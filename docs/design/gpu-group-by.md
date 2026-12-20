# 设备哈希 GROUP BY（GB1、GB3、GB4、E3、C2）

GB1 在执行器层提供分组聚合：一张常驻设备的哈希表，可以跨任意多个常驻批次累加，整次查询只在最后读回一次。DataFusion 接入（GB2）见 [SQL GROUP BY](sql-group-by.md)。

```rust
use cuberel::{Aggregate, Batch, ColumnData, DataType, Executor, Field, Parameters, Schema, col, prepare};

let schema = Schema::from_fields(
    &[
        Field::new("k", DataType::I32).with_nullable(true),
        Field::new("x", DataType::I32).with_nullable(true),
    ],
    &[],
)?;
let key = prepare(&col("k"), &schema)?;
let x = prepare(&col("x"), &schema)?;
let mut table = executor.group_table(
    &key,
    &[
        ("n", Aggregate::CountStar),
        ("valid", Aggregate::Count(x.clone())),
        ("total", Aggregate::Sum(x.clone())),
        ("lo", Aggregate::Min(x.clone())),
        ("hi", Aggregate::Max(x)),
    ],
    1024, // max_groups
)?;
for batch in &resident_batches {
    // or accumulate_filtered(batch, &[predicate, ...], ..) / accumulate_selected
    table.accumulate(batch, &Parameters::new())?;
}
let groups = table.materialize()?.sorted();
```

## 语义

- **键**：一个 I32 表达式，可以为 NULL；所有 NULL 键归为一组。键 -1 与其他值一样是普通的组。
- **聚合**：COUNT(*)、COUNT(expr)（任意类型）、SUM(I32) → I64（精确加宽）、MIN / MAX(I32)。组内参数全为 NULL 时，SUM / MIN / MAX 为 NULL，COUNT 为 0。F32 的 SUM / MIN / MAX 在建表时就被拒绝。
- **输出**：每个存在的组一行，顺序不确定（与 SQL GROUP BY 相同）。`GroupedResult::sorted()` 按键升序排列，NULL 组排最后。
- **选择**：`accumulate_selected` 只累加选中的原始行；提交时不读回选择计数。
- **检查**：键和参数的 checked I32 溢出照常报告。

## 上界与错误

- `max_groups` 取值为 1 到 `MAX_GROUPS`（2^22，GB4 之前是 2^20）。表容量 `C = next_pow2(2 × max_groups)`，另有键 -1 和 NULL 两个固定槽位。
- 一张表累计接受的输入行数不超过 `MAX_GROUP_INPUT_ROWS`（2^32 − 1）。在这个界下，U32 计数精确，I64 SUM 不会越界（与全局 SUM 的证明相同）。超出时，这一批在提交前就被拒绝。
- 错误都在 `complete()` 或 `materialize()` 时报告，顺序是：
  1. 键或参数的 checked 错误：最早的批次优先，同一批次内取最小行号；
  2. 组数超过 `max_groups`，报 `GroupLimitExceeded`。表满导致探测失败时也报这个错误，不会静默丢行。
- 报告过错误的表会被标记为失败，之后的所有调用都返回错误。

## 设备布局与算法

- **键平面**：`C` 个字，初值 `0xFFFF_FFFF`。一行从 `fmix32(key) & (C − 1)` 开始线性探测。每个槽位先读键字：已经是自己的键就直接使用，是别的键就继续探测，只有空槽才做一次 compare-exchange 去认领（GB3 起）。已有组的行因此从不写键字，热点键上没有 CAS 争用。键写入后不再改变，所以不需要等待其他线程，也就不会出现 SIMD 组内自旋死锁。最多探测 `C` 次。
- **状态平面**：按槽位连续存放，每个槽位 `stride` 个字。第 0 字是行数；每个不同的可空参数一个有效计数字；SUM 占两字（低、高），MIN / MAX 各占一字。
- **SUM**：低字原子加上值，从返回的旧值判断是否进位；高字原子加上符号扩展加进位。结果按 2^64 取模精确。
- **MIN / MAX**：存 I32 位模式异或 `0x8000_0000`，用无符号原子 min / max。初值分别为翻转后的 `i32::MAX` 和 `i32::MIN`。
- **参数去重**：相同的参数程序只求值一次，并共享有效计数。克隆的程序，以及分别准备、但节点、schema 和根都相同的程序（SQL 为 `count(x)`、`sum(x)`、`min(x)`、`max(x)` 各翻译一次，得到的就是这种）都算相同。只有字面量参数名不同的程序（SQL 按聚合给字面量起名）不合并。
- **初始化**：一个 kernel 写入所有初值，不经过 host 上传。
- **线程组预聚合（GB3）**：在 GPU 上，`max_groups ≤ 96` 时启用（CPU 后端从不启用；2026-12-12 之前是 `≤ 64`）。
  - 每个线程组负责连续 16 个 tile，即 `16 × cube_dim` 行。
  - 先把这些行累加到共享内存里的局部表：`next_pow2(⌈4/3 × max_groups⌉)` 个哈希槽位，至少 16、至多 128（每个可能的组都放下时最多四分之三满），外加 -1 和 NULL 两个固定槽位。局部表的结构与全局表相同，也使用同样的原子操作。2026-12-12 之前是“最多半满、至少 64 个槽位”：每个线程组都要初始化并合并全部局部槽位，状态宽时（TPC-H Q1 有 16 个聚合）这份固定开销比更满的表多出的探测还贵（[路线 #5](../experiments/gpudb-roadmap.md)）。
  - 一个 barrier 之后，每个非空的局部槽位只合并进全局表一次：
    - 计数直接相加；
    - SUM 的低字相加后，把进位加到高字；
    - MIN / MAX 做一次原子 min / max。
  - 局部表最多探测 32 次。仍找不到位置的行直接走全局路径，所以局部表只影响全局原子的次数，不影响结果。
  - 阈值来自 M1 上的扫描：1–32 组时局部表把耗时降到 9–10 ms（全局路径为 13–58 ms）；从 128 组开始没有收益，更大的局部表只会增加每个线程组的初始化和合并开销。见 [GB3 报告](../experiments/benchmarks/gpu-group-by-gb3.md)。
- **压缩读回（GB4）**：`materialize` 先完成，再启动一个压缩 kernel：每个槽位一个线程，行数非零的槽位用原子计数领取一个输出位置，写出一行 `[槽位号, 键字, stride 个状态字]`。输出缓冲按“已认领槽位数 + 2”分配，这是组数的精确上界；读回一次，读计数和这些行。固定槽位按槽位号解码为 -1 和 NULL。因此读回量与实际组数成正比，不再与容量 `C` 成正比；代价是两个很小的 launch（清零计数、压缩）。输出顺序由原子决定，不再是槽位顺序（本来就是未定义的）。
- **设备端扩容（GB4）**：`grow(max_groups)` 先完成，再分配一张容量更大的新表（一个 init kernel），然后一个 rehash kernel 把旧表每个非空槽位合并进去：哈希槽位按键在新表里重新探测、认领，固定槽位映射到新表的固定槽位，状态用 GB3 的合并规则（计数相加、SUM 带进位、MIN / MAX 原子 min / max）。不读回任何东西，旧表在下次完成时释放。容量不变时只提高上限。扩容后按新上限重新选择局部预聚合计划。已报告过错误的表不能通过扩容恢复。
- **自适应局部预聚合（GB4）**：`adapt_local_plan()` 按上次完成时已认领的组数（而不是上限）选择局部表。大表如果实际只见过 ≤ 64 个组，后续批次也会在共享内存里预聚合；组数变多后自动关掉。完成时已经读过控制字，所以不需要额外读回。
- **每批的工作（E3 起）**：一个累加 kernel。键、每个不同的参数和各个过滤谓词都在这个 kernel 里，从批次的列逐行求值（与全局聚合的融合 kernel 一样用 `emit_scalar` 内联），不写任何逐行的中间平面，也不做选择。
  - `accumulate_filtered(batch, predicates, ..)`：一行只有在每个 Bool 谓词都为 TRUE 时才累加（NULL 视为不通过），与依次过滤等价。
  - **错误**：每个谓词一个错误字，再加一个键和参数共用的错误字，各自记录溢出的最小行号（原子 min，初值 `0xFFFF_FFFF`）。谓词只在前面的谓词都通过的行上计数溢出，键和参数只在通过所有谓词的行上计数。完成时这些字和控制字一次读回，按批次顺序、谓词顺序、再到键和参数报告，与依次选择再投影的报告顺序相同。
  - **回退**：程序的输入声明不一致、输入加 4 个表缓冲超过设备的 buffer 绑定上限，或者键、参数和谓词合计超过 384 个表达式节点时，走原来的路径。最后一条来自 M1 上的测量：深度 112 的链（449 个节点）融合后仍更快，深度 128（513 个节点）在哈希 kernel 里却慢到 76–690 ms（不融合为 41–50 ms）。原来的路径是：每个不同的表达式一个 kernel（有谓词时先做选择链），累加 kernel 读这些平面，平面保留到完成时检查错误。`set_fusion(false)` 强制走这条路径，用于对照。`accumulate_selected` 也总是走这条路径。
  - 融合 kernel 的输入缓冲数只取决于用到的列，不再随聚合个数增长，所以聚合个数不再受“每个参数一个平面”的 buffer 绑定数限制。

## 多列键（C2）

`Executor::group_table_keys(&[key, ...], aggregates, max_groups)` 接受 1 到 `MAX_GROUP_KEYS`（16）个 I32 键表达式。一个键时就是上面的单键表；两个及以上用“宽键”布局。结果里 `GroupedResult::keys` 是第一列，`extra_keys` 是其余各列，`key(row)` 取一行的整个键；`sorted()` 按各列依次升序，每列的 NULL 排在该列所有值之后。

- **相等**：各列逐一相等；同一列的 NULL 彼此相等（SQL GROUP BY 的语义）。任何位模式（包括 -1）都只是数据，宽键不使用固定槽位。
- **键平面**：每个槽位 `1 + W` 个字：一个标签字，然后 `W` 个键字。每个键列一个字（NULL 时写 0）；只要有一列可空，再加一个 NULL 掩码字（第 i 位表示第 i 列为 NULL）。
- **标签**：键字的哈希（从种子开始，每个字异或后 fmix32）取 31 位，最低位清零为“写入中”，置 1 为“就绪”；两者都不可能等于 `EMPTY`。探测从 `哈希 & (C − 1)` 开始。
- **认领**：读到 `EMPTY` 的槽位，用 compare-exchange 把标签从 `EMPTY` 换成自己的“写入中”标签；成功的线程紧接着用原子交换写入键字，再写“就绪”标签。这段是直线代码，认领者自己从不等待。
- **查找**：标签不同就继续探测，不读键字；是自己哈希的“就绪”标签就比较全部键字，相同即找到，不同则继续；是自己哈希的“写入中”标签就原地重试（重试也计入探测上限）。
- **Metal 上的一个坑**：重试时如果用普通的 relaxed 原子 load 读标签，Metal 可能一直返回旧的缓存行，另一个 SIMD 组的线程就永远看不到“就绪”，探测耗尽后报 `GroupLimitExceeded`（CPU 后端没有这个问题，单个 SIMD 组内也不出现）。所以重试时改用“原子 OR 0”读标签（读-改-写总是读到最新值）；第一次探测仍是普通 load，热点组上不增加读-改-写。单键表不受影响：它从不依赖 load 读到新值才能前进（读到旧的 `EMPTY` 时 compare-exchange 会返回真实值）。
- **重复键的兜底**：如果比较键字时读到旧值，同一个键可能占两个槽位。`materialize` 在 host 上按整个键合并重复的行（计数相加、SUM 环绕相加、MIN / MAX 取极值），所以结果总是精确的；扩容时 rehash 也会把重复的槽位合并。测试里认领数与实际组数完全一致，没有观察到重复。
- **局部预聚合、扩容、压缩读回**：与单键相同。局部表的键平面也是每槽 `1 + W` 字（共享内存预算按此计算）；合并和 rehash 从源槽位读出键字，重新计算哈希后在目标表里查找或认领；压缩读回每行是 `[槽位号, W 个键字, stride 个状态字]`。
- **不融合的路径**：每个键列一个表达式平面（值和有效性），ABI 为 `每个键列的（值，有效性），选择计数，控制，键，状态，参数...`。
- **性能**：[测量报告](../experiments/benchmarks/gpu-group-by-c2.md)里，SQL 设备 4 分区相对 DataFusion 4 分区，Q1 形状（两列字符串键，4 组）是 1.28 倍，两列 Int32 键、65536 组是 1.18 倍。

## 预算与计数

- 建表时按整张表计入预算：`partial_bytes = device_bytes = (C × k + (C + 2) × stride + 4) × 4`，其中 `k` 是每槽的键平面字数（单键为 1，宽键为 `1 + W`），`output_rows = max_groups`。每批另按现有规则计入表达式平面。
- `GroupTableStats` 报告容量、表字节数、批次数、输入行数、局部表的槽位数（`local_slots`，0 表示不使用）、扩容次数（`grows`），以及走融合 kernel 的非空批次数（`fused_batches`）。融合批次只额外计入错误字（每个谓词 4 字节，再加 4 字节）。局部表只占共享内存，不计入设备预算。扩容时按新表重新检查预算；rehash 期间新旧两张表同时存在。
- 读回是一次 API 调用，读压缩后的计数和行。控制字在完成时单独读一次，并缓存下来：`groups_upper_bound()` 在没有待完成批次时不读回任何东西。

## 限制

- 键只能是 I32（字符串列按字典码，见 [字符串](sql-strings.md)），不支持 I64 键、F32 SUM / MIN / MAX、DISTINCT。
- 65 到约 128 组之间不使用局部表（槽位按负载 0.5 计算要 256 个），这一段仍有一些全局原子争用。
- CPU 后端在共享内存上做原子操作和 barrier 非常慢，比全局原子慢几个数量级，所以 CPU 上总是走全局路径。
- 融合 kernel 里，谓词和键 / 参数之间的公共子表达式会各算一次（谓词各自单独求值）。

性能测量见 [GB1 报告](../experiments/benchmarks/gpu-group-by-gb1.md)、[GB3 报告](../experiments/benchmarks/gpu-group-by-gb3.md) 、[GB4 报告](../experiments/benchmarks/gpu-group-by-gb4.md)、[E3 报告](../experiments/benchmarks/gpu-group-by-e3.md) 和[流水线报告](../experiments/benchmarks/gpu-group-by-pipeline.md)（参数共享）。每行计算量（聚合个数、表达式深度）对设备收益的影响见 [计算强度报告](../experiments/benchmarks/gpu-group-by-intensity.md)。
