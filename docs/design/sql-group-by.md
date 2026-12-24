# SQL GROUP BY 接入（GB2、GB4、E3、C2、B4、请求流水线）

DataFusion 适配器可以把分组聚合放到设备上执行，用的是 [GB1 / GB3 的设备哈希表](gpu-group-by.md)。

**目前需要显式开启**：`AdapterOptions::with_group_aggregate_placement(Placement::Device)`，默认仍由 DataFusion 在 CPU 上执行（包括 throughput 预设）。原因是 M1 上它还不是在所有基数下都比 4 分区的 DataFusion 快：请求流水线和参数共享之后是 0.75–1.31 倍，只有 1024 组仍然慢（E3 时 0.95–1.7 倍，GB4 时 1.0–2.0 倍，GB2 时 2.0–4.4 倍）；比 1 分区的 DataFusion 快 1.7–4.7 倍。见[限制](#限制)和[流水线报告](../experiments/benchmarks/gpu-group-by-pipeline.md)。

```sql
SELECT k, count(*), count(x), sum(x), min(x), max(x)
FROM t WHERE x >= CAST(0 AS INT)
GROUP BY k;
```

放置后，这一段计划变成一个 `CubeGroupAggregateExec`，在 EXPLAIN 里可以看到：

```
CubeGroupAggregateExec: keys=1, string_keys=0, aggregates=5, filters=1, input_upper_bound=..., max_groups=..., initial_groups=..., table_bytes=..., local_preaggregation=adaptive, fusion=hash_kernel, packed_keys=0, merge=device_table+device_grow+host_spill, partitions=1, ...
```

## 接受的形状

- **聚合节点**：一个 `Single` 或 `SinglePartitioned` 的 AggregateExec；或者一个完整的 `Final` / `FinalPartitioned ← [CoalescePartitions | Repartition]* ← Partial` 区域，两层的聚合表达式和输入 schema 必须一致。一个算子替换整个区域，直接读原始行，不会把 Partial 的中间状态当作原始行。
- **分组键**：1 到 16 个（C2），每个是 Int32 的 checked I32 表达式，或者一个字符串**列**（Utf8 / LargeUtf8 / Utf8View，按快照字典的码分组，输出时解码，见 [字符串](sql-strings.md)）。Int64、decimal、日期、时间戳和布尔也可以。`date_trunc` 和 `date_bin` 的键是从第一个值起的步数，不超过 64 个的月、季、年是它们的序号，输出时换回时间：组少，键的值域就小，放得进工作组内的小表。多个键用设备上的[宽键表](gpu-group-by.md#多列键c2)；值域都已证明的多个键字（字典码、有范围的 Int32 / Date32），如果各自值数加 NULL 的乘积不超过 `i32::MAX`，就打包成一个字（NULL 的位为 0，按混合进制编码，输出前解开；EXPLAIN 里的 `packed_keys`）。打包后的键按单字键处理，表按组数上界分配。不支持 grouping sets、ROLLUP 和 CUBE。字符串表达式键和 DataFusion 默认的环绕 I32 运算（例如 `k + 1`）留在 CPU 上。
- **聚合**：COUNT(*)、COUNT(expr)、SUM(Int32) → Int64、MIN / MAX(Int32)；Int64 和 decimal 的精确宽 SUM（[B1 / B2 / C1](../experiments/tpch-b1-b2-c1.md)）；decimal AVG（见 [Q1](../experiments/tpch-q1.md#decimal-avg)）。全局聚合也接受同样的 SUM 和 AVG。也可以没有聚合，`SELECT DISTINCT k` 就是这样。不支持聚合函数自己的 DISTINCT（见[对分组再聚合](#对分组再聚合)）、FILTER、ORDER BY 和 limit。字段的类型、可空性和名字与 DataFusion 一致。
- **过滤和投影**：聚合下面紧挨着的过滤和投影。计算列的投影（例如 DataFusion 为公共子表达式生成的 `__common_expr_1`）被代入键、参数和谓词，见 [Q1](../experiments/tpch-q1.md#计算列投影)；代入后放不上设备时，退回到在第一个计算列投影处停下。只引用一个字符串列的谓词在字典上求值，变成码区间（见 [字符串](sql-strings.md#谓词)）。E3 起，过滤条件和键、参数一起在哈希 kernel 里逐行求值，按原来的顺序：前面的过滤都通过的行，才计算后面过滤的错误。`AdapterOptions::with_group_fusion(false)` 时按原来的方式，在设备上依次做选择，再用单独的 kernel 求键和参数。
- **输入存储（8b）**：每个输入列按快照证明的值域（字典列按码数）选最窄的精确存储：值域跨度不超过 255 时存 1 字节（U8），不超过 65535 时存 2 字节（U16），存的是 `值 − 基准`。值域已经在 `0..=255`（或 `0..=65535`）里时基准为 0，否则基准取最小值。跨度更大的 Int64 / decimal 列在 I32 内时存 4 字节，其余列不变。kernel 读到的存储先零扩展成 I32，基准非零时再加上基准（一个 I32 参数），Int64 / decimal 列再扩展成 I64，所以每个程序看到的值都和原值相同。拼请求时编码，有效行的值超出存储时报 `ValueRange` 错误，不会截断；NULL 行存 0。TPC-H Q1 的 7 列由此从每行 28 字节变成 12 字节（168 → 72 MB）。融合 join 查找在设备上按 4 或 8 字节补 build 侧的列，所以这些列不存成 U8 / U16。存储宽度是 kernel 身份的一部分；输入缓存的 key 包含存储类型和基准。
- **行数上界**：与全局聚合相同，必须从不可变的 MemTable 快照证明。这个上界决定表的大小。如果查询里有 SUM，上界还必须不超过 2^32 − 1。
- **放置门槛**：`min_device_rows` 同样适用。

## 语义

- 每个出现过的组输出一行，顺序不确定（与 SQL 相同）。需要确定顺序时加 ORDER BY。输入为空时输出零行，这一点与全局聚合不同。
- NULL 键自成一组；多列键里每一列的 NULL 各自与同列的 NULL 相等。组内参数全为 NULL 时，SUM / MIN / MAX 为 NULL，COUNT 为 0。
- 执行时报告 checked I32 错误，CPU 不会重试，出错后也不输出任何行。
- 实际输入行数一旦超过证明的上界，查询就失败。

## 执行

1. **表的上限和初始大小**：`max_groups`（EXPLAIN 里的上限）取 `min(行数上界, 2^22)`。如果按表的实际布局算出的峰值放不进共享设备上限的一半，或者超出执行器预算的设备字节和输出行数，就把上限减半，直到放得下（最少 1024，否则留在 CPU）。峰值是上限那张表，加上它扩容之前那张容量最多一半的表（rehash 时两张表同时存在）。GB2 用每个聚合的最坏字数估算表大小，比实际大约 1.6 倍；GB4 按表自己的布局精确计算，所以 8M 行时上限仍是 2^20。这个峰值从流开始到结束一直挂在流的 lease 上。表一开始只建 `initial_groups = min(上限, 2^18)` 个组；第一个请求更长时（数据已在设备上时一个请求可以有 2^21 行），直接按这个请求建，免得马上扩容。
2. **合并输入**：DataFusion 的输入批次通常只有 8K 行，在 host 上先拼成请求，每个请求最多 `2^18 − 4096` 行；凑不满一个请求的余数留到下一个请求，不单独提交。一个请求在设备上运行时，host 同时拉取并拼接下一个请求（请求流水线）；下一个请求要等前一个完成才提交，所以同一时间最多一个请求在飞，顺序和错误都与逐个执行相同。拉取输入出错时，先等在飞的请求结束，它的错误先报告；在飞的请求失败后，下一次拉取后就停止拉取。少留的 4096 行，是给已有的组预留的空间：已有组数不超过约 4096 时，一个完整的请求仍然放得进初始表，不会因为请求大小就触发扩容。
3. **按剩余空间切块（GB4）**：累加之前，用“已认领的槽位数 + 2”和“自上次清空以来的行数”中较小的一个，作为表里现有组数的上界。完成时已经读过控制字并缓存，所以这一步不读回任何东西。
   - 如果“现有组数 + 剩余行数”超过当前表的上限，但没超过 `max_groups`，就在设备上把表扩容到能放下的最小的 2 的幂（不超过 `max_groups`；`grow`，一次 init 和一次 rehash kernel，不读回），然后继续。表越紧凑，探测和缓存越好：65536 组时，扩到 2^19 比直接扩到上限 2^20 快约 40%。例外是到目前为止至少四分之三的行都是新的组：以后多半也是，所以一次扩到上界，不再每个请求扩一次。
   - 如果超过了 `max_groups`，这个请求就只累加放得下的那一块行，剩下的行重新判断。
   - 只有当离上限的剩余空间小于 16K 行（并且小于剩下的行数）时，才把表 materialize 到 host 的哈希表里合并、清空后继续（溢出）。所以任何基数下结果都是精确的，而溢出只在组数真的接近上限时发生。
   - 每一块的工作是：上传，一个 kernel 完成过滤、键和参数求值以及累加（E3），然后一次完成等待，在这里检查错误。不融合时是上传、过滤选择、每个表达式一个 kernel、累加，完成后释放这一块的中间平面。
4. **自适应局部预聚合（GB4）**：每块完成后，按已认领的组数重新选择 GB3 的局部表。实际组数不超过 64 时，后面的块先在共享内存里预聚合（只在 GPU 上）。
5. **输出**：EOF 时用设备端压缩读回存在的组（GB4），读回量与组数成正比。还有未完成的批次、表也不大时，先猜组数不超过 4096：压缩和完成一起提交，错误、组数和组在一个来回里读回；猜错了再按实际组数读一次。如果中途溢出过，就把 host 上的部分结果也合并进来，然后按 session 的 `batch_size` 切成若干个 RecordBatch 输出，每个都转为流 lease 下的输出所有权。
6. **推迟完成**：计划能认领的槽位上界不超过上限和当前表时，第 3 步不读回已认领的槽位数。整段命中输入缓存、走融合 kernel 的请求只提交、不等完成：表持有输入句柄，下一次完成（host 请求或 materialize）按批次顺序检查错误，最多积累 64 个批次。没有命中缓存的上传也一样推迟，但它的输入字节要另外预留（失败就立即完成），而且一个流最多保留 8 个上传：再多时先等最老那个上传自己的工作（提交后立即取的 `sync_buffers` future，不等后面的批次），释放它的输入和预留，错误仍在下一次完成时按顺序检查。
7. **指标**：`group_spills`、`group_grows`、`group_fused_batches`（走融合 kernel 的块数）、`group_deferred_completions`（推迟完成的请求数）、`max_deferred_uploads` / `max_deferred_upload_bytes`（同时保留的未完成上传及其字节）、`output_groups`，以及 `dictionary_misses`（没有识别为快照数组、按值编码的数组数，正常为 0）。

## 对分组再聚合

DataFusion 把 `count(DISTINCT x)` 改写成两层：里层 `GROUP BY x` 去重，外层计数。两层都在设备上时，外层直接读里层的分组表，不读回分组（[nested.rs](../../src/datafusion/nested.rs)，EXPLAIN 里是 `input=groups_on_device`，指标是 `nested_groups`）：

- 里层表的每个槽位变成外层的一行。一个小 kernel 把键字拆成各列的值和有效位，外层的第一个谓词跳过空槽位。
- 外层可以有自己的键、过滤和聚合，也可以是全局聚合，但只能读里层的键列。读里层的 COUNT 或 SUM 时，分组照旧经过 host。
- 里层的键必须是一个字：一个 Int32、Date32、字符串（字典码），或范围小于 2^32 的 Int64 列，或者几个打包在一起的列。两个字以上的宽键在设备上可能把同一组存两次，只有 host 合并后才准确。
- 里层溢出过时，分组经过 host，结果相同。

## 对连接的结果分组

聚合的输入是设备上的哈希连接，而且构建侧的键唯一时，每个探测行最多匹配一行，所以不必先产生连接的结果：探测侧每行查一次表，取来的构建侧列就和探测侧自己的列一样长，直接进累加 kernel（[lookup.rs](../../src/datafusion/lookup.rs)）。内连接和右半、右反连接支持。没有匹配的行由一个 0 / 1 的标记列过滤掉。

- **字符串：** 两侧的字符串列都按各自的字典换成码。构建侧每个查询编码一次；同一个字符串视图只查一次字典，所以 50 万行、4 个不同值的列编码从 12 ms 降到 1 ms 左右。
- **全局汇总：** 没有 `GROUP BY` 时也这样做，条件是探测侧是内存快照，而且打开了输入缓存。
- **输入缓存：** 探测侧是快照时，它的键和参数列留在设备上，后面的查询不再上传。这时一次请求最多 2²¹ 行，请求少，来回也少。
- **过滤：** 过滤原来在连接下面执行，选中的行要读回来再上传。打开输入缓存时改成移到连接上面，作为查表前的一个谓词：没通过的行不查表，也不取列。样本里能通过的行少于 1/32 时不移，因为只上传很少的行更快。
- **缓冲区：** 取列的 kernel 每个构建侧列要一个输入和一个输出，没有 NULL 的列不带有效位。一个 kernel 绑不下就分几遍取。

## 只取前 k 组

`ORDER BY 一个聚合 LIMIT k` 只要 k 组，其余的不必离开设备（[group_top.rs](../../src/group_top.rs)，EXPLAIN 里是 `first_groups=k`，指标是 `first_groups_read`）：

1. 一个 kernel 给每个槽位算一个 14 位的名次：排序值的符号、指数和 7 位尾数。它只会把相差不到 1% 的值算成一样，不会颠倒顺序。同时用原子计数统计每个名次有多少组。
2. 另一个 kernel 从最高的名次往下加，找到第 k 组所在的名次。
3. 压缩 kernel 只写出名次不低于它的组，缓冲区是 4k 行，至少 4096 行。这三步一次提交，只读回一次。

上面的排序保留，所以相等的值、第二个排序键和 `OFFSET` 都由它处理，结果与读回全部组相同。

- **支持的排序值：** `count`、`sum`、`min`、`max`，升序或降序，NULL 在前或在后都可以。它必须是 64 位整数：`avg` 不行，每个值超过 32 位的 `sum` 也不行。中间只能隔着投影，隔着 `HAVING` 不行。
- **读回全部组的情况：** 组数不到 4k 或 1.6 万，键多于一个字，溢出过，或者太多组与第 k 组的名次相同。最后一种多花两个小 kernel 和一次读回。
- **`sum` 不会溢出 64 位才用它：** 由行数上界和取值范围证明。否则本该报溢出错误的组可能被略过。

## 限制

- **上传和 kernel 不能重叠。**流水线只把 host 的拉取、拼接和设备的 kernel 重叠；CubeCL 的上传会等流上已排队的工作完成，所以下一个请求的上传仍要等前一个 kernel。低基数时算子约 20–25 ms，执行器 API 含上传约 14 ms。
- **1024 和 65536 组仍有差距。**两边的 kernel 源码相同，SQL 每个请求的等待完成仍比执行器 API 长，原因还没有确定（见[流水线报告](../experiments/benchmarks/gpu-group-by-pipeline.md#剩下的差距)）。
- **表至少要能放下一个请求的新组。**安全条件“已有组数 + 本请求行数 ≤ 上限”让表比实际组数大不少（65536 组时扩到 2^19 组），稀疏的表探测和缓存都更差。
- **溢出仍然可能发生。**组数接近上限（行数上界、2^22 或预算决定）时，剩余空间不足 16K 行就会溢出到 host 合并。
- **单分区输出**：只输出一个分区，上层需要的话由 DataFusion 重新分区。

性能见 [GB2 报告](../experiments/benchmarks/gpu-group-by-gb2.md)、[GB4 报告](../experiments/benchmarks/gpu-group-by-gb4.md)、[E3 报告](../experiments/benchmarks/gpu-group-by-e3.md) 和[流水线报告](../experiments/benchmarks/gpu-group-by-pipeline.md)。

```sh
cargo test --release --locked --all-features --test all datafusion_group::
cargo test --release --locked --all-features --test all datafusion_strings::
```
