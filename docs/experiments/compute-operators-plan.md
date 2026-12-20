# 计算密集算子规划：GROUP BY、hash join、排序 / top-k、表达式融合（2026-12-08）

## 1. 为什么转向计算密集算子

H 阶段之后，吞吐预设下四个聚合场景都比单分区 CPU 快，但时间分布显示 GPU 只在做很少的计算：

- 8M / 256K 的 warm 约 9.4 ms，其中 GPU 执行只有 1.6–2.4 ms（[R3 归因](benchmarks/sql-r3-attribution.md)）。其余是设备线程上串行的复制、launch、每个窗口约 260 µs 的往返和 SQL 规划。
- 现在设备上只跑全局 COUNT / SUM / MIN / MAX、过滤和投影。每读一个字节只做一两次运算，属于带宽型负载，Apple Silicon 的 CPU 也能跑满内存带宽。
- 另做的零拷贝探针（`newBufferWithBytesNoCopy` 包住 Arrow 内存）显示：新包装的页在第一次 GPU 使用时要映射，在 1 MiB plane 上与今天的 memcpy 成本相当，剩下那次复制基本省不掉。

继续削减固定开销的空间已经不大。要让 GPU 有实质优势，必须让每字节输入上的计算更多，并让中间状态留在设备上。本文规划四个方向，按价值和依赖关系排序：

| 顺序 | 方向 | 计算强度来源 | 主要复用 | 新增前提 |
|---|---|---|---|---|
| 1 | GROUP BY（GPU 哈希聚合） | 每行一次哈希、探测和多次原子更新；状态常驻设备 | 表达式 kernel、选择、checked I32、预算 | 设备原子操作、哈希表 ABI |
| 2 | 表达式融合（CASE、算术链） | 多个表达式一次读入、寄存器内计算 | `emit_scalar`、FusedPlan | CASE / 比较 / 类型扩展 |
| 3 | hash join probe 端 | 每行一次探测和比较，构建端常驻设备 | GROUP BY 的哈希表 | 构建端上传、输出放大 |
| 4 | 排序 / top-k | O(n log n) 比较 / 交换 | 选择、行号输出 | 分块排序、归并 |

GROUP BY 排在第一位：它是 SQL 里最常见的计算密集算子，能直接复用已有的聚合语义和窗口机制，哈希表又是 join 的基础。

## 2. GROUP BY（GPU 哈希聚合）

### 2.1 语义范围

与现有全局聚合（[SQL 聚合](../design/sql-global-aggregates.md)）对齐，只增加分组：

- 分组键：一个 I32 表达式，可为 NULL。按 SQL 规则，所有 NULL 键归为同一组。
- 聚合：COUNT(*)、COUNT(expr)、SUM(I32) → I64（精确加宽）、MIN / MAX(I32)。空组不存在；一个组内参数全为 NULL 时，SUM / MIN / MAX 为 NULL，COUNT 为 0。
- checked I32 参数和键的溢出错误照常报告，不会被分组掩盖。
- 输出行顺序在 SQL 中没有定义。执行器 API 按槽位顺序输出（顺序扫描读回的表），需要确定顺序时调用 `GroupedResult::sorted()`（键升序，NULL 组排最后）。
- 暂不支持：F32 SUM（原子加的顺序不确定，与现有确定性规约冲突）、多列键、DISTINCT、HAVING 下推、GROUPING SETS。

### 2.2 设备哈希表

采用开放寻址、线性探测，容量 `C` 是 2 的幂。键单独一个平面（探测只碰它）；聚合状态按槽位连续存放：槽位 `s` 占用 `s × stride` 起的 `stride` 个字，一行的所有更新落在同一两条 cache line 上。

| 数据 | 位置 | 初值 | 更新方式 |
|---|---|---|---|
| 键 | `keys[C]` | `0xFFFF_FFFF`（空） | `atomic_compare_exchange` 认领 |
| 行数，即 COUNT(*) | 槽位第 0 字 | 0 | `atomic_add(1)` |
| 可空参数的有效计数 | 每个不同参数一字 | 0 | `atomic_add(1)`，同一参数的 COUNT / SUM / MIN / MAX 共享 |
| SUM 低 / 高字 | 两字 | 0 | 两次 `atomic_add`，见下文 |
| MIN / MAX | 一字 | 符号位翻转后的 `i32::MAX` / `i32::MIN` | 无符号 `atomic_min` / `atomic_max` |
| 控制字 | 独立 4 字 | 0 | 已认领组数、溢出标志 |

- **MIN / MAX 的编码。** 存的是 I32 位模式异或 `0x8000_0000`。翻转符号位后，无符号顺序等于有符号顺序，所以全部状态都能放在同一个 `atomic<uint>` 缓冲里。
- **相同参数只算一次。** 同一个准备好的表达式（克隆）作为多个聚合的参数时，只求值一次，有效计数也只维护一份。不可空参数的计数直接用行数字。

- **哨兵冲突。** I32 的所有取值都是合法键，所以 `0xFFFF_FFFF`（即 -1）不能放进 `keys`。键 -1 和 NULL 各自使用固定的额外槽位 `C` 和 `C + 1`，不进入哈希探测。
- **认领。** 一行的键 `k` 从 `h = fmix32(k) & (C - 1)` 开始，`old = CAS(keys[h], EMPTY, k)`。`old` 为空（认领成功）或等于 `k`（组已存在）时找到槽位，否则 `h + 1` 继续。键一旦写入就不再改变，所以不需要等待其他线程，也就不存在 SIMD 组内自旋死锁的问题。认领成功时 `atomic_add(groups, 1)`。
- **有界探测。** 探测最多 `C` 次。表满时置溢出标志并放弃这一行，结果在完成时报错，不会静默丢行。
- **容量。** 调用方给出 `max_groups`，`C = next_pow2(2 × max_groups)`，负载因子不超过 0.5。完成时如果已认领组数超过 `max_groups`，同样报错。
- **SUM 的 64 位累加。** M1 没有 64 位原子操作。每个值拆成低 32 位 `lo` 和符号扩展的高 32 位 `hi`：`old = atomic_add(low, lo)`；若 `old + lo` 回绕（`< old`）则进位 1；然后 `atomic_add(high, hi + carry)`。加法可交换，每次进位都在同一次低位相加时确定，所以结果按 2^64 取模精确。在总输入行数不超过 2^32 − 1 的界下（与现有 SUM 证明相同），真实和一定落在 I64 内。
- **计数宽度。** 计数是 U32。表在多个批次间累加时，总行数同样受 2^32 − 1 的界限制，超过时提交前就拒绝。

### 2.3 执行流程

1. **建表。** 分配所有平面，用一个初始化 kernel 写入初值，不经过 host 上传。
2. **逐批累加。** 对每个常驻批次（可带选择结果）：
   - 复用现有表达式 kernel 计算键和每个参数的 value / validity 平面。有选择时用 `project_selected`，结果已按选择压缩，行数由设备上的 count 控制。
   - 一个哈希聚合 kernel：每个线程处理一行，求槽位，然后更新 `rows` 和每个聚合的状态平面。
   - 表达式的错误平面和中间平面都保留到完成时检查，与全局聚合一致。
3. **完成与读回。** 同步，按提交顺序检查表达式错误，再读控制字检查溢出，然后一次读回键平面和状态平面。host 按槽位顺序扫描，只保留行数非零的槽位，解码 I64 和 NULL。

与全局聚合的关键区别：**状态在批次之间留在设备上**，整次查询只有一次读回，没有逐批的 host 合并。

### 2.4 分阶段交付

| 阶段 | 内容 | 验收 |
|---|---|---|
| **GB1（已完成）** | 设备哈希表（槽位连续存放）、初始化 / 累加 kernel、执行器 API（`group_table` → `accumulate[_selected]` → `materialize`）、单个 I32 键、上述 5 种聚合、相同参数去重、`max_groups` 上界与报错、预算接入 | CPU 与原生 Metal 上和独立 oracle 完全一致：NULL 键、键 -1、`i32::MIN/MAX`、全 NULL 组、多批累加、选择、溢出报错、checked 错误；微基准见 [GB1 报告](benchmarks/gpu-group-by-gb1.md) |
| **GB2（已完成）** | DataFusion `CubeGroupAggregateExec`：接受单个 Int32 分组列的 `Single` / `SinglePartitioned` 和 `Final(Partitioned) ← Partial` 区域；从 MemTable 快照证明行数上界；按请求判断表是否会溢出，可能溢出时先把表读回 host 合并、清空后继续，所以任意基数都正确；输入拼成 256K 行的请求。**需要显式开启**（`with_group_aggregate_placement(Placement::Device)`），默认仍在 CPU | SQL 结果与 DataFusion 一致（1 / 4 分区、过滤、空输入、溢出合并）；EXPLAIN 字段；筛选见 [GB2 报告](benchmarks/gpu-group-by-gb2.md)。契约见 [SQL GROUP BY](../design/sql-group-by.md) |
| **GB3（已完成）** | 线程组共享内存预聚合：`max_groups ≤ 64` 时先在 threadgroup 内合并，再一次性写全局表；全局探测先读键再 CAS。扫描显示从 128 组起预聚合不再有收益，所以阈值比原计划的 1K 低 | 低 / 中 / 高基数的筛选，见 [GB3 报告](benchmarks/gpu-group-by-gb3.md) |
| **GB4（已完成）** | 设备端结果压缩（只读回存在的组）；设备端扩容（rehash 到更大的表，`MAX_GROUPS` 提高到 2^22）；SQL 表从 2^18 组开始按 2 的幂扩容、请求按剩余空间切块、只在接近上限时溢出；按实际组数自适应启用 GB3 的局部表；SQL 表大小按实际布局精确计算。键与参数融合进哈希 kernel 当时没有做，之后在 E3 完成 | 读回字节、扩容 / 溢出次数和 p50，见 [GB4 报告](benchmarks/gpu-group-by-gb4.md) |
| GB5 | 多列键（键打包或独立比较）、F32 MIN / MAX（用有序位键做原子 min / max） | 语义测试 |

### 2.5 风险与对策

- **原子争用。** 低基数时大量线程更新同一个地址，Apple GPU 的全局原子吞吐会成为瓶颈。GB1 先测量低 / 中 / 高三档基数，再决定 GB3 的阈值。
- **基数未知。** SQL 规划时不知道分组数。GB1 由调用方给 `max_groups`；GB2 用“表满时 flush 到 host”保证正确性，上界只影响性能，不影响结果；GB4 先在设备上扩容，只在接近上限时才 flush。
- **读回量。** GB1 读回整张表（C + 2 个槽位）。高基数时这部分开销不小（100 万组时约 11 ms）。GB4 起改为设备端压缩，只读回存在的组。
- **CPU 后端。** CubeCL CPU 后端经 LLVM 支持同样的原子操作。测试在两个后端都跑。
- **确定性。** 槽位位置取决于线程调度，但每个组的状态是可交换运算的结果，与顺序无关。`sorted()` 之后完全确定。

## 3. 表达式融合（CASE 和算术链）

现状：`FusionMode::Auto` 已经把过滤谓词和聚合参数融合进一个 kernel（`aggregate/fused.rs`，用 `emit_scalar` 内联表达式）。投影仍是每个表达式一个 kernel，CASE 不支持。

规划：

- **E1 CASE WHEN。** 在 `Expr` 中加入 `Case { branches: [(Bool, T)], else: T }`，按 SQL 三值逻辑求值：条件为 NULL 视为假；checked I32 只对选中的分支报告溢出（未选分支不得报错）。用 `SelectOp` 生成无分支代码，但溢出标志也要按分支选择。
- **E2 多输出投影融合。** 一个 kernel 读一次输入、写多个输出平面，共享公共子表达式。`merge_programs` 已有公共子表达式合并的基础。
- **E3 与 GROUP BY 融合（已完成）**：键、参数、谓词在哈希 kernel 里一次求值，每批一个 launch，不写逐行的中间平面，也不做选择；错误按谓词顺序、再到键和参数报告。超过 384 个节点的程序走原来的分平面路径（M1 上更长的链在哈希 kernel 里编译得很差）。SQL 默认启用。见 [GROUP BY 契约](../design/gpu-group-by.md) 和 [E3 报告](benchmarks/gpu-group-by-e3.md)。
- **SQL GROUP BY 请求流水线（已完成）**：一个请求在设备上运行时，host 拉取并拼接下一个请求；分别准备的等价参数共享表里的字（SQL 每组从 9 个字降到 6 个）。SQL 设备 4 分区相对 DataFusion 4 分区从 0.96–1.73 倍降到 0.75–1.31 倍。见[流水线报告](benchmarks/gpu-group-by-pipeline.md)。

验收：与 CPU 语义一致（尤其是 NULL 和溢出在未选分支中的行为）；launch 数下降；用一个有 8–16 个算术节点和 CASE 的投影做筛选。

## 4. hash join 的 probe 端

前提：GB1 的哈希表 ABI 与 GB2 的 DataFusion 接入经验。

- **范围。** 等值内连接，单个 I32 键，构建端（小表）行数有证明的上界，并且能整体放进设备内存。探测端流式按批处理。
- **构建。** 构建端上传一次，用同样的 CAS 认领建键表；重复键用“首行索引 + next 链”或“计数 + 前缀和 + 行号数组”两种布局之一。倾向后者：probe 时可以直接算出输出位置。
- **探测。** 每个探测行查表得到匹配数，第一遍算出每行匹配数并做前缀和，第二遍写出（探测行号，构建行号）对。输出放大由设备 count 控制，不在提交时读回。
- **物化。** 复用选择 / 投影的 gather，把两侧列按行号对取出。
- **风险。** 输出行数事先未知（需要两遍或分块）；重复键倾斜；DataFusion 的 HashJoinExec 有分区模式和动态过滤，接入面比聚合大。第一版只接受 `CollectLeft` 模式。

## 5. 排序 / top-k

- **top-k 先行。** `ORDER BY x LIMIT k`（k ≤ 1024）比全排序更常见，也更适合 GPU：每个线程组维护本地 top-k（bitonic 网络），再归并各组结果，最后在 host 合并为 k 行。只读回 k 个（键，行号）对。
- **全排序。** 键 + 行号按块做 bitonic 排序，再多轮归并；或者对 I32 键做基数排序（4 轮，每轮 8 位：直方图 + 前缀和 + 散射）。基数排序的计算量与数据无关，更适合 GPU。
- **NULL 与稳定性。** NULLS FIRST / LAST、ASC / DESC 都通过编码有序键实现；行号作为次键，保证稳定。
- **风险。** 全排序需要输入完整驻留，受设备内存和 host 上界约束；超出时只能分块排序后在 host 归并。

## 6. 节奏与测量

- 每个阶段一个 PR，按 [next-stage §6](metal-performance-next-stage.md) 的精简协议测量：功能阶段先给出正确性测试和微基准，接入 SQL 的阶段再做单项筛选和 CPU 对比。
- 每个 PR 都要说明适用范围（单分区 / 单查询，H3 的限制依然成立），不把微基准当作 SQL 端到端结论。
