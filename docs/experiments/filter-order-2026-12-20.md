# 过滤条件分级：Q12（2026-12-20）

**结论：** TPC-H SF10 Q12 405 → 157 ms（−61%），Q19 222 → 93 ms（−58%，靠键位图测试放到第一级），21 题合计 4871 → 4459 ms（−8.5%），其他题没有确认变化。ClickBench 改写了 8 题（Q23、Q37–Q43），重复执行都变快，`CounterID = 62` 那几题快 18–56%；Q22 判断为不改写。

## 问题

Q12 在 main 上约 240 ms，算子 CPU 时间约 97% 花在一个 `FilterExec` 上（1.4 s CPU）。它的条件按 SQL 的写法排列：

```sql
l_shipmode IN ('MAIL', 'SHIP')
AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
AND l_receiptdate >= DATE '1994-01-01' AND l_receiptdate < DATE '1995-01-01'
```

DataFusion 对 `a AND b` 的求值（`datafusion-physical-expr` 的 `binary.rs`）：

- 先在整个批次上算 `a`；
- 如果通过 `a` 的行不超过五分之一（`PRE_SELECTION_THRESHOLD = 0.2`），把这些行拷成一个新批次，在上面算 `b`，再把结果按行散回整个批次；
- 否则在整个批次上算 `b`。

Q12 第一个条件是两次字符串比较，留下 29% 的行，超过五分之一，所以字符串在全部 6000 万行上都要比较。日期条件很便宜，`l_receiptdate` 的范围只留七分之一的行。

在 SF10 lineitem 的真实数据上单核测量，每行耗时：

|表达式|ns/行|
|---|---:|
|日期比较（列对常量、列对列）|0.24|
|`l_shipmode = 'MAIL'`（Utf8View；Utf8 是 5.2）|3.9|
|`l_shipmode IN (...)`（两次比较的 OR）|7.9|
|`ge AND lt` 两个日期条件|0.43|
|原写法的整个条件|15.9|
|把日期条件提到前面，仍是一个过滤算子|7.5–7.9|
|`filter_record_batch`，5 列，留 14%|1.09|

只重排、仍放在一个 `AND` 里，从 15.9 降到 7.5–7.9：每个走“先选再散回”的 `AND`，散回整个批次就要约 1.6 ns/行，比六次日期比较还贵。

## 做法

新改写 `src/datafusion/filter_order.rs`，在 CPU 改写里放在聚类聚合之后、共享子树之前（`Rewrites::apply`）。它把内存快照上的一个 CPU 过滤拆成一串过滤算子（“分级”）：

- 便宜、筛掉行多的条件先算；
- 每一级只在前一级留下的行上算，输出只保留后面各级和最终输出要用的列；
- 后面各级不再散回，前一级留下多少行就处理多少行。

**测量。** 每个条件在快照的样本上真实执行一次并计时（取 3 次里最快的一次），这个样本就是行数估计用的那份，共 4096 行。每个前缀留下多少行，直接在样本上把各条件的位图相与来数，不把各条件的选择率当成相互独立再相乘。每个输入列还测两种拷贝的代价：

- **选取**：`filter_record_batch`，DataFusion“先选再散回”时这样拷；
- **输出**：选取之后再进 `BatchCoalescer` 攒成整批，过滤算子的输出这样拷。

输出拷贝在快照的原始切片上测（4 个整批、每 8 行留 1 行），减去同样调用一行不留的时间，去掉每次调用的固定开销。在切片上测是关键：切片里 string view 的缓冲区比切片本身大得多，`BatchCoalescer` 会把字符串正文拷出来。ClickBench 的 `URL` 每留一行要 10 多 ns，日期只要约 1 ns。

**选择。** 不超过 7 个条件时尝试所有顺序；对每个顺序，用动态规划决定在哪里切级。一级的代价按 DataFusion 的左深 `AND` 语义计算：留下的行不超过五分之一时，按“散回 1.6 ns/行 + 留下的行乘以条件和选取的代价”，否则按条件在整个输入上的代价；再加上每行 0.15 ns 扫描掩码和留下的行的输出拷贝。只依赖“前面跑过哪些条件”、不依赖顺序的量（留下的比例、后面要用的列的拷贝代价）按子集预先算好，6 个条件的搜索约 0.2 ms。估计不超过原写法的 80% 才改写。

**记住。** 测量结果和选择按“谓词、投影、输入 schema、快照首尾批次的列”记在一个 64 项的表里（快照用弱引用，地址不会被复用），同一个查询再规划时不再测量，计划也和第一次一样。第一次约 0.2–1 ms，之后约 10 µs。

**安全。** 原写法的顺序可能挡住了会出错的行：`b <> 0 AND a / b > 1` 换序后就会除零。所以只改写每个条件都不会出错的过滤：比较、`IN`、`LIKE`、`NOT`、`IS [NOT] NULL`、`AND`/`OR`、加宽的类型转换、数值的 `+`、`-`、`*`（DataFusion 溢出时回绕，不报错）。有除法、函数调用或其他表达式就不动。共享子树（`SharedSubplanExec`）下面也不动：它们按子树的结构去重。

**门槛。** 预设只改写 400 万行以上快照上的过滤（`THROUGHPUT_FILTER_ORDER_ROWS`）。TPC-H 的 part 表（SF10 200 万行）上，Q2 分级后反而慢约 1 ms：每行省下的几纳秒抵不过规划和多一个算子的开销。

**规划开销。** 第一版放在所有改写之后，分级后祖先节点要重建，`CachedJoinResultExec` 和 `KeyBitmapJoinExec` 会重新计算键，多花约 1.1 ms。现在放在共享子树和缓存相关改写之前，行数估计的缓存（`estimate.rs` 的 `Passing`）也扩展到了过滤链，规划多出的时间只剩测量本身。

**与键位图的配合（TPC-H Q19）。** 键位图（`key_bitmap.rs`）把 join 构建侧的键记成位图，交给探测侧的扫描去测，原来只认“扫描或扫描上的一个过滤”。Q19 的 lineitem 过滤分级之后，键测试只能套在最上面一级外面，下面两级的字符串比较照样在 6000 万行上做，Q19 从约 230 ms 变成 378 ms。现在 `push`（和与它对应的 `scan_of`、`detached`）穿过分级，把键测试放到第一级上：先测键（Q19 只留下极少的零件），第一级的条件只算留下的行，后面各级更少。`tests/datafusion_filter_order.rs` 的 `key_tests_before_the_stages` 覆盖这个形状。

**第一版用固定权重，ClickBench Q22、Q23 变慢。** 最初按表达式类型给固定代价（字符串比较 4 ns、`LIKE` 10 ns、每列拷贝 1.2 ns）。Q22 是 `URL LIKE '%google%' AND SearchPhrase <> ''`：固定权重认为先用 `SearchPhrase <> ''` 筛掉 87% 的行、再在剩下的行上算 `LIKE` 更便宜，可实际上要把 `URL` 和 `SearchPhrase` 的正文拷进新批次，每留一行约 40 ns，重复执行从 18 ms 变成 26 ms。改为在样本上计时、并分开测量两种拷贝之后，Q22 判断为不改写。

## 结果

### TPC-H SF10

同一个二进制，`--no-filter-order` 对照，21 题（不含 Q13）交替各跑 3 轮，每轮每题 6 次取中位数。M1 8 核，测量期间只有基准自己在跑（load average 约 9）。

|题|关|开|变化|
|---|---:|---:|---:|
|Q12|405 (398–412)|157 (153–172)|−61.2%|
|Q19|222 (222–223)|93 (93–96)|−57.9%|
|Q14|134 (134–137)|118 (115–123)|−12.4%|
|合计|4871|4459|−8.5%|

只有 Q12 和 Q19 的计划变了（逐题比较 `--plans` 的输出）。Q14 计划完全相同，两次复测都快 12–14%，原因没查，不算作这个改写的效果；其余各题的范围都重叠。

- **Q12**：分级后先算 `l_receiptdate > l_commitdate AND l_receiptdate < 1995-01-01 AND l_shipdate < l_commitdate`（留 3.4%），再算 `l_receiptdate >= 1994-01-01`，最后才比较 `l_shipmode`。过滤的 CPU 时间从 1.41 s 降到约 0.33 s。
- **Q19**：键测试先丢掉不在零件集合里的行，第一级只在剩下的行上比较 `l_shipinstruct`，后面两级行数更少。比原来“键测试 + 整个谓词”还快：原来键测试之后仍要对剩下的行算整个 `AND`，每个 `AND` 都要散回。

### ClickBench

合成数据 1000 万行，`scripts/bench_parquet.py clickbench`，每题每个引擎 4 次，“首次”是第一次，“重复”是后三次最快的一次；main（`b4fd3f5`）和本分支交替各跑 2 轮取中位数。测量期间机器上有别的负载（load average 8–16），没有改写的题也有 ±15% 的波动，下面只列计划变了的题和 Q22。

|题|条件|main 首次 / 重复|本分支|DuckDB|
|---|---|---:|---:|---:|
|Q22|`URL LIKE '%google%' AND SearchPhrase <> ''`|131 / 20.8|141 / 21.5|109 / 99|
|Q23|`Title LIKE '%Google%' AND URL NOT LIKE '%.google.%' AND SearchPhrase <> ''`|266 / 28.8|223 / 25.9|157 / 155|
|Q37|`CounterID = 62`、日期范围、两个标志、`URL <> ''`|111 / 12.3|139 / 9.1|97 / 96|
|Q38|同上，`Title <> ''`|102 / 11.7|99 / 8.8|78 / 76|
|Q39|`CounterID = 62`、日期范围、三个标志|164 / 16.6|135 / 7.2|92 / 92|
|Q40|`CounterID = 62`、日期范围、`IsRefresh = 0`|238 / 16.6|206 / 13.6|151 / 155|
|Q41|同上加 `TraficSourceID IN (-1, 6)`、`RefererHash = ...`|82 / 10.2|84 / 7.1|62 / 51|
|Q42|同上，`URLHash = ...`|77 / 11.3|71 / 7.6|51 / 45|
|Q43|`CounterID = 62`、两天的日期范围、两个标志|59 / 9.2|60 / 6.2|50 / 47|

`CounterID = 62` 只留 0.9% 的行。原写法里后面每个 `AND` 都走“先选再散回”，五六个 `AND` 就是五六次散回整个批次，每行约 8–10 ns；分级后第一级只算 `CounterID`，其余条件只算 0.9% 的行。43 题重复执行合计 2570 → 2521 ms，首次执行与 DuckDB 的几何平均比 0.98 → 0.95；这两个数受上面的波动影响，只作参考。

Q22 不改写：`SearchPhrase <> ''` 留 13% 的行，分级要把 `URL` 和 `SearchPhrase` 的正文拷进新批次，估计与原写法相同（3.75 对 3.75），没有达到 80% 的门槛。

原始记录：ClickBench 在 [`benchmarks/clickbench-filter-order-2026-12-20/`](benchmarks/clickbench-filter-order-2026-12-20/)（`main-*`、`staged-*`，每行一题一个引擎；本分支这两轮的二进制还没有键位图的改动，ClickBench 没有 join，不受影响），TPC-H 在 [`screening/filter-order-{off,on}-runs.jsonl`](benchmarks/tpch-compare-2026-12-19/screening/)。

## 文件

- `src/datafusion/filter_order.rs`：改写本身；
- `src/datafusion/estimate.rs`：`sample` 改为 `pub(super)`，`Passing` 记住过滤链；
- `src/datafusion/key_bitmap.rs`：键测试穿过分级，放到第一级；
- `src/datafusion/mod.rs`：`AdapterOptions::with_filter_order`、`THROUGHPUT_FILTER_ORDER_ROWS`；
- `examples/tpch.rs`：`--no-filter-order`；
- `tests/datafusion_filter_order.rs`：与 DataFusion 逐行比较（分级、不分级、预设三种配置），以及 Q12 形状的分级顺序；`tests/support/settings.rs` 让模糊测试、SLT 等也跑这个改写。
