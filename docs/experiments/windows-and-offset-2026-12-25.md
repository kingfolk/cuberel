# 大 `OFFSET` 和窗口聚合（2026-12-25）

**结论：** 跳过很多行的 `ORDER BY … LIMIT … OFFSET` 快 5 到 53 倍，多数窗口查询快 2.6 到 22 倍。这两类查询原来比 DuckDB 慢，现在多数比它快。TPC-H 和 ClickBench 没有变化。

## 为什么

已有的基准（TPC-H、SSB、ClickBench，共 78 条查询）没有一条用到窗口函数，最大的 `OFFSET` 是 1 万。用 18 条基准之外的查询和 DuckDB 对比，差距最大的是这两类：`LIMIT 10 OFFSET 1000000` 慢 12 倍，窗口里的 `sum` 和 `avg` 慢 2.4 到 4 倍。

- **大 `OFFSET`：** 有 `LIMIT` 的排序由 DataFusion 用堆保留每个分区的前 `OFFSET + LIMIT` 行，再用一个线程归并。要保留的行很少时这样最快，行多了就比排完所有行还慢：150 万行全部排完只要 28 ms，跳过 100 万行却要 649 ms。
- **窗口聚合：** DataFusion 对每一行都要找出窗口的范围，从列里切出新进入的行，通过指针调用累加器，再把结果存成一个 `ScalarValue`。150 万行的 `row_number()` 连同排序要 76 ms，换成 `sum` 就要 311 ms，多出的都花在这里。

## 做法

### 排序

`RadixSortExec`（[sort.rs](../../src/datafusion/sort.rs)）现在也替换有 `LIMIT` 的排序，连同上面的归并和 `OFFSET`：

- 分桶之后，每个桶有多少行是已知的，桶之间又有序，所以只排含有结果的桶。`LIMIT 10 OFFSET 1000000` 只需要排一个桶，跳过的行不会被取出来。
- 选哪种方法取决于输入行数和 `OFFSET + LIMIT` 之比，超过 600 就用堆。行数在规划时未知的（例如 Parquet 上带过滤的查询），先按基数排序收集，超过这个比例时把收集到的行和剩下的输入一起交给堆。
- 数据本来就大致按这个顺序存放时（例如按主键翻页），堆只需要插入开头的行，扫描还能整块跳过后面的数据，这时基数排序要慢得多。所以先在第一批里隔开取 64 行，九成以上的相邻两行顺序正确，就把上面的 600 换成 60。
- 排序和 `LIMIT` 之间的投影移到最上面，只计算要返回的行。

### 窗口函数

`DirectWindowExec`（[window.rs](../../src/datafusion/window.rs)）替换 `WindowAggExec` 和 `BoundedWindowAggExec`。输入已经按 `PARTITION BY` 和 `ORDER BY` 排好，它对每一批：

1. 整列比较相邻的行，找出分区和同值行（`ORDER BY` 相等的行）从哪里开始。
2. 每个函数用一个循环读完自己的列。一行的窗口一结束，就有这一行的结果。
3. 所有函数都有结果的批次马上交出去。

所以只有窗口还没结束的行留在内存里，最多一个分区。DataFusion 在窗口到分区末尾时要留下全部输入。

|函数|支持的类型|
|---|---|
|`sum`|BIGINT、UBIGINT、DOUBLE、DECIMAL（最多 38 位）；更窄的整数由 DataFusion 先转成 BIGINT|
|`avg`|DOUBLE、最多 25 位的 DECIMAL；整数由 DataFusion 先转成 DOUBLE|
|`count`|任意|
|`min`、`max`|整数、浮点数、DECIMAL、日期、时间|
|`row_number`、`rank`、`dense_rank`||
|`lag`、`lead`|任意，偏移是常数，没有默认值|

窗口必须包含当前行：`ROWS` 的其他边界都可以，`RANGE` 和 `GROUPS` 只支持从分区开头到当前行或到末尾。滑动窗口的 `min` 和 `max` 用单调队列，每行的开销与窗口大小无关。

**仍由 DataFusion 做的：** `FILTER`、`DISTINCT`、`IGNORE NULLS`、字符串的 `min` 和 `max`、`first_value` 等其他函数、不含当前行的窗口、`RANGE` 带数字的边界。同一个窗口里只要有一个这样的函数，整个算子就不替换。

## 结果

Apple M1 8 核，TPC-H SF1 的 Parquet 文件（`orders` 150 万行，`lineitem` 600 万行），8 线程，`--release`，列已在内存里。改动前后两个程序交替测 3 轮，每轮每条查询执行 7 次，取第 3 次起最快的一次，再取 3 轮的中位数，单位毫秒。DuckDB 用常驻内存的表，另外测了一轮。

|`ORDER BY o_totalprice DESC, o_orderkey`|之前|之后|倍数|DuckDB|
|---|---:|---:|---:|---:|
|没有 `LIMIT`|22.5|22.7|1.0||
|`LIMIT 10`|1.5|1.6|1.0|0.9|
|`LIMIT 10 OFFSET 10000`|49.8|9.5|5.2|14.5|
|`LIMIT 10 OFFSET 100000`|230|9.4|24|21.0|
|`LIMIT 10 OFFSET 1000000`|513|9.7|53|45.9|

|窗口，未注明时是 `PARTITION BY o_custkey ORDER BY o_orderdate, o_orderkey`|之前|之后|倍数|DuckDB|
|---|---:|---:|---:|---:|
|`row_number()`|63.0|24.6|2.6|39.5|
|`rank()`|112|26.0|4.3|40.1|
|`lag(o_orderkey)`|82.8|26.3|3.1|43.4|
|累计 `sum(BIGINT)`|265|27.4|9.7|69.7|
|累计 `sum(DECIMAL)`，`ROWS`|170|34.9|4.9|73.6|
|`avg`，前 6 行到当前行|193|35.1|5.5|72.5|
|`max`，前 6 行到当前行|175|37.3|4.7|69.0|
|`row_number`、`sum`、`lag`、`count` 一起|588|40.1|15|79.8|
|累计 `sum`，没有 `PARTITION BY`|774|35.2|22|62.5|
|`sum`，只有 `PARTITION BY o_custkey`|59.1|18.7|3.2|17.2|
|`sum`，只有 `PARTITION BY o_orderpriority`（5 个分区）|21.7|21.9|1.0|12.3|
|lineitem：`avg`，前后各 100 行，每个供应商|538|208|2.6|459|

没有 `ORDER BY` 的窗口仍要排序，DuckDB 只需要分组，所以最后两种这样的查询里它更快。

没有 `PARTITION BY` 时提升最大：这时只有一个线程做窗口，前面的排序仍用所有线程。

**数据已经有序时。** `lineitem` 按 `l_orderkey` 存放，`orders` 按 `o_orderkey` 存放。2 轮：

|查询|之前|之后|
|---|---:|---:|
|`SELECT * FROM orders ORDER BY o_orderkey LIMIT 10 OFFSET 3000`|2.1|2.4|
|同上，`OFFSET 30000`|10.5|19.9|
|同上，`DESC`，`OFFSET 3000`|48.0|20.2|
|lineitem，`ORDER BY l_orderkey, l_linenumber`，`OFFSET 11000`|5.7|5.8|
|lineitem，`ORDER BY l_shipdate, …`，`OFFSET 11000`|154|37.4|

第二行变慢：60 是两张表各自打平点（约 27 和 120）之间的取值。

**其他查询。** TPC-H SF1 的 22 条合计 320 对 321 ms，ClickBench 真实数据里带 `OFFSET` 的 5 条合计 112 对 109 ms，都没有可见的差别。开头提到的 18 条基准之外的查询，与 DuckDB 耗时之比的几何平均从 0.985 降到 0.670，慢一成以上的从 8 条减到 5 条。其中没有改到的 15 条，比值前后是 0.727 和 0.737，提升都来自用到窗口和大 `OFFSET` 的 3 条。两次测量之间机器的状态不同，DuckDB 自己也快了约两成，所以只看比值。

## 核对

- 集成测试（[datafusion_windows.rs](../../tests/datafusion_windows.rs)）用 26 种聚合、10 种窗口和 11 种编号与 `lag`、`lead`，加上不同的行数、分区数和批次大小，逐行比较开和关这个改写的结果。它也检查溢出时两边报同样的错误，以及不支持的写法确实留给了 DataFusion。
- 单元测试用 9 组 `LIMIT` 和 `OFFSET`、4 种行数和 3 组排序键，跟 DataFusion 完整排序后截取的行比较，包括同一个计划重复执行（递归查询会这样）。
- 随机查询现在也生成窗口函数和 `OFFSET`，带着这两个改写运行，全部通过。
- DataFusion 自己的 SQL 测试（27.7 万次比较）里有 4 条语句返回了另外几行：`LIMIT` 的边界落在排序键相等的行之间，留下哪几行都对，已经用原始数据核对。它们列在 `INTENDED` 里。
