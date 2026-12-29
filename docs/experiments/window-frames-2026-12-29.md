# 按值取范围的窗口和更多窗口函数（2026-12-29）

**结论：** `RANGE` 带距离的窗口（例如“最近 30 天”）快 13 到 33 倍，`first_value`、`ntile`、`percent_rank` 等函数快 2.7 到 28 倍。测的 10 条查询原来没有一条比 DuckDB 快，现在都比它快。原来就由我们计算的滑动窗口慢了 2% 到 5%。

## 为什么

[留出查询](heldout-2026-12.md)里，和 DuckDB 差得最多的两条是窗口：

- `range_window`：每个客户最近 30 天的订单额，550 ms 对 79 ms。
- `other_windows`：`first_value`、`ntile`、`percent_rank` 一起，320 ms 对 56 ms。

[`DirectWindowExec`](windows-and-offset-2026-12-25.md) 当时没有包括它们，所以仍由 DataFusion 一行一行地做。只要有一个函数不支持，整个算子就不替换。

## 做法

都在 [window.rs](../../src/datafusion/window.rs) 里。

**按值取范围。** `ORDER BY` 的列换成保持顺序的整数，`NULL` 也在其中。DataFusion 对每一行用 `ScalarValue` 加减距离，再逐个比较；这里整列一次算出两端的目标值，之后的查找只比较整数。范围的两端都只会向前移动，所以一个分区里每行最多经过两次。

距离可以是数字或 `INTERVAL`，键可以是整数、浮点数、DECIMAL、日期或时间戳。加减超出类型范围时，窗口到分区的边界为止，与 DataFusion 相同。

**更多函数。**

|函数|怎么算|
|---|---|
|`first_value`、`last_value`、`nth_value`|找到窗口之后记下行的位置，一批一起取，所以任意类型都可以|
|`percent_rank`、`cume_dist`、`ntile`|分区结束时按同值行或按份数成段填写|

**更多边界。** `ROWS` 的窗口现在可以不含当前行，例如 `BETWEEN 3 PRECEDING AND 1 PRECEDING`。

**仍由 DataFusion 做的：** `FILTER`、`DISTINCT`、`IGNORE NULLS`、字符串的 `min` 和 `max`、带距离的 `GROUPS`、有默认值的 `lag` 和 `lead`。

## 结果

Apple M1 8 核，TPC-H SF1 的 `orders`（150 万行），8 线程，`--release`，列已在内存里。改动前后两个程序交替测 3 轮，每轮每条执行 7 次，取第 3 次起最快的一次，再取 3 轮的中位数，单位毫秒。DuckDB 1.5.5 用常驻内存的表，测了一轮。每条都是 `SELECT max(v) FROM (SELECT … AS v FROM orders)`，时间包括排序。

|窗口，未注明时是 `PARTITION BY o_custkey ORDER BY o_orderdate`|之前|之后|倍数|DuckDB|
|---|---:|---:|---:|---:|
|`sum`，最近 30 天|507|31.4|16|77.0|
|`avg`，前后各 15 天，`PARTITION BY o_orderpriority`|605|47.2|13|181|
|`max`，`o_orderkey` 之前 1000 以内，没有 `PARTITION BY`|1515|46.5|33|1510|
|`first_value`|166|34.5|4.8|50.3|
|`last_value`（文本），整个分区|1153|40.6|28|66.4|
|`nth_value(…, 3)`|173|35.7|4.9|51.0|
|`ntile(4)`|67.4|25.3|2.7|40.8|
|`percent_rank()`|65.1|17.6|3.7|32.0|
|`cume_dist()`|63.0|17.2|3.7|32.5|
|`sum`，`ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING`|203|35.8|5.7|68.5|

原始数据在 [window-frames-2026-12.jsonl](benchmarks/window-frames-2026-12.jsonl)，`df56_fixed` 是之前，`win2` 是之后。

**原来就支持的窗口。** 找范围的代码现在是通用的，按行数的窗口单独留了一个循环。另外 8 条这样的查询，用同样的两个程序比较 3 轮：4 条滑动窗口平均多约 1 ms（2% 到 5%），其余在误差之内。

**留出查询。** 50 条里没有一条慢于原版 DataFusion，耗时之比的几何平均从 0.650 降到 0.572。

## 核对

- [datafusion_windows.rs](../../tests/datafusion_windows.rs) 逐行比较开和关这个改写的结果。按值取范围的窗口有 14 种键（包括会溢出的整数，带 `NaN`、`-0.0` 和无穷的浮点数）、4 种排序方向和 8 种边界。
- DataFusion 56.1 自己的 8 个窗口测试文件，在全部设置下比较了 11124 条语句，没有不一致。
