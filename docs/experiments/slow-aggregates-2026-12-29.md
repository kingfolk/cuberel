# `string_agg`、`DISTINCT ON` 和读两次的子查询（2026-12-29）

**结论：** 组多时 `string_agg` 快 6 倍，`DISTINCT ON` 快 4 到 11 倍，读两次的 `stddev` 子查询快 1.9 倍。留出查询从 50 条加到 53 条，没有一条慢于原版 DataFusion。`stddev` 本身不慢，没有改。

## 为什么

[留出查询](heldout-2026-12.md)里，窗口之外落后 DuckDB 最多的几条是 `string_agg`、`stddev_self_join` 和 `DISTINCT ON`。原因各不相同：

|查询|原因|
|---|---|
|`string_agg`，组多|DataFusion 给每组一个 `String`，各自分配、各自变长|
|`string_agg`，组少|字符串长到几 MB，每次变长都要搬动。在 macOS 上偶尔一次要几百毫秒，[原因在这里](realloc-pauses-2026-12-29.md)|
|`DISTINCT ON`|计划成每列一个 `first_value(列 ORDER BY …)`。每列都把所有行的顺序再比一遍，字符串逐行复制|
|`stddev_self_join`|同一个 CTE 读两次，但两份的中间列名不同（`__common_expr_1` 和 `__common_expr_2`），没有认出是同一个|

## 做法

**`string_agg`**（[string_agg.rs](../../src/datafusion/string_agg.rs)）。先把所有值依次写进不会搬动的内存块，同时记下组号和长度。要结果时长度都已知道，所以一次分配好，再过一遍把每个值复制到它的位置。`ORDER BY`、`DISTINCT` 和没有 `GROUP BY` 的仍由 DataFusion 做。

**`DISTINCT ON`**（[first_rows.rs](../../src/datafusion/first_rows.rs)）。先按组键和顺序做[基数排序](radix-sort-2026-12-24.md)，再从每组开头的行取所有列。`first_value` 和 `last_value` 带 `GROUP BY` 时也这样做，只要它们用同一个顺序。

组少时 DataFusion 更快，因为它只留每组一行，而排序要搬动所有行。所以用抽样估计组数，超过“行数 ÷ 96 ÷ 列数”才排序。抽样看不出时留给 DataFusion。

**子查询共享。** 比较两个子计划时，不看优化器自己起的列名里的编号。`stddev` 和方差现在也可以共享。

**基准程序。** `parquet_queries` 原来没有打开子查询共享，而产品的连接一直是打开的。现在两者一致。

**简单聚合。** 内存表上只有一个普通列的聚合、没有分组时，不再用融合算子。例如 `count(*)` 带过滤，600 万行原来要 4.1 ms，DataFusion 3.0 ms，现在 3.2 ms。这是留出查询 `scalar_buckets` 超过界限时发现的。Parquet 里读来的列存得更窄，仍用融合算子，同一条查询是 1.1 ms。

## 结果

Apple M1 8 核，TPC-H SF1，8 线程，`--release`，列已在内存里。改动前后两个程序交替测 3 轮，每轮每条执行 13 次，去掉前 2 次，取其余的中位数，单位毫秒。DuckDB 1.5.5 用常驻内存的表，测了一轮。

|查询|之前|之后|DuckDB|
|---|---:|---:|---:|
|`string_agg`，10 万组|164|27.3|30.9|
|`string_agg`，5 组|32.7|18.4|14.7|
|`DISTINCT ON`，10 万组，2 列|132|33.6|55.1|
|`DISTINCT ON`，10 万组，`*`|614|60.9|99.3|
|`last_value`（文本），10 万组|264|50.9|39.2|
|`stddev_self_join`|57.8|30.9|18.1|
|`DISTINCT ON`，7 组（600 万行）|16.4|16.4|104|

`string_agg` 5 组的那条，之前最慢的一次是 2326 ms，之后是 21 ms。

组数的分界，`orders`（150 万行）：

|组数|2 列，之前|2 列，之后|5 列，之前|5 列，之后|
|---:|---:|---:|---:|---:|
|1024|10.0|10.2|31.3|30.1|
|16384|43.4|44.0|253|79.4|
|65536|106|41.4|883|80.7|

原始数据在 [slow-aggregates-2026-12.jsonl](benchmarks/slow-aggregates-2026-12.jsonl)，`win2` 是之前，`agg4` 是之后。

**留出查询。** 新加了 `distinct_on_wide`、`distinct_on_few` 和 `string_agg_few`。第一条在改动前比 DataFusion 慢约 40%。

**其他查询。** 比较了 TPC-H、SSB 和 ClickBench 的计划，只有 TPC-H 的一条变了：基准程序打开共享后，它的子查询只算一次。

## 还落后 DuckDB 的

`stddev_self_join`、5 组的 `string_agg` 和文本的 `last_value` 仍慢 1.3 到 1.7 倍。其中 `stddev_self_join` 后来[又快了四分之一](many-group-means-2026-12-29.md)，后两个见[取每组首行和 `string_agg`](text-aggregates-2026-12-29.md)。留出查询里还有 `recursive`，后来在[递归查询](recursion-2026-12-29.md)里解决了。这里原来还列了 `minmax_strings`，那是写错了：它用 209 到 217 ms，DuckDB 要 645 到 706 ms。

## 核对

- [datafusion_string_agg.rs](../../tests/datafusion_string_agg.rs) 和 [datafusion_first_rows.rs](../../tests/datafusion_first_rows.rs) 逐行比较与 DataFusion 的结果，包括 `NULL`、空字符串、`FILTER`、比内存块长的值，以及提前交出一部分组的情况。
- 测试发现 DataFusion 分组时把 `0.0` 和 `-0.0` 算作一组，排序却分开它们。所以浮点数的组键仍由 DataFusion 做。
- DataFusion 56.1 自己的全部 547 个 SQL 测试文件，在 CPU 和 Metal 的全部设置下比较了 342312 条语句，没有不一致。先前只跑了 36 个相关文件，漏掉了一处：`DISTINCT ON` 上面再接聚合时，推导行数上界的代码不认识新算子，查询报错。
- 随机查询现在也生成 `DISTINCT ON` 和 `string_agg`。临时去掉上面那处修正，它们能发现这个错误。
