# CUBE、ROLLUP 和 GROUPING SETS（2026-12-30）

**结论：** 基准外的查询里有四条带分组集，其中三条比 DuckDB 2.0.1 慢，现在都比它快：`rollup` 从 49 降到 4.6 ms（DuckDB 29 ms），`grouping_sets` 从 57 降到 5.9 ms（37 ms），`cube_join` 从 49 降到 15.5 ms（19 ms）。

## 原来慢在哪里

DataFusion 把每一行放进每个分组集各一组。三列的 `CUBE` 有 8 个分组集，每行要在哈希表里找 8 次。带分组集的聚合又不能用这里的快路径：融合聚合、radix 聚合和 GPU 聚合都只支持普通的 `GROUP BY`。

## 做法

任何一个分组集的结果，都可以从“按全部列分组”的结果得到。所以先做这一次普通的分组，再从它的组算出每个分组集（[sets.rs](../../src/datafusion/early_groups/sets.rs)）：

```text
Final(PartialReduce(Expand(Aggregate(输入) GROUP BY a, b, c)))
```

- 下面的聚合是普通的 `GROUP BY`，快路径都能用。
- `ExpandExec` 把它的每一组复制给每个分组集，不在集合里的列置 NULL。
- 上面两步是 DataFusion 自己的聚合，合并的是中间状态。`avg` 因此合并行数与和，不是平均数的平均。

条件：

- 抽样估计每组至少有 4 行。组几乎和行一样多时，多做一次分组没有好处。
- 聚合函数是 `count`、`sum`、`avg`、`min`、`max`，可以带 `FILTER`。有 `DISTINCT` 时不改写。
- 溢出时报错的 64 位整数 `sum`，要求查询的分组集里本来就有全部列的那一个。否则某一小组可能溢出，而原来的查询不会。

它与[按连接键提前分组](heldout-2026-12.md)共用一个选项 `AdapterOptions::with_early_groups`，默认的 `throughput` 预设打开它，从 13 万行起生效。

**空输入。** 没有任何行时，`ROLLUP` 和 `CUBE` 仍要输出总计那一行。`ExpandExec` 没收到行时，把原来的聚合放在空输入上执行，用它给出的初始状态。

## 结果

Apple M1，8 线程，`--release`，列已在内存里，设备由代价模型选择。单位毫秒，交替跑两轮，每轮 9 次，取第 4 次以后的中位数。

|SF1 的查询|最细的组数|之前|之后|DuckDB 2.0.1|
|---|---:|---:|---:|---:|
|`cube_join`：订单连接客户和国家，三列 `CUBE`|875|48.6|**15.5**|19.4|
|`rollup`：`(l_returnflag, l_shipmode)`|21|48.4|**4.6**|29.2|
|`grouping_sets`：`(l_returnflag, l_shipmode)`、`(l_linestatus)`、`()`|28|56.8|**5.9**|36.8|
|`CUBE (l_shipdate, l_shipmode, l_returnflag)`|约 2.6 万|193|16.1|53.3|
|`CUBE (l_suppkey, l_shipmode)`|7 万|112|15.4|56.4|
|`ROLLUP (l_suppkey, l_partkey)`|80 万|191|63.7|67.5|
|`CUBE (l_returnflag, l_shipmode)`，含 `max(l_comment)`|21|105|26.9|36.4|
|`ROLLUP (o_orderpriority, o_orderstatus)`，只有 `count(*)`|15|15.3|6.8|9.3|
|`ROLLUP (l_orderkey, l_linenumber)`|600 万|265|260|160.7|

|SF10 的查询|之前|之后|
|---|---:|---:|
|`cube_join`|455|256|
|`rollup`|470|**19.1**|
|`grouping_sets`|550|**27.1**|
|`ROLLUP (l_suppkey, l_partkey)`|3111|1376|

`rollup` 和 `grouping_sets` 下面的那次分组由代价模型放到了 GPU 上。

## 还慢在哪里

- **每组只有一行时**（表里 `l_orderkey, l_linenumber` 那条）没有改写，DuckDB 是这里的 0.62 倍。
- 对[并集的结果](../../benchmarks/heldout/queries/union_rollup.sql)做 `ROLLUP` 时估计不出组数，也不改写。那条查询本来就比 DuckDB 快（15 对 52 ms）。

## 核对

[datafusion_early_groups.rs](../../tests/datafusion_early_groups.rs) 逐行对照 DataFusion：六条改写的查询和三条不该改写的。其中有列本身是 NULL、`grouping()`、重复的分组集、没有全部列的分组集、`FILTER`、溢出时报错的 `sum` 和没有任何行的输入。

原始数据：[benchmarks/grouping-sets-2026-12-30.jsonl](benchmarks/grouping-sets-2026-12-30.jsonl)。
