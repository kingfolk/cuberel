# SQL GROUP BY 接入（GB2）

DataFusion 适配器可以把单键的分组聚合放到设备上执行，用的是 [GB1 / GB3 的设备哈希表](gpu-group-by.md)。

**目前需要显式开启**：`AdapterOptions::with_group_aggregate_placement(Placement::Device)`，默认仍由 DataFusion 在 CPU 上执行（包括 throughput 预设）。原因是 M1 上它还比 4 分区的 DataFusion 慢 1.2–4 倍，见[限制](#限制)和 [GB2 报告](benchmarks/gpu-group-by-gb2.md)。GB4 解决这些问题之后再改为默认开启。

```sql
SELECT k, count(*), count(x), sum(x), min(x), max(x)
FROM t WHERE x >= CAST(0 AS INT)
GROUP BY k;
```

放置后，这一段计划变成一个 `CubeGroupAggregateExec`，在 EXPLAIN 里可以看到：

```
CubeGroupAggregateExec: keys=1, aggregates=5, filters=1, input_upper_bound=..., max_groups=..., table_bytes=..., merge=device_table+host_spill, partitions=1, ...
```

## 接受的形状

- **聚合节点**：一个 `Single` 或 `SinglePartitioned` 的 AggregateExec；或者一个完整的 `Final` / `FinalPartitioned ← [CoalescePartitions | Repartition]* ← Partial` 区域，两层的聚合表达式和输入 schema 必须一致。一个算子替换整个区域，直接读原始行，不会把 Partial 的中间状态当作原始行。
- **分组键**：恰好一个，类型为 Int32，可以是 checked 的 I32 表达式。不支持多列键、grouping sets、ROLLUP 和 CUBE。Int64 键和 DataFusion 默认的环绕 I32 运算（例如 `k + 1`）留在 CPU 上。
- **聚合**：与[全局聚合](sql-global-aggregates.md)相同：COUNT(*)、COUNT(expr)、SUM(Int32) → Int64、MIN / MAX(Int32)。不支持 DISTINCT、FILTER、ORDER BY 和 limit。字段的类型、可空性和名字与 DataFusion 一致。
- **过滤**：聚合下面紧挨着的过滤和纯列映射，会按原来的顺序在设备上依次选择。
- **行数上界**：与全局聚合相同，必须从不可变的 MemTable 快照证明。这个上界决定表的大小。如果查询里有 SUM，上界还必须不超过 2^32 − 1。
- **放置门槛**：`min_device_rows` 同样适用。

## 语义

- 每个出现过的组输出一行，顺序不确定（与 SQL 相同）。需要确定顺序时加 ORDER BY。输入为空时输出零行，这一点与全局聚合不同。
- NULL 键自成一组。组内参数全为 NULL 时，SUM / MIN / MAX 为 NULL，COUNT 为 0。
- 执行时报告 checked I32 错误，CPU 不会重试，出错后也不输出任何行。
- 实际输入行数一旦超过证明的上界，查询就失败。

## 执行

1. **建表**：每个流在第一个请求里创建一张设备表，容量 `max_groups = min(行数上界, 2^20)`。如果按保守的表大小，放不进共享设备上限的一半，或者超出执行器预算的设备字节和输出行数，就把容量减半，直到放得下（最少 1024，否则留在 CPU）。表的字节从流开始到结束一直挂在流的 lease 上。
2. **合并输入**：DataFusion 的输入批次通常只有 8K 行，在 host 上先拼成最多 256K 行的请求。每个请求的工作是：上传、过滤选择、累加，然后一次完成等待，在这里检查错误，并释放这一批的中间平面。
3. **溢出**：在累加之前先判断这个请求会不会让表溢出。
   - 从上次清空以来累计的行数加上本请求的行数，是组数的上界；这个上界没超过容量时，不需要读回任何东西。
   - 超过时，读一次控制字，得到“已认领的槽位数 + 2”这个更紧的上界。
   - 如果仍可能超过容量，就把表 materialize 到 host 的哈希表里合并，然后清空设备表（一次 init kernel），再继续。
   - 所以任何基数下结果都是精确的。只有当表的容量被预算压到小于输入行数时，才会发生溢出（EXPLAIN 里 `max_groups` 显示实际容量）。
4. **输出**：EOF 时把设备表读回一次。如果中途溢出过，就把 host 上的部分结果也合并进来，然后按 session 的 `batch_size` 切成若干个 RecordBatch 输出，每个都转为流 lease 下的输出所有权。
5. **指标**：新增 `group_spills` 和 `output_groups`。

## 限制

- **低基数时仍有原子争用。**SQL 的表容量远大于 64，所以 GB3 的局部预聚合不会启用。1 组时只能走全局原子。
- **高基数时溢出太频繁。**“已有组数 + 本请求行数 > 容量”这个判断很保守。1M 组、容量 2^20 时，从第 5 个请求起每次都会溢出，host 合并成了主要开销。
- **读回整张表。**容量按行数上界决定。8M 行时是 2^20 组，表约 92 MB，即使实际只有 16 组，也要整张读回。GB4 的设备端压缩会解决这个问题，见[规划](compute-operators-plan.md#2-group-bygpu-哈希聚合)。
- **不支持 windowed 完成模式**：每个请求都单独等待完成。
- **单分区输出**：只输出一个分区，上层需要的话由 DataFusion 重新分区。

性能见 [GB2 报告](benchmarks/gpu-group-by-gb2.md)。

```sh
cargo test --release --locked --all-features --test datafusion_group
```
