# TPC-H 基线：A1 正确性与 A2 覆盖率（2026-12-08）

[TPC-H 规划](../tpch-plan.md)的 A1 和 A2。数据由 `tpchgen-arrow` 4.0.0 生成（Int64 键、Decimal128(15,2)、Date32、Utf8View），整表放进 MemTable；22 个查询用规范的验证参数，在 [`benchmarks/tpch`](../../../benchmarks/tpch)。适配器开启全部设备放置：过滤 / 投影片段、全局聚合，以及 `with_group_aggregate_placement(Placement::Device)`。

```sh
cargo test --release --locked --all-features --test tpch
cargo run --release --locked --all-features --example tpch -- metal 0.1 1
```

## 1. A1：L0 正确性

| 配置 | 结果 |
|---|---|
| `tests/tpch.rs`：SF 0.01，1 和 4 分区，CPU 与原生 Metal 后端 | 44 个测试全部通过，结果与 DataFusion CPU 逐行一致（schema 名称与类型、decimal 精确值、输出顺序） |
| `examples/tpch.rs`：Metal，SF 0.1，1 分区 / 4 分区 | 22 / 22 一致 |
| `examples/tpch.rs`：Metal，SF 1，1 分区 | 22 / 22 一致 |
| `examples/tpch.rs`：CPU 后端，SF 0.1，1 分区 | 22 / 22 一致 |

唯一需要的修改：cuberel 的 DataFusion 依赖只开了 `sql`，EXTRACT（Q7–Q9）和 SUBSTRING（Q22）无法规划，即使不经过适配器也一样。现在加上 `datetime_expressions` 和 `unicode_expressions`。

原始输出（M1，Rust 1.99）和 1 / 4 分区下 22 个查询的实际物理计划（`plans-*.txt`）在 [tpch-baseline-2026-12-08](tpch-baseline-2026-12-08)。其中的时间列是测量时有其他编译任务并行的单次 warm 运行，不作为性能结论；L3 之后按正式协议测量。

## 2. A2：覆盖率

**22 个查询都没有任何算子上设备**：没有 `Cube*Exec`，设备输入行数为 0。SF 0.1 和 SF 1、CPU 和 Metal 后端的放置结果完全相同；4 分区时多出 `partition_contract` 拒绝（见下）。

下表是 SF 0.1、1 分区时留在 CPU 上的候选（过滤、投影、聚合），按拒绝代码汇总。每个候选只记录**第一个**失败的检查，所以去掉一个原因后，同一个节点可能暴露下一个原因。

| 拒绝代码 | 候选数 | 内容（查询） | 解决阶段 |
|---|---|---|---|
| `semantic_mismatch` | 46 | 过滤里的比较被归为“float total-order/NaN”：Date32、Decimal 比较（除 Q9、Q13 外的全部 20 个查询）；聚合区域里的同类过滤（Q6、Q15、Q22）；decimal 算术被归为未验证的浮点算术（Q1、Q14、Q20） | B1（Date32）、B2（Decimal 比较与算术） |
| `unsupported_type` | 23 | 输入列 Utf8View（9 个查询）、Int64（5 个）、Decimal128(38,4) / (15,2)（4 个）；GROUP BY 键不是 Int32（Q17、Q18） | B4、B1、B2、C2 |
| `unknown_aggregate_bound` | 15 | 聚合的输入经过 HashJoinExec（12 个查询）或另一个聚合（Q13、Q15），证明不了行数上界 | 新问题，见 §3 |
| `unsupported_operator` | 11 | 除法（Q8、Q14、Q17，聚合之后的小结果）；LIKE / NOT LIKE（Q2、Q9、Q13、Q16、Q20 等） | 除法留 CPU；LIKE 在 B4 |
| `unsupported_aggregate` | 9 | GROUP BY 不是恰好一个键（Q1、Q3、Q7、Q9、Q10、Q16、Q18、Q20） | C2 |
| `unsupported_cast` | 2 | decimal 的 rescale CAST（Q11、Q17） | B2 |

4 分区时另有 21 个 `partition_contract`：外层 Final 聚合因为别的原因被拒后，报告继续检查它下面的 Partial，Partial 单独不能放置。这是报告的噪声，不是新的缺口；真正的多分区问题在 D5。

## 3. 发现

1. **比较的分类掩盖了真正的类型问题。** Date32 与 Decimal 的比较都落在 `semantic_mismatch` 的“浮点比较”分支里，而不是 `unsupported_type`。B1 / B2 需要先把这两类比较从浮点分支里分出来，否则加了类型以后过滤仍然留在 CPU。
2. **join 上面的聚合没有行数上界。** 12 个查询的主聚合直接位于 HashJoinExec 之上。即使 join 留在 CPU，只要上界证明不了，聚合也不能上设备。上界目前有两个用途：表的容量规划（GB4 起已能在设备上扩容，基数任意时也正确）和 SUM 的 2^32 − 1 行证明。可选做法：
   - 在规划时传递 join 的上界：构建端键唯一的内连接，输出不超过探测端行数。唯一性要在数据上证明（快照时统计），或在执行时检测；
   - 或者允许“运行时上界”：按实际累加的行数检查 2^32 − 1，超出时报错。这改变了“规划时证明”的约定（会把一个原本能在 CPU 上算完的查询变成运行时错误），需要单独决定。

   这一项加入 D1 之前的准备工作，在 [TPC-H 规划](../tpch-plan.md) 中列为 D0。
3. **事实表上的 LIKE 只有 Q13。** 其余 LIKE 都作用在 part、supplier 这些构建端维表上，与规划里的判断一致。
4. **除法只出现在聚合之后。** Q8、Q14、Q17 的除法都作用于一两行结果，留在 CPU 上没有代价。
