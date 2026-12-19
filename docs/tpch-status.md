# TPC-H 现状与剩余缺口（2026-12-09，D0–D4、B1/B2/B4、C1/C2 合并之后）

> **2026-12-19 三层对比：** 路线图阶段 0–4 之后重测，见 [tpch-compare-2026-12-19.md](tpch-compare-2026-12-19.md)。SF10 换常量首次合计 Cuberel 4.5 s、DataFusion 18.1 s、DuckDB 3.5 s；Cuberel 是 DuckDB 的 1.21 倍（逐题几何平均），SF1 也是 1.21 倍。提升主要来自计划改写和 CPU join，GPU 放置只贡献约 1.11 倍。

> **2026-12-16 三层对比：** 方法见 [benchmark-method.md](benchmark-method.md)，结果见 [tpch-compare.md](tpch-compare.md)。SF10 换常量首次合计 Cuberel 9.3 s、DataFusion 16.3 s、DuckDB 3.6 s、gpudb 92–118 s；Cuberel 是 DuckDB 的 2.58 倍（逐题几何平均）。差距主要在被放置规则留在 CPU 上的 `Partitioned` join 和高基数分组，GPU 内核不输 gpudb。后续计划见 [roadmap-2026-12.md](roadmap-2026-12.md)。

> [关闭结果缓存的对照](tpch-baseline-a.md)（在 G44 之前的 5f0f08f 上测量）：SF10 重复合计 Cuberel 10416 ms，gpudb 1950 ms，比值 5.34（开启结果缓存时为 0.50）。gpudb 的 join 常驻同样只服务原样重复，两个比值都不是对等口径。同一模板换常量后的首次合计 Cuberel 12.4 s、DataFusion 20.4 s、gpudb 163.6 s（剔除 gpudb 结果错误的 Q13）。首次 30.7 s 中规划占 16.9 s，主要是每个快照一次的字典构建和列值域扫描。

> [G47](tpch-g47.md) 延迟读取跨重分区的 Decimal128，SF10 Q10 单题首次中位数 1445.71 → 1348.79 ms，重复中位数 47.51 → 48.14 ms。

> [G46](tpch-g46.md) 根据已有分组上限跳过后续字典构建，SF10 Q10 单题首次中位数 3745.21 → 1397.38 ms，重复中位数 46.90 → 47.12 ms。

> [G45](tpch-g45.md) 在紧凑缓存中复用宽键 Decimal 分区聚合状态，SF10 Q10 单题重复中位数 97.59 → 53.94 ms，首次中位数下降5.2%。全套合计仍以 G41 为准。

> [G44](tpch-g44.md) 在容量不足时提前释放不会保留的上传引用，SF10 Q1 独立对照重复 P95 489.82 → 413.86 ms，首次中位数增加 5.7%。

> [G42–G43 字典优化](tpch-g43.md) 的 SF10 Q1 独立对照，首次中位数 7000.04 → 3257.99 ms，重复中位数 137.62 → 125.84 ms。重复 P95 升至 573.31 ms。全套合计仍以 G41 为准。

> [G41 全量验收](tpch-g41.md) 同轮重测 SF1、SF10，SF10 重复合计 Cuberel 1176.88 ms，gpudb 2033.79 ms，比例 0.579。

> [G40](tpch-g40.md) 预筛日期范围，SF10 Q6 独立重复中位数 220.77 → 43.47 ms，Q14 控制为 28.55 ms。

> G39 用完整来源键复用标量连接，并在放置前命中，SF10 Q22 重复中位数约 151.56→4.40 ms，首次代价与范围控制见 [G39](tpch-g39-scalar.md)。

> G38 避免 Q16 的百万级宽键去重中间层，SF10 单题重复中位数约 954.69→38.81 ms，完整证据见 [G38](tpch-g38-distinct.md)。

> G37 后再次完整复测 44 条查询，SF10 重复合计约 2528 ms（G35 为 3024 ms），gpudb 沿用 G35 的 1953 ms。Q16 波动主导剩余差距，隔离控制仍有波动。完整原始数据见 [最终复核](tpch-g37-final.md)。

> G37 把编码分组输入缓存扩展到非 decimal 查询，SF10 Q12 在 G36 基础上重复中位数约 24.84→15.39 ms，见 [G37](tpch-g37-q12.md)。全套基线仍使用 [G35](tpch-g35-baseline.md) 的完整记录。

> G36 让 SF10 Q10 的连接输入在原 256 MiB 配额下入库，普通 SQL 重复中位数约 479→89 ms，首次增加。见 [G36](tpch-g36-q10.md)。

> G35 已补齐当前版本 SF1/SF10 的 44 条同源查询对照，全部引擎各 176 次。完整数据与局限见 [G35](tpch-g35-baseline.md)。

> G34 新增显式固定快照计划复用，范围、测试与 Q9 对照见 [G34](tpch-g34-prepared.md)。普通 SQL 的全套性能不由此推算。

> **2026-12-14 更新。** [G28 同源对照](tpch-g28.md) 和 [G29 复核](tpch-g29-resident.md) 已覆盖首次与重复成本。SF1 22 条重复中位数合计 Cuberel 193.5 ms、gpudb 219.4 ms；首次 Cuberel 3731.5 ms，慢于 DuckDB 551.1 ms。G28 SF10 可比的 21 条重复合计 3984.1 / 1552.7 ms。参见 [G30 超容量扫描和 Q21 补测](tpch-g30-scan.md)。[G31 SF10 Q9](tpch-g31-q9.md) 在 256 MiB 下启用十进制压缩，重复中位数从 1162.91 降至 110.50 ms，首次从 7490.22 变为 7611.61 ms。[G32 分组输入复用](tpch-g32-q9.md) 同轮复测 SF10 Q9，G31 / G32 / gpudb 的重复中位数分别为 110.26 / 29.25 / 29.20 ms。[G33 规划优化](tpch-g33-planning.md) 复测 SF10 Q9，首次中位数从 7.19 s 降至 2.29 s，重复中位数从 29.49 ms 降至 22.22 ms。以下历史数据不同期，不能直接合并。

数据来自 `examples/tpch.rs`（Metal，SF 0.1 / 1，1 / 4 分区，所有放置选项打开）。`--plans` 现在会在每个计划后面逐个列出留在 CPU 的候选节点（`CPU <fragment_id> <code>: <node>: <detail>`）。

> **2026-12-13 更新。** [G15](tpch-g15-resident-probe.md) 与 [G16](tpch-g16-resident-aggregate.md) 新增设备选择探测及聚合交接接口，[G17](tpch-g17-shared-build.md) 共享同任务重叠执行的只读构建。[G18](tpch-g18-query-cost.md) 提供显式实测查询路径选择。SF1 四分区校准后 Q3/Q14/Q11 走 CPU，Q7/Q21 保留适配器路径。G15/G16 尚未自动组合至一般 SQL 计划，具体范围及五查询同轮结果见各阶段文档。

> **2026-12-13 更新。** [G14](tpch-g14-semijoin.md) 提前用小维表的精确连接键过滤内连接输入。Q7 的 SF1 中位耗时在 1 分区由 121.4 降至 53.8 ms（−55.7%），4 分区由 114.0 降至 47.4 ms（−58.4%），两种配置均快于同轮 DataFusion。

> **2026-12-13 更新。** [G13](tpch-g13-sparse-filter.md) 根据已完成过滤请求的低通过率适当增加单分区请求规模。Q14 单分区耗时中位数由 26.4 降至 24.4 ms（-7.6%），仍慢于同轮 DataFusion。更大请求增加工作区占用，单分区主机峰值由约 48 MB 升至 93 MB。四分区保留原请求规模。

> **2026-12-13 更新。** [G12](tpch-g12-late-values.md) 将 Q3 和单分区 Q7 的金额、折扣取值推迟到 join 确定所需行之后。SF1 的 Q3 耗时中位数在 1、4 分区分别下降 18.0%、15.6%，仍慢于 DataFusion。Q7 单分区适配器主机峰值下降约 51 MB，耗时下降 1.3%，四分区未启用延迟取值，耗时增加 2.4%。本轮不能确认 Q7 稳定提速。

> **2026-12-13 更新。** [G11](tpch-g11-filter-reuse.md) 在一次 Q21 执行内复用两路相同的迟交过滤结果。SF1 每次少处理 6,001,215 行，少上传约 48 MB、回读约 15 MB。1 分区耗时中位数从 146.5 降至 138.4 ms（−5.5%），4 分区从 134.2 降至 119.0 ms（−11.3%）。两种配置下，优化版三轮进程中位数均低于对应基线。

> **2026-12-12 更新。** 下文保留各阶段的历史基线。[G9](tpch-g9-join-chains.md) 已在单分区 join 链延迟读取输出列。[G10](tpch-g10-sf1.md) 复查了 G8 列出的五条 SF1 查询，减少 Q21、Q7、Q3、Q14 过滤前的列拼接，以及 Q11 单分区分组聚合的输入行数。各分区的实测数据、限制和后续步骤见 G10。

## 1. 结论

- **L0：22 个查询全部能跑，结果与 DataFusion 逐行一致。** 测过 SF 0.1 和 SF 1、1 和 4 分区、Metal 和 CPU 后端。这个 PR 之前，SF 1 的 Q10、Q18、Q21 会报 `shared host_bytes` 超限，Q21 要 9.5 s；修复见 §4。
- **L2 只有 Q1 和 Q6。** 其余 20 个查询的 hash join 都在设备上（SF 0.1、1 分区下 62/62），但 join 的输入过滤和 join 之上的分组聚合基本都在 CPU 上。D2 的融合（聚合 + 查表）在 TPC-H 里一次也没有触发，原因见 §3 的 G2。
- **L3：SF 1 上只有 Q1、Q18 比 DataFusion 快。** Q6 已经是 L2，却慢了约 9 倍（556 ms，DataFusion 59 ms），这是最先要查的性能问题。

## 2. 逐查询（SF 0.1，1 分区）

| 查询 | 设备上 | 主要卡点 |
|---|---|---|
| Q1 | 分组聚合（L2） | 只剩顶层改名投影（Utf8View 输入，几行，可忽略） |
| Q2 | 8 个 join | 维表字符串过滤（`r_name =`、`p_type LIKE`），Int64 分组键，聚合结果上的 decimal 值域 |
| Q3 | 2 个 join | lineitem / orders 日期过滤输出 Int64，分组键 Int64 + Date32 + Int32，`c_mktsegment =` |
| Q4 | 1 个 join（LeftSemi） | 过滤输出 Int64，join 之上的字符串分组键没有字典 |
| Q5 | 5 个 join | `r_name =`，orders 过滤输出 Int64，join 之上的 `n_name` 分组键没有字典 |
| Q6 | 全局聚合（L2） | 只剩顶层投影；**性能**（§1） |
| Q7 | 5 个 join | `n_name` 过滤，lineitem 过滤输出 Int64，EXTRACT(YEAR)，字符串分组键 |
| Q8 | 7 个 join | 字符串过滤，EXTRACT(YEAR)，按国家名的 CASE，聚合后的除法 |
| Q9 | 5 个 join | `p_name LIKE`，EXTRACT(YEAR)，Utf8View 投影 |
| Q10 | 3 个 join | `l_returnflag =` 且输出 Int64，7 列分组键（Int64、字符串、decimal） |
| Q11 | 4 个 join + 全局聚合 | Int64 分组键，HAVING 比较 SUM 结果（值域），decimal CAST |
| Q12 | 1 个 join | lineitem 上的字符串 IN + 日期比较，join 之上的 `l_shipmode` 分组键，字符串 CASE |
| Q13 | 1 个 join（Left outer） | `o_comment NOT LIKE`，两层 Int64 分组键 |
| Q14 | 1 个 join | lineitem 过滤输出 Int64，`CASE WHEN p_type LIKE`，聚合后的除法 |
| Q15 | 1 个 join | Int64 分组键，过滤输出 Int64，聚合结果上的 MAX / 比较（值域） |
| Q16 | 2 个 join | `LIKE` 过滤，没有聚合函数的去重分组（COUNT DISTINCT 改写后的内层），join 之上的字符串分组键 |
| Q17 | 2 个 join + 全局聚合 | `p_brand =` / `p_container =`，Int64 分组键，`0.2 * avg` 的 CAST |
| Q18 | 3 个 join | Int64 分组键 + HAVING SUM（值域），join 之上的 5 列分组键 |
| Q19 | 1 个 join + 全局聚合 | part 和 lineitem 上的大 OR 字符串过滤 |
| Q20 | 4 个 join | 字符串过滤与 LIKE，Int64 分组键，`0.5 * sum` 浮点运算 |
| Q21 | 5 个 join | `o_orderstatus =`、`n_name =`，日期比较过滤输出 Int64，join 之上的 `s_name` 分组键 |
| Q22 | 1 个 join（LeftAnti） | `substr(c_phone, 1, 2) IN`，全局 AVG 输出类型 / 可空性不一致 |

## 3. 缺口，按影响排列

| # | 缺口 | 节点数（SF 0.1） | 查询 | 说明 |
|---|---|---|---|---|
| G1 | **行片段的输出类型**（已完成，见 [G1](tpch-g1-passthrough.md)：16 个过滤片段上设备） | 11 个 FilterExec、5 个 ProjectionExec | Q3、Q4、Q5、Q7、Q8、Q10、Q13、Q14、Q15、Q20、Q21 | 独立的 Filter / Projection 片段只能输出 Int32 / Float32 / Bool（`fragment.rs`）。TPC-H 的事实表过滤（lineitem / orders 的日期范围）都要把 Int64 键、Decimal、字符串原样传给上面的 join，所以全部留在 CPU。最便宜的做法：设备只算谓词掩码，透传列在主机上按掩码 `filter`。这一步做完，事实表的扫描和过滤就上了设备 |
| G2 | **分组键类型与字典血缘**（已完成，见 [G2](tpch-g2-group-keys.md)：13 个分组聚合上设备，D2 融合在 Q2、Q3、Q11 生效） | 15 个 AggregateExec | Int64 / Date32 / Decimal 键：Q2、Q3、Q10、Q11、Q13、Q15、Q17、Q18、Q20；join 之上的字符串键：Q4、Q5、Q12、Q16、Q18、Q21 | C2 还没做 I64 键。字符串键只认快照扫描列上的字典，穿过 join / 过滤就找不到了。D2 融合要求聚合能上设备，所以这一项是 D2 在 TPC-H 上生效的前提 |
| G3 | **行片段里的字典字符串谓词**（已完成，见 [G3](tpch-g3-string-filters.md)：18 个过滤片段上设备） | 13 个 `=` / `IN`，5 个 LIKE，2 个 substr | Q2、Q3、Q5、Q7–Q13、Q16、Q17、Q19–Q22 | B4 的字典求值（等值、IN、LIKE）只接在聚合区域里；行片段调用 `translate_named` 时不带字典，于是 `n_name = 'FRANCE'` 被当成“浮点比较”拒绝（`semantic_mismatch`）。大多在小维表上，性能价值低；落在事实表上的是 Q10、Q12、Q19、Q21（还有 Q13 的 `o_comment`） |
| G4 | **表达式**（CASE、EXTRACT(YEAR) 已完成，见 [G4](tpch-g4-expressions.md)；substr 和聚合后的 CAST/浮点留在 CPU） | 约 10 个 | EXTRACT(YEAR)：Q7、Q8、Q9；CASE：Q8、Q12、Q14；CAST：Q11、Q17；浮点运算：Q20；substr：Q22 | 即原计划的 B3 和 B1 中没做的 EXTRACT。聚合之后的除法（Q8、Q14、Q17）只作用于几行，留在 CPU |
| G5 | **聚合结果的值域** | 8 个 | Q2、Q6、Q11、Q15、Q18、Q19 | D0 没有把值域传过 SUM 的输出，HAVING / 子查询比较 SUM 结果时证明不了 I64 能装下。行数都很少，留在 CPU 无代价，优先级最低 |
| G6 | **聚合形状** | 2 个 | Q16、Q22 | 没有聚合函数的去重分组；全局 decimal AVG 的输出可空性与 DataFusion 不一致 |
| G7 | **多分区（D5）**（已完成，见 [G7](tpch-g7-partitioned-joins.md)：Partitioned join 可上设备，吞吐预设默认留在 CPU；修复 SF 1 / 4 分区下 Q15、Q17 的计划错误） | 4 分区下少 4 个 join | Q4、Q10、Q12 | `target_partitions = 4` 时这些 join 被选成 Partitioned 模式，整段退回 CPU |
| G8 | **性能（E）**（第一批 join 已完成，见 [G8](tpch-g8-join-performance.md)：按键链接的设备表、输出所有权不再重复校验、view buffer 去重；SF 1 总计 3038 → 2269 ms，低于 DataFusion 的 2414 ms。第二批见 [G8 设备并发](tpch-g8-device-concurrency.md)：设备请求并发（默认 4 个，各用独立 stream），4 分区总计 1660 → 1525 ms，DataFusion 为 1052 ms。第三批见 [G8 join 差距](tpch-g8-join-gaps.md)：重复键的探测只回读有匹配的行，4 分区 1578 → 1470 ms，1 分区 2294 → 2234 ms。第四批见 [G8 并发探测与共享键](tpch-g8-join-lock-keys.md)：同一张 join 表的多个探测分区不再串行，探测键不再复制两次；3 轮取最小值，4 分区 1456 → 1321 ms，1 分区 2682 → 2375 ms。第五批见 [G8 设备 join filter](tpch-g8-join-filters.md)：LeftSemi / LeftAnti 的 join filter 在 Mark kernel 里逐对求值，Q21 的两个 join 不再读回匹配对；Q21 6 轮中位数 4 分区 177 → 156 ms、1 分区 284 → 254 ms；Q17、Q20 的 filter 超出设备类型，仍在主机上） | — | 几乎全部 | G8 当时落后的主要是 Q21、Q7、Q3、Q14、Q11：设备上 lineitem 行片段的主机开销（拼接请求、上传、收集输出），构建端拼接，探测键上传 |

## 4. 本 PR 的修复（SF 1 下的 join 输出）

- **输出记账重复。** `CubeHashJoinExec` 给每个输出批次按 `get_array_memory_size()` 预留 workspace，再把新 buffer 转成输出所有权。同一批次切出来的片段、`take` 之后共享 data buffer 的 Utf8View，`get_array_memory_size` 都会重复计入，只有新 buffer 那部分被转走，剩下的额度一直留在 stream lease 里，直到流结束。新加的 `StreamLease::own` 只按未被持有的 buffer 字节精确预留，同一份内存只计一次。
- **Utf8View buffer 膨胀。** 拼接 view 数组会保留每个输入的 data buffer：同一个 supplier buffer，每个批次一份，Q21 里有几百个。`take` 和切片又全部继承下来，每个输出批次都要逐个包装做所有权记账。join 的构建端和探测端拼接之后，data buffer 超过 8 个的 view 列现在会用 `gc()` 压缩。
- 效果（SF 1，Metal）：

  | 查询 | 修复前 | 修复后 |
  |---|---|---|
  | Q10 | `host_bytes` 超限 | 155–180 ms |
  | Q18 | `host_bytes` 超限 | 583–647 ms，比 DataFusion 的 762–796 ms 快 |
  | Q21 | `host_bytes` 超限；只修记账后要 8.9 s | 536–543 ms |

## 5. 建议的顺序

1. **查 Q6 的性能。** 它已经整段在设备上，慢的原因应该在执行路径（默认选项没开吞吐路径、小输入阈值、128 位合并），不需要新功能。
2. **G1（已完成）：设备过滤 + 主机透传的过滤片段。** 改动集中在 `fragment.rs` / `exec.rs`，能让 11 个查询的事实表过滤上设备。
3. **G2（已完成）：I64 / Date32 / Decimal 分组键和穿过 join 的字典血缘。** D2 融合在 Q2、Q3、Q11 生效；高基数分组（Q18、Q20）在设备上比 CPU 慢，吞吐预设按可证明的分组数上界把它们留在 CPU（见 [分组数上界](tpch-group-cardinality.md)）。
4. **G3、G4**（字符串谓词接进行片段，EXTRACT / CASE / CAST）。
5. **G7（D5）和 G8 的逐查询性能工作。** G5、G6 价值低，最后做。
