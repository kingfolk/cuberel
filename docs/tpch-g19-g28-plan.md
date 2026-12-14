# TPC-H G19–G28 路线

G19–G28 已合并。见 [G27 分阶段成本](tpch-g27-phases.md) 和 [G28 跨引擎验收](tpch-g28.md)。

| 阶段 | 状态 | 路线 |
|---|---|---|
| G19 | 已合并 #179 | 修正 semijoin：在 `small()` 的域计算中应用 `FilterExec` 投影，并在 `push()` 中映射回投影列。遇到 fetch 或 join 不跨越。 |
| G20 | 已合并 #180 | 全局聚合缓存与批处理。 |
| G21 | 已合并 #181 | 让 Filter/Join 输入常驻。 |
| G22 | 已合并 #182 | G15/G16 使用真实 SQL；Filter→唯一键内连接路径。 |
| G23 | 已合并 #183 | 跨查询复用符合条件的不可变 inner join build。 |
| G24 | 已合并 #184 | 有界且经过验证的 join 结果缓存。 |
| G25 | 已合并 #185 | Q18：半连接下推、聚分区流式聚合、聚合进入结果缓存。 |
| G26 | 已合并 #186 | Q11/Q15：一条查询内的公共子计划只执行一次。 |
| G27 | 已合并 #187 | 比较首次运行与缓存命中成本。 |
| G28 | 已合并 #188，SF10 gpudb Q21 缺测 | SF1/SF10 跨引擎验收。 |

## G19 当前范围

修改位于 `src/datafusion/semijoin.rs`：`small()` 在小侧过滤的投影域求值；`push()` 将筛选列映射至下推侧。所有节点遇到 fetch 时停止，且不跨越 join。

## G22 当前范围

G22 已合并 #182（main `4927b5e`）；实现说明见 [G22 Filter→Join 路径](tpch-g22-selected-join.md)。

## G23 当前范围

见 [不可变 build 缓存](tpch-g23-build-cache.md)。已合并 #183。

## G24 当前范围

见 [Join 结果缓存](tpch-g24-result-cache.md)。521 项回归、22 条 TPC-H × 3 种配置和 264 条筛选样本已完成。

## G25 当前范围

见 [Q18 半连接下推与聚分区聚合](tpch-g25-semi-join-pushdown.md)。Q18 首次执行 231 → 54 ms，结果缓存热命中 235 → 4.3 ms。

## G26 当前范围

见 [公共子计划只执行一次](tpch-g26-shared-subplans.md)。不开结果缓存时 Q11 13.2 → 10.4 ms、Q15 10.1 → 8.0 ms；开共享后每个进程第一次计时的 Q11 有一笔约 15 ms 的一次性开销，尚未定位，留给 G27。

## G28 后续复核

[G29 已合入 #189](tpch-g29-resident.md)。[G30 超容量扫描](tpch-g30-scan.md) 补充 SF10 Q6 和 Q21 的结果。
