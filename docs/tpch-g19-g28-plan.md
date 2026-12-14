# TPC-H G19–G28 路线

G19 已合并 #179；G20 已合并 #180；G21 已合并 #181；G22 已合并 #182（main `4927b5e`）；G23 已合并 #183（main `3795b40`）；G24 进行中；G25–G28 待处理。

| 阶段 | 状态 | 路线 |
|---|---|---|
| G19 | 已合并 #179 | 修正 semijoin：在 `small()` 的域计算中应用 `FilterExec` 投影，并在 `push()` 中映射回投影列。遇到 fetch 或 join 不跨越。 |
| G20 | 已合并 #180 | 全局聚合缓存与批处理。 |
| G21 | 已合并 #181 | 让 Filter/Join 输入常驻。 |
| G22 | 已合并 #182 | G15/G16 使用真实 SQL；Filter→唯一键内连接路径。 |
| G23 | 已合并 #183 | 跨查询复用符合条件的不可变 inner join build。 |
| G24 | 进行中 | 有界且经过验证的 join 结果缓存。 |
| G25 | 待处理 | 处理 Q18 高基数。 |
| G26 | 待处理 | 提取 Q11/Q15 的公共计算。 |
| G27 | 待处理 | 比较首次运行与缓存命中成本。 |
| G28 | 待处理 | SF1/SF10 跨引擎验收。 |

## G19 当前范围

修改位于 `src/datafusion/semijoin.rs`：`small()` 在小侧过滤的投影域求值；`push()` 将筛选列映射至下推侧。所有节点遇到 fetch 时停止，且不跨越 join。

## G22 当前范围

G22 已合并 #182（main `4927b5e`）；实现说明见 [G22 Filter→Join 路径](tpch-g22-selected-join.md)。

## G23 当前范围

见 [不可变 build 缓存](tpch-g23-build-cache.md)。已合并 #183。

## G24 当前范围

见 [Join 结果缓存](tpch-g24-result-cache.md)。521 项回归、22 条 TPC-H × 3 种配置和 264 条筛选样本已完成。
