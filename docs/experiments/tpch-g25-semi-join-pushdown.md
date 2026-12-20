# G25 — Q18：半连接下推、聚分区流式聚合与聚合进入结果缓存

Q18 在 G24 之前约 229 ms（SF1、Metal、4 分区），与 DataFusion 持平：LeftSemi 在三表内连接的 600 万行结果上建哈希表（约 435 ms CPU 累计）只为了留下 57 个订单；集合侧 `lineitem GROUP BY l_orderkey HAVING sum > 300` 把 600 万行聚成 150 万组，是 CPU 上的高基数聚合；G24 的结果缓存又因为最上层可缓存的是 600 万行内连接而超额放弃。G25 用三项互相独立、均可单独开关的改动处理这三点。

## 1. 半连接下推（`AdapterOptions::with_semi_join_pushdown`，默认关）

`LeftSemi(Inner(A, B), S) ON k = s` 只保留 `k` 等于某个非 NULL `s` 的内连接行。若 `k` 是从 `A` 一路传上来的普通列，先过滤 `A` 得到完全相同的行与重数：`Inner(RightSemi(S, A) ON s = k, B)`。规则（`src/datafusion/semi_pushdown.rs`，放置之前运行）沿 key 的来源穿过内连接、过滤、投影、重分区与 coalesce，在能到达的最深输入上放一个 `CollectLeft` 的 `RightSemi`；`S` 成为只读一次的建表侧，上面所有连接只看到匹配行。`RightSemi(S, Inner(A, B))` 同样处理。

- 适用：单个普通列等值键、无连接过滤、`NullEqualsNothing`、非 null-aware、无 fetch。外层投影合并进改写后的内连接（或在重分区之上加投影）。
- 为保留表达式错误，过滤、投影及连接条件必须通过 G14 的安全检查，哈希重分区键必须为普通列。例如下推不得让原本触发除零的行在计算前被过滤掉。
- 停止条件：内连接的另一侧含过滤、limit 或半/反连接时不越过它——那个连接本身可能丢掉 key 一侧的大部分行，半连接留在上面探测的行更少（Q20 的 supplier⋈过滤后的 nation 因此保持不变）；叶子必须至少位于一层内连接之下，否则只是交换建表侧，不改写。
- 形状不变：每个重建节点必须保持 schema 与分区承诺；外层替换必须保持 schema、分区与排序。`UnknownPartitioning(n)` 和投影掉键列后的 `Hash(UnKnownColumn)` 只承诺分区数（DataFusion 自身的 `Partitioning` 相等对二者永远为假）；`CollectLeft` 半连接保留建表侧时报告探测侧分区数，改写后分区数不同则补一个 RoundRobin。

22 条 TPC-H 中只有 Q18 的计划因此改变（SF0.1 与 SF1 逐条比较计划文本）。

## 2. 聚分区流式聚合（`AdapterOptions::with_clustered_aggregates`，默认关）

对内存快照上按单个整数列（Int32/Int64/Date32）分组的 CPU 聚合，从快照扫描证明该列在每个分区内非 NULL 且单调不减，并判断各分区的取值区间是否两两不相交；证明按每个分区的批次数与数组身份缓存（`Weak`，不延长数据生命周期，地址不复用）。在放置之后运行（只影响留在 CPU 的聚合）：

- **有序**：扫描声明 `key ASC` 顺序，直接位于其上的 Partial/Single/SinglePartitioned 聚合由 DataFusion 改为有序流式模式，只保留当前组。
- **折叠**：区间还不相交时每个组只在一个分区出现，`CoalescePartitionsExec` 之下（可经过 Filter/Projection）的 `Final(Repartition(Partial(scan)))` 换成 `ClusteredAggregateExec`：对每个扫描分区运行 `SinglePartitioned` 有序聚合，不再重分区，也不建 150 万组的最终哈希表。DataFusion 的 `SinglePartitioned` 要求输入按 key 哈希分区，而范围分区的快照不能如实这样声明；包装节点不要求输入分布，并如实报告扫描的未知分区。项目在 CubeRule 之后再次运行的 `SanityCheckPlan` 因此仍然通过。lineage（行数界、值域、唯一性）、字典来源与结果缓存键都穿过包装节点读取内部聚合。

TPC-H 生成器按分区生成连续的订单号区间，所以 lineitem 满足条件；任何不满足的数据（无序、分区间重叠、有 NULL、其他类型）保持原计划。SF1 下只有 Q18 的计划改变；SF0.1 下这些聚合在设备上，不受影响。

## 3. 结果缓存接纳聚合（G24 扩展）

G24 的可缓存子树把聚合当作边界。G25 允许 join 子树内部出现：`AggregateExec`（count/sum/min/max/avg/bool_and/bool_or，无 limit、无动态过滤、无 ORDER BY 参数；键记录模式、分组表达式、grouping sets、每个聚合的名称/DISTINCT/IGNORE NULLS/输出字段/参数/FILTER）、设备 `CubeGroupAggregateExec`/`CubeAggregateExec`（按其 DataFusion 源计划记键）以及 `ClusteredAggregateExec`。根仍必须是 join。array_agg 等顺序敏感聚合仍是边界（有测试）。这使 Q18 的整棵连接树（399 行，约 0.5 MB）可缓存，同时改变了 Q2、Q17、Q20 的包装位置（包装到含聚合的更高 join）。

## 验证

完整回归（`cargo test --release --all-features --no-fail-fast`）共 530 项，529 项通过；`tests/datafusion_join.rs` 的 `metal::selected_filter_probe` 有一次在查询结束后读到 1,262,224 字节的主机预约未归零。该测试不开启 G24/G25 的任何选项，G25 改动的代码路径在选项关闭时不出现；单独重跑 6 次、整文件重跑 5 次均通过，按偶发的既有资源计数时序问题记录，未在本阶段修改。新增 CPU/Metal 专项：

- `tests/datafusion_semi_pushdown.rs`：1/3/4 分区、CollectLeft/Partitioned、设备/CPU join 五种配置 × 8 条查询（Q18 形状、键来自另一侧且集合含 NULL 与重复、相关 EXISTS、带连接过滤与空集合、表达式键、另一侧有过滤、外连接、NOT EXISTS），每条与独立 DataFusion oracle 及关闭下推的适配器结果一致；该下推的查询必须由"半连接在连接树顶"变为不在，其余半连接数量不变；资源归零。另测集合侧在 4 分区下只建一次（`build_input_rows` 等于集合行数）。
- `tests/datafusion_clustered_aggregate.rs`：1/3/4 分区、CollectLeft/Partitioned × 不相交/有序但重叠/无序/含 NULL 四种布局 × 5 条查询（Q18 形状、sum/count/min/max/avg/FILTER/count DISTINCT、Int32 与 Date32 键、分组聚合之上的全局聚合），全部与 oracle 一致；不相交布局必须有序且 Q18 形状必须折叠，重叠布局有序但不折叠，无序/NULL 键不改写。另测折叠后的聚合位于结果缓存子树内：一次未命中后连续命中。单元测试覆盖证明：跨批次有序、重复键、空分区、乱序给出的分区、共享边界键、交错区间、分区内/跨批次递减、NULL。
- `tests/datafusion_result_cache.rs` 增加两条含聚合的查询（IN 子查询的 GROUP BY HAVING；count DISTINCT 与 max 的派生表）与一条 array_agg 边界。
- 22 条 TPC-H 在 Metal SF1×4、Metal SF0.1×1、CPU SF0.1×4 下同时开启输入、build、结果缓存与两项 G25 改写，全部与 DataFusion 一致。

## 性能证据

SF1、Metal、4 分区，剖析关闭。父版是 G24 候选二进制（`91578b0`），候选为 G25（tpch 示例默认开启两项改写）。按父/新/新/父/父/新交替，每版 3 个新进程，每进程每条查询跑 11 轮（第一轮之前各有一次不计时的 CPU 与适配器预热），计时包含 SQL 规划与 collect，结果核对在计时外，全部与同轮 DataFusion 一致。约每 1.5 秒检查一次，没有 CPU 超过 5% 的并行 Rust 编译、测试或示例；不能保证设备独占，机器 swap 已用约 3 GB。

**A. 不开结果缓存（每轮都完整执行；双方开 512 MiB 输入缓存与 128 MiB build 缓存）**，Q18，132 条样本：

| 版本 | 中位 ms | 约 P95 ms | 最大 ms | 进程中位 ms | 同轮 DataFusion ms |
|---|---:|---:|---:|---|---:|
| 父版 G24 | 231.2 | 1370.7 | 1795.8 | 249.6 / 227.2 / 240.2 | 229.6 |
| G25 | 54.4 | 63.3 | 64.0 | 53.9 / 58.2 / 52.1 | 224.8 |

中位 −76.5%，进程中位不重叠。父版 33 条中有 11 条超过 300 ms；G25 没有超过 100 ms 的样本。尾部来自集合侧的 CPU 高基数聚合：诊断进程（不计入上表）里父版计划的 Partial 聚合平时约 130 ms CPU 累计，尖峰时 0.8–2.3 s；只做有序声明时尖峰转移到 FinalPartitioned 的 150 万组哈希表（0.47–1.05 s）；折叠后两者都不再出现，30 轮最大 76 ms。

**B. 再开 256 MiB 结果缓存（最多 64 项），热命中**，Q2/Q17/Q18/Q20（结果缓存包装位置改变的全部查询），528 条样本：

| 查询 | 父版中位 ms | G25 中位 ms | 变化 | 父版/G25 约 P95 ms | 父版/G25 进程中位 ms | 同轮 DataFusion ms |
|---|---:|---:|---:|---|---|---:|
| Q2 | 15.5 | 6.4 | −58.7% | 19.3 / 8.5 | 16.9/16.1/14.9 ; 6.2/6.3/6.9 | 23.1 / 23.5 |
| Q17 | 35.6 | 4.2 | −88.2% | 44.1 / 5.1 | 39.2/40.1/29.1 ; 4.3/4.1/4.3 | 135.2 / 134.6 |
| Q18 | 234.8 | 4.3 | −98.2% | 1042.3 / 6.0 | 246.0/234.5/218.7 ; 4.1/4.2/4.5 | 219.0 / 224.3 |
| Q20 | 45.5 | 4.4 | −90.3% | 54.6 / 6.1 | 47.5/45.1/42.2 ; 4.1/4.6/4.7 | 37.0 / 37.8 |

每组 n=33，P95 取最近秩 ceil(0.95×n)。**B 全部是命中后的热跑**：每个进程第一次运行由不计时预热完成未命中、执行与复制；首次代价在 G27 测量。另一个诊断进程记录的缓存占用：G25 四项共 2.1 MB（Q2 0.59、Q17 0.47、Q18 0.51、Q20 0.55 MB）；父版五项 6.6 MB，Q18 两次复制途中超额放弃。作为量级参照，报告中 gpudb 常驻热跑为 Q2 7.35、Q17 12.83、Q18 7.10、Q20 19.00 ms（不同时间、不同进程测得，不是同轮对照）。

**归因（中间二进制，只含半连接下推与聚合进入结果缓存，不含聚分区聚合）**：同样协议下 A 组 Q18 为 226.8 → 120.8 ms（进程中位 98.1/122.2/186.7，P95 977.6，同样的聚合尖峰），B 组 Q2/Q17/Q18/Q20 为 6.2/4.2/3.7/4.2 ms。即首次执行的约 106 ms 来自下推（去掉 600 万行的半连接建表与大部分内连接输出），另约 66 ms 与尾部稳定性来自聚分区聚合。

[全部 660 条样本](benchmarks/tpch-g25-q18.csv)保留（`set` 列区分最终 A/B 与中间二进制的 A/B）。

## 限制

- 半连接下推只处理单个普通列键；多列键、带连接过滤或 null-aware 的半连接不动。是否越过一个连接只看另一侧是否含过滤类节点，不是基于基数的代价模型。
- 折叠只在 coalesce 之下（经 Filter/Projection）进行，父节点需要哈希分区时只做有序声明。证明按分区扫描整列一次（SF1 lineitem 约 600 万值），之后按数组身份命中。
- 结果缓存接纳的聚合中，浮点 sum/avg 的回放结果是某一次执行的结果；不同执行之间的浮点舍入差异本来就存在。
