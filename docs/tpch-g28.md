# G28 同源数据跨引擎验收

## 方法

Apple M1，16 GB，macOS，release，Metal。SQL 为 benchmarks/tpch 下 22 个文件，DuckDB 去掉末尾分号。首次表示本组进程第一次执行该编号，随后连续执行 3 次，取中位数。首条还可能包含运行时和编译成本。每组每个引擎一个进程，DataFusion 与 Cuberel 共用进程和不可变 Arrow 数据，逐次先跑 DataFusion。SF1 按编号顺序，SF10 因内存分为 (1,6,15)、(2,11,13,16,22)、(3,5,7,8,9,10,14)、(4,12,21)、(17,18,19,20)，组间重建上下文和缓存。每组的总和是各条查询耗时之和，不能当作单进程批量吞吐或带置信区间的稳定排名。

- DuckDB 1.5.5 与 duckdb-gpudb 0.7.5 共用 dbgen 数据库，只读，8 线程。gpudb 使用 eager，核对 runtime=metal。Python execute 到 fetchall，包含结果转 Python 对象。每次读取 last_rewrite 和 memory。GPU 表示有重写，仍可能混用 CPU。CPU、fallback 和 memory 原因单列。
- DataFusion 55.2 与 Cuberel 4 分区，计 SQL 规划到 collect，不计注册、输入生成或结果格式化。关闭实测放置，强制尝试设备路径，保留未支持的 CPU 算子。启用 512 MiB 输入、128 MiB build、256 MiB join 结果缓存、64 MiB 查询内共享估算阈值。SF10 共享设备额度提高到 1024 MiB。预热不隐去。计时含每次 SQL 规划、重写、执行和必要的数据移动。不同语言的取数接口、存储格式、并发度、缓存内容有差异。全程串行调度进程，系统其他负载和换页未隔离。
- 第一轮独立生成，发现地址和注释不同，包括 Q13 的分组计数，保留原始结果但排除出验收。第二轮用 PyArrow 26.0.1 从同一 DuckDB 文件分批导出所需列，按列名恢复 tpchgen 的字段类型和非空约束，保留连续的 8192 行批次。列筛选只接受本仓库显式列名的内置 SQL。重用 DuckDB 两个引擎计时，只重跑 Rust 侧。生成、导出和载入均在计时外。
- Cuberel 对 DataFusion 检查顺序、类型、行数及显示值。DuckDB 与 gpudb 比较所有返回行。跨栈比较同时保留重复行，另标出排序差异。整数、定点值、日期、文本须一致。只有 DuckDB 双精度输出允许相对误差 1e-12，绝对容差为 1e-12 或对应 Arrow 小数的末位单位，precision 单列。检查仅覆盖固定查询的输出格式，不构成通用 SQL 等价证明。

## 复现

先用 DuckDB 的 tpch 扩展分别生成 SF1 和 SF10 数据库。安装上述 Python 依赖，使用空的输出路径。macOS 下运行

```sh
cargo build --release --all-features --locked --example tpch
python3 benchmarks/compare/cross.py target/release/examples/tpch initial sf1.duckdb sf10.duckdb
python3 benchmarks/compare/report.py initial
python3 benchmarks/compare/matched.py target/release/examples/tpch initial matched sf1.duckdb sf10.duckdb
python3 benchmarks/compare/report.py matched
```

report.py 对缺测或不符返回非零，仍输出 CSV。initial 报错时检查差异后再继续。gpudb 子进程默认限时 180 秒，可用 GPUDB_TIMEOUT_SECONDS 调整。该上限源于 SF10 第四组首次 Q21 长时间未返回，实测在组启动约 183 秒后终止，组峰值内存足迹 14.68 GB，系统交换空间使用约 7.45 GB。1 秒采样显示主线程在 DuckDB JoinHashTable::GetRowPointers 探测，不能据此确定 gpudb 最终会走哪条路径或推断 GPU 用时。保留此前 Q4、Q12 数据。

## 记录

[验收逐次记录](benchmarks/tpch-g28-runs.csv) · [逐题首次和重复中位数](benchmarks/tpch-g28-summary.csv) · [进程内存](benchmarks/tpch-g28-memory.csv) · [独立生成对照](benchmarks/tpch-g28-initial-runs.csv) · [独立生成内存](benchmarks/tpch-g28-initial-memory.csv)

时间单位 ms，内存单位字节。hits / misses 为当次输入、build、join 结果三种缓存的计数增量；cache_bytes 为输入设备、build 主机、build 设备、join 结果主机四项当前值。host_peak / device_peak 为适配器共享资源累计峰值，不含全部缓存。gpu_resident / gpu_allocated 为 gpudb 的驻留量与分配量。进程 footprint 和 RSS 口径不同，共享内存不能与以上计数直接相加。节点数反映计划结构，命中后子树可能未执行。

## 同源数据结果

首次总和 / 重复中位数总和，单位 ms。只对有共同数据的查询计算跨栈胜负。

|范围|DataFusion|Cuberel|DuckDB|gpudb|Cuberel 重复快于 gpudb|
|---|---|---|---|---|---|
|SF1 (22)|1043.5 / 1004.0|3619.2 / 208.1|551.1 / 457.5|10463.5 / 219.4|13|
|SF10 (22)|22538.3 / 17063.5|45462.0 / 4019.2|5085.7 / 3878.6|缺测 / 缺测|—|
|SF10 (21)|19416.3 / 13987.3|43875.4 / 3984.1|4648.5 / 3488.2|116676.8 / 1552.7|12|

176 次 Cuberel 输出均与 DataFusion 一致，172 次返回的 gpudb 结果均与 DuckDB 一致。跨栈 Q1、Q8、Q14 有浮点和十进制精度差异，其余逐值一致。SF1 的 gpudb 在 Q2、Q6、Q11、Q16、Q20 走 CPU，Q17 混合；SF10 的 Q1、Q2、Q12、Q16、Q20 走 CPU，Q11、Q15 混合。详细原因和 Cuberel 算子覆盖见逐次记录。G26 的 Q11、Q15 在 SF1 重复为 7.83、8.14 ms，gpudb 为 5.27、10.71 ms；SF10 为 14.06、73.98 ms，gpudb 为 21.21、133.89 ms。整条查询的效果包含缓存，单独的共享收益见 G26。

SF1 重复合计略快于 gpudb，尚不足以宣称稳定领先。SF10 共同样本重复总和仍落后。首次均慢于原生 DuckDB 与 DataFusion。SF10 Q16 的单次开销波动很大，同一进程中 DataFusion 和 Cuberel 都出现过秒级样本，保留但不做归因。主机仅有 16 GB 统一内存，部分测量有显著换页风险。以上是工程测试，未执行完整的 TPC-H 认证流程。

## 后续验证

1. SF10 的 Q9、Q10 在重复时仍有 join 结果未命中，优先做容量对照，检查增大配额是否值得。若命中确实有效，继续评估输出列裁剪和复制开销。
2. SF1 Q6 即使 46 段输入全部命中，仍花约 26 ms。全局聚合在查缓存前先构造快照批次，尝试提前查找，复用原始设备输入并重新检查每次执行的预算。SF10 的 512 MiB 容量出现 458 段全未命中，须同时验证容量不足时的表现。
3. Q22 没有设备节点，仍支付适配器分析开销。先核对执行计划和重复计算，再决定如何降低纯 CPU 计划的分析成本。
