# 全量基准（2026-12-21）：提升来自 CPU 还是 GPU

在 main 的 `1eb949d`（#245 之后）上，重跑 TPC-H、SSB 和合成 ClickBench，并用同一二进制的有、无设备两种放置，把相对 DataFusion 的加速拆成 CPU 侧和 GPU 侧两部分。

## 结论

- **主指标继续变好。** TPC-H SF10 换常量首次，Cuberel / DuckDB 的逐题几何平均（21 题，剔除 Q13）从 12-19 的 1.21 降到 **0.66**，合计从 4517 ms 降到 2190 ms，DuckDB 为 3479 ms。加载后首次从 1.87 降到 0.96（22 题为 0.97），但 21 题合计仍为 DuckDB 的 1.43 倍。
- **几乎全部提升来自 CPU 侧。** Cuberel 比 DataFusion 快 4.59 倍（SF10 换常量首次，22 题）。统一为 21 题时为 4.84 倍。旧 `--cpu-placement` 对 Q6 仍启用了设备，并且影响一部分 CPU 键域改写。原始拆分的 1.04 倍（21 题为 1.03 倍）只代表这组开关的估计，独立 GPU 贡献需用修复后的开关重新测量。12-19 之后的进步（#240–#244：晚取列、Q11 共享 join、多列键基数聚合、过滤条件分级）全部在 CPU 上。
- **GPU 只在一题上明显有用：** TPC-H Q1，517 → 211 ms（2.44 倍），也是全部基准里唯一的 GPU 大胜。Q13 快 1.19 倍，Q6 缺少有效的 CPU 对照，Q15 在设备上耗时增加 21%（86 对 71 ms）。
- **产品路径（`cuberel::connect()`）连 Q1 的收益也拿不到。** `AdapterOptions::throughput` 的 GROUP BY 和 join 放置默认是 `Placement::Cpu`，代价模型根本不被询问（放置原因：`eligible GROUP BY kept on CPU by group aggregate placement`）。只有 `examples/tpch.rs` 显式改成了 `Device`。所以数据库路径上，TPC-H、SSB、ClickBench 共 78 题里只有 TPC-H Q6 有一个设备算子，metal 与无设备的 host 模式在噪声内持平（几何平均 0.96–1.00）。
- **GPU 主要增加首次运行的时间。** 包含规划、输入准备和 Metal 编译等工作，加载后首次多 0.5–1.5 s：Q1 753 → 2265 ms，Q15 73 → 604 ms；数据库路径的 Q6 首次 57 → 约 600 ms。
- **数据常驻时，Cuberel 与 DuckDB 大体持平或略快：** SSB SF10 0.96、SF1 1.19，ClickBench（合成）0.89，TPC-H SF1 0.96。

## 方法

- **代码：** main `1eb949d`，`cargo build --release --locked --features metal --example tpch --example parquet_queries`。唯一未提交的改动是本分支对 `scripts/bench_parquet.py` 的 `--device host|none`，不影响二进制。
- **机器：** Apple M1（4 性能核 + 4 能效核，16 GB），macOS 15.5，DuckDB 1.5.5，8 线程 / 8 分区。每组开始前等 1 分钟负载降到 3 以下，每组都持有 `bench.lock`，见 `log.txt`。gpudb 版本未变，没有重跑，对比沿用 [12-19](tpch-compare-2026-12-19.md) 和 [SSB 12-21](ssb-2026-12-21.md) 的数据。
- **TPC-H 换常量（主指标）：** `benchmarks/compare/bench.py run --sf 10 --rounds 3 --engines cuberel,duckdb`，方法同 [benchmark-method.md](benchmark-method.md)，132 个进程全部正确。轮数比 12-19 少（3 对 5）。
- **GPU 消融（tpch.rs 路径）：** 计划中有设备内存占用的四题（Q1、Q6、Q13、Q15），同一二进制默认放置与 `--cpu-placement` 逐题相邻运行，各 3 轮。
- **数据常驻（产品路径）：** `scripts/bench_parquet.py SUITE DATA --resident --runs 5`，先跑 `metal`（含同进程的 DataFusion 和独立进程的 DuckDB），再跑 `host`（`AdapterOptions::throughput_cpu()`：同样的改写和 CPU 算子，没有设备）。拆分口径：DataFusion / host 是 CPU 侧的收益，host / metal 是 GPU 的收益。
- **交错复测：** TPC-H SF10 常驻在一个进程里装入全部 22 题的列，大题受内存压力影响严重（同进程的 DataFusion 在 metal 那一轮也慢了约 30%）。所以对 Q1、Q6、Q7、Q9、Q15、Q21 每题单独起进程，metal 与 host 交替各 3 轮。下文 SF10 的产品路径结论以复测为准。

原始数据和脚本在 [benchmarks/full-2026-12-21](benchmarks/full-2026-12-21/)，`decomp.py` 复算下面的拆分表。

## TPC-H SF10 换常量（tpch.rs 路径）

|场景|Cuberel（12-19）|Cuberel|DataFusion|DuckDB|
|---|---:|---:|---:|---:|
|换常量首次 / DuckDB（21 题，几何平均）|1.21|**0.66**|3.18|1|
|换常量首次合计（ms，21 题）|4517|2190|—|3479|
|加载后首次 / DuckDB（21 题）|1.87|0.96|3.24|1|
|原样重复 / DuckDB（21 题）|0.17|0.17|3.38|1|

逐题换常量首次（ms，3 轮中位数）。Cuberel 比 DuckDB 慢的只有 Q6（54 对 41）、Q11（21 对 16）、Q15（86 对 79）；Q19 快 7 倍，Q12 快 2.8 倍。

### GPU 消融

|题|旧 `--cpu-placement`|默认放置|耗时比（旧开关 / 默认）|加载后首次（旧开关 → 默认）|
|---|---:|---:|---:|---|
|Q1|517|211|2.44|753 → 2265|
|Q13|310|260|1.19|328 → 513|
|Q6|54|56|0.97（两组均使用设备）|683 → 666|
|Q15|71|86|0.83|73 → 604|

其余 18 题按耗时比 1 计入。Q6 的 [旧开关记录](benchmarks/full-2026-12-21/ablate/tpch-cpu/raw.jsonl) 中 18 个样本的 `peak_device` 均为 18,956,288 字节。全局聚合的代价模型会绕过最小行数阈值。修复后的示例关闭此模型，并在 CPU 模式发现设备节点、已完成请求或设备内存占用时中止。

## 产品路径，数据常驻：CPU 侧与 GPU 侧

逐题几何平均。DataFusion 取两个进程的平均；大于 1 表示右边更快。

|基准|DataFusion / host（CPU 侧）|host / metal（GPU）|metal / DuckDB|
|---|---:|---:|---:|
|TPC-H SF1|1.77|0.98|0.96|
|SSB SF10|5.24（不含 Q4.1：3.83）|1.00|0.96|
|SSB SF1|2.39|0.96|1.19|
|ClickBench 合成 1000 万行|1.80|0.98|0.89|
|TPC-H SF10|见下表|≈ 1|—|

SSB 的 Q4.1 在 DataFusion 内存表上要 20 s（没有统计信息，join 顺序很差），所以给出不含它的值。ClickBench 有 7 题与 DataFusion 的行不同，是 `ORDER BY ... LIMIT` 有并列，与 [12-20 的报告](clickbench-placement-2026-12-20.md)相同。

TPC-H SF10 交错复测（单题进程，第 5–9 次运行的中位数，ms，3 轮）：

|题|host|metal|metal 设备算子|首次 host / metal|
|---|---:|---:|---|---|
|Q1|484–489|495–518|无|490 / 504–870|
|Q6|55–57|50–51|全局聚合|57 / 586–670|
|Q7|719–753|710–753|无|2062 / 2082–2217|
|Q9|304–339|305–307|无|5406–5475 / 5483–5527|
|Q15|114–116|118–121|无|122–136 / 125–133|
|Q21|342–367|348–369|无|1639–1681 / 1660–1675|

Q1 在产品路径上约 490 ms，而 tpch.rs 路径的 GPU 版本是 211 ms，DuckDB 是 373–420 ms。

## 仍然落后的地方

|位置|Cuberel|DuckDB|备注|
|---|---:|---:|---|
|SSB SF10 Q4.3 / Q4.2|214 / 238|55 / 109|CPU，12-21 已发现，未处理|
|产品路径 TPC-H SF10 Q1|~490|~400|GROUP BY 不上设备；CPU 聚合 2.6 s CPU 时间|
|产品路径 TPC-H SF10 Q5|217|112|单进程常驻数据，待复测|
|ClickBench Q10 / Q30|212 / 19|129 / 6|CPU|
|产品路径首次（列已常驻）|Q9 5.4 s、Q7 2.1 s、Q21 1.7 s、Q5 1.6 s|—|常驻后 0.3、0.7、0.35、0.22 s；首次的规划期成本|
|GPU 首次|+0.5–1.5 s|—|含规划、首次上传和编译|

## 下一步

按收益和把握排序。

1. **让产品路径用上代价模型（小，先做）。** `throughput` 预设在 Metal 上把 GROUP BY 和 join 的放置设为 `Device`，交给已有的代价模型决定，与 tpch.rs 一致。预期 Q1 从约 490 ms 降到约 210 ms。验收：TPC-H / SSB / ClickBench 常驻 metal 对 host 逐题不回退（交错复测），默认资源上限下不报错。预设的文档注释现在说 GROUP BY 和 join “由代价模型放置”，与行为不符，要一起改正。
2. **去掉 GPU 让题变慢的情况。** Q15 在设备上耗时增加约 21%，Q6 持平但首次多 0.5 s。先查 Q15 代价模型的估计误差；再处理首次：Metal 管线缓存跨进程持久化，或者首次在 CPU 上跑、内核编译好以后再换到设备上。验收：每题的加载后首次不比 `--cpu-placement` 慢超过 10%。
3. **用一个有门槛的实验决定 GPU 还值不值得继续投。** 在 M1 上，GPU 只在计算密集的低基数聚合（Q1）上有效，扫描型算子受共享带宽限制。值得试的只剩 SSB 的“事实表按维表键过滤 + 聚合”在设备上融合（gpudb 的 Q4.1 快 4 倍正是这种）。门槛：SSB SF10 常驻，Q2–Q4 的 host / metal 几何平均达到 1.3 倍以上；达不到就停止扩展设备算子，GPU 只保留给第 1、2 项覆盖的聚合。
4. **补 CPU 上的差距。** SSB Q4.2、Q4.3（慢 2–4 倍），产品路径 Q5，ClickBench Q10、Q30。这些和 GPU 无关，按以往经验，CPU 侧的改进对主指标贡献最大。
5. **产品路径的首次运行。** 列已常驻时，Q9 首次仍要 5.4 s，是常驻后的 18 倍。先用 host 剖析拆出规划、采样、键位图和字典各占多少。
6. **基准方法。** `bench_parquet.py --resident` 在 SF10 TPC-H 上应改为每题一个进程（或按题交错），否则内存压力会让大题的单进程数字差 2–4 倍。以后对外报告 GPU 收益时，同时给 host / metal 的拆分。
