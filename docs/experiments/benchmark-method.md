# GPU 引擎对比方法

本文规定 Cuberel 与 DataFusion、DuckDB、gpudb 对比时的测量方法。测量程序是 [`benchmarks/compare/bench.py`](../../benchmarks/compare/bench.py)，结果见 [tpch-compare.md](tpch-compare.md)（2026-12-16）和 [tpch-compare-2026-12-19.md](tpch-compare-2026-12-19.md)。

## 要回答的三个问题

单个比值无法同时排除宿主 CPU 引擎的差距和缓存口径的差距，所以分三层测量，每层只回答一个问题。

| 层 | 问题 | 排除了什么 | 不能说明什么 |
|---|---|---|---|
| 第一层：内核 | 同一算子、输入已在设备上，GPU 上谁更快 | 宿主引擎、规划器、上传 | 端到端快慢 |
| 第二层：加速比 | GPU 引擎比自己的 CPU 宿主快多少 | DuckDB 与 DataFusion 的执行器差距 | 宿主越弱，加速比越容易做高 |
| 第三层：端到端 | 在这台机器上谁最快 | 不排除，这是产品口径 | 差距来自哪里 |

第二层的配对是 Cuberel / DataFusion 和 gpudb / DuckDB。Cuberel 现在还改写计划、改变 CPU join 的方式，所以 Cuberel / DataFusion 不等于 GPU 的贡献；要单独看 GPU，用同一个二进制对比默认放置和 `--cuberel-flags=--cpu-placement`。自 #247 和 #248 起，严格 CPU 模式会检查设备节点、请求和峰值设备字节，CPU 键域改写独立于设备开关。用没有设备算子的题检查测量噪声，不将其差异计作 GPU 加速。gpudb 借助 DuckDB 是它的设计，不是要剔除的偏差；第三层如实计入。

## 场景

每个进程只跑一题，依次执行原题、原题、变体 1、变体 1、变体 2、变体 2。变体只改 TPC-H 第 2.4 节规定的替换参数，见 [`benchmarks/tpch/variants.py`](../../benchmarks/tpch/variants.py)。

| 场景 | 取值 | 含义 |
|---|---|---|
| 加载后首次 | 原题第 1 次 | 新进程中的第一条查询，含规划期扫描、上传和编译 |
| 原样重复 | 原题第 2 次 | 各引擎正常缓存全部可用 |
| 换常量首次 | 两个变体第 1 次的平均 | 同一模板换常量；结果缓存不命中，输入可以已驻留 |
| 换常量重复 | 两个变体第 2 次的平均 | — |

三种场景缺一不可：只看原样重复会奖励结果缓存，只看加载后首次会放大每个快照一次的成本。日常使用最接近换常量首次。

## 规则

- **相同输入：** 每题需要的列从 TPC-H DuckDB 数据库单线程导出为 Arrow IPC（8192 行一批），所有引擎都从这份数据开始。Cuberel 和 DataFusion 读入内存表；DuckDB 和 gpudb 建内存表。载入不计时。
- **SF10 的稳定期：** SF10 的表接近 16 GB 内存的上限，加载时会被系统压缩，加载后十几秒内的查询都要付解压的代价。Cuberel 进程在第一次换常量之前，用 DataFusion 把原题重复跑 10 s（`TPCH_SETTLE_S`），否则加载后首次越快的版本，换常量测得越慢（2026-12-18 起，见 [roadmap 阶段 4 第 3 项](roadmap-2026-12.md#阶段-4-第-3-项实施记录2026-12-18)）。
- **每次执行之后释放计划和结果：** 执行过的计划还拿着连接的构建侧，SF10 的 Q9 约 500 MB。`parquet_queries` 在 2026-12-29 到 12-30 之间把上一次的计划留到下一次执行结束，Q9 因此从约 350 变成约 700 ms（[经过](duckdb-2.0-2026-12-30.md#tpc-h-q9)）。
- **先排除内存压力：** 时间忽高忽低、系统态 CPU 时间接近用户态时，比较运行前后 `vm_stat` 的 `Compressions` 和 `Decompressions`。macOS 在换页之前先压缩内存，所以没有换页不等于内存够用。
- **线程对齐：** DataFusion 的分区数等于 DuckDB 和 gpudb 的线程数，由 `--threads` 指定。
- **各用默认配置：** 不强制任何引擎上 GPU。
  - Cuberel 用 G41 认可的缓存配置：输入 512 MiB、build 128 MiB、结果 256 MiB、紧凑结果；主机上限 1024 MiB，SF10 的设备上限也是 1024 MiB。8 个分区时，Q7、Q12、Q19 在默认的 512 MiB 主机上限下报错退出（SF1 和 SF10 都需要约 546–566 MB），不会退回 CPU，所以调高了主机上限（`TPCH_HOST_MIB`）。
  - gpudb 测两种：`gpudb-bg` 是它的默认 `residency='background'`，首次查询先走 DuckDB、后台上传；`gpudb-eager` 在查询内同步上传，是它的 GPU 路径。
  - DataFusion 在 Cuberel 的同一进程中、同一输入上先执行，作为 Cuberel 的结果对照。
- **轮次与顺序：** 每轮每题每个引擎一个新进程，引擎顺序按轮次和题号轮换。默认 5 轮，耗时大的引擎可以少跑几轮（`--engine-rounds`）。逐题取各轮中位数；合计给出各轮合计的最小–最大。
- **校验：** 每条 SQL 都对照数据库文件上原生 DuckDB 的结果，数值相对误差 1e-9、绝对误差 1e-4；顺序不同但多重集相同也算正确，因为 TPC-H 的若干题在排序键上有并列。Cuberel 还须与同进程 DataFusion 一致。任一引擎在某题出错，该题从所有合计中剔除并列出。
- **记录：** 每次运行的二进制被复制到输出目录并记录哈希；`meta.json` 记录提交、版本、机器和开始时的负载。

## 第一层的做法

7 条微查询，覆盖全局聚合、带过滤聚合、低/中/高基数分组、小 join 和大 join。每个进程同一条查询执行 8 次：第 1 次含上传，第 2–8 次为稳态。

- **Cuberel：** 输入缓存开，build 缓存和结果缓存关，所以输入驻留、算子每次重算。墙钟时间来自不开剖析的进程。设备时间另开一个 `--profiling-device` 进程（`cuberel-prof`），取设备窗口之和。设备剖析给每个请求开一个窗口，请求多的算子会被严重拖慢（SF10 全局求和从 31 ms 变成 2.7 s），所以它的墙钟时间不能用；多个分区的窗口可能重叠，设备时间也可能大于墙钟时间。
- **gpudb：** `residency='eager'`、`thresholds=False`、`floor_rows=0`，能上 GPU 就上。内核时间取 `gpu_last_stats()` 的 `kernel_ms`，它只报告最后一个 GPU 算子。gpudb 会物化并复用 join 结果，所以 join 微查询的稳态只重算 join 之后的部分，表中如实标出路径。
- DuckDB 和 DataFusion 的稳态耗时作为 CPU 参照。

## 耗时拆分

`bench.py attrib` 以 host 剖析模式逐题运行 Cuberel，拆出规划、上传、分配、等待设备完成、回读和 CPU 算子时间。host 剖析不增加设备同步；设备剖析会放大请求多的算子，只在加 `--device` 时使用。两种剖析都与计时进程分开运行。

## 已知的问题

- **gpudb 0.7.5 的 Q13 换常量后返回原题答案**（同一连接先跑原题时）。`gpudb-eager` 稳定复现，因此 Q13 会被剔除。
- **gpudb 会在同一模板第三次执行时额外运行一次原生 DuckDB 做性能校准**，这会抬高换常量首次的时间。这是它的正常行为，不做修正。
- **同一个程序的热运行可能有两种时间**，每个进程固定取其中一种。见过两个原因：进程的环境变量占的字节数不同，内存布局就不同（Q12 SF1 是 7.7 或 8.9 ms）；代码的地址影响间接跳转的预测（[例子](regex-groups-2026-12-31.md#顺带发现逐行问一个数组是不是-null)）。所以每边至少跑 10 个进程，并且看全部样本，不只看中位数。只有一边出现第二种时间时，不要当成噪声，用 `sample` 比较快和慢的进程。
- **加载后首次在每个进程内只有一个样本**；它受操作系统和 Metal 编译缓存的影响，两者都没有清空。

## 运行

依赖放在 `CUBEREL_BENCH_HOME`（默认 `~/Library/Caches/cuberel-bench`），不要放在 `/private/tmp`：macOS 会定期删除那里久未访问的文件。

- `venv/`：duckdb 1.5.5、duckdb-gpudb 0.7.5、pyarrow。
- `venv-duckdb201/`：只有 duckdb 2.0.1。用它的 Python 运行 `scripts/bench_parquet.py`，就是与 2.0.1 对比。
- `data/sf1.duckdb`、`data/sf10.duckdb`：TPC-H 数据库。
- `ipc/`、`ref/`：导出的输入和参考结果，按需生成并复用。

```bash
cargo build --release --locked --all-features --example tpch
```

```bash
python3 benchmarks/compare/bench.py run OUT --sf 10 --threads 8 --rounds 5 --engine-rounds gpudb-bg=3,gpudb-eager=3
```

```bash
python3 benchmarks/compare/bench.py kernels OUT-kernels --sf 10 --threads 8
```

```bash
python3 benchmarks/compare/bench.py attrib OUT-attrib --sf 10 --threads 8
```

```bash
python3 benchmarks/compare/bench.py summarize OUT
```

### 筛选一项改动

只测 Cuberel 和受影响的题，基线和候选逐轮交错。`--cuberel-flags` 传 `examples/tpch` 的参数，`--cuberel-env` 传它的环境变量（harness 会去掉父进程里的 `TPCH_*`，所以只能这样传）：

```bash
for r in 1 2 3; do
  python3 benchmarks/compare/bench.py run BASE --sf 10 --engines cuberel --queries 1,4,6 --rounds $r --resume
  python3 benchmarks/compare/bench.py run CAND --sf 10 --engines cuberel --queries 1,4,6 --rounds $r --resume --cuberel-flags=--partitioned-joins
done
```

```bash
python3 benchmarks/compare/screen.py BASE/raw.jsonl CAND/raw.jsonl
```

`screen.py` 按题列出换常量首次的中位数和范围，并标出范围是否重叠。例子见 [roadmap-2026-12.md 第 3 节](roadmap-2026-12.md#3-筛选放宽两条放置规则会怎样)。
