# TPC-H Q1：cuberel 与 DuckDB gpudb 扩展对照（2026-12-11）

> 测量基线：本文所有 cuberel 数字（包括 §6、§7 的筛选）都是在 lingodb 栈（`feat/lingodb-06-group-state-reuse`）上用 `examples/bench_join_payload` 测得的。该栈后来没有合并就关闭了，本批提交已 rebase 到 main（69ce9b7），`bench_join_payload` 不在 main 上。main 上的等价入口是 `examples/tpch metal 1 1 1,...`，它的计时口径不同，数字不能直接对照。

## 结论

同一台 M1、同一条 SF1 Q1（[`q01.sql`](../../../../benchmarks/tpch/q01.sql) 原文）：

| 配置 | first ms | warm 中位数 ms（10 个） | warm 范围 ms |
|---|---:|---:|---:|
| DuckDB 2.0.1 原生，8 线程 | 26.3 | **17.6** | 17.0–17.9 |
| DuckDB 2.0.1 原生，1 线程 | 85.0 | 74.2 | 74.0–74.8 |
| DuckDB 2.0.1 + gpudb 0.7.5（未改写，走原生） | 65.9 | 17.7 | 17.6–18.4 |
| DuckDB 1.5.5 原生，8 线程 | 49.6 | 36.8 | 35.8–45.4 |
| **DuckDB 1.5.5 + gpudb 0.7.5（Metal）** | 671.9（含上传） | **10.2** | 9.8–46.5 |
| **cuberel Metal**（`bench_join_payload`，1 分区） | 844.5 | **57.6** | 56.4–58.9 |

- warm 中位数 cuberel 比 gpudb 慢约 5.7×，比 DuckDB 2.0.1 原生 8 线程慢约 3.3×；gpudb 比 DuckDB 2.0.1 原生快约 1.7×，比同版本 1.5.5 原生快约 3.6×。
- 这不是 kernel 对 kernel 的比较。gpudb warm 计时的数据已常驻 GPU、表达式和 WHERE 已在上传时算好；cuberel 每次查询从主机 Arrow 读入、上传 264 MB、在设备上算过滤/表达式/哈希聚合。见 §3。
- gpudb 的结果与 DuckDB 1.5.5 原生逐行相同；cuberel 每个样本与 DataFusion CPU oracle 一致。各一个进程，没有跨进程重复，数字只用于量级对照，不是性能验收。
- pip 默认解析到 DuckDB 2.0.1，此时 gpudb **不改写 Q1**：`avg over DECIMAL: DuckDB 2.0 finalises it per statement ... the rewrite does not reproduce that choice`。必须固定 `duckdb==1.5.5` 才走 GPU。

## 1. gpudb 如何加速

来源：[扩展页](https://duckdb.org/community_extensions/extensions/gpudb)、[源码仓库](https://github.com/singhpratech/duckdbgpumetaldbram) README，以及 wheel 内 Python 包源码（`gpudb/connection.py`、`_exprs.py`、`_thresholds.py`）。

1. **SQL 改写，而非替换物理算子。** `gpudb.connect()` 包装 DuckDB 连接，用 `json_serialize_sql` 得到 AST，能表达的形状改写成表函数调用；其余语句原样执行。只 `LOAD gpudb` 不会透明加速，只能手动调用 `gpu_*` 函数。本次 Q1 被改写为一个 `gpu_groupby_exact_multi(...)`，再 `LEFT JOIN gpu_resident_dictionary(...)` 还原字符串键，外加 `gpu_assert_rows` 行数守卫。
2. **常驻集（resident set）。** 第一次看到某个形状时上传相关列（`residency='eager'` 同步上传，默认在空闲时分段后台上传）。列按值域压成最窄整数宽度，键字典编码，按键排序一次，之后 GROUP BY 是分段归约。预算默认统一内存的 1/4（本机 4 GiB）；Q1 常驻物理字节约 126 MB。
3. **计算 lane。** 单表、确定性的行内表达式由 DuckDB 在**上传时**求值，作为虚拟列常驻：`l_extendedprice*(1-l_discount)` 等是 payload lane；WHERE 里非“列 op 常量”的谓词变成 BOOLEAN lane。Q1 的 `l_shipdate <= date '1998-12-01' - interval '90' day` 被整体物化，改写后只剩 `'i0 = 1'`：
   - 把 90 改成 100，首次 162 ms（重新上传 lane），之后约 11 ms；
   - 写成字面量 `date '1998-09-02'` 时变成真正的设备比较 `'i0 <= 10471'`，换日期首次 22 ms，warm 约 11 ms。
4. **一个 kernel。** `gpu_last_stats()`：`op=groupby_exact_multi rows_in=6001215 groups=4 payloads=5 passes=5 wall_ms=9.24 kernel_ms=9.00 transfer_ms=0.000`。DECIMAL 求和在设备上用 128 位精确累加。
5. **“不比原生慢”。** 形状阈值表（[`_thresholds.py`](https://github.com/singhpratech/duckdbgpumetaldbram) 在 M4 Max 上扫出）挡掉会输的形状；同一模板在若干次改写执行后用侧游标测一次原生时间，输了就退回。本次 warm 中约 45 ms 的单个样本出现在每个模板的第 3 次执行，与这一测量时机一致（推断，未单独打点）。

## 2. 三边 profiling 对照

DuckDB 原生/gpudb 用 DuckDB 自带的 JSON profiler（`profiles/*.json`、`*.explain.txt`），在 6 次预热之后采一次；cuberel 用 `examples/tpch --metrics` 的 Off/Host/Device 三个新进程（`cuberel/q1-tpch-*.stderr.txt`），一次 warm。

| 指标 | DuckDB 2.0.1 原生 | DuckDB 1.5.5 原生 | 1.5.5 + gpudb | cuberel Metal |
|---|---:|---:|---:|---:|
| 查询延迟 ms | 18.0（`query.total_time`） | 37.5（`latency`） | 10.8（`latency`） | 56–58（`stream_wall`） |
| CPU 时间 ms（各线程之和） | 117.9 | 266.9 | 9.4 | — |
| 扫描 | `SEQ_SCAN` 50.7 ms CPU | 91.4 ms CPU | 0 行（常驻） | 733 批 → 24 个请求，上传 264.1 MB |
| 表达式/投影 | 3 个 PROJECTION 合计 22.5 ms CPU | 28.4 ms CPU | 上传时已算 | 设备内（与聚合同一 kernel 路径） |
| 分组聚合 | `PERFECT_HASH_GROUP_BY` 44.7 ms CPU | 147.0 ms CPU | GPU kernel 9.0 ms（`gpu_last_stats`） | 27 次 launch；等待设备完成 `profile_completion_sync_ns` 41.7–42.5 ms |
| 规划 | planner 0.40 ms，optimizer ≈0.3 ms | planner 0.22 ms，optimizer 0.22 ms | 同左 | `prepare` 0.26 ms |
| 其他 | — | — | 行数守卫被折叠 | `upload_submit` 3.7–3.9 ms，读回 API 2.3–2.5 ms，worker 48.6–51.5 ms |

读法：

- **DuckDB 2.0 比 1.5.5 快一倍的来源在 GROUP BY。** 2.0 把 `avg` 拆成共享的 `sum_no_overflow / count`，聚合 CPU 时间 147 → 45 ms。这正是 gpudb 在 2.0 下拒绝 `avg(DECIMAL)` 的原因。
- **DuckDB profiler 看不到 GPU 内部。** gpudb 路径上约 9.3 ms 记在拉取表函数结果的 `HASH_JOIN` 上，`GPU_GROUPBY_EXACT_MULTI` 自身只有 0.46 µs；kernel 时间只能看 `gpu_last_stats()`。
- **cuberel 的大头是等设备完成（约 42 ms，占 stream_wall 约 74%）。** 上传提交约 4 ms、读回约 2.3 ms、规划约 0.3 ms。`--profiling-device` 在 group 路径没有产生设备窗口（`profile_device_windows=0`），所以纯 GPU 时间未知；完成同步等待包含排队和设备执行，是 GPU 时间的上界代理而不是测量值。（§6 之后 group 路径每个非空请求有一个设备窗口，Q1 GPU 时间为 18.46 ms。）
- 与 gpudb 的 9 ms kernel 比，cuberel 每次查询多做了：读主机数据并上传 264 MB、在设备上求过滤和 3 个 decimal 表达式、哈希聚合 22 个状态列（`aggregates=22`）、24 个请求依次提交与同步。计划显示 `groups_upper_bound=12` 却 `initial_groups=262144`、`table_bytes=67109376`；4 个热点组在大表上的原子争用可能是 kernel 慢的原因之一。**这是待验证的假设，本次没有单独归因。**

## 3. 两种计时口径的差别

| | gpudb warm | cuberel warm |
|---|---|---|
| 数据位置 | GPU 常驻（首次上传约 0.6 s，摊销；README 称约 100–150 次重复聚合后回本） | 主机 MemTable，每次查询上传 |
| 表达式/谓词 | 上传时 DuckDB 求值并缓存为 lane | 每次在设备上求值 |
| 分组 | 字典编码 + 预排序，分段归约 | 设备哈希表 |
| 计时包含 | 改写、DuckDB 规划、kernel、结果拼装 | DataFusion 规划、读批、上传、kernel、同步、读回、Arrow 输出 |
| 换参数 | 谓词常量在 lane 内时需重新上传 | 无额外成本 |

要做 kernel 级的公平对照，需要 cuberel 也有常驻输入，或者把 gpudb 的上传计入每次查询；这次两者都没有做。

## 4. Profiling 工具对比

| 能力 | DuckDB | gpudb | cuberel |
|---|---|---|---|
| 开关 | `SET enable_profiling='json'\|'query_tree'\|'query_tree_optimizer'\|'html'\|'graphviz'`（2.0 还接受 `yaml`）；`SET profiling_output=...`（须在 `enable_profiling` 之后设）；`PRAGMA disable_profiling` | `gpu_last_stats()`、`last_rewrite()`、`memory()`、`gpu_build_info()` | `AdapterOptions::with_profiling_mode(Off\|Host\|Device)`；DataFusion `EXPLAIN ANALYZE` / `DisplayableExecutionPlan::with_metrics`（`examples/tpch --metrics`） |
| 详细度 | 1.5.5：`profiling_mode='detailed'` + `custom_profiling_settings`；2.0：`duckdb_profiling_settings()` 与 `tracked_metrics` glob（如 `['query.*','optimizer.*']`），`profiling_renderer_settings` | 每次一条统计 | Off=粗粒度计数器；Host=上传/编码/提交/同步/读回等主机区间；Device=加设备窗口（会同步，group 路径本次无窗口） |
| 算子级 | 每个物理算子的时间（各线程 CPU 时间之和）、基数、扫描行数、行组裁剪、中间结果字节 | 无（DuckDB 把 GPU 时间记到上游算子） | 每个 `Cube*Exec` 的请求/上传/launch/读回计数与时间 |
| 查询级 | 延迟、总 CPU 时间、阻塞线程时间、峰值缓冲内存、I/O | kernel/传输/墙钟时间、行数、组数、pass 数 | stream_wall、worker、queue_wait、资源峰值 |
| 规划 | 每条优化器规则耗时、binder、物理规划 | 改写原因（`reason`/`detail`） | `prepare`；放置/拒绝原因（`--plans`、诊断 API） |
| 可视化 | `python -m duckdb.query_graph --profile_input x.json --out x.html`（1.5.5 可用；2.0.1 读自己的新 JSON 格式时报错 `could not convert string to float: 'N/A'`） | 无 | [查询火焰图](../../../design/query-flamechart.md)（时间线）、[执行图](../../../design/execution-visualization.md)（StageGraph） |
| GPU 时间 | 不适用 | 有 `kernel_ms` | 无逐 kernel 设备时间；Device 模式只在部分路径给窗口 |

值得借鉴的两点：DuckDB 一条 SQL 设置就能拿到带基数和优化器规则耗时的整棵算子树；gpudb 每次执行都报 `kernel_ms` 与 `transfer_ms`。cuberel 目前在 group 路径上拿不到设备执行时间，无法把约 42 ms 的完成等待拆成 GPU 计算与排队。

## 5. 复现

```sh
python3 -m venv venv155 && venv155/bin/pip install "duckdb==1.5.5" duckdb-gpudb==0.7.5
venv155/bin/python -I scripts/bench_duckdb.py sf1-155.duckdb gen 1
venv155/bin/python -I scripts/bench_duckdb.py sf1-155.duckdb gpudb benchmarks/tpch/q01.sql 10
venv155/bin/python -I scripts/profile_duckdb.py sf1-155.duckdb gpudb benchmarks/tpch/q01.sql profiles/q1-155-gpudb detailed
cargo build --release --locked --all-features --example tpch
target/release/examples/tpch metal 1 1 1 --metrics --profiling-host
```

版本、二进制哈希、命令与系统负载见 [metadata.json](metadata.json)，汇总见 [summary.json](summary.json)。

## 6. GPU 时间归因与优化（同日追加）

### 6.1 消融：GPU 时间花在哪

`examples/tpch --profiling-device`，`TPCH_SQL_FILE` 替换 SQL（[`ablation/sql`](ablation/sql)），SF1，每个变体一个进程一次 warm（[`ablation`](ablation)）：

| 变体 | GPU 窗口 ms | 上传 MB |
|---|---:|---:|
| v1 只 `count(*)` | 1.83 | 72 |
| v2 4 个普通 decimal SUM | 14.80 | 264 |
| v3 Q1 的 SUM（13 个设备聚合） | 15.07 | 264 |
| v4 完整 Q1（22 个设备聚合） | 18.46 | 264 |
| v5 Q1 去掉 WHERE | 18.18 | 240 |
| v6 Q1 聚合按 `l_shipdate` 分组（2436 组） | 44.78 | 264 |
| v7 只 `count(*)`，但过滤读全部 4 个 decimal | 8.18 | 264 |

- 表达式和过滤几乎不花 GPU 时间；读 44 B/行约 6 ms，其余主要是聚合 atomic：每个 decimal SUM 拆成高/低两个 I64 SUM，每个又是两次 atomic；AVG 不和同参数的 SUM 共享。
- 请求大小 2^18→2^22 行，GPU 窗口不变（18.4–18.9 ms）。
- 完成同步约 41 ms 中 GPU 只占约 18 ms，其余是延迟到 server 线程执行的上传 memcpy 和往返。

### 6.2 四项优化

1. 同一参数的 SUM/AVG（以及重复的 MIN/MAX）共享状态字（`group_layout`）。Q1 设备聚合 22→16。
2. 偏移 SUM：值域证明宽度 < 2^31 时，对非负 I32 `x - lo` 做一个 SUM，结果为 `s + n·lo`，代替高/低两组求和（`Total::Offset`，GROUP BY 与全局聚合共用）。
3. kernel 在高位字增量为 0 时跳过那次 atomic（kernel 标识 `sum-i64-carry-words-v3`）。
4. GROUP BY 输入中值域证明落在 I32 的 Int64/decimal 列按 I32 上传（逐值检查，越界报 `ValueRange`），kernel 内 `Cast` 加宽。Q1 上传 264→168 MB。

| | 改前 | 1–3 | 1–4 |
|---|---:|---:|---:|
| GPU 窗口 ms | 18.46 | 12.61 | **10.38** |
| 上传 MB | 264 | 264 | 168 |
| 设备实际分配 MB | 331 | 306 | 210 |

（[`optimization/device`](optimization/device)，`o1` = 1–3，`o2` = 1–4，各一个进程一次 warm。）`table_bytes` 是容量上限加一次扩容的峰值估计：每组更小后同一预算可容纳的上限翻倍（262144→524288 组），所以该估计变大，初始表大小不变。

### 6.3 筛选

问题：这批优化是否降低 Q1 SF1 端到端 warm。parent = b3b171c，candidate = 本批；`bench_join_payload metal 1 10 1`，Off，各 3 个新进程，first + 10 warm，顺序 P C C P P C（6 进程 / 66 样本，[`optimization/screen`](optimization/screen)），每个样本与 DataFusion CPU oracle 一致。

| | first ms | warm 中位数 ms | warm p95 ms | warm 范围 ms | 各进程中位数 ms |
|---|---|---:|---:|---:|---|
| parent | 807 / 861 / 759 | 56.5 | 58.6 | 54.5–60.2 | 55.5 / 57.3 / 56.9 |
| candidate | 833 / 796 / 760 | **42.5** | 45.7 | 40.7–49.0 | 44.5 / 41.1 / 42.5 |

- warm −25%，两组范围不重叠；first 不变（kernel 编译为主）。
- 22 条 TPC-H SF1 Metal 与 DataFusion 一致（[`optimization/tpch22-metal-sf1.md`](optimization/tpch22-metal-sf1.md)，单次，只作正确性回归）。
- GPU 时间已与 gpudb `kernel_ms`（9.0）同量级；剩余差距在主机端：每次查询收集、收窄、编码并上传 168 MB，gpudb 只在首次做。

## 7. GROUP BY 常驻输入

gpudb 的 warm 计时建立在常驻集合上：首次查询（约 0.67 s）收窄、编码、上传，之后 transfer 为 0。cuberel 的 `InputCache` 原来只服务 windowed 全局聚合，§6 之后 Q1 每次查询仍要拼接、收窄、适配并上传 168 MB。现在 device GROUP BY 也查询它（[`sql-diagnostics.md`](../../../design/sql-diagnostics.md#input-cache-2026-12-07)）：

- 请求按其来源切片做 key：投影后的源数组，字符串列是快照字典缓存的码数组，各带 offset/长度，以及上传后的设备类型。命中时跳过拼接、收窄、适配和上传，直接在常驻 `DeviceBatch` 上跑 kernel。
- 只保留整段累加的请求（拆成多段的请求逐段上传）；命中后若需要拆分，从切片重新收集。
- 整个流成功才插入；出错或取消时，流用过的 key 全部失效。
- 字符串码属于 adapter 的字典缓存，所以字符串列只在同一个 adapter（克隆的 `AdapterOptions`）的查询之间命中；其他列跨新 adapter 也命中。
- `examples/tpch` 用 `TPCH_INPUT_CACHE_MIB` 挂缓存。

单进程归因（[`input-cache/device`](input-cache/device)，`TPCH_INPUT_CACHE_MIB=512`，第二次设备查询）：24 个请求全部命中，上传 0 字节；GPU 窗口 9.26 ms，完成同步 15.69 ms，stream_wall 20.2 ms（无缓存时 39.8 ms）。

筛选（[`input-cache/screen`](input-cache/screen)）：同一个二进制，无缓存 vs `TPCH_INPUT_CACHE_MIB=512`，`bench_join_payload metal 1 10 1`，Off，各 3 个新进程，first + 10 warm，顺序 off on on off off on（6 进程 / 66 样本），每个样本与 DataFusion CPU oracle 一致；有缓存的进程 first 全部未命中（24），10 个 warm 全部命中（240）。

| | first ms | warm 中位数 ms | warm p95 ms | warm 范围 ms | 各进程中位数 ms |
|---|---|---:|---:|---:|---|
| 无缓存 | 785 / 749 / 777 | 43.4 | 47.5 | 40.6–77.4 | 41.7 / 43.4 / 43.6 |
| 有缓存 | 795 / 730 / 795 | **23.0** | 23.6 | 22.1–23.9 | 23.0 / 23.3 / 22.8 |

| Q1 SF1 warm 中位数 | ms |
|---|---:|
| cuberel 原始（结论表） | 57.6 |
| cuberel §6（窄求和 + I32 输入） | 42.5 |
| cuberel §6 + 常驻输入 | **23.0** |
| DuckDB 2.0.1 原生 8 线程 | 17.6 |
| DuckDB 1.5.5 + gpudb | 10.2 |

剩余约 13 ms 差距：GPU 9.3 ms 对 gpudb kernel 9.0 ms 基本持平；差在 24 个请求各自完成同步的往返（完成同步 15.7 ms − GPU 9.3 ms ≈ 6.4 ms，约 0.27 ms/请求）和 DataFusion 规划/输出（约 3.5 ms）。把请求放大到 2^20 行的单次试验让请求被拆分、不能缓存，没有收益，数据未保留。

## 8. 打包键与推迟完成（2026-12-12，rebase 到 main 之后）

§7 剩下的往返来自每个请求的完成同步。它之所以必需：Q1 的两个字符串键是两个键字，多字键的探测在宽松读下可能把一个组拆成两个槽位，所以槽位上界只能取输入行数（6M）。每个请求提交前都要读回已认领的槽位数，才能证明这个请求放得进表。

- **打包键**：多个键字的值域都已证明（字典码、有范围的 Int32 / Date32），且各自 `值数 + 1`（NULL）的乘积不超过 `i32::MAX` 时，合成一个非负字：NULL 的位为 0，否则为 `值 − lo + 1`，按混合进制编码，输出前在 host 解开。单字键没有拆分问题，槽位上界就是组数上界。Q1 的 `l_returnflag × l_linestatus` = 4 × 3 = 12，表从 2^18 组缩小到 12 组（`table_bytes` 2456），探测也不再走宽键协议。EXPLAIN 显示 `packed_keys=2`。窄 Int64 和宽键保持原来的键字。
- **推迟完成**：计划能认领的槽位上界同时不超过上限和当前表时，任何一块都不会溢出或扩容，所以不必读回已认领的槽位数。此时常驻（缓存命中）且走融合 kernel 的请求只提交、不等完成：融合提交不在 lease 下分配平面，表自己持有输入句柄。下一次完成（host 请求的完成，或 materialize）按批次顺序检查所有未完成批次的错误，最多积累 64 个。指标为 `group_deferred_completions`。Q1 warm 的 24 个请求全部推迟，readback 从 25 次降到 2 次。

筛选（[`packed-keys/screen`](packed-keys/screen)）：
- **问题**：这两项是否降低 Q1 SF1 端到端 warm。
- **对照**：parent = 4a4dbf8（本文 §7 的常驻输入，已 rebase 到 main），candidate = 本批；两边都设 `TPCH_INPUT_CACHE_MIB=512`。
- **命令**：`examples/tpch metal 1 1 1,1,1,1,1,1,1,1,1,1,1`，Off。每次计时运行之前有一次未计时运行，所以第 1 个计时样本已经命中缓存。
- **规模**：各 3 个新进程，第 1 个样本 + 10 个 warm，顺序 P C C P P C（6 进程 / 66 样本）。每个样本与 DataFusion CPU 结果一致。
- **环境**：机器上有其他会话的负载，1 分钟 load 为 5–9。

| | 第 1 个 ms | warm 中位数 ms | warm 范围 ms | 各进程中位数 ms |
|---|---|---:|---:|---|
| parent | 23.8 / 24.8 / 24.1 | 22.85 | 21.8–23.4 | 22.8 / 23.0 / 22.7 |
| candidate | 13.0 / 13.2 / 13.0 | **12.4** | 12.2–12.7 | 12.4 / 12.5 / 12.35 |

两组样本不重叠。这个口径（`examples/tpch` 的 adapter ms）与 §7 的 `bench_join_payload` 不同，但 parent 的 22.85 ms 与 §7 的 23.0 ms 一致。

| Q1 SF1 warm 中位数 | ms |
|---|---:|
| cuberel §6 + 常驻输入（parent） | 22.85 |
| + 打包键、推迟完成 | **12.4** |
| DuckDB 2.0.1 原生 8 线程 | 17.6 |
| DuckDB 1.5.5 + gpudb | 10.2 |

另外，TPC-H 22 条查询在 SF1 Metal 上每条连跑两次（`TPCH_INPUT_CACHE_MIB=1024`）：除 Q18 外全部与 DataFusion 一致。Q18 报 `shared host_bytes` 超过 512 MiB；parent 在同样的序列上也一样失败，单独运行时两边都通过。所以这是缓存在前面的查询里累积后超出 host 预算，不是本批引入的。

后续工作路线和现状归因见 [gpudb-roadmap.md](../../gpudb-roadmap.md)。
