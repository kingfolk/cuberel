# H4：吞吐预设的 F7 验收（2026-12-07）

## 结论

**吞吐预设下，两个主场景都通过了原 F7 CPU-win 门槛，余量比上次 F7 大很多。**

| 主场景 | CPU | 候选（预设） | 候选 / CPU（5 对） | 上次 F7（2026-12-06） |
|---|---:|---:|---:|---:|
| 1M / 256K | 3.369 ms | 1.983 ms | **0.583–0.592x**（中位数 0.590x） | 0.820–0.888x |
| 8M / 256K | 22.581 ms | 9.482 ms | **0.406–0.423x**（中位数 0.419x） | 0.778–0.808x |

- 门槛的两个条件都满足：
  - 每对重复中，候选 p50 ≤ 0.90 × CPU p50；
  - 候选进程 p50 区间与 CPU 不重叠：1M 候选最大 2.002 ms < CPU 最小 3.356 ms，8M 候选最大 9.550 ms < CPU 最小 22.248 ms。
- 独立审计从原始 stdout 重新计算，1,151 项检查全部一致。
- 三个对照场景中，1M / 64K 和无 NULL 现在也比 CPU 快；64K projection 仍比 CPU 慢（1.23x）。

**适用范围（必须和结论一起读）**：

- 门槛对比的 CPU 是**单分区**的 DataFusion plan，冻结协议如此。[H3](sql-concurrency.md) 测得：
  - DataFusion 用 4 个分区时，单个查询就比 Metal 快（8M 1.37x，1M 1.22x）；
  - 4 个查询同时运行时，CPU 快约 1.4 倍。

  所以这个结论**不能**理解为比 DataFusion 默认配置快，也不适用于并发负载。
- 结论只覆盖这一组配置：受限的 nullable-I32 filter / global aggregation，以及 `AdapterOptions::throughput` 预设。crate 和 adapter 的默认值都没有变。
- 首次查询仍比 CPU 慢约 75–90 ms，主要是 kernel 编译。

## 冻结版本与协议

与 [2026-12-06 F7](sql-f7-acceptance.md) 相同：同一个父版本二进制，同一个 CPU 基线，同样的五个 fixture、预算和门槛。只换了候选。

| 角色 | 来源 | 二进制 SHA-256 |
|---|---|---|
| CPU | 父二进制，使用 `datafusion` backend 执行匹配的单分区 DataFusion plan | `97638115…` |
| 父版本（旧 Metal） | F6 冻结 `116d17f`，Windowed（窗口 2），MultiRow / Compact / Batched | `97638115…`（与 12-06 相同） |
| 候选（预设） | `fa111da`，`sql_acceptance --preset throughput` | `bafe8037…` |

- **候选的配置**：
  - `AdapterOptions::throughput_with_resources`：MultiRow / Compact / Batched 输入 / Batched 读回 / Windowed，窗口 16；
  - 行输出 fragment 留在 CPU；
  - 最小设备行数 512K。
- **冻结记录**：见 [freeze.json](sql-f7-2026-12-07/freeze.json)。采样前后，所有二进制的 hash 都由 runner 逐进程复核。
- **候选二进制的来源**：与 [H2](sql-min-device-rows.md) 的验证二进制 hash 相同，因为 H3 / H4 没有改 `sql_acceptance`。
- **采样前的测试**：在 `fa111da` 上全部 release 测试通过（291 个），严格 Clippy、fmt 和 Python 测试也通过。
- **runner**：`f7.py --candidate-preset throughput`（本 PR 新增）。候选的 argv 不带单项模式参数，只加 `--preset throughput`；输出里报告的模式仍要求与上次相同（multirow / compact / batched / windowed）。
- **计数器一致性**：上次 F7 要求父版本和候选的计数器逐样本一致。这次不检查，因为预设的执行本来就与父版本不同：
  - 窗口 16，而不是 2；
  - projection 留在 CPU。

  计数器的值照常记录。独立审计会从 argv 里确认每个候选都带 `--preset`，并核对 runner 记录了同样的判断。
- **环境**：
  - Apple M1、macOS 15.5、rustc 1.99.0；
  - 正式运行前等 1 分钟负载降到 4 以下再开始（实际 3.59），之后各进程开始前的负载为 2.39–3.38，没有等待或超时；
  - 5 分钟负载约 11–13，因为之前在编译和跑测试。
- **预算**：
  - 正式运行：5 个 fixture × 3 个变体 × 5 次重复，每进程 first + 30 warm，共 **75 进程 / 2,325 样本**，全部有效；
  - smoke：15 进程 / 45 样本；
  - 没有重试、剔除或追加样本。
- **统计**：与上次相同。表中为 5 个进程 nearest-rank warm p50 的中位数（ms）；比值逐对计算后取中位数。

## 结果

| 场景 | CPU | 父版本 | 候选 | 候选 / 父（配对中位数） | 候选 / CPU（配对中位数） | 范围 |
|---|---:|---:|---:|---:|---:|---:|
| **1M / 256K**（主） | 3.369 | 3.518 | 1.983 | −43.6% | **0.590x** | 0.583–0.592x |
| **8M / 256K**（主） | 22.581 | 22.128 | 9.482 | −57.7% | **0.419x** | 0.406–0.423x |
| 1M / 64K | 3.396 | 7.608 | 2.433 | −67.8% | **0.717x** | 0.710–0.761x |
| 1M / 256K，无 NULL | 2.003 | 3.228 | 1.923 | −40.4% | **0.957x** | 0.764–0.979x |
| 64K projection | 0.541 | 1.489 | 0.663 | −55.5% | 1.229x | 1.208–1.234x |

逐对的候选 / CPU 比值：

- 1M：0.583、0.592、0.590、0.591、0.589；
- 8M：0.422、0.406、0.423、0.419、0.417；
- 无 NULL：0.957、0.946、0.979、0.962、0.764。第 5 对的 CPU 进程较慢（p50 2.476 ms，其他四个为 1.98–2.01 ms），照实保留。

| 场景 | p95 中位数（CPU / 父 / 候选） | first 中位数（CPU / 父 / 候选） | 候选每个 warm 样本的 launch / 读回调用 / 峰值请求 |
|---|---|---|---|
| 1M / 256K | 3.423 / 3.852 / 2.133 | 4.9 / 122.2 / 79.9 | 8 / 1 / 5 |
| 8M / 256K | 22.845 / 23.266 / 9.686 | 24.5 / 140.2 / 91.8 | 64 / 2 / 16 |
| 1M / 64K | 3.506 / 7.932 / 2.848 | 4.9 / 125.2 / 82.6 | 32 / 1 / 16 |
| 无 NULL | 2.074 / 3.552 / 2.065 | 3.5 / 116.0 / 79.6 | 8 / 1 / 5 |
| projection | 0.580 / 1.681 / 0.838 | 1.8 / 94.4 / 2.4 | 0 / 0 / 0 |

- projection 在预设下完全不用设备。它比 CPU 慢 23%，与 [H1](sql-projection-warmup.md) 的分析一致：Metal 进程在设备初始化后的前几十毫秒，CPU 上的工作会变慢，first + 30 warm 里还有一部分样本落在这段时间内。
- 预设下 projection 的 first 只有 2.4 ms，因为不需要编译 kernel。聚合的 first 仍有 80–92 ms。

## 审计

`f7_audit.py` 不依赖 runner 的统计，从每个进程的原始 stdout 重新计算 p50 / p95 / first、配对比值和门槛，再与 runner 的 `process-summary.csv` 和 `analysis.json` 比较。本 PR 让它支持预设候选：

- 只有在每个候选的 argv 都带同一个 `--preset`，并且 runner 也记录了不检查计数器时，才跳过逐样本的计数器一致性；跳过的数量单独报告（本次 6,975 项）；
- 其他检查不变。结果：1,151 项检查，0 项失败，门槛通过。
- 用修改后的审计重新审 2026-12-06 F7 的原始数据：8,126 项检查，0 项失败。比原来多的 2 项是新增的预设一致性检查，原有的计数器一致性检查照常执行。
- 修改审计之前先跑了一次，因为计数器不一致报告了失败。这次输出保留在证据包中（`audit-before-preset-support.json`）。

## 证据

[sql-f7-2026-12-07/](sql-f7-2026-12-07/)：

- `freeze.json`、`formal-start-load.txt`；
- `analysis.json`、`process-summary.csv`、`independent-audit.json`、`smoke-analysis.json`；
- `evidence.tar.gz`：
  - 正式运行和 smoke 的全部原始 CSV、stderr、命令和 `run.json`；
  - runner 日志；
  - freeze.json 的 hash；
  - 修改审计之前的审计输出；
- `SHA256SUMS`。
