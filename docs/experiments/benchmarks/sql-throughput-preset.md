# G3：吞吐预设与五场景 CPU 确认（2026-12-07）

## 结论

`AdapterOptions::throughput(executor)` 一次设好经过测量的配置。在同一二进制里与匹配的 DataFusion CPU plan 对比：

| 场景 | CPU | 预设 | 预设 / CPU | 三对范围 | 预设区间更快且不重叠 | 合并后 main（窗口 16，[对比](sql-main-cpu.md)） |
|---|---:|---:|---:|---:|:---:|---:|
| 8M / 256K | 22.717 | 9.229 | **0.404x** | 0.403–0.406x | 是 | 0.406x |
| 1M / 256K | 3.375 | 2.037 | **0.604x** | 0.597–0.605x | 是 | 0.608x |
| 1M / 64K | 3.411 | 2.430 | **0.712x** | 0.708–0.717x | 是 | 0.768x |
| 1M / 256K，无 NULL | 2.018 | 1.928 | **0.955x** | 0.936–0.973x | 是 | 0.979x |
| 64K projection | 0.547 | 0.741 | 1.345x | 1.343–1.360x | 否（更慢，不重叠） | 1.989x |

- 四个聚合场景都是预设更快，且区间不重叠。
- projection 从 1.99x 降到 1.35x。它已经完全不在设备上运行（launch、读回、分配都是 0），剩下的差距见下文。
- 预设下 Metal 的 first：聚合为 78–100 ms；projection 为 2.4 ms，因为没有 kernel 编译。

这是筛选级的同二进制对比，不是 F7 验收。F7 只验收过更早冻结的版本，用的是默认窗口 2。

## projection 剩下的 0.19 ms

> **2026-12-07 修正（[H1](sql-projection-warmup.md)）**：下面把差距拆成 adapter 规划开销和执行变慢，这个拆分不成立。在 Metal 进程里，设备初始化后的前几十毫秒，CPU 上的工作都会变慢；不注册 adapter 的纯 DataFusion 查询也一样。first + 100 warm 时，预设 / CPU 为 1.035–1.054x，后 50 个 warm 为 1.022–1.024x。adapter 的规划开销在 0.01 ms 以内。下文保留原样。

两边的物理 plan 完全相同（`ProjectionExec ← FilterExec ← DataSourceExec`，都在 CPU 上）。warm 中位数：

| | prepare | execute |
|---|---:|---:|
| CPU 进程 | 0.34 ms | 0.21 ms |
| Metal 预设进程 | 0.46 ms | 0.28 ms |

- **prepare 多约 0.12 ms**：adapter 的规划开销，包括 rewrite 规则遍历 plan，以及注册时追加的 `SanityCheckPlan`。
- **execute 多约 0.07 ms**：同一个 CPU plan，在加载了 Metal runtime 的进程里跑得更慢（FilterExec 的 elapsed_compute 为 244 µs 对 181 µs）。原因没有归因，可能和进程里的 runtime 线程或内存布局有关。

这两项都与设备执行无关，留作后续：可以考虑在没有任何候选时跳过 rewrite，再归因进程间的 CPU 执行差异。

## 预设的内容

| 设置 | 值 |
|---|---|
| 聚合归约 | MultiRow |
| 输入 validity | Compact |
| 聚合读回 | Batched |
| 输入上传 | Batched（只在原生 CPU 和 Metal 上；其他 runtime 保留 executor 原设置） |
| 聚合完成 | Windowed，每个窗口最多 16 个请求，受共享限额和公平余量（[G1](sql-fair-window.md)）约束 |
| 行输出 fragment | 留在 CPU（[G2](../../design/sql-diagnostics.md#row-output-fragments-2026-12-07)） |
| 最小设备行数 | 原生 Metal 上为 512K，其他 runtime 为 0（2026-12-07 [H2](sql-min-device-rows.md) 加入；本页的五个 fixture 都至少有 64K 行的 projection 或 1M 行的聚合，聚合不受影响） |

crate 和 adapter 的默认值都不变。理由：Batched 上传只在原生 CPU 和 Metal 上验证过；直接调用 Executor API 的用户和现有测试都依赖当前默认值。之后的 builder 调用仍可以覆盖单项设置。

`sql_acceptance --preset throughput` 通过同一个 API 构建 adapter，并且不能和单项模式参数同时使用。它会用放置报告核对实际生效的模式，与 CSV 中报告的一致。`screen.py --candidate-preset throughput` 用这个参数运行候选。

## 测试

- `*_throughput_preset_sets_verified_modes`（CPU 和原生 Metal）：各项设置正确，之后的 builder 调用可以覆盖。
- `*_row_fragments_stay_on_cpu_by_policy` 中的预设部分（CPU 和 Metal）：
  - projection 没有 CubeExec，结果与 DataFusion 相同；
  - 聚合是 CubeAggregateExec，确实在设备上执行，结果与 DataFusion 相同。
- harness 参数解析测试；`screen.py` 预设 argv 的测试。
- 全部 release 测试通过（288 个），严格 Clippy 和 fmt 通过，Python 测试全部通过。

## 筛选

- **问题**（采样前声明）：用吞吐预设时，五个 F6 fixture 上 Metal 与同一二进制的匹配 CPU plan 相比如何？
- **变体**：父版本为 `--parent-backend cpu`，候选为 `--candidate-preset throughput`。二进制为本分支 `24317b6`。
- **配置**：caps 为 256 MiB host / 64 MiB device，profiling Off。
- **预算**：5 个 fixture × 3 对进程 × (first + 10 warm)，共 30 进程 / 330 样本，全部有效。候选先跑了 1 个预热进程（不计入）。
- **环境**：各场景开始前 1 分钟负载为 4.35–4.96，5 分钟负载约 15，机器之前负载较高。没有重试或剔除。

## 证据

[sql-throughput-preset-2026-12-07/](sql-throughput-preset-2026-12-07/)：

- `evidence.tar.gz`：五场景的原始 CSV、stderr、命令、`run.json`、声明好的脚本、日志和预热输出，以及 harness 的冒烟输出；
- 各场景的 `summary.json`；
- `binaries.json`；
- `SHA256SUMS`。
