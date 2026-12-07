# 投影读回合并与 Arrow bitmap 按字打包（2026-12-06）

## 结论

64K projection 的 warm p50 中位数从 1.244 ms 降到 **1.105 ms**，配对变化中位数 **−14.2%**（−15.5%…−11.2%），3 对全部改善。

- launch（11）、allocation（16）和 host 峰值都不变；
- 读回调用从 7 降到 2。

CPU 同一查询约 0.55–0.66 ms，所以 projection 仍慢约 2 倍。剩下的差距主要是一次 GPU 往返，原因见下文。

## 归因（父版本，单进程 first + 2 warm）

| 部分 | Metal（warm） | DataFusion CPU（warm） |
|---|---:|---:|
| prepare（SQL 规划和优化） | 0.45–0.52 ms | 0.39–0.43 ms |
| execute | 0.82–0.84 ms | 0.22–0.24 ms |
| 其中：完成同步（11 个 kernel，一次 GPU 往返） | 0.31 ms | — |
| 其中：Arrow 导出 | 0.16 ms | — |
| 其中：读回 API（7 次） | 0.08 ms | — |
| 其中：上传与提交 | 0.09 ms | — |

## 改动

- **读回合并。** 已选择行的 projection 先读 count，再用**一次** `client.read` 读回所有输出的 value / validity 前缀；非选择路径同样一次读回全部平面。
  - 新增 `ExecutionCounters::read_planes`：一次 API 调用，按平面分别记 `readback_buffers` 和字节数，并逐个校验长度。
  - count 为 0 时不读回。读回只在所有依赖和错误检查成功之后进行，这一点不变。
- **bitmap 打包。** Arrow 导出的 validity 和 Bool value 改用 `BooleanBuffer::collect_bool`，每 64 行写一次 u64，不再逐位追加。
  - 结果完全相同；全部有效时仍不生成 null buffer。
  - 预热进程中，导出从约 160 µs 降到约 16 µs。

测试：

- `*_selected_projection_reads_planes_once`（CPU 和原生 Metal）：在 `complete` 之外只多 1 次读回调用、5 个平面，值和 NULL 与独立 oracle 一致；
- `word_packed_bitmaps_match_per_row_oracle`：0–1000 行，包括 63 / 64 / 65 / 127 / 128 / 130 等边界。

## 筛选

- **问题**（采样前声明）：读回合并和按字打包之后，64K projection 的 warm 耗时如何变化。
- **变体**：父版本为 `feat/aggregate-workspace-bound`（#85）的二进制，候选为本分支。
- **配置**：Windowed、MultiRow / Compact / Batched、profiling Off。
- **预算**：3 + 3 个新进程，各 first + 10 warm，共 66 样本，A/B 轮换。
- **环境与有效性**：开始前 1 分钟负载为 4.36；候选先跑 1 个预热进程，不计入样本；没有重试或剔除。

| | 父版本 | 候选 |
|---|---:|---:|
| warm p50（3 个进程） | 1.433 / 1.217 / 1.244 ms | 1.210 / 1.044 / 1.105 ms |
| 配对变化 | | −15.5% / −14.2% / −11.2% |
| first | 100.8 / 67.8 / 70.8 ms | 85.0 / 69.0 / 69.2 ms |
| 读回调用 | 7 | 2 |

## C 组其余项

| 项 | 处理 | 原因 |
|---|---|---|
| C2 单遍扫描 / C3 filter+project 融合 | 暂缓 | 改动在 kernel 和 IR 层，需要新的扫描算法。完成同步这 0.31 ms 主要是一次 GPU 往返的固定延迟，减少 kernel 数最多能省约 0.1–0.2 ms，仍然赢不了 CPU 的 0.23 ms execute。 |
| C4 显式重分批 | 暂缓 | projection fixture 只有一个批次。1M / 64K 聚合已经可以用扩展窗口（−33%）；重分批的适用条件属于 SQL 语义问题，需要单独设计。 |
| C5 计划复用 | 暂缓 | Metal 的 prepare 只比 CPU 多约 0.06 ms，两边的主要开销都是 DataFusion 自身的规划。 |

## 限制

- 筛选级证据（3 对），不是 F7 验收。
- 只测了 64K projection。聚合路径没有改动。

## 证据

[sql-projection-readback-2026-12-06/](sql-projection-readback-2026-12-06/)：

- `evidence.tar.gz`：筛选的原始 CSV、stderr、命令和 `run.json`，预热输出，以及归因用的 Metal Off / Host 和 CPU 输出；
- `proj-readback-project.summary.json`；
- `binaries.json`；
- `SHA256SUMS`。
