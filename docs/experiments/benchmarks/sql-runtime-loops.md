# 整数聚合 kernel 改用运行时循环：缩短首次查询（2026-12-06）

## 结论

整数聚合的 partial / merge kernel 原来在 IR 中把每线程 8 行和 6 轮树形归约都展开了，现在都改为运行时循环。生成的 MSL 缩小约 4 倍：

| kernel | 原 MSL | 新 MSL |
|---|---:|---:|
| partial | 38,747 B | 9,774 B |
| merge | 33,140 B | 9,134 B |

8M / 256K 筛选结果：

- **first 中位数 127.3 → 104.7 ms（−18%）**，区间 126.7–132.7 → 87.3–104.9 ms，不重叠；
- **warm 持平**：配对 p50 中位数为 −0.03%（−0.28%…−0.00%）；
- launch、读回、allocation 和 host 峰值都不变。

## 原因

[首次查询报告](sql-first-query.md)中的诊断显示，Metal 的 MSL→library 编译时间大致与源码大小成正比：merge 的 33 KB 约 24 ms，partial 的 39 KB 约 61 ms（其中约 35 ms 是进程首次编译的固定成本）。[R3 归因](sql-r3-attribution.md)显示 GPU 时间对每线程行数不敏感，所以展开在运行时没有收益，却让编译变慢。

## 改动

- 新增 `ir_support::range_loop`，用 `RangeLoopOp` 生成运行时循环。循环体不能 break 或 return。
- **行循环**：`for offset in (0..tile*8).step_by(tile)`，每行的 `gid = base + offset`。访存模式和越界保护与原来一样。
- **归约循环**：第 `k` 轮合并相距 `1 << k` 的 lane，共 `ceil(log2(tile))` 轮，和原来 distance 从 1 开始翻倍、直到不小于 tile 的轮数相同。
  - 每轮之后的屏障在循环体内。循环次数在整个 cube 内一致，所以每个 lane 都会到达每个屏障。
- kernel id 版本升为 2，避免和旧编译结果混用。

测试：

- `*_integer_runtime_loops_match_oracle_for_every_tile`（CPU 和原生 Metal）：
  - tile 取 2、3、8、12、31、64，包括非 2 的幂；
  - 行数覆盖 1、`tile*8 ± 1` 和 5000；
  - 包含 NULL，以及会进位到高位字的 SUM；
  - 与独立的 host oracle 对比 COUNT、SUM、MIN、MAX。
  - 计划拒绝（超过归约深度限制）的组合会跳过，但每个 tile 至少执行 2 种行数。
- **变异检查**：把归约轮数减 1 后，该测试在 CPU 和 Metal 上都失败。
- 原有的整数聚合测试全部通过。

## 筛选

- **问题**（采样前声明）：改用运行时循环后，8M / 256K 的 first 和 warm 分别如何变化。
- **变体**：父版本为 `feat/projection-readback`（#86），候选为本分支。
- **配置**：默认窗口，Windowed、MultiRow / Compact / Batched、profiling Off。
- **预算**：3 + 3 个新进程，各 first + 10 warm，A/B 轮换。
- **环境与有效性**：开始前 1 分钟负载为 4.32。候选已先跑过 1 个带编译日志的进程（不计入样本），用于测 MSL 大小，同时完成预热。没有重试或剔除。

| | 父版本 | 候选 |
|---|---:|---:|
| first（3 个进程） | 132.7 / 126.7 / 127.3 ms | 104.9 / 104.7 / 87.3 ms |
| warm p50（3 个进程） | 12.004 / 11.999 / 11.916 ms | 12.004 / 11.996 / 11.883 ms |

## D 组其余项

| 项 | 处理 | 原因 |
|---|---|---|
| D1 在轮询输入之前预编译 | 不做 | 之前试过 partial 和 merge 并行编译，Metal 编译服务内部有争用，只省约 5 ms。如果每批都检查是否需要预编译，warm 还会变慢。 |
| D2 持久化 MSL 缓存 / D3 MTLBinaryArchive | 不做 | 会写用户缓存目录，并且要改 CubeCL；按要求不向 CubeCL 提交改动。 |
| D5 后台预热编译器 | 不做 | 本 harness 在 init 之后只有约 2.5 ms 的规划时间，测不出收益。 |

## 限制

- 筛选级证据（3 对）。first 的单进程方差很大，但这次两组区间不重叠。
- 只测了 8M / 256K。改动只涉及整数聚合 kernel，所有使用它的聚合场景都受影响；projection 没有改动。
- 剩下的首次查询时间主要是进程首次调用编译器的固定成本（约 35 ms）和 pipeline 创建。

## 证据

[sql-runtime-loops-2026-12-06/](sql-runtime-loops-2026-12-06/)：

- `evidence.tar.gz`：筛选的原始 CSV、stderr、命令和 `run.json`，以及两个带编译日志的进程输出（含完整 MSL）；
- `msl-loops-scale8m.summary.json`；
- `binaries.json`；
- `SHA256SUMS`。
