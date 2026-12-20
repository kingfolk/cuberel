# 吞吐预设 8M 查询的端到端归因（2026-12-07）

## 结论

**8M 查询慢，主要不是哪一段特别贵，而是每个窗口里各段完全串行：**

1. worker 编码 16 批；
2. 设备线程复制；
3. launch；
4. 提交后等 GPU 开始；
5. GPU 执行；
6. 唤醒 worker。

一段做完才开始下一段，任何两段都没有重叠。另外，下一个窗口的编码要等上一个窗口的 GPU 做完才开始。

其中第一处串行的直接原因是 CubeCL 的任务通道：`DeviceHandle::submit` 不立即把任务交给设备线程，而是在调用方攒到 32 个任务，或者遇到阻塞调用时，才一起交过去。结果是：

- worker 编码完整个窗口的 16 批、又提交了一部分 launch 之后，设备线程才开始复制第一批；
- 第一批从提交到开始复制晚了约 0.85 ms。

**本地实验**：CubeCL 新增 `ComputeClient::flush_queue()`（非阻塞，只把已排队的任务交给设备线程），cuberel 每上传一批就调用一次。这样设备线程的复制和 worker 的编码重叠起来。

- **筛选**（8M F6 布局，P = 1，同一二进制用环境变量切换）：p50 从 9.09–9.34 ms 降到 7.36–7.58 ms，三对比值 0.79–0.83，中位数 **0.806**。
- **确认**（I1 布局，P = 8）：
  - 8M：10.97 → 9.12 ms；
  - 1M：3.01 → 2.67 ms；
  - 再加上零拷贝缓存，8M 为 8.60 ms。

  仍比 DataFusion 8 分区慢：8M 1.27–1.34 倍，1M 1.60 倍。
- 该实验打开时，cuberel 全部 291 个测试通过。

这个改动要合入，必须在 CubeCL 增加一个公开 API；按要求，只在本地验证。

**剩下的串行**是：每个窗口的 GPU 要等整窗复制和 launch 完才开始，下一窗口又要等这次 GPU 做完。要让它们重叠，需要：

- **CubeCL**：`write` 不再先等整个 stream 完成，再提前提交一部分工作（R1）；
- **cuberel**：在等待当前窗口时，准备下一个窗口（R4）。

如果复制、编码、GPU 三段能完全重叠，每个窗口的下限大约是其中最长的一段加上固定延迟，约 1.8–2 ms，比现在的约 4.2 ms 少一半多。这只是推算，没有验证。

## 1. host 端：`query_timeline --preset throughput`

本 PR 给 `examples/query_timeline.rs` 加了 `--preset throughput` 选项：使用 `AdapterOptions::throughput_with_resources`，caps 与 F7 相同（256 MiB host / 64 MiB device）。不加这个选项时，行为不变。

- **配置**：8M、F6 布局（1 批，session batch 256K，32 个请求，每个窗口 16 个，共 2 个窗口），20% NULL，P = 1。
- **采样**：timeline 开、关各一个新进程，first + 2 warm，共 2 进程 / 6 样本，按 AGENTS 的默认归因预算。开始前 1 分钟负载 4.90。
- **timeline 的开销**：warm 总耗时开为 9.68 / 9.36 ms，关为 9.71 / 9.36 ms，可以忽略。

warm 样本 1 / 2 的分解（ms）：

| 部分 | 线程 | 样本 1 | 样本 2 |
|---|---|---:|---:|
| SQL 与逻辑计划 | async | 0.33 | 0.28 |
| 物理计划与优化 | async | 0.72 | 0.62 |
| Session 与数据源注册 | async | 0.09 | 0.07 |
| 设备计划放置与 lowering | async | 0.07 | 0.07 |
| 窗口批次准备（33 次，含编码和 `create_tensors`） | worker | 1.89 | 1.80 |
| 窗口提交（launch 入队） | worker | 0.37 | 0.35 |
| 等待完成（`completion_sync`，2 次） | worker | 5.74 | 5.74 |
| 标量读回 | worker | 0.12 | 0.11 |
| **总计** | | **9.68** | **9.36** |

- 规划部分约 1 ms。CPU 执行同一条 SQL 也要规划，所以这部分不是 Metal 特有的开销。
- 时间大头是 worker 等待完成的 5.7 ms。每个窗口（约 4.0–4.2 ms）的顺序是：编码 0.88–0.94 ms → 提交 0.14–0.20 ms → 等待 2.9–3.0 ms。
- 下一个窗口在上一个窗口的等待结束后才开始。

## 2. 设备线程和 GPU：本地 CubeCL 事件时间线

worker 在等什么，host timeline 看不到。所以在本地 CubeCL 里加了一个事件日志，只在本地，不提交：

- **时钟**：用 `mach_absolute_time`，也就是 Metal `GPUStartTime` / `GPUEndTime` 使用的同一个时钟，所以 host 事件和 GPU 区间可以直接对齐。
- **记录的事件**：
  - worker 线程：`create`、`sync`；
  - 设备线程：`write`、`launch`、`sync`、`read`；
  - command buffer 的提交；
  - GPU 开始 / 结束，完成回调；
  - 事件等待。
- **采样**：一个 trace 进程（AGENTS 允许的追加 trace），`exp_timing`，8M F6 布局，P = 1，吞吐预设，first + 3 warm。
- **负载**：第一次运行时 1 分钟负载为 10.9，作废但保留，不做分析；等负载降到 4.98 后重跑，下面只用重跑的数据。

warm 查询 2（9.37 ms），时间从查询开始算：

| 时刻（ms） | 事件 |
|---|---|
| 0 – 1.16 | 规划等 |
| 1.16 – 1.93 | worker 依次 `create` 16 批，约每 50 µs 一批；设备线程**没有动** |
| 2.01 – 3.11 | 设备线程复制 16 批，1.10 ms。第一批在提交后约 0.85 ms 才开始复制：通道攒满 32 个任务（16 个 create 加 16 个 launch）后才交给设备线程 |
| 3.11 – 3.26 | 32 次 launch 编码 |
| 3.28 | 提交 command buffer |
| 3.65 – 5.01 | GPU 执行 1.36 ms。提交后 0.375 ms 才开始 |
| 5.18 | worker 醒来，比 GPU 结束晚 0.17 ms |
| 5.40 – 9.17 | 第二个窗口，顺序相同：编码 0.78 ms → 复制 1.10 ms → launch 0.15 ms → 提交 → 0.34 ms 后 GPU 开始，执行 1.21 ms → 0.13 ms 后唤醒 |

- 每个查询合计：复制 2.17 ms，launch 0.17 ms，GPU 2.57 ms（两个 command buffer）。
- [R3](sql-r3-attribution.md) 的 device profiling 测得 GPU 1.78 ms。那种模式按批切分，测量边界与这里不同，两者不能直接比较。
- GPU 执行时 worker 和设备线程都闲着；worker 编码时 GPU 和设备线程闲着；设备线程复制时 GPU 闲着。

## 3. 实验：每次上传后把任务交给设备线程

- **本地 CubeCL**：新增 `ComputeClient::flush_queue()`，内部调用 `DeviceHandle::flush_queue`。它不阻塞，也不等设备线程执行，只把通道里已排队的任务交过去。
- **本地 cuberel**：`upload_batched` 和 `upload_compact` 在 `create_tensors` 之后调用它，用 `CUBEREL_EXP_FLUSH_QUEUE` 开关。
- **任务顺序不变**，只是更早送达。所有提交、等待和失败处理都不变。

trace 诊断（单进程，开始前负载约 10，只用来看结构）：

- 设备线程在第一批提交后 13 µs 就开始复制，与 worker 编码重叠；
- 第一个窗口的提交从 3.28 ms 提前到 2.47 ms；
- 整个查询 7.33 ms。

### 筛选（按单项优化的默认协议）

- **问题**（采样前声明）：上述改动能否缩短 8M 预设查询？
- **配置**：
  - fixture：F6 scale8m（8M，20% NULL，1 批，P = 1，session batch 262144，pass 50）；
  - harness：`sql_acceptance --profiling off --preset throughput`，本地 patch 构建，SHA-256 `da512a66…`；
  - 父版本 = 不设环境变量，候选 = 设置；同一个二进制。
- **采样**：各 3 个新进程，first + 10 warm，A/B 顺序按对轮换，共 6 进程 / 66 样本，全部有效。采样前先跑了一个预热进程。
- **环境**：开始前 1 分钟负载 4.96，5 分钟负载约 15（之前在编译和跑测试）。

| 对 | 父版本 p50（ms） | 候选 p50（ms） | 候选 / 父 |
|---|---:|---:|---:|
| 1 | 9.087 | 7.580 | 0.834 |
| 2 | 9.343 | 7.528 | 0.806 |
| 3 | 9.335 | 7.363 | 0.789 |

中位数 0.806，三个候选进程都比三个父版本进程快。

### 确认（I1 布局，P = 8，对比 CPU）

- **问题**（采样前声明）：在 I1 布局、P = 8 下，flush，以及 flush 加[零拷贝缓存](sql-cubecl-zero-copy.md)，能否让 Metal 达到或低于 DataFusion 8 分区？
- **配置**：harness `sql_concurrency`（单个查询），本地 patch 构建，SHA-256 `1c21c81d…`，同一个二进制用环境变量切换。
- **采样**：每个变体 3 个进程，first + 10 warm，每轮顺序轮换，共 21 进程 / 231 样本，全部有效。
- **环境**：开始前 1 分钟负载 3.59–3.82，5 分钟负载约 14。

| 格子 | CPU | 复制（现状） | flush | flush + 零拷贝缓存 |
|---|---:|---:|---:|---:|
| 8M，32 批 × 256K | 6.79 | 10.97（1.62x） | 9.12（1.34x） | 8.60（1.27x） |
| 1M，8 批 × 128K | 1.66 | 3.01（1.81x） | 2.67（1.60x） | — |

（warm p50 中位数，ms；括号内为相对 CPU 的倍数，逐轮比值见 `confirm-summary.json`。）

- 加了 flush 之后，零拷贝只多省约 0.5 ms：复制已经和编码重叠，去掉复制只省下没被重叠的那部分。
- [零拷贝那次测量](sql-cubecl-zero-copy.md)的数字（例如复制 10.47 ms）来自另一次运行、另一个二进制，不能和这里跨表比较。

## 4. 对下一步的意义

1. **flush_queue**：收益明确（8M 约 −17% 到 −19%，1M 约 −11%），改动很小。但它需要 CubeCL 新增公开 API，也就是要在 kingfolk/cubecl 上提交并更新 pin。按目前的要求，不对 CubeCL 开 PR，所以是否把这个提交推到 fork 上，需要先决定。
2. **让 GPU 更早开始**：现在每个窗口要等整窗复制和 launch 完才提交。如果分几次提交，每次后面的 `write` 会先等整个 stream 的 GPU 工作完成，反而更慢。所以先要在 CubeCL 让写入新分配的内存时不必等待（R1），这需要所有权和复用的证明。
3. **跨窗口流水线（R4，只改 cuberel）**：在等待当前窗口时编码下一个窗口，可以省下每个窗口约 0.8 ms 的编码时间。需要同时持有两个窗口的 host workspace，要在现有上界内证明。
4. **规划约 1 ms**：两条执行路径都要付，不影响与 CPU 的比较。

在 CPU 用 8 个分区时，单靠第 1 项和零拷贝还不够。要追上 CPU，需要第 2、3 项一起做，让三段真正重叠。

## 证据

[sql-host-attribution-2026-12-07/](sql-host-attribution-2026-12-07/)：

- `evidence.tar.gz`：
  - `host-timeline/`：开 / 关两个进程的原始 JSON、stderr 和汇总脚本；
  - `device-timeline/`：本地 CubeCL 事件日志（包括作废的高负载那次）和分析脚本；
  - `screen/`、`confirm/`：声明脚本、日志、每个进程的原始 CSV / stderr / 命令和环境变量；
  - `patches/`：本地 CubeCL 和 cuberel 的 diff（未提交、未 push）、`exp_timing.rs`；
  - `binary.sha256`、测试日志；
- `screen-summary.json`、`confirm-summary.json`；
- `SHA256SUMS`。
