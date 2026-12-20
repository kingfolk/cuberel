# 本地 CubeCL 实验：写入不等整条 stream、并发 dispatch 与 merge 延后（2026-12-07）

## 结论

在本地修改的 CubeCL（kingfolk/cubecl `0ca7d1b`，只在本地，没有 push，也没有开 PR）上试了两组改动，都用环境变量开关，默认关闭。cuberel 侧的配合改动也只在本地。

**第 2 步：不开缓存（每次查询都上传）**。基线为 cuberel `bf5be49`（输入缓存）：

| 变体 | warm p50 中位数（ms） | 相对基线（逐轮） |
|---|---:|---|
| 基线 | 9.42 | — |
| flush_queue | 7.50 | 0.730、0.790、0.800 |
| flush_queue + R1 + 逐请求 launch | **6.03** | 0.586、0.641、0.630 |
| 开缓存 | 5.24 | — |
| 开缓存 + 同上三项 | 4.62 | 相对开缓存 0.895、0.868、0.879 |

- **flush_queue**：每次上传后，把 CubeCL 通道里已排队的任务立即交给设备线程（非阻塞）。
- **R1**：`write` 只有在目标范围与尚未完成的 GPU 工作重叠时，才 flush 并等待整条 stream。
- **逐请求 launch**：每个请求上传后立即 launch，每 2 个请求提交一次（`CUBEREL_EXP_INTERLEAVE=2`）。

结果：

- 不开缓存时，三项叠加比基线快 36%–41%。
- **R1 是逐请求 launch 的前提**：没有 R1 时，每次 `write` 都要等前面已经 launch 的 kernel 完成，逐请求 launch 反而更慢（单进程诊断 12.17 ms）。
- 提交间隔的单进程诊断：每 2 / 4 / 8 个请求提交一次，分别为 6.01 / 6.53 / 6.88 ms。
- 开缓存那一行后来由[缓存命中提前提交](sql-hit-commit.md)在 cuberel 里实现（不需要 CubeCL 改动，4.41 ms）。

**第 3 步：开缓存时的 GPU 执行**。基线为 cuberel `8d0ebe2`（缓存命中提前提交）加本地 CubeCL：

| 变体 | warm p50 中位数（ms） | 相对串行（逐轮） |
|---|---:|---|
| 串行 dispatch（现状） | 4.39 | — |
| 并发 dispatch | 4.13 | 0.964、0.939、0.941 |
| 并发 dispatch + merge 延后 | **3.73** | 0.839、0.852、0.851 |

- **并发 dispatch**：Metal encoder 用 `MTLDispatchType::Concurrent`，CubeCL 记录每次 launch 读写的 buffer 范围，只在读写冲突时插入 memory barrier。
- **merge 延后**：窗口内先 launch 所有请求的 partial，再 launch 所有 merge。
  - 只开并发时，每个请求的 merge 读取自己 partial 的输出，barrier 落在每对 partial / merge 之间（每 32 次 dispatch 有 16 个 barrier），partial 之间仍基本串行。
  - 延后之后，每个窗口只有 1 个 barrier，16 个 partial 可以重叠执行。
- 只延后、不开并发时为 4.38 ms（单进程诊断），与串行相同。所以收益来自 partial 的重叠，不是来自少切换 pipeline。
- 三个“并发 + 延后”进程都比三个串行进程、三个“只开并发”进程快。

**意义**：

- 不开缓存时，主要瓶颈是写入等整条 stream，以及设备线程任务交付的延迟。
- 开缓存后，GPU 端 partial 的串行执行仍有约 15% 的空间。
- 这些都需要 CubeCL 的新能力（见“若要正式实现”）。按要求不对 CubeCL 开 PR，所以只记录结果，不合入。

## 发现：CubeCL launcher 的元数据是线程级共享的

第一版 merge 延后时，结果错误：窗口里除第一个请求外，其他请求的计数只有正确值的约 1/512。

- 原因：CubeCL 的 `KernelLauncher` 把 scalar 和 buffer 长度等元数据记在线程局部的 `INFO` 构建器里，`launch` 时才取出。
  - 先构建一个 launcher 但不 launch，再构建下一个，后者的元数据里会混入前者的内容。
  - 这里，延后的 merge launcher 已经登记了 scalar，下一个请求的 partial 读到了 merge 的 `rows`。
- 修正：延后的是“构建 launcher + launch”整个过程，而不是已经构建好的 launcher。
- **对现有代码的意义**：cuberel 现有的所有路径都是构建后立即 launch，不受影响。以后任何延后或批量 launch 的改动，都必须在 launch 时才构建 launcher。

## 实现（只在本地）

- **CubeCL**（`patches/step3-cubecl-local.patch`，其中包含第 2 步的全部改动）：
  - `ComputeClient::flush_queue`（已有）和新增的 `commit`：非阻塞地提交 stream 上已排队的工作。
  - R1（`CUBECL_EXP_R1`）：
    - 每次 launch 记录绑定的物理范围（MTLBuffer 指针和 offset 区间），以及本次 command buffer 完成时 shared event 的值。
    - `write` 只有在没有未完成的重叠范围、且 stream 没有故障时，才跳过 flush 和等待。
  - 并发 dispatch（`CUBECL_EXP_CONCURRENT`）：
    - 每次 launch 计算访问列表（指针、起止、是否写）；写入的范围用与读取相同的方式解析。
    - 与上一个 barrier 之后的访问有 RAW / WAR / WAW 冲突时，插入 `memoryBarrierWithScope(Buffers)`。
- **cuberel**：
  - 第 2 步（`patches/step2-cuberel-local.patch`，基于 `bf5be49`）：`CUBEREL_EXP_FLUSH_QUEUE` 和 `CUBEREL_EXP_INTERLEAVE=N`。
  - 第 3 步（`patches/step3-cuberel-local.patch`，基于 `8d0ebe2`）：`CUBEREL_EXP_DEFER_MERGE`。
    - 窗口开始时打开一个线程局部的队列；integer 聚合的 merge 级别把“构建 launcher + launch”放进队列。
    - 所有请求的 partial launch 之后、读回之前，按提交顺序全部执行。
    - patch 里还留着环境变量控制的调试输出，测量时都没有打开。

## 正确性

- **R1 的冲突测试**（`tests_exp_r1.rs`，Metal）：
  - 写入的目标正被已排队的 kernel 读取（WAR）；
  - 写入的目标正被已排队的 kernel 写入（WAW）；
  - 释放后被内存池复用的 buffer。
  - 每个用例都检查数据和计数器（走了快路径或等待路径）。
- **变异检查**：把 R1 的重叠判断强制改为“没有重叠”后，测试的数据断言失败。
- cubecl-metal 全部测试：
  - 开 R1 和开并发 dispatch 时，都是 839 通过、4 失败；
  - 这 4 个失败在未修改的 CubeCL 上同样存在（空 tensor 的创建和读取、split window、超大 shared memory 的错误分类）。
- cuberel 全部测试（296 个）在两种配置下都通过：
  - 开 flush_queue + R1 + 逐请求 launch；
  - 开并发 dispatch + merge 延后。
- harness 每个样本都与 oracle 一致。

## 测量

两次都是筛选，按单项优化的默认协议：

- fixture：F6 scale8m（8M，20% NULL，1 批，P = 1，session batch 262144，pass 50）；
- harness：`sql_acceptance --profiling off --preset throughput`，caps 256 MiB host / 64 MiB device；
- 同一个二进制，用环境变量切换变体；
- 每个变体 3 个新进程，first + 10 warm，每轮顺序轮换；
- 采样前先跑一个预热进程，没有重试。

| | 第 2 步 | 第 3 步 |
|---|---|---|
| 问题（采样前声明） | 不开缓存时，flush_queue，以及 flush_queue + R1 + 逐请求 launch，能否缩短 8M 查询？开缓存时逐请求 launch 能否更快？ | 开缓存时，并发 dispatch 能否缩短查询？merge 延后能否在此基础上更快？ |
| 变体 | 5 个 | 3 个（全部开缓存 128 MiB） |
| 样本 | 15 进程 / 165 样本，全部有效 | 9 进程 / 99 样本，全部有效 |
| 开始前负载（1 分钟 / 5 分钟） | 4.99 / 约 10 | 4.76 / 约 11 |
| 二进制 | `sql_acceptance` `8c568da0…` | `sql_acceptance` `74a16ecd…` |

第 3 步每个进程的 warm p50（ms）：

| 轮 | 串行 | 并发 | 并发 + 延后 |
|---|---:|---:|---:|
| 0 | 4.388 | 4.230 | 3.682 |
| 1 | 4.403 | 4.133 | 3.751 |
| 2 | 4.384 | 4.126 | 3.731 |

第 2 步每个进程的数据见 `step2-summary.json`。上面提到的单进程诊断（没有 R1 时逐请求 launch、提交间隔、只延后）不计入样本：前两项的数字来自会话记录，原始输出没有写到磁盘；“只延后”的原始输出在 `step3/diag/`。

## 若要正式实现

- **CubeCL 侧**：
  - 非阻塞提交 API（`flush_queue` / `commit`）；
  - 写入按范围判断是否需要等待（R1），并保证跨流可见性、故障传播和内存池复用的正确性；
  - 并发 dispatch 和自动 barrier，并覆盖 indirect dispatch 和未知访问；
  - 也可以考虑让 `KernelLauncher` 的元数据不再是线程级共享，或者在文档里写明“构建后必须立即 launch”。
- **cuberel 侧**：
  - 在窗口内延后 merge，并且只在 launch 时才构建 launcher；
  - 错误顺序要保持：较早请求的错误仍然优先于较晚请求的错误。

## 证据

[sql-cubecl-local-pipeline-2026-12-07/](sql-cubecl-local-pipeline-2026-12-07/)：

- `evidence.tar.gz`：
  - `patches/`：两步的 cuberel 本地 diff、CubeCL 本地 diff（含第 2 步时的 Metal `server.rs`）、R1 测试文件；
  - `step2/`、`step3/`：声明脚本、日志、每个进程的原始 CSV / stderr / 命令和环境变量、二进制 hash；`step3/diag/` 为“只延后”的诊断；
  - `tests/`：cuberel 和 cubecl-metal 在各配置下的测试日志（gzip）；
- `step2-summary.json`、`step3-summary.json`；
- `SHA256SUMS`。
