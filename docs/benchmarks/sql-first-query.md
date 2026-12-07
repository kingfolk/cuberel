# 首次查询延迟：首次提交批量编译（2026-12-06）

## 结论

首次查询比 CPU 慢的部分几乎全是 kernel 编译。cuberel 原来在每个 kernel 第一次 launch 时才编译它，一个接一个。现在一个带 filter 的 pipeline 第一次提交时，先把这次会用到的 kernel（WHERE 表达式、selection 各阶段、各个 selected projection）放进 CubeCL 的编译队列，第一次 launch 就一起并行编译。

| 场景 | first 中位数（6 进程） | first 范围 | warm p50 配对中位数 |
|---|---:|---:|---:|
| **64K projection**（8 个 kernel） | 96.1 → **78.3 ms（−18.5%）** | 89.9–113.5 → 65.7–82.0（不重叠） | −0.6%（−6.9%…+2.8%，跨零） |
| 8M / 256K 聚合（2 个 kernel，**已撤掉**） | 127.0 → 121.6 ms（−4%） | 重叠 | **+2.9%（6/6 变慢）** |

整数聚合路径也试过同样的做法，但收益太小、代价可测，已经撤掉：

- partial 和 merge 两个 kernel 并行编译时，Metal 编译服务内部有争用，merge 的 library 编译从约 23 ms 涨到约 60 ms，所以只省了约 5 ms。
- 每个批次都要构造一次 kernel 并计算它的 id 来判断是否已排队。8M 一个查询有 32 个批次，warm 因此稳定变慢 2.9%。

撤掉后的复核（scale8m，3 + 3 进程）：warm 配对中位数 +1.4%，三对分别为 +1.4%、+1.9%、−10.4%，跨零。fused 整数路径的代码已与父版本一致，所以未判定为回退，也没有追加采样。

聚合的首次查询仍约 120–130 ms，比 CPU 慢约 100 ms。

## 归因（诊断构建，不是正式样本）

在 CubeCL fork 的诊断副本里，给编译各阶段和设备初始化加了计时，原始输出在证据包的 `first-query-diag-timing/`。

- **设备初始化 45–70 ms**：几乎全部花在 `MTLCreateSystemDefaultDevice` 上，之后的工作不到 1 ms。它计入 `init_ms`，不在首次查询里，cuberel 和 CubeCL 都无法优化。
- **8M 聚合首次查询**多出约 150 ms，全是两个 kernel 先后编译：
  - partial：IR→MSL 约 12 ms，MSL→library 约 61 ms，创建 pipeline 4–33 ms；
  - merge：IR→MSL 约 7 ms，library 约 23 ms，pipeline 约 19 ms。
- **64K projection** 有 8 个 kernel 串行编译，合计约 128 ms。第 1 个 kernel 源码只有 2.7 KB，library 却花了 38 ms，之后的小 kernel 只要 4–8 ms。可见**每个进程第一次调用 Metal 编译器有约 35 ms 的固定启动成本**。
- MSL→library 每个进程都会重做，没有被系统缓存。
- **新二进制第一次运行明显更慢**：预热进程的 first 为 366 ms，诊断构建也多次出现 200–400 ms 的离群值。看起来 macOS 的 shader 缓存与可执行文件绑定。因此每个新候选二进制都先跑 1 个不计入结果的预热进程。父二进制已经运行过很多次，不需要预热。

## 实现

- **CubeCL fork**：`kingfolk/cubecl` 分支 `feat/client-queue-compile`，提交 `0ca7d1b`。
  - 新增 `ComputeClient::queue_compile(kernel)`：以 `LaunchMode::Queue` 提交，只入队、不运行、不碰任何缓冲区，也不改 stream 模式。
  - 用 dummy server 测试验证：入队的 kernel 什么都不做，之后正常的 launch 照常运行。
- **cuberel**：
  - `Executor::queue_compile(first, rest)` 按 executor 记录已入队的 kernel id。之后每批只查一次第一个 kernel 的 id；命中就不构造其余 kernel。只有至少两个新 kernel 时才入队。
  - 排队清单按 `submit_selection` 和 `project_selected` 的实际逻辑生成。编译失败仍在该 kernel 自己 launch 时报告。
  - 只有带 filter 的非融合 pipeline 第一次提交时才排队。

## 验证

- release 全特性测试全部通过，严格 Clippy 和 fmt 也通过。
- 新增测试覆盖 CPU 与原生 Metal：
  - 4 个 projection 的结果与独立计算一致；
  - 入队集合恰好是 1 个谓词、3 个 selection 阶段和 4 个 projection；
  - 第一次执行的 define 次数没有超过实际 launch 的 kernel 数，第二次为 0；
  - 整数聚合不入队，结果正确。
- 变异检查：把 projection 入队的变体改错（selected 改成 dense），测试在 CPU 和 Metal 上都失败。

## 限制

- 只有 6 个进程的 first 样本，属于筛选级证据。first 的单进程方差很大，范围见上表。
- 聚合的首次查询基本没有改善。还能做的：
  - 持久化 MSL 缓存（cubecl-server 的 `persistence` feature），可省掉 IR→MSL 的约 20 ms，但会向用户缓存目录写文件；
  - 在开始轮询输入之前，就提前编译当前计划用到的 kernel，和真实 IO 重叠；
  - 在后台预热 Metal 编译器，但本 harness 在 init 之后只有约 2.5 ms 的规划时间，测不出收益。

## 证据

[sql-first-query-2026-12-06/](sql-first-query-2026-12-06/)：

- `evidence.tar.gz`：三次筛选的原始 CSV、命令和 `run.json`，以及诊断计时输出；
- 每次筛选的 `summary.json` 副本；
- `binaries.json`：二进制 SHA-256 与源码 revision；
- `SHA256SUMS`。
