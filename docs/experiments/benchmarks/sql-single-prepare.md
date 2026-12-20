# 每批只 prepare 一次、integer kernel id 按 pipeline 缓存（2026-12-06）

## 结论

窗口 16 下（父版本 #88 与候选都显式 `--aggregate-window-requests 16`）：

| 场景 | 父版本 warm p50 中位数 | 候选 | 配对 p50 中位数 | 三对 |
|---|---:|---:|---:|---|
| 1M / 64K | 3.188 ms | 2.664 ms | **−16.8%** | −20.7 / −16.5 / −16.8%，3/3 |
| 8M / 256K | 9.873 ms | 9.127 ms | **−8.2%** | −6.8 / −8.2 / −9.2%，3/3 |
| 64K projection（默认配置） | 1.089 ms | 1.121 ms | +4.6%（无结论） | +4.6 / +122.9（受干扰）/ −5.5% |

- 两个聚合场景的 launch、readback、allocation 和 host 峰值计数都与父版本相同。
- projection 那组的第 2 对，候选进程整体受到干扰：first 189 ms，而其他进程约 65–82 ms；warm 从约 4 ms 逐渐降到 1.1 ms，其中有一个 12 ms 的样本。按规则照实保留，不重跑，也不剔除。projection 路径只是少了一次冗余的 prepare，预期变化在噪声以内，结论记为“无可测变化”。

参照 [launch-overhead 报告](sql-launch-overhead.md)第一部分的 CPU 数值（来自不同的进程，不能作为 CPU 胜出的结论），1M / 64K 大约到 0.77x，8M 大约到 0.40x。

## 原因

#88 之后对 64K 进程采样（`sample`），worker 线程共约 1,994 个样本：

- 约 1,026 在完成同步上等待；
- **约 470 在 `submit_pipeline`**：其中 `kernel_key::intern` 113 个（完整 id 的哈希 49、释放 54），`Executor::kernel_identity` 约 200 个。每批的 partial 和每一级 merge 都会重新构建完整 id（三个表达式 identity 加上 layout、specs、shape），再哈希和释放；
- **约 240 在估算时的 `prepare_pipeline`，暂存时又算一次**：DataFusion 的 fragment、global 和窗口路径都是先调用 `estimate_pipeline_host` 做预检，然后 `execute_pipeline_host` / `stage_pipeline_host` 对同一批数据再完整 prepare 一遍（`merge_programs`、`FusedPlan::prepare`、各级 preflight）。

## 改动

**F1：每批只 prepare 一次。**

- 新增 crate 内部的 `HostPlan`，用法是先 `prepare_pipeline_host`，然后 `stage_prepared_host` 或 `execute_prepared_host`。预检得到的计划直接用于 enforce、上传和提交。
- 三个 DataFusion 调用点都改成这种用法；公开的 `estimate_pipeline_host` / `execute_pipeline_host` 行为不变。
- 估算就是被执行的那个计划，所以“估算 = 执行”在结构上成立。错误顺序不变，仍然是：prepare 错误 → `budget().check` → lease → `enforce` → upload。原来第二次 prepare 是对同一输入的确定性重算，不会产生新的错误。

**F2：integer kernel id 按 pipeline 缓存。**

- `GlobalPlan` 持有一个 `PipelineCache`，其中的 `KernelIds` 把 (executor 血缘, merge, layout, shape) 映射到已驻留的 launch id。
- executor 血缘用 `define_count` 这个 `Arc` 判断：同一 executor 的 clone 共用它，缓存条目也持有它，所以它的地址不会被别的 executor 复用。
- programs 和 specs 由 pipeline 决定，因此不放进键里；缓存跟它所属的 pipeline 放在一起，不会混用。
- 完整 id 对每个键只构建并驻留一次。每个 pipeline 最多缓存 32 个键，超出后仍能正确执行，只是不再缓存。

**profiling 指标**：`pipeline_prepare_ns` 原本是 upload/submit 的子区间。在 DataFusion 路径上，prepare 现在发生在资源预检中，所以这个指标改为只计 upload/submit 内的 budget 强制部分；直接调用 `execute_pipeline_host` 时仍包含 prepare。[文档](../../design/sql-detailed-profiling.md)已同步。这一点是被 `datafusion_profiling` 的嵌套断言抓出来的。

## Host 归因（64K，窗口 16，各 1 个进程 first + 2 warm）

| | 父版本 warm | 候选 warm |
|---|---:|---:|
| execute | 2.15–2.30 ms | 1.90–1.95 ms |
| resource preflight | 0.26–0.27 ms | 0.25–0.30 ms |
| upload / submit | 0.82–0.86 ms | **0.24–0.26 ms** |
| 其中 pipeline submit | 0.54–0.58 ms | 0.17–0.18 ms |
| 完成同步 | 0.81–0.88 ms | 1.10 ms |

worker 上的工作少了约 0.6 ms，其中一部分转为在完成同步上等待，因为设备线程仍是串行瓶颈。所以端到端只省了约 0.3 ms。

## 测试

- `*_integer_cached_kernel_ids_equal_full_ids`（CPU 和原生 Metal）：
  - 同一 pipeline 的不同批大小、Dense / Compact 两种 layout（共用 executor 血缘）、另一个 executor；
  - partial 和 merge 都覆盖；
  - 每次缓存得到的 id 都等于完整 id 驻留的结果，重复查询命中缓存，条目数正好按键增长；
  - 最后用缓存的计划执行一次，SUM / MAX 与 oracle 一致。
- **变异检查**：从缓存键中去掉 layout 后，该测试在 CPU 和 Metal 上都失败。
- 全部 release 测试通过（279 个），严格 Clippy 和 fmt 也通过。

## 筛选

- **问题**（采样前声明）：单次 prepare 加上 id 缓存后，1M / 64K 和 8M / 256K 在窗口 16 下的 warm 耗时如何变化？只走 fragment 路径的 64K projection 是否有变化？
- **变体**：父版本为 kernel-key（#88），候选为本分支。
- **配置**：两个聚合场景两边都用窗口 16；projection 用默认配置。Windowed、MultiRow / Compact / Batched、profiling Off。
- **预算**：3 个场景 × 3 + 3 个新进程 × (first + 10 warm)，共 18 进程 / 198 样本，A/B 轮换。
- **环境**：候选二进制先跑了 1 个预热进程，不计入样本。各场景开始前 1 分钟负载为 4.72 / 4.43 / 4.23（都低于 5），但 5 分钟负载约 13，说明机器之前负载较高。
- **有效性**：没有重试或剔除；projection 的受干扰样本照实保留。

## 下一步

| 候选 | 预期 | 说明 |
|---|---|---|
| 设备线程上的上传 memcpy 和 launch 处理 | 中 | 现在 worker 已基本空闲，完成同步（约 1.1 ms）主要是设备线程的串行工作和 GPU 往返。进一步削减需要改 runtime（CubeCL），按要求不做 |
| 扩展窗口默认化 | 大 | 需要先为并发流设计公平策略并补并发测试 |
| projection 的 GPU 往返 | 不能靠 cuberel 消除 | 0.3 ms 的固定延迟超过 CPU 的 execute |
| 1M / 256K、无 NULL | 小 | 每个 query 只有 4 批，每批的 host 开销占比低 |

## 限制

- 筛选级证据（3 对），不是 F7 验收。
- 窗口 16 是显式配置。默认窗口下，每批的节省相同，但窗口更多，GPU 往返的占比更高，所以相对收益会更小（没有测）。
- 没有对 CubeCL 做任何改动。

## 证据

[sql-single-prepare-2026-12-06/](sql-single-prepare-2026-12-06/)：

- `evidence.tar.gz`：三次筛选的原始 CSV、stderr、命令和 `run.json`，声明好的运行脚本和日志，预热输出，以及 Host 归因 CSV；
- 各次筛选的 `summary.json`；
- `binaries.json`；
- `SHA256SUMS`。
