# R1a / R2a 单项筛选与 R1a 定向确认（2026-12-06）

这是探索阶段的筛选，不是 F7 验收：没有同轮匹配的 CPU，不能据此声称 CPU 胜出。
协议遵循 [精简 benchmark 规则](../metal-performance-next-stage.md#6-精简-benchmark-的默认规则)。

## 结论

- **R1a（窗口内先上传全部请求、再按源顺序 launch）三个场景都更快**：8M / 256K 的配对 p50 中位数为 **−22.2%**，
  1M / 256K 为 **−12.6%**，1M / 64K 为 **−22.5%**。9 个配对进程全部改善。launch、读回、allocation 次数和 host peak 与父版本相同。
- **R2a（对齐的 Arrow value buffer 零拷贝上传，叠在 R1a 上）没有收益**：8M 配对 p50 中位数为 **+3.5%**（−3.7% 到 +8.3%），
  首次查询也更慢。它只保留在实验分支 `feat/arrow-shared-value-upload` 上，不进入候选组合。

## 结果

数值为每进程 nearest-rank warm p50（排除 first）在 3 个进程上的中位数，单位 ms；配对变化按进程逐一计算（候选 / 父 − 1）。

| 比较 | 场景 | 父 p50 | 候选 p50 | 配对 p50 变化（进程 0 / 1 / 2） | 中位数 |
|---|---|---:|---:|---|---:|
| R1a 相对 F6 stock | 8M / 256K | 25.102 | 22.068 | −24.4% / −6.6% / −22.2% | −22.2% |
| R1a 相对 F6 stock | 1M / 256K | 3.720 | 3.219 | −1.1% / −17.1% / −12.6% | −12.6% |
| R1a 相对 F6 stock | 1M / 64K | 7.819 | 6.101 | −23.0% / −18.8% / −22.5% | −22.5% |
| R2a 相对 R1a | 8M / 256K | 19.044 | 19.915 | +3.5% / −3.7% / +8.3% | +3.5% |

不同轮次之间机器状态漂移明显：R1a 在第一轮为 22.07 ms，在 R2a 轮中作为父版本时为 19.04 ms；
8M 父版本本轮为 25.10 ms，而 F6 报告中为 23.89 ms。所以只比较同一轮内的配对结果，不跨轮拼接绝对值，
也不拿历史 CPU 中位数（3.640 / 22.964 ms）计算 CPU 比值。

## 协议

- 每个比较：3 个新进程 × (first + 10 warm)，父与候选按进程交替先后（P、C、C、P、P、C），只跑 Off，profiling 全关。
  共 4 个比较 / 24 个进程 / 264 个样本；没有重试、剔除或追加样本。
- 场景来自冻结的 [F6 清单](../../benchmarks/sql-f6.json)：scale8m、primary、batch64k；
  模式为 MultiRow / Compact / Batched / Batched 读回 / Windowed，256 MiB host / 64 MiB device caps。
- 每个样本都通过了结果、模式、caps 以及 plan（capture=0、timeline=false）校验。
  R1a 筛选之前，R1a 源码通过了 fmt、严格 Clippy 和 258 个 release 测试；R2a 栈通过 260 个。
- 入口：`scripts/post_f6_attribution/screen.py --parent … --candidate … --case <id> --out … --execute`。

## 机制与限制

- R1a 的预期机制来自 [R0](sql-post-f6-attribution.md)：CubeCL 的 write 会先 flush，再等待整个 stream 上已排队的工作。
  改为先上传后，第二个请求的写入不再等第一个请求的 kernel。本轮没有跑 trace，所以“每窗口 work command buffer 由 2 降到 1”尚未直接验证。
- R2a 的零拷贝确实生效：server 的 write 只读取 Bytes 并做一次 memcpy。
  没有收益的原因推测是：复制成本从 worker 挪到了 runtime 线程，而且 server 现在要从冷内存读取。这一点未经 trace 验证。首次查询变慢的原因也未调查。
- 每个场景只有 3 个进程，不足以支持 p95 或稳定性结论。

## 证据

[binaries.json](sql-r1a-screen-2026-12-06/binaries.json)、四份 summary 和
[evidence.tar.gz](sql-r1a-screen-2026-12-06/evidence.tar.gz)（原始 stdout/stderr/命令/退出码/run.json）；校验见 SHA256SUMS。
