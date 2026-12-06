# R1a / R2a 单项筛选与 R1a 定向确认（2026-12-06）

这是探索阶段的筛选，不是 F7 验收：没有同轮匹配的 CPU，不能据此声称 CPU 胜出。
协议遵循 [精简 benchmark 规则](../metal-performance-next-stage.md#6-精简-benchmark-的默认规则)。

## 结论

- **R1a（窗口内先上传全部请求、再按源顺序 launch）三个场景都更快**：8M / 256K 的配对 p50 中位数为 **−22.2%**，
  1M / 256K 为 **−12.6%**，1M / 64K 为 **−22.5%**。9 个配对进程全部改善。launch、读回、allocation 次数和 host peak 与父版本相同。
- **R1a 的机制已由 trace 直接确认**：每查询的 work command buffer 从 32 个降到 16 个，写入前的等待从约 4.5 ms 降到约 0.4 ms。
- **R2a 的筛选没有测到零拷贝**：F6 fixture 先构造 `rows + 3` 行再 `slice(3, rows)`，所以每个 session batch 的 value 指针都偏移 12 字节，
  达不到 CubeCL shared Bytes 要求的 16 字节对齐，每次都回退为复制（trace 中仍是 64 次 / 64 MiB 的 owned 复制）。
  因此其 +3.5% 只反映额外包装的开销和噪声，不能证明或否定零拷贝。R2a 只保留在实验分支 `feat/arrow-shared-value-upload` 上。

- **并行输入编码（叠在 R1a 上）**：配对 p50 中位数在 8M / 256K 为 **−8.3%**（3/3 改善），1M / 256K 为 **−4.6%**（3/3），no-null 为 **−1.4%**（2/3，跨零）。
  `upload_compact` 对 ≥64K 行、多列的批次，把每列的 value 复制和 validity 编码放到 scoped 线程上；上传顺序、admission 和 runtime 调用都不变。

- **CPU 差距检查（当前候选 = R1a + 并行编码）**：同一二进制下，匹配的单分区 DataFusion CPU 对比 Metal Windowed。
  1M / 256K 的候选/CPU 比值为 0.837–0.857（中位数 3.122 ms 对 3.651 ms），8M / 256K 为 0.794–0.802（18.168 ms 对 22.894 ms）。
  在这个小样本里，两项门槛检查（每对 ≤ 0.90、进程 p50 区间不相交且更快）都满足；但这**不是 F7 验收**。

## 结果

数值为每进程 nearest-rank warm p50（排除 first）在 3 个进程上的中位数，单位 ms；配对变化按进程逐一计算（候选 / 父 − 1）。

| 比较 | 场景 | 父 p50 | 候选 p50 | 配对 p50 变化（进程 0 / 1 / 2） | 中位数 |
|---|---|---:|---:|---|---:|
| R1a 相对 F6 stock | 8M / 256K | 25.102 | 22.068 | −24.4% / −6.6% / −22.2% | −22.2% |
| R1a 相对 F6 stock | 1M / 256K | 3.720 | 3.219 | −1.1% / −17.1% / −12.6% | −12.6% |
| R1a 相对 F6 stock | 1M / 64K | 7.819 | 6.101 | −23.0% / −18.8% / −22.5% | −22.5% |
| R2a 相对 R1a | 8M / 256K | 19.044 | 19.915 | +3.5% / −3.7% / +8.3% | +3.5% |
| 并行编码相对 R1a | 8M / 256K | 19.302 | 17.631 | −10.7% / −6.8% / −8.3% | −8.3% |
| 并行编码相对 R1a | 1M / 256K | 3.257 | 3.058 | −4.6% / −6.1% / −2.0% | −4.6% |
| 并行编码相对 R1a | 1M / 256K no-null | 2.908 | 2.893 | −3.2% / +1.5% / −1.4% | −1.4% |

### CPU 差距检查

| 场景 | CPU p50（进程 0 / 1 / 2） | 候选 p50（进程 0 / 1 / 2） | 候选 / CPU | CPU 首次查询 | 候选首次查询 |
|---|---|---|---|---:|---:|
| 1M / 256K | 3.644 / 3.678 / 3.651 | 3.124 / 3.122 / 3.055 | 0.857 / 0.849 / 0.837 | 4.9–17.7 ms | 117.7–220.1 ms |
| 8M / 256K | 22.894 / 22.483 / 23.094 | 18.168 / 18.040 / 18.334 | 0.794 / 0.802 / 0.794 | 24.4–25.9 ms | 131.5–135.2 ms |

单位为 ms。每个场景 3 个进程 × (first + 10 warm)，CPU 与 Metal 交替先后，共 12 个进程 / 132 个样本，期间 1 分钟负载约 2.5。
1M 离 0.90 的余量只有约 4–6 个百分点，F7 的 5 次重复 × 30 warm 仍可能有某一对超过 0.90。
Metal 的首次查询（新进程、包含 kernel 编译）比 CPU 慢约 100 ms 以上；F7 门槛只看 warm p50，但首次查询必须如实报告。

并行编码的第一次 8M 筛选与外部负载重叠：5 分钟负载约 76，fseventsd 约 177% CPU，编辑器在重新索引，另一个会话的 Python 约 50% CPU；父版本 p50 达 48 ms。
该轮完整保留在 evidence 的 `penc-vs-r1a-CONTAMINATED/` 中，不参与分析。待 1 分钟负载降到 5 以下后，按同样范围重跑一次，即上表的数据。

不同轮次之间机器状态漂移明显：R1a 在第一轮为 22.07 ms，在 R2a 轮中作为父版本时为 19.04 ms；
8M 父版本本轮为 25.10 ms，而 F6 报告中为 23.89 ms。所以只比较同一轮内的配对结果，不跨轮拼接绝对值，
也不拿历史 CPU 中位数（3.640 / 22.964 ms）计算 CPU 比值。

## 协议

- 每个比较：3 个新进程 × (first + 10 warm)，父与候选按进程交替先后（P、C、C、P、P、C），只跑 Off，profiling 全关。
  共 7 个有效比较 / 42 个进程 / 462 个样本，另有 1 个受污染并保留的比较（6 个进程）；除那次污染重跑外，没有重试、剔除或追加样本。
- 场景来自冻结的 [F6 清单](../../benchmarks/sql-f6.json)：scale8m、primary、batch64k；
  模式为 MultiRow / Compact / Batched / Batched 读回 / Windowed，256 MiB host / 64 MiB device caps。
- 每个样本都通过了结果、模式、caps 以及 plan（capture=0、timeline=false）校验。
  R1a 筛选之前，R1a 源码通过了 fmt、严格 Clippy 和 258 个 release 测试；R2a 栈通过 260 个。
- 入口：`scripts/post_f6_attribution/screen.py --parent … --candidate … --case <id> --out … --execute`。

## 诊断 trace（scale8m，每个变体 1 个 Host 诊断进程，first + 2 warm）

对照组为 [R0](sql-post-f6-attribution.md) 的 stock trace；各列为每个 warm 样本的累计值（ms），属于不同线程或相互嵌套的 scope，不能相加。

| 变体 / 样本 | `sql_execute` | work / signal CB | GPU work 并集 | 写入前等待 | worker 等 sync | 窗口编码 | owned 复制 |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock s1 / s2 | 21.20 / 20.54 | 32 / 32 | 1.69 / 1.70 | 4.55 / 4.36 | 3.47 / 3.52 | 7.18 / 6.90 | 3.62 / 3.38 |
| R1a s1 / s2 | 18.55 / 17.51 | 16 / 48 | 2.29 / 2.02 | 0.41 / 0.34 | 5.74 / 4.70 | 6.41 / 6.79 | 3.32 / 3.61 |
| R2a s1 / s2 | 18.60 / 17.96 | 16 / 48 | 2.55 / 2.01 | 0.43 / 0.44 | 5.69 / 4.98 | 6.32 / 6.54 | 3.21 / 3.41 |

- R1a 让两个请求的 4 个 kernel 进入同一个 command buffer。每个 work buffer 从提交到回调的中位数从约 270 µs 升到 300–380 µs，所以 worker 等待 sync 的时间增加了约 1.2–2.3 ms；但每个窗口少了一次完整往返。
- 现在每次写入前，都会提交一个 signal-only buffer 并等待（共 48 个）。窗口编码约 6.5 ms 和 sync 等待约 5 ms 仍然完全串行。
- 诊断入口：`prepare.py --harness-revision <rev>` 生成源码，`trace.py` 运行一个诊断进程，`summarize.py` 汇总。证据见
  [sql-r1a-trace-2026-12-06](sql-r1a-trace-2026-12-06/)。

## 机制与限制

- R1a 的预期机制来自 [R0](sql-post-f6-attribution.md)：CubeCL 的 write 会先 flush，再等待整个 stream 上已排队的工作。
  改为先上传后，第二个请求的写入不再等第一个请求的 kernel。上面的 trace 已确认每窗口的 work command buffer 由 2 个降到 1 个。
- R2a：server 的 write 只读取 Bytes 并做一次 memcpy，本身不要求 16 字节对齐；但 CubeCL 的 shared controller 声明的是 16 字节对齐，所以 cuberel 只对满足 16 字节对齐的指针才走共享。
  要覆盖 F6 fixture 这类 4 字节对齐的切片，就需要一个如实报告对齐的 controller，并先证明写入路径不依赖 16 字节对齐。首次查询变慢的原因未调查。
- 每个场景只有 3 个进程，不足以支持 p95 或稳定性结论。

## 证据

[binaries.json](sql-r1a-screen-2026-12-06/binaries.json)、四份 summary 和
[evidence.tar.gz](sql-r1a-screen-2026-12-06/evidence.tar.gz)（原始 stdout/stderr/命令/退出码/run.json）；校验见 SHA256SUMS。
