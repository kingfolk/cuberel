# P1 后续：当前瓶颈与下一阶段性能计划

2026-12-06。状态：R0 归因、R1a 与并行输入编码已完成（PR #78），F7 已按原协议验收通过（见 [F7 报告](benchmarks/sql-f7-acceptance.md)）。
产品基线：已合并 F6 的 `1b50bb1f188af8c571b4914e9f0c03b09fb82b7c`。
承接 [P1 契约](metal-performance-milestone.md)，F1–F6 已交付；F7 CPU 门槛于 2026-12-06 在冻结候选 `455798b` 上通过，已经 #78 / #79 合入 main `c0e2d3a`，合并后的 1M 小样本确认仍满足两项门槛检查。
本文用 R0–R4 标记后续工作包，不重编号 F7，也不改变 M5/M6 关系能力范围。

## 1. 目前能够下的结论

**当前数据规模存在让 Metal 超过匹配 DataFusion CPU 的工程空间，但 F6 产品路径尚未稳定做到。**
优先调查 Windowed 的运行时完成边界和输入构造；归约形状、状态布局及更深流水线为待验证候选。
不能用 profiler scope 占比、原型倍数或 feature 数量替代完整 SQL 验收。

本机为 Apple M1、8 核 GPU、16 GB。CPU 基线为匹配的单分区 DataFusion 执行计划。
最新结果来自 [F6 最终集成确认](benchmarks/sql-f6-integration.md)，同一冻结二进制、五次独立进程、每进程 first + 30 warm；表中为进程 warm p50 的中位数，单位 ms。

| 场景 | CPU | F6 PerBatch | F6 Windowed | Windowed / CPU |
|---|---:|---:|---:|---:|
| 1M / 256K，20% NULL | 3.640 | 3.853 | 3.613 | 0.993× |
| 8M / 256K，20% NULL | 22.964 | 24.950 | 23.888 | 1.040× |
| 1M / 64K，20% NULL | 3.640 | 9.715 | 7.462 | 2.050× |
| 1M / 256K，无 NULL | 2.405 | 3.493 | 3.311 | 1.377× |
| 64K projection | 0.550 | 1.503 | 1.474 | 2.681× |

主场景 1M 仅 3/5 次快于 CPU，8M 为 0/5。PerBatch → Windowed 的配对 p50 改善为 6.2% / 3.9%，不是 CPU 加速幅度。
早先 F6 的 0.96× / 0.97× CPU 比值保留在原报告，不作为当前稳定性质，也不与新数据混池。
实验采用显式 MultiRow / Compact / Batched / Windowed；默认仍为 Pairwise / Dense / Separate / PerBatch，默认读回仍为 Scalar。

[原生可行性研究](benchmarks/metal-ceiling-2026-12-01/README.zh-CN.md)的固定查询原型，≤1M 内部分块时完整 SQL 为 1.470 / 5.763 ms，同轮 DataFusion 为 3.412 / 22.306 ms。
它包括输入复制与 SQL 规划，但绕过产品 worker、资源 admission、取消和通用表达式机制；只证明可行性，不能作为 F6 A/B 或产品目标延迟承诺。
原生原型仍未胜过该研究的四线程 NEON 简单聚合内核，因此不能声称 GPU 超过优化后的 CPU 极限。

理论上，这条查询主要做整数比较、NULL 判定、计数和宽整数归约，FP32 TFLOPS 不能直接换算查询耗时。
按研究中的名义约 67–68 GB/s、8.25 B/row 输入估计，1M / 8M 连续扫描一次约 0.13 / 1.0 ms；它不含复制、写入、归约与提交，缓存和条件读取还会改变实际流量，不是严格延迟下界。
同一研究 GPU 流式读写约 59.2 GB/s、CPU memcpy 约 63.5 GB/s，说明不能假设 M1 GPU 有数量级带宽优势。

## 2. 整合后的瓶颈判断

| 项目 | 已验证事实 | 尚未证明的部分 / 修正 |
|---|---|---|
| 完成与读回 | 锁定 CubeCL 的 create_tensors → write，以及 sync/read，会 flush + wait；空 encoder 的 flush 会提交 signal-only buffer。F6 8M read API 96→16，launch 仍 64。R0：每窗口两次 work 往返在关键路径上，写 B 会等待 A 的 kernel（约 4.4–4.5 ms/查询） | 最大 observed scope 不等于最大可删除成本；等待与回调延迟中提交、调度、唤醒各占多少未拆分 |
| 输入构造与复制 | 数值路径仍是 Arrow → aligned owned Bytes → shared MTLBuffer。R0：worker 编码约 7 ms/查询（其中 owned 复制约 3.4–3.6 ms），runtime 第二次复制约 2.0 ms；重复 describe/prepare/has_null 合计低于 1 ms | 逻辑复制量不是实测 DRAM 流量；去掉一次复制后的关键路径变化未测 |
| Bitmap | offset=3 不能直接字节复制，但 F6 已优化移位完整 word 与块追加 | 不能把它称为未优化退化路径，或继续承诺消除 F5 的 4.84 ms |
| 归约与分配 | 64-thread 多行整数归约仍用 shared-memory tree，256K 批两次 launch；原生使用 SIMD-group 与 CPU partial merge | 256 threads 不会自动消除最终 merge；Plane Ops/I64 声明不等于目标组合已验证、更不等于必然更快 |
| 固定成本与放置 | 小批、无 NULL、projection 在当前实现上明显偏 CPU；完整查询包含规划 | CPU 也承担规划；0.22 ms 为某同步方法实测值，不是 Metal 物理下限；不能只按 ≥1M 自动放置 |

当前 Host scope 的进程 p50 中位数，单位 ms：

| Scope | 1M PerBatch → Windowed | 8M PerBatch → Windowed |
|---|---:|---:|
| Bitmap encoding | 0.234 → 0.245 | 1.873 → 2.128 |
| Value encoding | 0.267 → 0.396 | 2.294 → 3.486 |
| Checked completion | 1.591 → 1.643 | 13.786 → 14.337 |
| Readback API | 0.516 → 0.094 | 3.795 → 0.756 |

这些 scope 混有运行时、队列和等待，并可能与其他工作重叠。不能相加后计算 Off 总耗时占比，也不能相减宣布可回收收益。
原生预载入实验相同 kernel/32 个块统一提交与逐块等待 wall 为 2.459 / 10.905 ms，证明完成粒度值得优化；4.44× 不是产品预期收益，GPU command-buffer interval 也不是纯 shader busy。

内存也是调度约束：当前 256K 请求 device estimate 为 2,175,000 B，两请求为 4,350,000 B；8M Windowed host peak 为 186,673,944 B。
但每请求 workspace 公式为 `11264 + 224 * rows`，256K 约 56 MiB。保留四个原样请求再加源数据等，会超过 256 MiB host cap。
因此 4–8 窗口不能只检查 64 MiB device cap；增大 chunk 也必须重新证明 host、device 和保留生命周期的总上界。

## 3. 目标、边界和执行顺序

沿用 P1/F7：两主场景在每对重复中，完整 SQL warm p50 都 ≤ 匹配 CPU 的 90%，且候选进程 p50 区间与 CPU 不重叠。
按当前 CPU 中位数换算，目标约为 3.276 / 20.668 ms，较当前候选还需约 9.3% / 13.5% 的中位数降幅；这是距离，不是收益预测。新一轮按当轮 CPU 验收。

256 MiB host / 64 MiB device caps、源批次/分区、SQL 语义和显式 placement 保持原契约。
不以 CPU fallback、跨查询结果缓存、隐式合批或省略错误检查取得表面优势。

执行顺序是 **R0 归因（已完成） → 选择并冻结一个实现契约 → 单变量实现/评估 → 更新剩余差距 → F7**。
R1 优先调查，R2 可先做其中已隔离的低风险子项；R3/R4 由证据触发，不预先承诺全部实施。
达到验收目标后先收尾；未达到时依据证据选择下一项，不叠加所有候选再猜收益来源。

| 工作包 | 具体交付 | 进入 / 退出条件 |
|---|---|---|
| R0 当前 Windowed 归因 | 冻结基线、可复现 trace、运行时事件计数、输入构造次数与成本报告 | 先做；产出每个候选可观察的机制、语义边界和 A/B 方案，明确仍不可归因的区间 |
| R1 运行时完成边界 | 先做 R1a：窗口内先上传全部请求、再按源顺序 launch（仅 cuberel）；再分别验证 fresh-owned upload 不排空无关工作、已完成事件的冗余 flush/wait 消除、一次等价完成检查与读回 | R0 证实对应往返；每个子项独立证明故障/跨流/复用等价，再用 Off SQL 判断收益 |
| R2 输入准备与复制 | PreparedPipeline/输入元数据复用；独立 bitmap bit-offset ABI 候选；如复制仍显著，再做一次复制的 owned upload API | 分开提交、分开测；错误顺序、估算、offset/tail、所有权与 kernel identity 完整 |
| R3 紧凑归约状态与 SIMD | 先共享连续状态/减少分配；再分别评估 SIMD-group、64/128/256 threads、GPU/CPU final merge | 仅目标整数路径；极值/进位/NULL 语义通过，固定策略后验证完整 SQL，保留不利配置 |
| R4 有界流水线 / 累计 | 在有限 staging slots 内重叠准备、上传与计算，必要时维护 device accumulator | R0/R1 仍显示批边界成本，且先有 workspace/背压/复用证明；EOF 才发布最终结果 |
| F7 最终验收 | 冻结实现、三方 CPU/旧 Metal/新 Metal 对照、控制组、独立复算与证据报告 | 只纳入已选且验证的实现；门槛未过则明确未通过 |

## 4. 第一工作包 R0：下一步实际要做的事

1. 固定 main 基线、锁定依赖及二进制 hash（stock 即 F6 冻结可执行文件 `97638115…`，源码 116d17f 与 1b50bb1 产品文件相同；诊断构建必须用独立 `CARGO_TARGET_DIR`，不能覆盖 stock）；默认只复核 `scale8m`（8M / 256K、20% NULL）的 Windowed 模式、结果、预算、launch/read/descriptor/byte 计数。Off 与 Host 各一个进程、first + 2 warm，共 2 进程 / 6 样本；不先跑其他四 fixture、CPU 或 PerBatch。失败先修实验，不开始性能采样。
2. 对当前 Windowed 记录请求/窗口、worker 与 runtime 线程边界：preflight/prepare、编码、排队到实际 write、allocation/copy、flush（work 或 signal-only）、事件 wait、完成检查、read 和 host merge。单 CPU worker 不等于 GPU 必然无重叠，用时间轴核验。
3. 对运行时每次等待记录触发 API、stream、事件编号及是否已有完成信息，区分新逻辑 handle、实际 backing 复用和跨 stream 依赖；给出每查询次数。共享事件或 command buffer 涉及多个请求时保留多对多关系，不强行唯一归属。
4. 在上述场景观察输入重复 describe/prepare/has_null 的次数和扫描量。只有它们成为当前假设时，才定向补一个 all-valid、尾部 NULL 或对齐 bitmap 对照；不把所有偏移/NULL 组合扩成性能矩阵。完整偏移/尾部语义由正确性测试覆盖，辅助诊断不并入主验收统计。
5. 先复用现有 source-function/trace 能力；缺失的 runtime 信息以独立、可归档源码的诊断构建补齐。诊断开关不新增同步，Off 路径保持无事件收集；对结果、计数、错误和生命周期做开关等价验证，并单独报告计时扰动。
6. 当前 Device profiling 保留 PerBatch 边界，不能冒充 Windowed GPU 时间。原生 trace 的 command-buffer interval/span 与 Host scope 各按其边界解释；没有硬件 busy/带宽计数就明确没有。
7. 输出 `docs/experiments/benchmarks/sql-post-f6-attribution.md`、可重放命令与原始数据、source/binary/dependency 身份、事件次数和未解释区间。选择一个候选，写下可证伪假设与实验契约后才进入实现。

R0 不要求先跑完整昂贵验收矩阵，也不从单次 trace 宣布性能加速。当前约 14.34 ms 的 completion scope 是调查入口，不是预先认定的驱动耗时。

### R0 结果（2026-12-06）与下一步

[R0 报告](benchmarks/sql-post-f6-attribution.md)：3 进程 / 9 样本，仅 `scale8m`。有工作的 command buffer 的 GPU 区间并集约 1.69 ms，查询约 21 ms；每个 work buffer 的 GPU 区间约 51 µs，注册到回调约 270 µs。
每窗口在单一 worker 上串行经过：编码 A/B（约 0.43 ms）→ 写 A → 写 B 时 flush 并等待 A 的 kernel（约 0.27 ms）→ sync 等待 B（约 0.21 ms）→ signal-only 读回。worker 在等待期间不准备下一窗口。

据此选择 **R1a：窗口内“先上传、后 launch”** 作为第一个单变量候选：
- 机制：`execute_pipeline_host` 已分为 prepare/enforce → upload → submit。窗口改为对每个请求先完成 prepare、预算和 upload，再按源顺序 submit。第二次 write 时 encoder 里没有 kernel，只需 signal-only flush；A、B 的 kernel 进入同一 command buffer，由一次 sync 完成。
- 可证伪假设：`scale8m` Off 下每窗口的 work command buffer 从 2 降到 1，`metal_write_wait` 降到 signal-only 量级，SQL warm p50 低于父版本。若 work buffer 数不降或 p50 不降，就否定该假设，转向 R1 runtime 侧候选。
- 不变量：kernel/ABI、launch 数、预算与 device 保留量、资源生命周期都不变。错误顺序保持：B 的准备/上传/admission 错误不能掩盖已上传 A 的 SQL 错误，所以 A 仍要 submit 并先完成；取消只停止尚未开始的上传。
- 只改 cuberel，不改 CubeCL fork。评估使用 §6 的单项筛选预算（6 进程 / 66 样本），需要时加一个诊断 trace 进程，以确认 command buffer 数量。

**CPU 差距检查（2026-12-06）**：当前候选（R1a + 并行编码）在小样本中，候选/CPU 比值在 1M 为 0.837–0.857，在 8M 为 0.794–0.802，两项门槛检查都满足。这只是差距估计，随后已冻结该组合并按原协议完成 F7。

**F7 最终验收（2026-12-06，[报告](benchmarks/sql-f7-acceptance.md)）**：冻结候选 `455798b`，75 进程 / 2,325 样本，独立审计 8,124 项全部一致。两主场景**通过**原门槛：候选/CPU 在 1M 为 0.820–0.888（中位数 0.871），在 8M 为 0.778–0.808（中位数 0.793），候选进程 p50 区间与 CPU 不重叠。CPU 有利对照仍慢于 CPU（1M/64K 2.0x、no-null 1.28x、64K projection 2.9x），首次查询比 CPU 慢约 100 ms 以上，64K projection 相对父版本回退 5.1%（5/5 对）；之后的定向筛选未能把它归因到执行代码，但发现并行编码在 64K 聚合批次上慢 10.3%，阈值因此提高到 131,072 行（batch64k −6.4%，见[筛选报告](benchmarks/sql-r1a-screen.md#64k-批次与并行阈值f7-之后)）。1M 最差一对余量只有 1.2 个百分点；候选不含 main 上的 #77。

**筛选结果（2026-12-06，[报告](benchmarks/sql-r1a-screen.md)）**：R1a 的配对 p50 中位数在 8M / 256K 为 −22.2%，1M / 256K 为 −12.6%，1M / 64K 为 −22.5%，9 个配对进程全部改善，工作计数不变。没有同轮 CPU，所以不构成 CPU 胜出结论。
trace 已确认 R1a 的机制：work command buffer 由 32 个降到 16 个，写入前等待由约 4.5 ms 降到约 0.4 ms。R2a（16 字节对齐的 Arrow value 零拷贝）在 F6 fixture 上从未生效：fixture 的 3 行切片偏移导致每次都回退为复制，所以其筛选结果不能用来判断零拷贝。
R1a 之后的关键路径是：窗口编码约 6.5 ms 和 sync 等待约 5 ms 完全串行，另有 48 个 signal-only flush。R4 的字面形式（等待期间编码下一窗口）与窗口契约冲突：不能在持有 permit 时轮询子流，8M 的 host cap 也只够多留 1 个请求；而且 CubeCL 的 write 会等待整个 stream，把上传与 GPU 交叠会重新引入一次往返。所以先实现不改契约的并行列编码：8M −8.3%，1M −4.6%，no-null −1.4%（跨零）。跨窗口重叠需要先修改契约（在 permit 之外保留已暂存请求、显式模式、单独的 host 上界）。其余候选：runtime 侧在没有待完成工作时跳过 signal-only flush/wait；如实报告对齐的零拷贝 controller。

**F7 之后的一批优化（2026-12-06，[报告](benchmarks/sql-r2-window.md)）**：#81 让 CubeCL 在没有待提交工作时跳过 signal-only flush（8M −7.7%）；R2 以共享 `Bytes` 上传 Arrow value buffer，不受对齐限制，并加快偏移 bitmap 编码（8M −22.2%）；显式 opt-in 的扩展窗口在剩余资源允许时保留 2 个以上请求（1M / 64K −33.1%，1M / 256K −5.9%，8M 按预测仍为 2）。同二进制筛选级 CPU 对比：两主场景为 0.63x / 0.57x，1M / 64K 约 1.0x，no-null 0.95x，64K projection 仍为 2.3x，首次查询差距没有改善。这不是 F7 协议的验收。

**首次查询延迟（2026-12-06，[报告](benchmarks/sql-first-query.md)）**：多出的时间几乎全是 kernel 编译（每个进程第一次调用 Metal 编译器约 35 ms 固定成本，加上逐个 launch 时串行编译）；设备初始化约 57 ms 在 `MTLCreateSystemDefaultDevice`，不可优化。带 filter 的 pipeline 首次提交时一起排队编译，64K projection 的 first 中位数 96.1 → 78.3 ms（6 进程，区间不重叠），warm 持平；整数聚合路径同样尝试后，首次查询只省约 5 ms，warm 变慢 2.9%，已撤掉。

**R3 归因（2026-12-06，[报告](benchmarks/sql-r3-attribution.md)）**：8M warm 中 GPU 执行只有 1.6–2.4 ms，对每线程行数不敏感，因此暂缓 kernel 改写。（2026-12-07 修正：原文“已接近内存带宽”只是用逻辑字节量估算的，没有 DRAM 计数器支持，已删去；见报告中的修正说明。）主要时间在 16 个窗口各一次的 GPU 往返（约 260 µs 每次）以及设备线程上串行的复制（约 1.8 ms）、launch（约 1 ms）和等待。下一步先减少窗口数，再考虑跨窗口流水线。

**全局聚合 workspace 上界（2026-12-06，[报告](benchmarks/sql-workspace-bound.md)）**：全局聚合的 host workspace 按实际分配改为每个输入列 12 B/行（原来按输入和输出各 32 B/行）。8M / 256K 在 256 MiB cap 下可以开到窗口 16，读回调用 16 → 2，配对 p50 −17.8%（3 对全部改善，需要显式 `--aggregate-window-requests 16`）。no-copy buffer 受页对齐限制不做；跨窗口流水线在只剩 2 个窗口时收益很小；扩展窗口改为默认前，需要先解决并发流之间的公平性。

**投影读回合并（2026-12-06，[报告](benchmarks/sql-projection-readback.md)）**：projection 的所有输出平面在 count 之后一次读回（7 次 → 2 次），Arrow 导出的 bitmap 每 64 行打包一次（导出约 160 → 16 µs）。64K projection 配对 p50 −14.2%（3 对全部改善），1.244 → 1.105 ms；CPU 约 0.55–0.66 ms，剩下的差距主要是一次 GPU 往返。kernel 融合、重分批和计划复用暂缓。

**聚合 kernel 运行时循环（2026-12-06，[报告](benchmarks/sql-runtime-loops.md)）**：整数聚合 partial / merge kernel 不再在 IR 中展开 8 行和归约树，MSL 从 39 / 33 KB 降到 10 / 9 KB。8M 的 first 中位数 127.3 → 104.7 ms（区间不重叠），warm 持平。持久化缓存需要写用户目录并修改 CubeCL，暂不做。

**现状与每批开销（2026-12-06，[报告](benchmarks/sql-launch-overhead.md)）**：#85–#87 叠加后，在窗口 16 下与同一二进制的 CPU 对比：1M / 256K 0.634x，8M 0.475x，1M / 64K 1.00x，无 NULL 1.02x，projection 1.95x。SQL 规划两边都约 0.85 ms。设备线程是串行瓶颈，而每批约 13 次同步分配和设备线程上的 kernel id 重算都占用它。状态平面改为分组分配、integer kernel id 改为驻留后，窗口 16 下 1M / 64K 为 −11.6%，8M 为 −7.4%（各 3/3）。

**每批单次 prepare 与 kernel id 缓存（2026-12-06，[报告](benchmarks/sql-single-prepare.md)）**：DataFusion 路径上每批原来 prepare 两次（预检一次、暂存或执行一次），现在复用预检得到的计划；integer kernel 的完整 id 按 pipeline 只构建一次。窗口 16 下 1M / 64K 为 −16.8%，8M 为 −8.2%（各 3/3）；projection 无可测变化。worker 已基本空闲，剩下的主要是设备线程上的串行工作和 GPU 往返。

**合并后对比与 G 阶段（2026-12-07，[报告](benchmarks/sql-main-cpu.md)）**：main `c45c931` 在窗口 16 下与同一二进制的 CPU 对比：8M 0.406x，1M / 256K 0.608x，1M / 64K 0.768x，无 NULL 0.979x，projection 1.99x。projection 在 64K、1M、8M 下都慢约 1.7–2 倍。下一阶段 G 的目标是让已验证的快路径能被实际查询放心采用：G1 公平的窗口增长，G2 行输出 fragment 留在 CPU，G3 吞吐预设。

**G 阶段结果（2026-12-07）**：

- [G1](benchmarks/sql-fair-window.md)：窗口增长时为其他流留出余量，默认请求槽改为 18，单流计数不变。
- [G2](../design/sql-diagnostics.md#row-output-fragments-2026-12-07)：行输出 fragment 可以选择留在 CPU。
- [G3](benchmarks/sql-throughput-preset.md)：`AdapterOptions::throughput` 预设。与同一二进制的 CPU 对比：8M 0.404x，1M / 256K 0.604x，1M / 64K 0.712x，无 NULL 0.955x（都是区间不重叠的更快），projection 1.345x（不再有设备工作，剩下的是 adapter 规划开销约 0.12 ms，以及 Metal 进程里 CPU 执行慢约 0.07 ms）。

**H 阶段（2026-12-07）**：G 之后，预设下四个聚合场景都比 CPU 快。H 阶段依次处理：

- H1 projection 剩余差距的归因；
- H2 小输入时聚合留在 CPU 的规模阈值；
- H3 并发查询下与 CPU 的对比；
- H4 冻结后做完整 F7 验收。

设备线程上的复制和 launch、首次查询编译都需要改 CubeCL，不在范围内。是否把预设改为默认，等 H4 之后再决定。

- [H1](benchmarks/sql-projection-warmup.md)：projection 的 1.345x 主要是 Metal 进程在设备初始化后 CPU 频率爬升的暂态，不是 adapter 开销。first + 100 warm 时为 1.035–1.054x，后 50 个 warm 为 1.02x。不改代码。
- [H2](benchmarks/sql-min-device-rows.md)：`with_min_device_rows`，输入的已证明行数低于阈值时留在 CPU。预设在 Metal 上取 512K。交叉点：有 NULL 时约 256K，无 NULL 时在 512K–1M 之间。64K / 256K（无 NULL）从 1.6x / 1.35x 降到约 1.0x，512K 仍为 0.65–0.68x。
- [H3](benchmarks/sql-concurrency.md)：新增并发 harness `sql_concurrency`。Metal 的总耗时随并发查询数线性增长：
  - 8M 在 1 / 2 / 4 个查询时为 0.42x / 0.74x / 1.41x，1M 为 0.59x / 0.85x / 1.44x；
  - DataFusion 用 4 个分区时，单个查询就比 Metal 快（8M 1.37x，1M 1.22x）。

  F7 的门槛对比的是单分区的 CPU plan，不能被理解为比 DataFusion 默认配置快。并发正确，没有出现拒绝。
- [H4](benchmarks/sql-f7-preset-acceptance.md)：用同一个父版本 / CPU 基线和原协议（75 进程 / 2,325 样本），对吞吐预设做 F7 验收：
  - 两个主场景都通过，1M 为 0.583–0.592x，8M 为 0.406–0.423x（上次为 0.82–0.89x / 0.78–0.81x）；
  - 对照场景中，1M / 64K 为 0.72x，无 NULL 为 0.96x，projection 为 1.23x；
  - 独立审计 1,151 项全部一致。

  适用范围仍限于 H3 指出的单分区 CPU、单查询。

**I 阶段（2026-12-07）**：目标是让 Metal 在 CPU 用多核时仍然有用。计划顺序为：

- I1 多分区 CPU 基线；
- I2 设备忙时让新查询在 CPU 上执行；
- I3 一个查询同时用 CPU 和 GPU；
- I4 对多分区 CPU 重新验收。

[I1](benchmarks/sql-multi-partition.md) 的结果：DataFusion 用 4 / 8 个分区时，四个聚合场景都是 Metal 更慢。

- 单个查询，P = 8：1M 为 1.83x，8M 为 1.62x，1M / 64K 批为 1.91x，无 NULL 为 1.94x；
- P = 8、4 个查询同时运行：8M 为 2.28x，1M 为 3.82x。

CPU 随分区数变快（8M 从 22.4 ms 降到 6.7 ms），Metal 始终约 10.5 ms。I2 的前提（单个查询时 Metal 比 CPU 快）在多分区下不成立；剩下能让 Metal 有用的只有 I3。

[I3 可行性](benchmarks/sql-hybrid-feasibility.md)：同一进程里，CPU 和 Metal 同时各算一部分数据，测上限：

- 8M 时，10 种配置中只有一种比纯 CPU 8 分区快约 5%（单进程诊断），其余持平或更慢；
- 1M 没有一种配置更快。

原因是 Metal 路径本身每个 8M 查询约用 7.6 ms 的 CPU 时间，与 CPU 分区争抢核。混合执行的合并语义风险高、收益小，所以不实现。只改 cuberel 时，这个工作负载上 Metal 只在 CPU 能用的核很少时有优势；要进一步改善，需要修改 CubeCL runtime（设备线程上的复制和 launch、多个流在设备上并行、零拷贝输入）。

[本地 CubeCL 零拷贝实验](benchmarks/sql-cubecl-zero-copy.md)（只在本地修改 CubeCL，不提交）：

- 每个查询新建 no-copy buffer 比复制更慢；
- 加上跨查询的 buffer 缓存后，P = 8 时：8M 单查询 10.47 → 8.25 ms（CPU 6.74 ms，仍慢 1.22 倍），1M 不变，8M 4 个查询同时 48.0 → 40.8 ms；
- 8M 单查询约 9.5 ms 中，GPU 约 1.8 ms，设备线程上的复制约 2.2 ms，其余大部分在 host 路径上，尚未拆开。

下一步先做 host 端归因。跨查询复用的收益也可以在 cuberel 里通过缓存已上传的输入得到，不需要改 CubeCL。

[端到端归因](benchmarks/sql-host-attribution.md)：8M 预设查询的每个窗口里，以下几段完全串行：

- worker 编码 16 批（约 0.8 ms）；
- 设备线程复制（1.1 ms）；
- launch；
- 提交后等 GPU 开始（约 0.35 ms）；
- GPU 执行（1.2–1.36 ms）；
- 唤醒。

复制晚开始的原因是 CubeCL 通道攒满 32 个任务才交给设备线程。本地实验在每次上传后调用非阻塞的 `flush_queue`：

- 筛选：中位数 0.806x；
- P = 8：8M 10.97 → 9.12 ms，1M 3.01 → 2.67 ms。

仍比 CPU 8 分区慢（1.34x / 1.60x）。合入需要 CubeCL 新增 API；要继续缩小差距，需要 R1（写入不等整个 stream）和 R4（跨窗口流水线）一起做。

[跨查询输入缓存](benchmarks/sql-input-cache.md)（只改 cuberel，可选，默认关闭）：同一批 Arrow 数组被重复查询时，windowed 聚合直接复用驻留的上传。

- 筛选（8M F6，P = 1）：9.33 → 5.10 ms，中位数 0.546x；不开缓存时与父版本持平。
- P = 8：8M 单查询 6.67 ms，CPU 6.85 ms，逐轮 0.97–1.00x，第一次与 CPU 8 分区持平；1M 2.18 ms（1.19–1.25x）；8M 4 个查询同时 36.1 ms（1.60–1.65x）。
- 只对重复查询同一批数据有效。命中时没有写入，所以 flush_queue / R1 只影响未命中的上传；命中路径剩下窗口往返和 GPU 执行。

[缓存命中提前 launch 与分段提交](benchmarks/sql-hit-commit.md)（只改 cuberel）：窗口还没有上传时，命中请求一准备好就 launch，每 4 次提交一次。

- 筛选（8M F6，P = 1，开缓存）：5.02 → 4.41 ms（0.80 / 1.00 / 0.88）；不开缓存时不变。
- P = 8：8M 单查询 5.53 ms，CPU 6.76 ms，逐轮 **0.81–0.85x**，重复查询时第一次明显快于 CPU 8 分区；1M 1.99 ms（1.16–1.22x），仍慢。

[默认请求槽改为 72](benchmarks/sql-shared-request-slots.md)（只改 cuberel）：原来的 18 个槽只够一个流开到完整窗口，4 个查询同时运行时大部分流停在小窗口，窗口数约为依次运行时的 3.5 倍。改为 4 ×（16 + 2）后：

- P = 8，8M，4 个查询同时：开缓存 35.91 → 21.93 ms（0.60–0.61x），为 CPU 的 1.02–1.04x（原来 1.70x）；不开缓存 47.49 → 41.43 ms（0.84–0.88x），仍为 CPU 的约 2 倍。
- 单流不变；峰值 host 字节变大，仍受字节上限约束。

[本地 CubeCL 实验：R1、并发 dispatch 与 merge 延后](benchmarks/sql-cubecl-local-pipeline.md)（只在本地，不对 CubeCL 开 PR）：

- 不开缓存：flush_queue + R1（写入不等整条 stream）+ 逐请求 launch，9.42 → 6.03 ms（0.59–0.64x）；
- 开缓存（在缓存命中提前提交之上）：并发 dispatch 加上把 merge 延后到整个窗口的 partial 之后，4.39 → 3.73 ms（0.84–0.85x）。

原计划的后续顺序：R2 单次复制 owned upload（去掉 worker 上约 3.5 ms 的 owned 复制，或 runtime 上约 2 ms 的第二次复制）；R4 让 worker 编码下一窗口与当前 GPU/等待重叠（约 7 ms 的编码与约 8 ms 的等待目前完全串行，但先要满足 host workspace 上界）。R3 归约算法只影响约 1.7 ms 的 GPU 区间，在本场景排后。

## 5. 后续实现必须回答的设计问题

**R1 运行时。** 先调查 write 的前置等待是否阻断真正排队，再评估完成/读回重复往返。
`active_encoder == None` 不证明没有待完成工作；新逻辑 buffer 也可能来自复用 backing。
跳过等待必须有明确的 last-use、跨流可见性和所有权证明，并保持 sticky fault、失败隔离及后续恢复。
无 SQL error plane 不代表无运行时故障；单次读回须覆盖当前同步检查的全部保留资源，不能只检查最终状态。
依赖改动放进版本管理的 fork/补丁并固定 revision；不修改 Cargo cache 冒充产品实现。诊断补丁和正式优化分别归档。

**R2 输入。** 优先复用本批已准备的描述/计划，避免重复工作，但保留 allocation/upload 前的预算检查和既有错误优先级。
Bitmap ABI 若直传偏移，x/y 独立 bit offset、0–63 偏移、非整齐尾部、全 NULL/全有效、空输入均需验证，估算计入必要的覆盖字节及保留 owner。
单次复制仍是 owned transport：Arrow 生命周期、共享 storage 写入排他性和异步完成都必须明确；不借裸指针绕开 ownership。

**R3 归约。** 共享 count 与连续状态先证明布局/容量、read descriptor 和 allocation 变化，再单独测 SIMD 算法。
SUM 保持完整 I32→I64 与 low/high 进位；独立验证负数、INT_MIN/MAX、空集合、count(*)/count(y)、NULL 和多批累计。
原生 I64/subgroup 组合需在目标 Metal 编译、运行并测量。F32 树和 checked effects 不变。
每组 256 threads 仍有 partial；GPU final merge 与 CPU merge 的选择必须包含实际读回字节、CPU 合并和整体延迟。
`/32`、`%32` 与局部 Load/Store 的优化先看生成代码，不能把 IR 当作寄存器溢出的证据。

**R4 调度。** 先计算 host source/backing、workspace、device 状态、在途输入与输出上界，必要时用更精确且经证明的 workspace 或分阶段保留替代现有保守规则。
从有界双缓冲开始，slot 只在其消费者完成后复用；即使最终只读一次，也可能需要中间事件退休 slot，不能承诺只在 EOF 才发生任何等待。
不持 device permit 拉取 child；取消停止未来输入，提交过的工作持资源到 drain。子流错误与较早 SQL/运行时错误保持原顺序。
更大窗口、device accumulator 和更大 chunk 是不同变量，不合成一次不可归因的改动。

## 6. 精简 benchmark 的默认规则

按用户 2026-12-06 的反馈，将探索与验收分开：**每个任务不再默认完整矩阵。**
选择场景是为了回答当前问题，不能把缩小后的探索结果称为完整性能验收。

| 阶段 | 默认场景与变体 | 独立进程 × warm | 默认总量 / 用途 |
|---|---|---|---|
| 文档、源码审阅、已有数据分析 | 复用有效证据 | 0 | 不启动 benchmark |
| R0 机制归因 | 仅 `scale8m`，当前 Windowed 的 Off / Host | 各 1 × 2，另保留 first | 2 进程 / 6 样本；定位调用与等待，不判断加速 |
| 单项优化筛选 | 仅 `scale8m`，父版本 / 候选 Windowed，均 Off | 各 3 × 10，另保留 first | 6 进程 / 66 样本；轮转 A/B 顺序，不重复测 CPU |
| 定向确认 | 增加 `primary`（1M / 256K）；按影响面再选择必要控制组 | 每场景、每变体 3 × 10，另保留 first | 每加一个场景增加 6 进程 / 66 样本；不自动补齐五个 |
| F7 最终验收 | 原五 fixture，CPU / 冻结父版本 / 最终候选，仅 Off | 各 5 × 30，另保留 first | 75 进程 / 2,325 样本；保留原 CPU-win 门槛 |

若候选不能沿用 Windowed，提前声明实际模式和不变的比较条件，不能无记录地切换策略。
R0 若缺原生 trace，最多先加一个所需诊断进程、first + 2 warm；不自动增加 Device profiling 或五场景 Host 全矩阵。
预算按一次预先声明的比较计算，失败与无效运行也记录，不能在表外无限追加尝试。

**何时扩展：**

- 筛选出现一致收益后，确认 1M 主场景，并检查明确受影响的路径。输入/validity 改动优先选 no-null；窗口/完成调度优先选 batch64k；公共 runtime/输出分配改动按机制选 project-output。选择和理由在采样前写明。
- 若筛选无收益、回退或噪声无法判定，保留全部结果并返回机制分析，不自动改成五场景/五重复/更多 warm 找正收益。
- 性能采样缩小不减少必须的正确性、故障、预算和生命周期测试；某路径即使未进入性能矩阵，也要覆盖受影响的语义。
- 阶段候选组合冻结后集中做一次 F7；单个实现 PR、文档更新或无执行变化的合并不自动触发完整矩阵。执行或环境变化导致旧证据不再适用时，只先补受影响的匹配确认并说明原因。

**复用与运行入口：**

- 源码/锁定依赖/工具链对应且未变的父版本二进制直接复用；不为每次筛选重建全套历史 F2–F6。历史 CPU 数字只用于上下文，F7 必须有当轮匹配 CPU，不能用旧 CPU 时间宣布胜利。
- 旧 `scripts/sql_f6_comparison.py` 强制五 fixture，承担冻结历史研究的复现；不修改其契约，也不再把它当日常探索入口。日常使用 `sql_acceptance` 的单场景 CLI，保留准确 argv、模式/caps、退出码、原始结果与对应校验；后续 R0 若需包装器，默认按本表选择场景且先输出运行清单。
- 关闭诊断的完整 SQL 延迟决定收益；Host/trace 只在需要归因时额外运行。正式验收默认也不重复全套 Host/Device。
- 每次采样前简要说明问题、场景、变体、重复/warm 和预计进程/样本数；扩大范围时说明是哪条证据触发，不追加无关场景。

过去一次含 Off/Host 的 F6 完整研究为 125 进程 / 3,875 样本；默认单项筛选降为 6 / 66，分别减少约 95% / 98%。
这是运行数量的比较，不是耗时承诺；首次编译、进程启动与语义验证仍可能占主要时间。

## 7. 验证和交付纪律

- 每个优化先通过有针对性的 CPU/native Metal 正确性、预算/生命周期与故障测试；按改动运行严格 Clippy、rustdoc、fmt、SQL-only/no-runtime 检查。文档变更只检查文档，不重跑 Cargo/benchmark，也不声称重新通过历史产品测试。
- 正式 A/B 使用同源同二进制模式切换（能做到时），或固定不可变父/候选与工具链，CPU/Metal 的 SQL 计划准备边界一致。保留模式、物理工作、预算、输出 schema/metadata/NULL 验证；不使用隐含驻留收益。
- 性能任务串行，全部 build/test 结束后执行；记录热状态、桌面活动和时钟控制的局限。不得因方向不利删除样本或重跑替换；失败、first/p95、process ranges 和控制组回退全部报告。少量探索样本不支持稳定尾延迟或 CPU 胜利结论。
- 最终评估已选组合的收益；若出现新的主线集成，保留旧 cohort 并冻结新身份，不把不同 source 的数字拼成因果链，也不无条件再跑完整矩阵。
- 证据包含源码/二进制/依赖 hash、命令、原始样本/计划/退出码和统计方法；F7 完成可迁移复算与独立数值审计。探索阶段保留足够原始记录即可，不为每次小改动制作一套历史全矩阵报告。

建议 stack：`docs/metal-performance-next-stage` → `feat/windowed-runtime-attribution` → attribution evidence → 一个已冻结的 R1/R2 实现 → matched evidence；之后再决定 R3/R4。
每层按自身范围审查和验证；不通过的候选可保留为实验报告，不能称为性能 feature 已验收。
最终默认 placement 是否变化另以实际 workload 代价数据决定；本阶段先完成受限整数聚合的 F7。
