# Metal 能否在当前 benchmark 规模超过 CPU：本机验证

日期：2026-12-01（America/New_York）。机器：Apple M1，8 核 GPU，4P+4E CPU，16 GB，macOS 15.5。
产品基线：`ffabee48ce7222b1838de387c0c1e84556a1f29e`；CubeCL `5037c063`，DataFusion 55.2.0，Arrow 59.2.0。

**结论：对当前 1M/8M 行的 nullable I32 过滤聚合，Metal 有能力超过现有 DataFusion CPU benchmark，固定查询实验原型已经实测做到。当前产品路径仍然输给 CPU；仅调整 batch size 不能解决。对 64K 简单查询，以及相对专门优化的四线程 NEON CPU，没有取得 Metal 优势。**

这里的“CPU”首先指 benchmark 使用的 DataFusion 执行器，不是 CubeCL CPU runtime。另测手写 CPU 内核，避免把 DataFusion 当前耗时当成 CPU 硬件极限。

## 1. 比较边界与可信度

固定原有 SQL：

```sql
SELECT sum(y) AS total, count(*) AS n, count(y) AS valid,
       min(y) AS lo, max(y) AS hi
FROM t WHERE x < CAST(50 AS INT)
```

完全复用 `examples/support/sql_acceptance.rs` 的数据生成、切片偏移 3、schema metadata 和独立 oracle。x/y 各自可 NULL，请求 NULL 比例 20%；predicate 排除 x=NULL，count(*) 与 count(y) 分别处理。SUM 保持完整 I32→I64 整数语义，不使用 F32 或数据值范围捷径。

同一 Rust release 可执行文件比较 DataFusion、原产品 Metal 和固定查询原型。每个配置运行 5 个独立进程，每进程保留 first 和 30 个 warm；五种模式轮转顺序。正文使用“每进程 warm 最近秩 p50，再取五个进程 p50 的中位数”，不混池、不删除慢样本。7 个配置共 175 进程、5,425 个 SQL 样本，全部逐次精确验证。

所有完整查询计时均包括 Session/SQL/物理计划准备，以及执行和 Arrow 结果构建；排除 fixture/oracle、设备初始化、结果验证和输出销毁。原型每次重新从 Arrow 主机输入复制数据到共享 MTLBuffer，复制、编码、提交、完成等待和 CPU partial merge 都计时，**不是重复查询省掉输入上传的常驻测试，也不是零复制**。

原型仍然生成相同 SQL 的物理计划，但用固定查询的原生 Metal 实现代替其执行。这证明该工作负载的工程可行性；它绕过了现有 SQL worker、共享资源 admission/accounting、取消/poison/drain 和通用表达式机制，**不是已完成的生产执行器优化**。其 x/y bitmap 共用一个偏移参数，只验证了本 fixture 的相同偏移；kernel 假定 M1 的 32-lane SIMD 与每组 256 threads。CPU 结果与原型都不能推广到所有 SQL。

原型 CSV 末尾继承的 launch/upload/readback 字段只统计 CubeCL；原生 bridge 绕过了 CubeCL，所以这些字段的 0 不表示未执行 GPU 或没有复制。原生行为由 bridge 源码、完成状态、GPU 时间及逐样本结果验证，不能拿这些 0 当作原生性能计数。

原型 MSL 编译在样本循环前，产品首次执行仍可能包含 kernel JIT；不据 first 时间比较冷启动。桌面活动和 CPU/GPU 时钟未受控；p50 区间是重复进程观察，不是置信区间。

## 2. 完整查询结果

单位 ms。所有 total rows 相同；CPU 和产品 Metal 的 source session size 为 256K，64K 小输入除外。原型内部块大小是新的执行策略，显式列出，不能归为现有 batch-size 配置收益。

| 数据与工作负载 | DataFusion CPU | 当前 Metal | 原型，每块≤256K | 原型，每块≤1M |
|---|---:|---:|---:|---:|
| 1M 行，20% NULL 聚合 | 3.412 | 8.337 | 2.092 | 1.470 |
| 8M 行，20% NULL 聚合 | 22.306 | 56.451 | 13.262 | 5.763 |
| 1M 行，无 NULL 聚合 | 1.990 | 6.788 | 2.125 | 1.500 |
| 64K 行，20% NULL 聚合 | 0.867 | 1.709 | 1.110 | 1.115 |

1M/8M nullable 聚合，即使保留 256K 内部分块、每块都等待，原型也分别超过 CPU 约 **1.63× / 1.68×**。使用≤1M 块后约 **2.32× / 3.87×**。五个进程的观察区间没有重叠：

| 条件 | CPU p50 区间 | 当前 Metal p50 区间 | 原型≤256K 区间 | 原型≤1M 区间 |
|---|---:|---:|---:|---:|
| 1M nullable | 3.367–3.455 | 8.292–8.566 | 2.058–2.225 | 1.459–1.508 |
| 8M nullable | 22.149–22.642 | 56.048–58.442 | 11.073–15.377 | 5.422–5.792 |

单块处理全部 8M 的原型为 5.226 ms，但它分配更大的输入缓冲，不用于声称符合原先 64 MiB device cap。≤1M 的版本只需要最多四个 4 MiB 输入缓冲和约 1.5 MiB partial 容量（这是原型实际分配的上界，bitmap 缓冲尚按 dense capacity 分配）；它说明不需要把 8M 全部常驻也能取得优势。它没有接入产品逻辑预算，不能把这个分配上界冒充已通过 admission 验证。

另外用归档原始 `sql_acceptance` 二进制复核 3 轮、每轮 20 warm，结果与新 harness 一致：1M/256K CPU 3.364、Metal 8.332；8M/256K CPU 22.711、Metal 56.065 ms。

当前产品的 64K projection/mixed 也重新实测，3 轮、每轮 20 warm：

| 原始 benchmark | CPU | 当前 Metal |
|---|---:|---:|
| 64K projection，四列完整输出 | 0.543 | 1.797 |
| 64K mixed，CPU Sort/Limit 边界 | 0.904 | 2.369 |

未实现这两类查询的原型，不能由 aggregate 的胜利宣称它们也能赢。

## 3. 瓶颈的可验证证据

### 3.1 分块间等待与请求往返：有独立对照证据

预载入相同数据，使用相同 kernel、相同 256K 分块、相同总输入和结果；比较一次命令缓冲区编码全部块并最终等待，与每块提交并等待。输入复制在计时外，所以这是计算/提交层对照，不是完整 SQL。

| 行数 | 全部块统一提交：wall | 每块提交并等待：wall | 前者 GPU 时间 | 后者 GPU 时间合计 |
|---|---:|---:|---:|---:|
| 1M，4 块 | 0.506 | 1.239 | 0.205 | 0.202 |
| 8M，32 块 | 2.459 | 10.905 | 1.894 | 1.867 |

**GPU 工作时间基本相同，8M 的 wall 却相差约 4.44×。** 这直接证明提交/完成粒度可构成主要瓶颈。计时包含命令编码、等待和最终 host merge；这里不把差额精确分配给驱动、操作系统唤醒或某一个事件 API。

当前产品 `src/datafusion/global.rs` 对每个输入 batch `run_observed(...).await`，worker 内又 `materialize()`，返回 host scalar 后才拉取下一批。这个结构让输入准备、GPU 执行和完成反复串行化。CubeCL Metal `server.rs` 的 write/read 路径会 flush 并 wait，空 stream flush 还会产生 signal-only buffer。现有 Batched readback 仍分参与行数、valid counts、values 等阶段读取，并非一个最终状态结构的一次完成。

之前同产品源码的 native trace 与这个机制相符：1M/256K 为 44 dispatch、4 work buffers、28 signal buffers；8M 为 352/32/224。工作 buffer 的 GPU 执行 interval union 为 1.110/8.952 ms，work-buffer span 却为 5.087/52.686 ms。它们是命令缓冲区时间边界，不能当作 shader busy、占用率或简单相减后的“驱动耗时”。

### 3.2 输入编码、validity 膨胀和复制：线性成本过高

当前路径是 Arrow bitmap→dense U32 validity，values/validity→Vec<u8>，owned Bytes 的对齐构造，然后复制到共享 Metal storage。无 NULL 输入也为每列上传 all-ones validity。统一内存省去了独显 PCIe 链路，并没有自动省掉这些 memcpy。

这条 SQL 只需要 x/y 两列：现有输入 payload 为 **16 bytes/row**，保留 Arrow bitmap 后为 **8.25 bytes/row**，减少约 48.4%。1M 为 16 MiB→8.25 MiB；8M 为 128 MiB→66 MiB。这里是逻辑 payload，不是硬件 DRAM 计数。

已有当前基线 trace 在 1M/8M 测得 aligned owned Bytes 约 0.982/8.029 ms，backend input copy 0.474/3.799 ms。这些 scopes 与队列/完成等待重叠，不能相加当作可兑现收益。原型直接把 Arrow values 和 bitmap 各复制一次到 MTLBuffer，避免逐值字节编码、dense validity 和对齐中间拷贝；完整 SQL 对照已包含这次复制。

单独 native 层的 dense-copy/bitmap-copy 对照（同一 SIMD 算法）：1M wall 1.159→0.661 ms，8M 7.508→4.356 ms。这是内核/输入布局组合变化，不能拆成 bitmap 本身的单一因果节省，也不能替代完整 SQL 数据。

### 3.3 归约形状：当前通用实现做了太多小归约

当前 `src/aggregate/fused.rs`：默认 tile=64，每 lane 处理一行；多个 aggregate 各自保留 state/count；threadgroup shared-memory tree 有初始 barrier 和每一层 barrier，之后按 aggregate 分别继续 merge。每个 256K 请求合计 11 dispatch。

原型：每组 256 threads，固定 128 个 groups，lane 跨行在寄存器累加；COUNT/SUM/MIN/MAX 共享 predicate 和有效计数；SIMD 内用 `simd_sum/min/max`，I64 用 low/high 加进位和 shuffle，跨 SIMD 只放 8 个 partial 并做一次 threadgroup barrier。每块只发一个 kernel，最后由 CPU 合并 128 个 24-byte partial，直接从已完成的 shared buffer 读。这也改变了 GPU/CPU 归约分工，**不是只换一条 SIMD 指令**。

改进方向是减少每行的 shared-memory/barrier 工作、减少 intermediate partial 和 merge dispatch，以及消除重复 aggregate 状态。F32 SUM 的归约树、checked 表达式的错误顺序不在本实验范围，不能直接套用。

32/64/128/256/512 groups 的额外 sweep 也都得到同一量级，未依据最快配置重写正式结果。1M bitmap-copy wall 为 0.559–0.719 ms，8M 为 4.158–4.395 ms；主报告固定 128 groups 的五进程结果。

### 3.4 只加大当前 batch 不是解决办法

原始 harness 的同日控制使用相同 512 MiB host / 256 MiB device caps，使两种大小都能接受：

| 行数 | 当前 Metal 256K source | 当前 Metal 1M source | launch 数变化 |
|---|---:|---:|---:|
| 1M | 8.332 | 8.302 | 44→16 |
| 8M | 56.065 | 57.997 | 352→128 |

减少 launch 没有兑现完整查询加速。8M 的逻辑 host peak 约 122→290 MiB，也说明不能免费扩大请求或沿用原 256 MiB host cap。需要联合改变输入、归约和完成策略。

## 4. 理论上界，以及本机实际可达范围

Metal 是 API，不自带一个 FLOPS 极限。本机硬件是 M1。Apple 给出约 2.6 TFLOPS FP32；这条查询主要是整数比较、NULL 判定、计数、I64 加法和 min/max，**不能拿 FP32 峰值去计算真实查询速度**。

把 M1 统一内存带宽按约 67–68 GB/s 的名义量级建模，理想连续扫描时间可以用 `D/B` 估计：

| 逻辑输入布局 | 1M 理想扫描 | 8M 理想扫描 |
|---|---:|---:|
| 16 B/row dense | 约 0.25 ms | 约 2.0 ms |
| 8.25 B/row bitmap | 约 0.13 ms | 约 1.0 ms |

这只是“全部逻辑输入连续读一遍”的模型：不含写入、复制、归约、提交或规划。cache 和按条件读取 y 会改变真实 DRAM 流量，因此它不是每个样本不可突破的严格延迟下界，也不是完整查询目标。

本机另外测了超出 cache 容量的 64 MiB→64 MiB stream，3 个进程、各 31 warm：GPU `y=x+1` 的命令缓冲区时间约 2.268 ms，逻辑 read+write 吞吐约 **59.2 GB/s**；CPU memcpy 墙钟约 2.114 ms，按相同双向逻辑字节计约 **63.5 GB/s**。这是不同操作的参考，不是物理内存计数或 SQL 比较。**CPU/GPU 共享带宽，M1 上不存在必然的十倍带宽差。**

最小 shader 在本实验 `waitUntilCompleted` 路径下，GPU 时间约 4.5 µs，编码到完成墙钟约 0.220 ms。这是所测同步方法的开销量级，不是所有 Metal 提交方式不可突破的理论下限。

正式 SQL 原型中，1M 单块的 GPU command-buffer 时间约 0.13 ms，每次输入复制约 0.21 ms，完整执行约 0.61 ms；规划再占约 0.85 ms。8M 单块对应 GPU 1.59 ms、输入复制 2.22 ms、完整执行 4.38 ms、完整查询 5.23 ms。各列分别取中位数，不能精确相加拆分。GPU 已远小于当前 SQL wall；继续只优化 shader 不会消除剩下的规划与复制。

## 5. CPU 的真实竞争能力

以下单独 microbenchmark 使用相同数据、完整 I64 sum/NULL/count/min/max 结果，排除 SQL 计划和 fixture。CPU 直接读取原始主机数据；GPU-copy 包括每次输入复制和完成；GPU 预载入不包括复制。5 个独立进程、各 31 正式样本。

| 行数 | CPU bitmap NEON，单线程 | CPU bitmap NEON，4 线程 | GPU bitmap，每次复制 | GPU bitmap，预载入 |
|---|---:|---:|---:|---:|
| 8K | 0.0049 | 0.0089 | 0.237 | 0.237 |
| 64K | 0.0387 | 0.0250 | 0.281 | 0.253 |
| 1M | 0.634 | 0.186 | 0.661 | 0.765 |
| 8M | 4.291 | 1.183 | 4.356 | 2.339 |

“预载入”是在每次 timer 前准备正确布局的输入，不保证长期 GPU cache 常驻。各模式交替执行，GPU 的 residency/copy/cache/唤醒影响会让 1M 预载入的 wall 偶尔比 copy 更差；保留这个结果，不能把分别取的 GPU 和 copy 中位数拼成延迟。

四线程使用 dispatch_apply，分发和合并也计时；系统不固定到 P cores。1M 输入可能受益于 CPU L2，8M 超出该容量后仍有明显优势。结果说明原型赢 DataFusion，主要是选择了更适合此查询的融合/输入/执行路径；**不能推出 GPU 超过了 CPU 的最佳能力**。针对这种低计算强度、结果很小的查询，同样值得为 CPU 实现 fused vectorized 扫描。

## 6. 应改什么，何时算真正完成

1. **先改执行粒度。** 避免每 source batch 都完整 materialize 后再开始下一批。用有界 staging、有限个在途请求/command buffers、device accumulator 或一次最终 partial merge，把完成边界移到更大的安全工作单元。不要取消所有同步；memory reuse、跨 stream hazard、fault、取消和 drain 必须继续成立。统一提交实验提供最直接证据。
2. **缩短输入路径。** 从 Arrow native values 直接进入合适对齐的 owned transport；批量创建/上传多个 planes，减少四次独立 write/event 往返。优先证明一次必要复制，而非把零复制当作前置条件。保留紧凑 bitmap，或至少在不需要 NULL plane 时不生成 all-ones；新的 bitmap ABI 必须把 slice/bit offsets、预算和生命周期算清楚。
3. **重写整数聚合归约。** 多行/每 lane 寄存器累加、SIMD-group reduction、少量跨 SIMD shared state；COUNT(y)/SUM/MIN/MAX 共享有效计数；融合 final states/merge，减少 11 次请求级 dispatch 和多次小 readback。根据 partial 大小选择 GPU 最终 merge 或 CPU 小规模 merge，不能默认递归 GPU merge 总是更好。
4. **保留 CPU 路径并按工作量放置。** 本次 64K aggregate 原型仍慢，projection/mixed 没有证明胜利。无 NULL 的 1M 查询在 256K 完成粒度下也未赢。阈值应依赖算子、NULL、selectivity、input/output bytes、request 次数与驻留情况；不能只设“超过某行数就 GPU”。
5. **将原型优势移回产品后重新验收。** 需要在正常 SharedResources、错误顺序、取消/poison、empty batches、多分区、预算/生命周期约束下通过现有测试，再用 profiling Off 的原始 acceptance harness 做同源、同限额 A/B。当前原型的 1.47/5.76 ms 是可行性证据，不是产品延迟承诺。

建议首个产品目标限定为本次 1M/8M nullable 整数聚合：先做到 bounded copy/submit/complete 和紧凑 partial，在不增加原有预算、不使用跨查询结果缓存的条件下，完整查询稳定超过匹配的 DataFusion CPU。不要把“降低若干 profiler scope 毫秒”当成已经完成这个目标。

## 7. 正确性、复现和原始证据

冻结版本独立正确性矩阵 81 个进程通过：0/1/3/31/32/33/255/256/257/65,539/1,048,579 行，固定与随机完整 I32，INT_MIN/INT_MAX，全 NULL/无匹配，bitmap 偏移和非整齐尾部；另对真实 Arrow fixture 的 0/20/100% NULL 与空输入执行独立 oracle。正式分块采样也逐样本验证。没有改变产品 Rust、依赖或 SQL 能力，不把历史全套产品测试声称为本次新运行。

本目录 `experiment/` 保留 C++/MSL 原型、Rust SQL probe、runner、分析器和预先记录的协议。JSON/CSV 汇总是派生结果；`evidence.tar.gz` 保留全部正式样本、stderr、正确性输出、构建记录、命令、baseline/source/binary SHA-256 身份。采样后核验冻结源文件/二进制 hashes 均未变化。

临时工作目录：`/private/tmp/cuberel-performance-20261201`。Rust 临时 snapshot 从 ffabee4 `git archive` 创建；唯一额外 example 为 `bench_ceiling_sql.rs`。构建使用 `cargo build --offline --release --all-features --example bench_ceiling_sql --target-dir /private/tmp/cuberel-runtime-stock -j2`；native 使用 Apple clang 17，`-std=c++17 -O3 -fobjc-arc -framework Foundation -framework Metal`。`CEILING_DYLIB` 指定 dylib，`CEILING_CHUNK_ROWS` 显式指定原型内部分块。完整命令见归档。

采样顺序：正确性→integrated→native→归档原 binary 控制→groups sweep→bandwidth→projection/mixed 边界。性能任务始终顺序执行，所有构建已结束；无其他代理性能任务。独立审阅检查了边界、bitmap offset、I64 和 CPU baseline；该审阅仅阅读源码/证据，实际 token usage 不可用。

外部依据：

- [Apple M1 overview：2.6 TFLOPS 与统一内存](https://www.apple.com/euro/business/mac/pdf/Apple-at-Work-M1-Overview.pdf)。
- [Apple GPU shared storage](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus)：CPU/GPU 共用 system memory 的存储语义。
- [Apple SIMD-group reduction](https://developer.apple.com/videos/play/tech-talks/10858/)：SIMD reduction 能力。
- [Apple command-buffer 指南](https://developer-mdn.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/CommandBuffers.html)：提交与同步粒度的取舍。
- [Hübner 等，Apple vs. Oranges，2025](https://arxiv.org/html/2502.05317v2)：M 系列架构及 CPU/GPU memory/compute 实测的研究背景；本报告采用自己的本机测量，不将论文结果当作本机 SQL 结果。
- 同源码历史 native 归因见上级目录 `sql-completion-attribution.md`；只用于解释机制，未把不同日期的数据差当作本次代码加速。
