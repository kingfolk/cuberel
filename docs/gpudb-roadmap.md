# 参考 gpudb 的后续工作路线（2026-12-12）

来源：[TPC-H Q1 与 gpudb 对照报告](benchmarks/gpudb-q1-2026-12-11/README.md) §1–§8，以及本文的归因（[`roadmap-attribution`](benchmarks/gpudb-q1-2026-12-11/roadmap-attribution)）。
本文列出可以从 DuckDB gpudb 扩展借鉴的点，按顺序逐项实现；每项一个 PR，PR 里附自评（见 §4）。

## 1. 现状归因（main 787189d，Q1 SF1，M1 Metal，`TPCH_INPUT_CACHE_MIB=512`）

一次未计时运行之后各一个新进程，Off / Host / Device（[`q1-*.md`](benchmarks/gpudb-q1-2026-12-11/roadmap-attribution)）。1 分钟 load 为 11–13，数字只用于定优先级。

| | Off | Host | Device |
|---|---:|---:|---:|
| adapter ms | 12.7 | 12.7 | 19.8 |
| stream_wall ms | 9.37 | 9.25 | 16.41 |
| worker ms（各请求之和） | 4.92 | 4.62 | 14.28 |
| 完成同步 ms | — | 3.61 | 11.41 |
| GPU 窗口 ms（24 个） | — | — | **5.89** |
| 推迟的完成 / readback 次数 | 24 / 2 | 24 / 2 | 0 / 26 |

- **GPU 已经不是差距所在。** 打包键之后 24 个请求的 GPU 窗口合计 5.89 ms（打包前 9.26 ms），低于 gpudb 的 `kernel_ms` 9.0；而 gpudb 的 kernel 还不用算过滤和表达式。Device 模式每个请求都同步，所以它的 wall 不可比。
- **剩下的约 6–7 ms 在主机。** adapter 12.7 ms 里 stream_wall 9.3 ms，其中 GPU 约 5.9 ms 与主机 gather 并行；stream 之外约 3.4 ms 是 DataFusion 规划、排序、投影和 Arrow 输出。
- **主机采样**（[`host-sample.md`](benchmarks/gpudb-q1-2026-12-11/roadmap-attribution/host-sample.md)，负载下的量级估计）：
  - 命中缓存时仍逐批（733 批）投影并做字典编码：约 4.6 ms/查询。gpudb 的 warm 查询完全不碰主机输入。
  - 缓存 key 的建立、查找、提交和释放：约 2.8 ms；24 个请求各自 spawn、launch、释放保留切片：约 3 ms（在 worker 线程）。
  - 每次 launch 重新计算 kernel 身份：约 0.8 ms；规划（`rewrite_at`）约 0.8 ms。

## 2. 实施顺序

| # | 项目 | 类别 | 预期 | 验收问题 |
|---|---|---|---|---|
| 1 | **输入缓存只服务内存快照输入**（连续运行超出 `shared host_bytes`）。原以为要把缓存计入 host 预算；复现后发现根因是缓存了 join 等中间结果：永远不会命中，却让已计入预算的输出缓冲一直存活 | 资源正确性 | 连续跑完整套 TPC-H 不再因缓存累积失败 | 22 条查询 × 2 在 1024 MiB 缓存下全部通过；非快照输入不入缓存的测试 |
| 2 | **命中时跳过主机 gather**：按源批（投影前的源数组切片）做 key，命中时不投影、不编码 | 主机开销 | Q1 warm 降低数 ms | parent vs candidate 筛选（3+3 进程，66 样本） |
| 3 | **常驻段合并**：同一流命中的连续请求合成一个常驻段，一次提交、一次 launch | 主机/launch | 进一步减少 per-request 开销 | 同上 |
| 4 | **kernel 身份缓存**：同一 kernel 的身份字符串只算一次 | 主机开销 | 约 0.8 ms 量级 | 归因确认；若低于噪声，并入 #3 不单独筛选 |
| 5 | **小值域直接寻址 GROUP BY**：打包键是密集下标时跳过哈希，threadgroup 本地累加后合并 | kernel | GPU 5.9 ms 继续下降、去掉热点原子 | GPU 窗口归因 + 端到端筛选 |
| 6 | **设备时间戳 profiling**：Metal counter sample 记录每个 kernel 的 GPU 时间，不改变同步 | 可观测性 | Device 模式不再串行化执行 | Device 与 Off 的 wall 接近；窗口与旧口径对照 |
| 7 | **计划缓存**：按 SQL 模板缓存放置和物理计划 | 主机开销 | 规划约 0.8 ms + 放置判断 | 归因后决定 |
| 8 | **最窄宽度存储**（u8/u16）、**派生列缓存**、**首次后台上传**、**统一内存免拷贝** | 研究 | 带宽、首次延迟 | 各自先写设计说明，再决定是否实现 |

顺序依据：1 是资源缺陷，先修；2–4 针对 §1 测到的主机开销，收益最大且不改语义；5 的收益在 GPU 部分降到 5.9 ms 后变小；6–8 涉及 CubeCL 或语义变化，放后面。

## 3. 性能之外可借鉴的点

| 方面 | gpudb / DuckDB 的做法 | cuberel 可借鉴 | 对应 |
|---|---|---|---|
| 每次执行的摘要 | `gpu_last_stats()` 一行给出 kernel/transfer/行数/组数/pass；`last_rewrite()` 给出没走 GPU 的原因 | 查询级单行摘要：设备时间、上传字节、缓存命中、推迟完成、readback | #6 |
| 一条开关拿完整算子树 | `SET enable_profiling='json'`，带基数、优化器规则耗时，可导出 HTML | 统一开关输出 JSON，喂给现有火焰图和执行图 | #6 之后 |
| 设备时间 | `kernel_ms` 不打断执行 | 时间戳计数器替代同步窗口 | #6 |
| 精确数值 | DECIMAL 在设备上 128 位精确累加；DuckDB 2.0 改了 `avg(DECIMAL)` 的 finalize 后，gpudb 主动拒绝改写 | cuberel 的进位字 + 偏移求和同样精确，证明不了就留在 CPU。补一条：每个设备聚合的输出类型与 DataFusion 对照的回归测试，防止升级 DataFusion 时语义漂移 | 随 #5 |
| 值域编码 | 列按值域压成最窄整数（frame of reference） | 偏移求和已在计算中用 FOR；推广到存储 | #8 |
| 数据组织 | 常驻数据是整列，与 DataChunk（2048 行）边界无关 | 常驻段与 Arrow 批边界脱钩 | #2、#3 |
| constant / dictionary 向量 | DuckDB 的向量有 flat/constant/dictionary/sequence 表示 | 常量列作为 kernel 参数而不上传；字符串码已缓存 | #3 之后 |
| 运行时守卫 | `gpu_assert_rows` 在运行时校验改写依赖的假设 | cuberel 靠计划期证明；证明不完整时可加运行时校验作兜底 | 按需 |
| 不照搬 | SQL AST 改写成表函数（只认固定形状）；运行时侧游标测原生时间并回退（造成约 45 ms 的抖动样本） | 保留物理算子替换；放置阈值按设备离线校准 | — |

## 4. 每个 PR 的自评

每个 PR 的描述末尾有一节“自评”，回答：

1. **性能**：按 AGENTS.md 的默认筛选（parent vs candidate，Off，各 3 个新进程，first + 10 warm，顺序 P C C P P C），给出 warm 中位数、范围、各进程中位数，保留全部样本；资源或正确性 PR 给出对应验收，不做性能声明。
2. **设计**：是否减少了特例或状态、是否让职责更清楚（例如缓存、预算、kernel 各自负责什么）、是否引入新的不变量以及由谁保证、有没有测试覆盖这些不变量。
3. **风险与遗留**：没覆盖的路径、观察到但未处理的问题。

结论写成“提升 / 持平 / 退步”，并说明依据；没有提升的项目不合并到路线里的下一项之前，而是记录原因。

## 5. 进展

| # | PR | 结果 |
|---|---|---|
| 1 | #160 | 只缓存内存快照输入。TPC-H SF1 每条两次、1024 MiB 缓存：44/44 通过（之前 Q21 两次失败），条目 925 → 805，命中数不变 |
| 2 | #162 | 快照输入的 GROUP BY 按快照行区间切请求，命中时不读主机输入（[证据](benchmarks/gpudb-q1-2026-12-11/snapshot-requests)）。Q1 warm 中位数 12.4 → **10.5 ms**（gpudb 10.2 ms），input_batches 733 → 24 |
| 5 | #164 | 局部表槽位改为“最多四分之三满、至少 16”（原来“最多半满、至少 64”）。Q1 GPU 窗口 5.86 → 4.29 ms，warm 中位数 10.55 → **9.0 ms**（[证据](benchmarks/gpudb-q1-2026-12-11/local-slots)）。plane 归约试验退步，未采用（见下） |

### #2 筛选

- **问题**：命中时跳过投影、字典编码和逐批 key，是否降低 Q1 SF1 warm。
- **对照**：parent = 226472d（#160），candidate = 本项；都设 `TPCH_INPUT_CACHE_MIB=512`，`examples/tpch metal 1 1 1×11`，Off。
- **规模**：各 3 个新进程，第 1 个样本 + 10 个 warm，顺序 P C C P P C（6 进程 / 66 样本），全部与 DataFusion 一致。1 分钟 load 6–13。

| | 第 1 个 ms | warm 中位数 ms | warm 范围 ms | 各进程中位数 ms |
|---|---|---:|---:|---|
| parent | 13.1 / 13.0 / 12.9 | 12.4 | 12.4–12.9 | 12.45 / 12.4 / 12.45 |
| candidate | 11.5 / 11.0 / 11.2 | **10.5** | 10.2–10.7 | 10.45 / 10.4 / 10.5 |

两组不重叠。单进程归因（Off/Host）：stream_wall 9.3 → 7.5 ms，adapter 12.7 → 11.0 ms。

### 重新归因（#2 之后）

macOS `sample`（10 s，循环 Q1）：GROUP BY 流约 7.8 ms/次，其中约 6.9 ms 是最后等推迟的 GPU 工作；规划约 2 ms（大部分是 DataFusion 自己，cuberel 改写约 0.5 ms）。主机端 gather 已不在热点里，#3（常驻段合并）和 #4（kernel 身份缓存）的收益随之消失，转做 #5（kernel）。

按聚合数拆 Q1 的 GPU 窗口（各两次，Device 模式）：只 count(*) 1.46 ms；加 2 个普通 SUM 2.35 ms；2 个表达式 SUM（I64 乘积）3.6 ms；全部 16 个聚合 5.9 ms。成本随每行的状态字原子数增长。

### #5 试验与结论

| 变体（Q1 GPU 窗口，各两次） | ms |
|---|---:|
| 基线：64 槽、16 tile | 5.83 / 5.84 |
| **plane 归约**：同一 plane 里落在同一局部槽位的行先用 `plane_sum` / `plane_min` / `plane_max` 归约（I32 拆成两个 16 位半字和符号，保持精确），每槽一个 lane 做原子 | 25.9（count 2.68 → 3.37，2 个 SUM 2.83 → 7.93） |
| 局部状态复制 2 / 4 份（lane 按 `lid % R` 选副本） | 32 槽：5.0 → 5.4；16 槽：4.3 → 4.6 / 5.8 |
| 槽位 32 / **16**（16 tile） | 5.0 / **4.3** |
| 16 槽、tile 32 / 64 / 128 | 4.03 / 5.5 / 9.2 |

- **plane 归约退步约 4×**，所以没有采用，补丁留在 [`plane-merge.patch`](benchmarks/gpudb-q1-2026-12-11/plane-merge/plane-merge.patch)，它通过了全部 group 测试和两项变异检查。M1 上每次迭代链式的 simd 归约比它省掉的线程组原子更贵。
- **复制局部状态没有帮助**：争用不是瓶颈。
- **瓶颈是每个线程组的固定开销**：每个线程组都要初始化并合并全部 `slots + 2` 个槽位，每个 Q1 槽位约 40 个字，而一个线程组只处理 4096 行。tile 加到 64 以上，一个 258K 行的请求只剩 16 个线程组，并行度不够，所以 tile 保持 16。
- **新规则**：`next_pow2(⌈4/3 × max_groups⌉)`，至少 16、至多 128。`bench_group_by`（5 个聚合、6M 行、批 262144，同一二进制用环境变量切换，交替两轮，各 7 warm，load 7–10）：

| 组数 | 4 | 12 | 16 | 24 | 32 | 48 | 64 | 80 | 95 | 96 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 旧规则 ms | 2.82 / 2.88 | 3.00 / 3.00 | 2.96 / 2.95 | 3.14 / 3.14 | 3.27 / 3.33 | 3.33 / 3.42 | 6.14 / 5.77 | 7.11 / 6.37 | 6.70 / 6.56 | 7.26 / 6.62 | 7.98 / 6.55 |
| 新规则 ms | 2.52 / 2.53 | 2.60 / 2.54 | 2.54 / 2.59 | 3.13 / 3.17 | 3.11 / 3.13 | 3.35 / 3.33 | 3.50 / 3.47 | 4.49 / 4.50 | 4.97 / 4.98 | 6.61 / 6.43 | 6.84 / 5.69 |

  64–95 组（含 NULL 组 65–96）原来超过 128 槽、走全局表，现在放得进局部表。96 组以上两边相同（都不用局部表），1024 组的差异是噪声。

### #5 筛选

- **问题**：新槽位规则是否降低 Q1 SF1 warm。
- **对照**：parent = 3790310（#162），candidate = 本项；`TPCH_INPUT_CACHE_MIB=512`，`examples/tpch metal 1 1 1×11`，Off。
- **规模**：各 3 个新进程，第 1 个样本 + 10 个 warm，顺序 P C C P P C（6 进程 / 66 样本），全部与 DataFusion 一致。1 分钟 load 5–8。

| | 第 1 个 ms | warm 中位数 ms | warm 范围 ms | 各进程中位数 ms |
|---|---|---:|---:|---|
| parent | 10.9 / 10.7 / 11.1 | 10.55 | 10.3–11.0 | 10.55 / 10.6 / 10.45 |
| candidate | 9.4 / 9.4 / 9.3 | **9.0** | 8.7–9.3 | 9.1 / 8.9 / 9.1 |

两组不重叠。

### 其余项目的状态（#164 之后）

Q1 warm 9.0 ms（gpudb 10.2 ms）：GPU 窗口约 4.3 ms，规划约 2 ms（大部分是 DataFusion 自己的逻辑与物理优化），其余是输出、排序和调度。

| # | 状态 |
|---|---|
| 3 常驻段合并 | **不做**：#2 之后主机 gather 已不在热点里，24 次 launch 的提交开销低于噪声 |
| 4 kernel 身份缓存 | **不做**：#2 之后采样里只剩约 4 个样本（≈0.2 ms/次） |
| 6 设备时间戳 profiling | **完成**：#165 + kingfolk/cubecl#9，见下 |
| 7 计划缓存 | **不做**：可复用的部分很少，复用物理计划在 DataFusion 里不安全，见下 |
| 8 研究项 | **设计说明**，见下；按收益排序：冷路径推迟完成 > 窄宽度存储 > 其余 |

### #6 不等待的设备窗口

- **原因**：fork 的 Metal profile 窗口已经读 command buffer 的 GPU 时间戳，但开窗口前排空流、关窗口时等 GPU 完成；cuberel 的 GROUP BY 在 Device 模式下还关掉了推迟完成。Device 模式因此串行化了执行，Q1 要 16.2 ms（Off 10.55 → 9.0 ms），它的 wall 和 Off 不可比。
- **CubeCL**（kingfolk/cubecl `feat/metal-deferred-profile`）：开、关窗口都只提交当前批次；窗口的 command buffer 在 duration 被 resolve 时才等待并读取；有 command buffer 失败时 resolve 为“无测量”。两个新测试分别在“关窗口等待”和“开窗口排空”两种变异下失败。
- **cuberel**：`DeviceWindow::finish` 只记下 duration；worker 结束时把它们交给算子的 `Observation`，输出流正常结束时读取，失败或取消时丢弃并计入 `profile_device_failed`。GROUP BY 的窗口在提交后关闭，推迟完成照常进行。
- **结果**（Device 模式筛选，同 #5 的规模，parent = #164）：

| | 第 1 个 ms | warm 中位数 ms | warm 范围 ms | 各进程中位数 ms |
|---|---|---:|---:|---|
| parent | 15.7 / 16.9 / 15.7 | 16.2 | 15.0–17.1 | 16.35 / 16.15 / 16.2 |
| candidate | 9.5 / 9.4 / 9.5 | **9.0** | 8.9–9.2 | 9.0 / 9.0 / 9.0 |

  Device 模式与 Off（9.0 ms）相同。窗口合计 4.39 ms / 24 个、0 失败（parent 4.28 ms / 24 个）：口径不变，GPU 时间现在可以和 Off 的 wall 一起读。Off 路径的代码不变（只有 Device 调用 profile 接口），单进程对照 Off 9.2 / 9.2 / 8.9 / 8.8 / 8.8 / 9.1 vs 9.4 / 9.2 / 8.7 / 9.1 / 8.9 / 9.3 ms。（[证据](benchmarks/gpudb-q1-2026-12-11/deferred-device-profile)）
- **没做**：逐 kernel 时间戳（Metal counter sample buffer）。窗口仍是“最晚结束 − 最早开始”，不能拆 kernel；这需要在 CubeCL 的 compute encoder 上加 sample buffer，留作后续。

### #7 计划缓存：不做

Q1 warm 的规划约 3.1 ms（[测量](benchmarks/gpudb-q1-2026-12-11/research/notes.md)）：

| 阶段 | ms | 属于 |
|---|---:|---|
| `ctx.sql`（解析、逻辑计划） | 0.65 | DataFusion |
| 逻辑优化 | 0.95 | DataFusion |
| 物理计划与物理优化 | 1.52 | DataFusion 1.07 + cuberel 改写 0.45 |

- **复用物理计划不安全**：同一个物理计划执行两次，Q2、Q3、Q10、Q21（`ORDER BY … LIMIT`）第二次少一行，**纯 DataFusion 也一样**：TopK 的动态过滤器保留了第一次的阈值。所以“按 SQL 缓存物理计划”会给出错误结果；要做必须由 DataFusion 提供可重置的计划。
- **缓存逻辑计划**最多省 0.65 + 0.95 ms，但 key 必须包含表数据的版本（MemTable 内容会变），DataFusion 的 `SessionContext::sql` 没有这个钩子。
- **cuberel 自己的 0.45 ms** 里，与快照批次数成正比的部分（`global::snapshot`、`lineage::column_ranges`、`DictionaryCache::get` 和计划析构）约 0.2 ms，低于 Q1 warm 的进程间噪声（8.7–9.3 ms），按 §4 的规则不做。

### #8 研究项：测量与设计

#### 8a 冷路径推迟完成（优先）

不带输入缓存时 Q1 warm 是 37.5 ms（缓存命中 9.0 ms）。拆开：stream_wall 34.5 ms，其中**完成同步 22.5 ms**，gather 约 6.6 ms，upload 3.5 ms；GPU 窗口只有 6.2 ms。每个请求的同步约 0.9 ms，而它的 GPU 时间约 0.26 ms、空闲时的一次同步约 0.17 ms。原因是未命中的请求逐个“上传 → 提交 → 等完成”：CubeCL 服务线程拷贝 7 MB 输入、GPU 执行、同步返回，彼此不重叠。命中路径从 #157 起推迟完成，所以没有这个问题。把列拷贝改成多线程并行（试过，已撤回）没有效果，也说明瓶颈不在 gather。

**设计**：未命中的上传也推迟完成，最多 `MAX_DEFERRED` 批。

- 上传的输入要保留到完成：它的设备字节从请求 lease 转到流级的 `hold` 预留，完成后释放。预留失败就像现在一样立即完成，所以不会超出共享上限。
- 错误顺序不变：推迟的批次在下一次完成或 materialize 时按行序检查（与命中路径相同）。
- 取消、错误：沿用命中路径的排空规则，流结束前完成所有推迟的批次。
- 预期：重叠主机拷贝与 GPU，冷路径省下大部分 22.5 ms 中的等待。这条路径也是所有没有快照的 GROUP BY 输入（join 输出等）走的路径。
- 风险：F2 资源记账（AGENTS.md 规定由主 agent 负责）；需要“预留失败回退为同步”的测试和“取消时排空”的测试。

#### 8b 窄宽度存储

Q1 的 kernel 受带宽限制：同样 4 个 SUM，读 96 MB 时 GPU 2.28 ms，读 168 MB 时 3.18 ms，多出的 72 MB 花了 0.9 ms（约 80 GB/s）。Q1 现在每行读 7 列 × 4 字节。按未缩放的十进制值：l_discount（0–10）、l_tax（0–8）和两个标志列的字典码各 1 字节，l_quantity（100–5000）2 字节，l_shipdate 用相对最小日期的偏移 2 字节，l_extendedprice 仍 4 字节，合计 12 字节/行（168 → 72 MB）。按上面的斜率，GPU 约省 1.2 ms（Q1 warm 的 13%）。

**设计**：

- 新增设备类型 `U8` / `U16`（只作输入，表达式内部仍按 I32 计算），由快照的列范围证明选择（`lineage::column_ranges` 已经算出每列的最小、最大值）。
- 编码：上传时减去基准值（日期）后截断；缓存 key 包含所选宽度。
- kernel：输入绑定按宽度加载并扩展成 I32；需要 CubeCL IR 支持 u8 / u16 缓冲加载（Metal 支持 `uchar` / `ushort`），属于 CubeCL 与 ABI 改动（AGENTS.md 规定由主 agent 负责）。
- 风险：kernel 身份按宽度分裂（编译次数增加），范围证明必须对每个快照重新验证；没有范围证明时回退为 4 字节。

#### 8c 派生列缓存：不做

上面同一组测量里，`qe` 在一列上算 3 个表达式 SUM（2.28 ms），比 `qf` 读 3 个额外的列（3.18 ms）便宜得多：在这台机器上，计算比读字节便宜。缓存派生列只会增加要读的字节。

#### 8d 首次后台上传、统一内存免拷贝：暂不做

冷路径里上传只占 3.5 ms / 37.5 ms，主要成本是 8a 的串行完成。免拷贝要求 Arrow 缓冲按页对齐、长度是页大小的整数倍，而且 cuberel 上传前要做窄化和字典编码，数据本来就不是原样上传。后台预热（例如 `InputCache::prefetch(table)`）等价于提前跑一次，在 8a 之后再看首次查询还剩多少成本。
