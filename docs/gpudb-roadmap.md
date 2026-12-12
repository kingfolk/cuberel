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

### #2 筛选

- **问题**：命中时跳过投影、字典编码和逐批 key，是否降低 Q1 SF1 warm。
- **对照**：parent = 226472d（#160），candidate = 本项；都设 `TPCH_INPUT_CACHE_MIB=512`，`examples/tpch metal 1 1 1×11`，Off。
- **规模**：各 3 个新进程，第 1 个样本 + 10 个 warm，顺序 P C C P P C（6 进程 / 66 样本），全部与 DataFusion 一致。1 分钟 load 6–13。

| | 第 1 个 ms | warm 中位数 ms | warm 范围 ms | 各进程中位数 ms |
|---|---|---:|---:|---|
| parent | 13.1 / 13.0 / 12.9 | 12.4 | 12.4–12.9 | 12.45 / 12.4 / 12.45 |
| candidate | 11.5 / 11.0 / 11.2 | **10.5** | 10.2–10.7 | 10.45 / 10.4 / 10.5 |

两组不重叠。单进程归因（Off/Host）：stream_wall 9.3 → 7.5 ms，adapter 12.7 → 11.0 ms。
