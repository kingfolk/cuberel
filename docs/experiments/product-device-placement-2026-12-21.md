# 产品放置、首次规划与 SSB 融合实验（2026-12-21）

在 [#246](https://github.com/kingfolk/cuberel/pull/246) 的 `1819589` 基础上开发，Apple M1、16 GB、8 个分区。实验结论限定在这台机器和现有数据上。原始计时见 [benchmarks/product-device-placement-2026-12-21](benchmarks/product-device-placement-2026-12-21/)。

## 改动

- Metal 的 `throughput` 预设启用 GROUP BY 和 join 的设备候选，由已有模型、能力与资源检查决定是否放置。原有非 Metal 默认放置保持 CPU。`--cpu-placement` 显式关闭分组、join、行片段的设备放置与代价模型。
- 精确的小维表键域传播成为 CPU 和 Metal 共用的计划改写。此前它与设备 join 开关绑定，Q5、Q7 的 CPU 收益会被误归到设备侧。
- 键唯一性检查在批内有序的情况下能按键区间重新排列批次。跨分区交错的有序批次仍可走精确的快速证明；重叠、不满足证明条件时使用原有哈希检查。
- 小快照（至多 16,384 行）在估计过滤行数时读取全部行。此前，SSB 的日期维表只有 2,557 行且按日期排序，仅采样开头 1,024 行会漏掉 1997、1998 年，进而选错 join 构建侧。
- 全局聚合的 CPU 对照代价使用已有分阶段过滤的采样成本，尽早拒绝收益不足的 GPU 放置。对只会留在 CPU 的字符串聚合，提前检查类型和键表达式，并对成本放置中的高基数字符串字典采用保守采样筛选。强制设备放置仍支持完整字典路径。
- 基准支持逐题独立进程、host/Metal 交错执行、首次规划时间和可选查询 profile。原始 12-21 报告中的 21/22 题口径也已更正。

## 核心计时

`bench_placement.py` 对每题 host/metal 各启动三个独立进程，交错顺序。每进程一次首次、两次预热、三次计时；表中常驻值为三个进程的逐进程中位数的中位数，首次取三个首次的中位数。此处只跑 Cuberel 的计时进程以避免参考引擎影响机器内存；另有独立正确性复测。原始 `times_ms`、`plan_times_ms`、设备节点均保留。二进制 SHA256 为 `6f1b030182b393fd1e3e15adaf92a4a570f18da07e68a01f5e875efb4a50c275`。

| TPC-H SF10 | host 常驻 ms | Metal 常驻 ms | host / Metal | host / Metal 首次 ms |
|---|---:|---:|---:|---:|
| Q1 | 494.5 | 72.7 | 6.80 | 526.5 / 1475.2 |
| Q5 | 57.1 | 58.2 | 0.98 | 81.0 / 80.3 |
| Q6 | 57.3 | 57.5 | 1.00 | 61.0 / 60.9 |
| Q7 | 78.5 | 80.0 | 0.98 | 93.1 / 93.6 |
| Q9 | 321.5 | 316.2 | 1.02 | 373.4 / 371.9 |
| Q13 | 312.4 | 276.2 | 1.13 | 322.1 / 515.1 |
| Q15 | 119.7 | 64.1 | 1.87 | 128.3 / 615.8 |
| Q21 | 273.1 | 275.1 | 0.99 | 279.0 / 281.8 |

Q1、Q13、Q15 实际存在设备算子。Q6 的初版估计相差很大（CPU 211 ms，设备 54 ms），实际常驻为 56–57 ms 与 52–53 ms，但首次设备多约 0.57 s。利用分阶段过滤的成本后留在 CPU，并提前拒绝候选，首次也解除额外的范围扫描。采样 CPU 估计仍低于实测，仅据此次放置结果验证方向，尚需扩大校准样本。

Q9 初版同一批基准中规划 5.26 s，修复唯一性快速证明后单次 host profile 约 63 ms、Metal 57 ms。三轮正常计时首次约 373 ms，接近常驻。原始 Q7 host 常驻约 719–753 ms；Q5 在初版独立对照约 207 ms，键域改写统一后约 57 ms。这些收益在 CPU 上实现。

| SSB SF10 | 之前报告常驻 ms | 当前 host ms | 当前 Metal ms |
|---|---:|---:|---:|
| Q4.2 | 238 | 69.6 | 73.2 |
| Q4.3 | 214 | 51.2 | 51.8 |

之前报告使用全套常驻进程，此轮逐题独立。初版独立 profile 的 Q4.2/Q4.3 host 为 235.8/208.1 ms。修复日期样本后两题的改善也见于匹配的独立测量。Q4.2/Q4.3 的首次约 235–255 ms，主要仍需完成初次规划证明。

### ClickBench 的首次回退

开启设备候选的第一版会为最终被拒绝的字符串分组或过滤建立昂贵字典。修复后（3 轮 Metal 首次中位数）：

| 查询 | 第一版单次 profile 首次 ms | 修复后首次 ms | 修复后常驻 ms |
|---|---:|---:|---:|
| Q15 | 150 | 34 | 31 |
| Q22 | 2801 | 18 | 17 |
| Q28 | 2657 | 23 | 19 |
| Q29 | 2495 | 467 | 486 |
| Q34 | 2841 | 177 | 180 |
| Q35 | 2913 | 185 | 187 |

Q13 的分组在设备上由约 29 降到 22 ms，但首次仍为 389 ms。Q10 的 `COUNT(DISTINCT UserID)` 混合聚合耗时主要在 DataFusion 的 Partial/Final 聚合；Q30 的约 18 ms 中 16–17 ms 在 Cuberel 物理改写规则之前的规划，执行仅约 1–2 ms。这两个 CPU 问题仍有待处理。

### 正确性与回退检查

最终二进制逐题独立执行 TPC-H SF10、SSB SF10、合成 ClickBench，共 78 题，每题 host 与 Metal 各执行两次，并在同一进程对照 DataFusion。156 个 Cuberel 进程全部正常退出。TPC-H 22 题、SSB 13 题以及 ClickBench 36 题的结果一致；ClickBench Q18、Q22、Q32、Q33、Q39、Q40、Q41 在两种放置下均出现既有的排序并列行差异。地址与样本见 `final-*-correctness.jsonl`。设备节点出现在 TPC-H Q1/Q13/Q15 与 ClickBench Q13 四道不同的题。

新增 `with_join_domains(bool)` 是独立 CPU 改写开关，可隔离键域与 bitmap 的消融；其默认行为与上述计时二进制一致。使用最终实现编译的 Metal 回归测试通过 16 项单元测试和 45 项集成测试，其中包含实际 `Config::connect()` 下的设备分组选择及 CPU 结果一致性、全部 TPC-H 题、SSB、Parquet、代价模型、位图传播和资源相关查询 profile。日志为 `unit-tests.txt`、`integration-tests.txt`。

### 验收边界与后续复核

- 原始 `tpch --cpu-placement` 的 Q6 仍使用 GPU，旧消融的约 1.04 倍只能视为开关对照的估计。此次提交修复该开关并增加设备节点、请求计数、峰值设备内存检查。SF10 Q6 原题和两个常量变体的回归检查均正确，三项设备统计均为零。
- 同一 SQL 常驻重复和 TPC-H 换常量首次使用不同的缓存与基准配置。Q1 的 72.7 ms 和 Q15 的 64.1 ms 属于前一种场景，原始主指标需要在相同配置下重新测量。
- 78 题完成正确性筛查，三轮交错性能计时覆盖其中 27 题（TPC-H 10、SSB 10、ClickBench 7）。其余 51 题及真实连接默认资源上限仍需验收。ClickBench 的七道非确定性 LIMIT 查询也需要确定性参考来核验。
- ClickBench Q1 原本因 `COUNT(*)` 未引用列名而访问 Parquet；提交前已修复 Python 和 Rust 两个常驻加载路径，单题测试通过且 `direct_scans = 0`。TPC-H 常驻基准默认采用逐题进程。
- 设备首次延迟仍超过 CPU 首次的 110% 目标，默认放置改动作为草稿 PR 等待验收。ClickBench Q10、Q30 仍待 CPU 优化。

一轮筛查中出现的 TPC-H Q3、Q14 常驻回退经过三轮逐题交错复测，耗时分别为 80.1/83.4 ms、44.9/45.5 ms。ClickBench Q29 分别测 host、Metal 默认和同一 Metal 运行时关闭设备放置，常驻中位数为 460.9、470.6、472.8 ms；关闭设备放置的 Metal 路径仍有约 2.6% 的差异。尚无证据表明这些题的设备算子拖慢执行。首次延迟的剩余问题主要出现在实际采用 GPU 的四道题，仍需进一步优化。

## SSB Q2–Q4 融合实验

[Swift/Metal 原型](../../benchmarks/ssb/fusion_probe.swift) 在一个内核中完成维表键查找、匹配过滤、混合进制分组编码和精确整数求和，以 128 个分片减少聚合原子操作争用。输入为实际 SSB SF10 的约 6,000 万行，使用共享缓冲区。每一组的 sum 和 count 都通过源 SQL 的 DuckDB 查询校验。计时含 GPU 调度、同步和分片结果合并。维表映射的准备、写入实验文件和缓冲区加载分别测量，GPU 常驻计时使用已准备映射。原型内核使用 Metal 共享缓冲区和 compute encoder，API 参考 [Apple Metal](https://developer.apple.com/documentation/metal/performing-calculations-on-a-gpu)。

初版 Python 构建映射和向量化构建映射的两组实验均验证正确。向量化版本使用内存 DuckDB 维表和 Arrow scatter，记录如下：

| 查询 | Cuberel host ms | GPU 常驻 ms | 映射构建 ms | 实验映射加载 ms |
|---|---:|---:|---:|---:|
| Q2.1 | 39.7 | 23.7 | 19.2 | 15.0 |
| Q2.2 | 29.5 | 21.6 | 15.7 | 21.5 |
| Q2.3 | 25.9 | 21.1 | 7.6 | 22.8 |
| Q3.1 | 75.0 | 22.1 | 49.5 | 20.5 |
| Q3.2 | 31.7 | 17.8 | 17.4 | 19.3 |
| Q3.3 | 26.5 | 15.4 | 9.5 | 17.5 |
| Q3.4 | 41.6 | 4.4 | 8.1 | 15.4 |
| Q4.1 | 79.7 | 28.4 | 100.1 | 9.7 |
| Q4.2 | 69.6 | 13.1 | 114.8 | 9.2 |
| Q4.3 | 51.2 | 12.7 | 38.3 | 9.7 |

向量化原型的常驻几何平均加速为 2.64 倍；逐次构建映射约 0.97 倍，再含磁盘实验映射加载约 0.67 倍。在同一映射使用三次的假设下，摊销两者的加速约 1.31 倍，暂不含首次内核编译（约 201 ms）。这些值证明融合扫描值得进一步验证，产品是否超过 1.3 倍还取决于维表映射的构建与复用。

进一步把维表提前字典编码、使用 Arrow 在编码上过滤并 scatter，十题重新校验正确。SF10 快照维表编码耗时 154 ms（数据载入后、每快照）；GPU 常驻几何平均为 2.68 倍，逐次重新构建映射为 1.02 倍。摊销映射构建和实验加载，在使用一次、三次、五次时分别为 0.69、1.34、1.66 倍。当前阶段直接融合算子有明确潜力，单次使用的端到端门槛尚未达到；后续应把快照身份验证和映射复用纳入 Cuberel 的设备执行路径，再进行产品级验收。

SSB 原型还缺少使用相同直接寻址、融合逻辑和数据表示的 CPU 对照，因此当前测量支持融合算法的潜力，GPU 的独立贡献和产品端到端门槛仍待验证。

## 跨进程 Metal 编译缓存实验

现有 CubeCL 以 `metal,cubecl/persistence` 编译、启用 `[compilation] cache = true` 时会保存 MSL 源码；每个新进程仍会从 MSL 构建 library 和 pipeline。相同二进制、各三次新进程交错测量的首次耗时如下（预先用正确性核验填充缓存）：

| 查询 | 无持久化 ms | MSL 缓存 ms |
|---|---:|---:|
| TPC-H SF10 Q1 | 2246.9 | 2157.0 |
| TPC-H SF10 Q13 | 520.3 | 468.4 |
| TPC-H SF10 Q15 | 599.4 | 588.2 |
| ClickBench Q13 | 382.8 | 362.3 |

从四题的 CubeCL 编译日志提取 18 个不同的实际 MSL 内核，并用 [metal_archive_probe.swift](../../benchmarks/compare/metal_archive_probe.swift) 保存每个 pipeline 的二进制 archive。在三个独立进程中用 `failOnBinaryArchiveMiss` 严格加载，18 个内核每次均命中。普通创建 library + pipeline 的逐轮总耗时中位数为 159 ms，archive 加载 + 创建 library 和 pipeline 为 72 ms。这里逐个创建内核，真实查询可能并行编译，因此原型差值不能直接当作 SQL 加速值。[Apple 的 archive 命中检查说明](https://developer.apple.com/documentation/metal/mtlpipelineoption/failonbinaryarchivemiss?changes=la_2)。

### CubeCL 端到端实现

实现已提交至 [kingfolk/cubecl#11](https://github.com/kingfolk/cubecl/pull/11)，Cuberel 的依赖固定版本仍需单独更新和验收。

在独立本地 worktree `~/Codes/cubecl-metal-archive` 的 `feat/metal-binary-archive-cache` 分支（基于 Cuberel 当前固定的 `60096bcc6fbf2808047b4c449d15b8749d0234e6`）实现了可选的 `[compilation] metal_binary_archive = true`，要求编译启用 `persistence` 且 `cache = true`。每个内核的 archive 与 MSL 一并保存在原有编译存储，使用独立命名空间。命中时严格要求 Metal archive 命中，读入失败或驱动拒绝 archive 时继续走普通 MSL pipeline 构建。默认保持原有运行方式。Metal 的 persistence 和非 persistence 编译检查均通过，archive 往返和无效数据测试通过。此改动尚未合并到 Cuberel 的固定依赖版本。

使用路径依赖构建实验二进制（SHA256 `6aedf9bc8203f678d32c4e75cece2609ced699901c76b64d4d81518880c9fffc`）。三个模式各三次新进程，每题先填充缓存并核对结果，再交错计时；最后重新核对结果并记录严格命中。首次和第二次的中位数如下，单位 ms：

| 查询 | 无持久化首次 | MSL 缓存首次 | binary archive 首次 | 相对无持久化降幅 | archive 第二次 | 严格命中 |
|---|---:|---:|---:|---:|---:|---:|
| TPC-H SF10 Q1 | 2173.5 | 2083.7 | 1979.5 | 8.9% | 86.1 | 4/4 |
| TPC-H SF10 Q13 | 525.6 | 474.3 | 406.4 | 22.7% | 275.8 | 5/5 |
| TPC-H SF10 Q15 | 631.0 | 602.8 | 510.0 | 19.2% | 65.1 | 4/4 |
| ClickBench Q13 | 402.0 | 364.3 | 290.0 | 27.9% | 22.8 | 5/5 |

四个独立环境的 SQLite 文件合计约 596 KiB，含 MSL 和二进制 archive。18 次严格加载全部命中、无 miss，填充与命中后的四题结果均与 DataFusion 一致。原始 52 条记录见 `metal-binary-cache.jsonl`。常驻执行时间基本一致。第一组 Q1 的物理放置和此轮数据驻留相同，但此前基础二进制更快，因此跨二进制/跨时段数值仅供参考；此处加速归因使用同一实验二进制的三模式对照。

额外的 Host profile 显示 Q1 的第一次规划仍需约 0.75–1.14 s，其中五次完整列范围证明合计约 416–668 ms。设备放置总共约 739–1124 ms，其余时间还包含字符串字典构建与其它放置工作。一次 archive 命中 profile 中，Q1 collect 约 1479 ms，其中设备请求累计约 380 ms；该次读取了 233 个首次输入缓存未命中的批次、上传约 720 MB 编码负载。请求之外的成本值得进一步对快照请求组装、列缩窄和驻留准备分段测量。后续执行规划约 15 ms、collect 约 66 ms。ClickBench Q13 的首次规划约 123 ms（主要为放置工作），保存 archive 只降低了 collect 的一部分。Q15 首次规划约 79 ms，Q13 约 6 ms。完整 profile 保存在本机 `~/Library/Caches/cuberel-bench/runs/product-device-placement/binary-cache-experiment/profile.jsonl`；提交范围内保留 `metal-binary-cache-profile-summary.jsonl`。首次延迟尚未达到接近常驻或 CPU 首次的目标。

实验构建时，在临时 Cuberel 源码副本中将 `cubecl`、`cubecl-common`、`cubecl-environment` 的 git 依赖分别指向上述 worktree 中的同名 crate 目录，然后以 `--features metal,cubecl/persistence` 构建 `parquet_queries`。正式依赖固定版本仍保留。用 `scripts/bench_metal_cache.py --binary-cache --binary BIN --tpch TPC_H_DATA --clickbench CLICKBENCH_DATA --output OUT_DIR` 复测，实验版本的 `parquet_queries --trace-metal-cache` 提供严格命中验证日志。新增该选项后重新构建、填充四个新环境并核验，仍为 18/18 命中且结果一致（`metal-binary-cache-trace-validation.jsonl`）。重新构建的内核标识可能改变，旧环境需重新填充。最后正常固定依赖版的 release 构建已恢复，Q1、Q6、Q9 的 Profile 查询正确性与预期设备放置再次通过核验。

复现主要计时：

```sh
cargo build --release --locked --features metal --example parquet_queries --example tpch
python3 scripts/bench_placement.py tpch DATA --only 1,5,6,7,9,13,15,21 --rounds 3 --warmup 2 --runs 3 --engine cuberel --output OUT.jsonl
python3 scripts/bench_ssb_fusion.py SSB_DATA OUT_DIR --map-engine duckdb --rounds 5 --shards 128
python3 scripts/bench_ssb_fusion.py SSB_DATA OUT_DIR_ARROW --map-engine arrow --rounds 5 --shards 128
```
