# H2：小输入留在 CPU（最小设备行数，2026-12-07）

## 结论

新增 `AdapterOptions::with_min_device_rows(rows)`：fragment 输入的已证明行数小于 `rows` 时，留在 CPU 上执行。

- **行数的来源**：只用已证明的行数上界，即不可变 memory source 快照里的行数。全局聚合放到设备上本来就要求这个上界。没有上界的 filter / projection 照原来放置。
- **默认值**：0，即不改变原来的放置。
- **预设**：吞吐预设在原生 Metal 上设为 `THROUGHPUT_MIN_DEVICE_ROWS = 512K`，其他 runtime 仍为 0。
- **放置报告**：
  - 新增 `min_device_rows` 字段；
  - 留在 CPU 的 fragment 标为 `placement_policy`，`RequireCandidates` 不把它当作失败。

| 输入（预设，Metal / CPU） | 之前 | 现在 |
|---|---:|---:|
| 64K，无 NULL | 1.56–1.63x | 1.04x（不再有设备工作） |
| 256K，无 NULL | 1.34–1.37x | 0.98–1.07x（不再有设备工作） |
| 512K，20% NULL | 0.674–0.683x | 0.646–0.676x（仍在设备上） |

之前的数字来自交叉点测量。阈值以下剩约 3–4%，与 [H1](sql-projection-warmup.md) 发现的暂态一致：设备初始化后的前几十毫秒，CPU 上的工作都会变慢。

## 交叉点

- **问题**（采样前声明）：吞吐预设在多大的输入下不再比匹配的 CPU plan 快？
- **fixture**：F6 全局聚合，pass 50，1 批，1 个分区，session batch size 等于行数。
- **二进制**：与 G3 相同（`eb7cbb59`）。
- **每格的采样**：3 个 CPU 进程 + 3 个预设进程，first + 10 warm，A/B 顺序按对轮换。

先测了 4K–256K 共 8 格（48 进程 / 528 样本）。看到结果后，又为 512K 单独声明了一次（12 进程 / 132 样本）。

| 行数 | 20% NULL：CPU / 预设 p50（ms） | 比值 | 无 NULL：CPU / 预设 p50（ms） | 比值 |
|---:|---|---:|---|---:|
| 4K | 0.74–0.77 / 1.15–1.24 | 1.48–1.68x | 0.73 / 1.17–1.24 | 1.60–1.70x |
| 16K | 0.76–0.77 / 1.22–1.25 | 1.60–1.64x | 0.74 / 1.22–1.26 | 1.64–1.70x |
| 64K | 0.88 / 1.24–1.27 | 1.40–1.45x | 0.78 / 1.22–1.28 | 1.56–1.63x |
| 256K | 1.34–1.40 / 1.36–1.39 | 0.99–1.02x | 1.00 / 1.34–1.37 | 1.34–1.37x |
| 512K | 2.15 / 1.45–1.47 | 0.67–0.68x | 1.35–1.37 / 1.43–1.46 | 1.05–1.08x |
| 1M（256K 批，[G3](sql-throughput-preset.md)） | — | 0.604x | — | 0.955x |

- 输入小时，Metal 有约 1.2 ms 的固定开销，主要是 GPU 往返；CPU 只要 0.7–0.9 ms。
- 有 NULL 时，交叉点在 256K 附近；无 NULL 时 CPU 更快，交叉点在 512K 和 1M 之间。
- 阈值取 512K，原因：
  - 阈值以下的所有格子都是 CPU 更快或持平；
  - 有 NULL 的 512K 是 0.68x，放到设备上明显更快；
  - 代价是无 NULL 的 512K–1M 段在设备上，约慢 5%。

  只用一个行数阈值，不按 NULL 比例区分：规划时不知道数据里有多少 NULL。
- 这些数字来自 Apple M1 和这一个 fixture。其他查询形状、硬件或多分区时，交叉点会不同，所以它只是预设里的值，不是全局默认。

## 验证筛选

- **问题**（采样前声明）：加上 512K 阈值后：
  - 阈值以下的输入是否完全不做设备工作，并且过了 H1 的暂态之后与 CPU 持平？
  - 阈值处的输入是否仍放在设备上，速度不变？
- **二进制**：本分支 `63ab137`（`bafe8037`；stack 到 #94 上之后提交为 `e525394`，代码相同），采样前先跑了 1 个预热进程，不计入。
- **格子**：
  - 64K 和 256K（都无 NULL，是交叉点测量中 Metal 最慢的两格），first + 100 warm；
  - 512K（20% NULL），first + 10 warm。
- **预算**：18 进程 / 1,278 样本，全部有效。
- **环境**：开始前 1 分钟负载为 4.80，5 分钟负载约 10，因为之前在编译和跑测试。没有重试或剔除。

| 格子 | CPU p50（ms） | 预设 p50（ms） | 比值（全部 warm） | 比值（后 50 个 warm） | 预设的 launch |
|---|---|---|---:|---:|---:|
| 64K，无 NULL | 0.777–0.809 | 0.809–0.810 | 1.001–1.042x | 1.036–1.038x | 0 |
| 256K，无 NULL | 0.939–0.996 | 0.973–1.032 | 0.990–1.073x | 0.982–1.073x | 0 |
| 512K，20% NULL | 2.175–2.213 | 1.406–1.482 | 0.646–0.676x | — | 每进程 33 |

## 测试

- `*_small_inputs_stay_on_cpu_by_policy`（CPU 和原生 Metal），分别覆盖全局聚合和 filter / projection fragment：
  - 阈值等于输入行数（4）时：放在设备上，有 launch，结果与 DataFusion 相同；
  - 阈值为 5 时：
    - 报告里该 fragment 为 `Cpu`，reason code 是 `placement_policy`，`min_device_rows=Some(5)`；
    - 没有 Cube 节点，没有设备工作，结果相同；
    - filter / projection 在 `RequireCandidates` 下也通过。
- 预设测试：
  - Metal 上阈值为 `THROUGHPUT_MIN_DEVICE_ROWS`，CPU runtime 上为 0；
  - 之后的 builder 调用可以覆盖。
- G2 的预设测试相应调整：
  - Metal 上，4 行的聚合在预设下留在 CPU；
  - 用 `with_min_device_rows(0)` 覆盖后，仍在设备上执行并检查 launch。
- 参数解析测试：`--min-device-rows`。harness 中，它和 `--preset` 不能同时使用；输入小于阈值时，按策略允许没有 Cube 节点。
- **变异检查**：分别去掉以下三处判断后，新测试在 CPU 和 Metal 上都失败：
  - rewrite 里全局聚合的阈值判断；
  - rewrite 里 filter / projection 的阈值判断；
  - 放置报告里的阈值判断。
- 全部 release 测试通过（291 个）。严格 Clippy、fmt 和 Python 测试也通过。

## 证据

[sql-min-device-rows-2026-12-07/](sql-min-device-rows-2026-12-07/)：

- `evidence.tar.gz`：三次运行的声明脚本、日志、原始 CSV / stderr / 命令，以及预热输出；
- 三个 `*.summary.json`；
- `binaries.json`；
- `SHA256SUMS`。
