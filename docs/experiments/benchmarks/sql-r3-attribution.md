# R3 归因：8M warm 时间花在哪里（2026-12-06）

## 结论

**暂缓 R3 的 kernel 改写。** 在这个诊断进程中，GPU 执行约占 8M warm 查询的 15%，并且对每线程行数不敏感。时间大头是每个窗口一次的 GPU 往返，以及设备线程上串行的复制、launch 和等待，所以先处理这些。

> **措辞修正（2026-12-07）**：原文说 kernel“已经接近内存带宽”、改写“最多只能省零点几毫秒”。证据不支持这两个说法，已删去。依据只是**逻辑字节量**（约 67 MB）除以单进程 Device 窗口时间（约 1.8 ms），约 37 GB/s，大约是 M1 理论带宽（约 68 GB/s）的一半多一点。这里没有实际 DRAM 流量，也没有 GPU busy、occupancy 等计数器，而且只有一个进程、少量窗口。这些数据只能支持“GPU 段占比小、参数扫描不敏感，暂不优先改写 shader”，不能说明已经达到硬件极限，也不能确定节省的上限。合并 #85–#89 后，8M warm 约 9.2 ms，GPU 段约占 20%。

此前判断“kernel 离带宽上限还很远”是错的：那是用整个 `completion_sync` 算出来的，而这段等待里大部分并不是 kernel 在执行。

后续改为：
1. 先减少窗口数：收紧全局聚合的 host workspace 上界，让 8M 在原有 cap 下也能开大窗口；
2. 再考虑跨窗口流水线（R4）。

## 8M / 256K warm 的分解

数据来自 main `7c4b694` 的单个诊断进程，Windowed、窗口 2、32 个批次 / 16 个窗口。

| 部分 | 时间 | 来源 |
|---|---:|---|
| GPU 执行（32 批 × partial + merge） | **1.6–2.4 ms** | Device profiling 的 `profile_device_window_ns` |
| 每个窗口等待 GPU（16 × 约 260 µs） | 约 4.2 ms，其中 GPU 执行约一半，其余是提交、调度、回调的往返延迟 | 诊断构建，对 `waitUntilSignaledValue` 计时 |
| 设备线程上的 memcpy（69 MB） | 约 1.8 ms（约 38 GB/s） | 诊断构建，`write` 计时 |
| 设备线程处理 64 次 launch | 约 1 ms（每次约 15 µs） | 诊断构建，`launch` 计时 |
| `write` 前的 flush 等待 | 约 0.2 ms | 诊断构建 |
| worker 侧的准备和编码 | `upload_submit` 约 1.9 ms，`prepare` 约 0.6 ms | Host profiling |

- worker 的 `completion_sync`（约 8–9 ms）基本等于设备线程上串行的复制、launch、等待和回读之和。
- Device profiling 会按批次切分边界，这里只用它报告的 GPU 时间，不用它的总耗时。

## kernel 参数扫描

Device profiling，每种设置 1 个进程，first + 2 warm。

| 每线程行数 | GPU 窗口时间（2 个 warm） | Off 总耗时（2 个 warm） |
|---:|---|---|
| 8（当前） | 1.85 / 1.73 ms | 13.28 / 13.66 ms |
| 16 | 1.75 / 2.28 ms | 14.02 / 12.73 ms |
| 32 | 1.95 / 2.52 ms | 13.84 / 13.34 ms |

GPU 时间对每线程行数不敏感。32 批的逻辑读取量约 67 MB，按 1.8 ms 折算约 37 GB/s，大约是 M1 理论带宽的一半多。这不是实测 DRAM 流量，不能说明已经接近带宽上限。SIMD-group 归约只能削减 6 轮 barrier 的树形归约，这部分本身不到 GPU 时间的一半，所以不实施。

## 限制

- 只是单进程诊断，不是筛选样本，不能作为性能结论。
- 诊断构建只加了计时打印（见 `diag-instrumentation.patch`），但计时本身也有开销。

## 证据

[sql-r3-attribution-2026-12-06/](sql-r3-attribution-2026-12-06/)：

- `evidence.tar.gz`：Host、Device 和 Off 的原始 CSV 与 stderr，以及诊断补丁；
- `binaries.json`：二进制与源码说明；
- `SHA256SUMS`。
