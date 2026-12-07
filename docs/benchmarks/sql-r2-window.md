# F7 之后的一批优化：idle flush、R2 共享上传、扩展窗口（2026-12-06）

## 结论

F7 之后连续做了三项优化，每项都按 §6 的单项筛选预算对紧邻的父版本测量（3 + 3 个新进程，各 first + 10 warm，profiling Off，A/B 轮换）。随后做了一次声明过的五场景同二进制 CPU 对比。

| 项 | 改动 | 筛选场景 | 配对 p50 中位数 | 范围（3 对） |
|---|---|---|---:|---:|
| #81 idle flush | CubeCL fork `8e7833e`：没有打开的 encoder、也没有未 signal 的提交时，flush 直接返回上一次 signal，不再提交空的 signal-only command buffer 并等待 | 8M / 256K | −7.7% | −9.0%…−5.2% |
| R2 | Arrow value buffer 以共享 `Bytes` 上传（不再复制到 host 中转），偏移切片的 bitmap 每 32 行用一次 u64 读取完成移位 | 8M / 256K | **−22.2%** | −22.8%…−21.6% |
| 扩展窗口（显式 opt-in） | `--aggregate-window-requests 8`：剩余资源足够时，一个 Windowed 完成可保留 2 个以上请求 | 1M / 64K | **−33.1%** | −37.4%…−31.9% |
| 扩展窗口（显式 opt-in） | 同上 | 1M / 256K | −5.9% | −6.5%…−5.2% |

9 对配对进程全部改善。每项的 launch、allocation 和上传计数都不变；扩展窗口只减少读回调用（64K：8 → 2；1M / 256K：2 → 1），并按预期提高 host 峰值（仍在 256 MiB cap 内）。

**同二进制 CPU 对比（筛选级，不是 F7 验收）。** 两个主场景的 Metal / CPU 比值从 F7 的 0.871x / 0.793x 降到 **0.63x / 0.57x**，每对都满足原门槛的两项检查。1M / 64K 从 2.0x 降到约 1.0x，no-null 从 1.28x 降到 0.95x。64K projection 仍慢 2.27x，首次查询仍比 CPU 慢约 110–150 ms。

## 五场景 CPU 对比

- **问题**（采样前声明）：在 R2 和扩展窗口(8) 之后，Metal 与同一二进制里匹配的 DataFusion CPU plan 相比如何。
- **变体**：父版本是 window 二进制加 `--parent-backend cpu`；候选是同一二进制加 `--aggregate-window-requests 8`（Windowed，MultiRow / Compact / Batched，256 MiB host / 64 MiB device caps）。
- **预算**：5 个 fixture × 3 对进程 × (first + 10 warm)，共 30 进程 / 330 样本，全部有效。每个场景开始前 1 分钟负载都低于 5（2.2–2.4）。没有重试或剔除。
- **统计**：表中是 3 个进程 warm p50 的中位数（ms）。比值逐对计算后取中位数。

| 场景 | CPU | Metal（窗口 8） | 实际窗口 | Metal / CPU（中位数） | 范围 | 每对 ≤ 0.90 | 区间不重叠且更快 | F7 时的 Metal / CPU |
|---|---:|---:|---:|---:|---:|:---:|:---:|---:|
| **1M / 256K**（主） | 3.674 | 2.314 | 4 | **0.630x** | 0.602–0.641x | 是 | 是 | 0.871x |
| **8M / 256K**（主） | 22.618 | 12.909 | 2 | **0.571x** | 0.556–0.589x | 是 | 是 | 0.793x |
| 1M / 64K | 3.395 | 3.461 | 8 | 1.023x | 0.986–1.031x | 否 | 否 | 2.002x |
| 1M / 256K, no NULL | 2.373 | 2.240 | 4 | 0.950x | 0.943–0.973x | 否 | 是 | 1.280x |
| 64K projection | 0.546 | 1.242 | 1 | 2.276x | 2.252–2.276x | 否 | 否 | 2.883x |

- 8M 的窗口保持为 2，和预测一致：8M fixture 的父 column buffer 在每个窗口按一次完整计入 host，256 MiB cap 只够两个请求。8M 的提升来自 #81 和 R2，与扩展窗口无关。
- 1M / 256K 只有 4 个批次，所以窗口 4 就是全部输入。
- projection 不走聚合窗口，它从 F7 的 1.569 ms 降到 1.242 ms，来自 R2 和 #81。

**first 样本。** Metal 首个样本为 111–159 ms（其中约 60 ms 是 runtime 初始化），CPU 为 1.8–24.5 ms，首次查询的差距没有缩小。#81 自身筛选时候选 first 为 178–199 ms，父版本为 131–162 ms。但下一轮筛选中，同一 idle-skip 二进制作为父版本，first 为 130–260 ms，其中两个进程是 130–131 ms。之后的 first 在 112–186 ms 之间波动。first 的单样本方差很大，筛选协议也不是为 first 设计的，所以不把这次差异判定为 #81 的回退，也不判定它已经消失。

## 机制

- **#81 idle flush。** 窗口内“先上传、后 launch”之后，每次 `write` 之前的 flush 都没有待提交的工作。旧逻辑仍然提交一个空的 signal-only command buffer，并同步等待 GPU 往返。fork 记录自上次 signal 以来是否有未 signal 的提交（`finish`、`wait_async`、`relocate` 会置位），两者都没有时直接复用上一次 signal 的 event，sticky fault 照常上报。
- **R2 共享上传。** 当 Arrow value buffer 的范围恰好等于列数据的范围时，用 `cubecl_common::bytes::Bytes::from_shared` 包装同一个 `arrow_buffer::Buffer`，不再复制到中转缓冲。Metal 的 `write_pitched` 和 CPU 的 `copy_from_slice` 都是纯字节复制，对齐不影响正确性，所以对 F6 fixture 的 3 行偏移切片也生效。之前的 R2a 筛选中零拷贝从未生效，原因就是那一版要求 16 字节对齐。所有权不一致或范围不符时仍回退为复制，有测试覆盖。
- **R2 bitmap。** fixture 的 validity bitmap 偏移为 `offset % 8 = 3`，需要移位。小端主机上每 32 行做一次未对齐的 u64 读取再右移，尾部仍走原逐位循环。
- **扩展窗口。** 契约见 [aggregate-window-contract.md](../aggregate-window-contract.md#extended-window-explicit-opt-in-2026-12-06)。只有共享资源还够再放一个最大请求时，才轮询下一个子批次：host 按本流最大请求计，device 按窗口内每个请求都取最大估算计，还要有一个空闲请求槽。每个批次仍在保留前被 admission，所有保留请求同时计入，cap 不放大，没有回退或重放。默认值仍为 2，此时所有计数与之前完全相同。

## 验证

- 窗口分支（包含 R2）：fmt、严格 Clippy 和 release 全特性测试通过，265 通过 / 0 失败。新增测试包括：
  - 扩展窗口的 CPU 与原生 Metal 用例：默认值、窗口 4、请求上限 3、host cap 恰好为窗口 2 峰值时不增长，以及溢出错误先于后续子流错误；
  - CLI 参数边界（2..=16，拒绝重复参数）；
  - `screen.py` 的候选参数测试。
- R2：新增测试覆盖偏移切片共享（指针相等）和所有权不一致时的复制。bitmap 移位快路径由既有的 `src/compact_arrow_tests.rs` 覆盖：bit 偏移 3 / 29、0–257 行，CPU 与 Metal，使用独立 oracle。
- CubeCL fork：3 个单元测试（idle flush 复用 signal、未 signal 提交强制新 signal、idle flush 仍报告 fault）。cubecl-metal 有 4 个失败，它们在 baseline `5037c06` 上同样失败，已在 #81 记录。

## 限制

- 这是筛选级证据（每场景 3 对），不是 F7 那样的 5 对 × 30 warm 验收；F7 的冻结结论不变。若要把 0.63x / 0.57x 作为验收结论，需要按 F7 协议重新冻结并测量。
- 扩展窗口是显式配置，默认仍为 2。比较时必须写明窗口大小和 caps。它用更高的 host 峰值换取更少的同步：1M / 256K 从 126 MB 升到 244 MB，仍低于 256 MiB cap。
- 1M / 64K 和 no-null 现在与 CPU 大致持平，projection 仍慢 2.3 倍。首次查询的差距没有改善。

## 证据

[sql-r2-window-2026-12-06/](sql-r2-window-2026-12-06/)：

- `evidence.tar.gz`：每次筛选的原始 stdout/stderr CSV、命令和 `run.json`，以及 first 诊断 CSV；
- 每次筛选的 `summary.json` 副本；
- `binaries.json`：二进制 SHA-256 与源码 revision；
- `SHA256SUMS`。
