# 全局聚合 host workspace 上界收紧（2026-12-06）

## 结论

全局聚合每个请求的 host workspace 估算从 **224 B/行** 降到 **24 B/行**（两个输入列，每列 12 B/行）。之前 8M 在 256 MiB host cap 下只能开到窗口 2，现在用 `--aggregate-window-requests 16` 可以开到 **16**。

8M / 256K 筛选结果：配对 p50 中位数 **−17.8%**（−21.2%…−16.3%），3 对全部改善。

- launch（64）和 allocation（416）计数不变；
- 读回调用从 16 降到 2；
- host 峰值从 186,673,944 B 降到 170,054,424 B；
- device 峰值为 34,800,000 B，低于 64 MiB cap。

默认窗口仍是 2。在默认窗口下，这次改动只降低了 host 的记账量，执行完全不变。

## 改动

`resources::aggregate_workspace(rows, inputs, outputs) = 4096 + 1024 × (inputs + outputs) + 12 × rows × inputs`，只用于全局聚合（PerBatch 和 Windowed）。projection 仍沿用原来的 `32 × rows × (inputs + outputs)`。

每个输入列在暂存时，adapter 最多分配三个按行计的平面，每个 4 B/行：

| 平面 | 何时分配 |
|---|---|
| validity 展开 | Dense 模式下，Arrow bitmap 展开为 u32 |
| dense flag 副本 | Dense 模式复制展开后的 flag；Compact 模式下 Dense 类 bitmap 最多也是 4 B/行，普通情况为 `rows / 8` |
| value 副本 | 只有 Arrow buffer 不能共享时才复制（R2 之后通常是共享的） |

- 每个平面按 16 字节向上取整。取整的余量、计划元数据和读回都已包含在每列、每输出的常数项里。
- 聚合输出与行数无关：每个 row / count / low / high 平面只读回一个 4 字节标量。
- 原公式按每个输出 32 B/行计，是给 projection 用的，对聚合过度保守。

新测试 `*_aggregate_workspace_bounds_staged_host_bytes`（CPU 和原生 Metal）用 encode / expand 的字节计数器核对这个上界，共享的 value 平面也按复制计。覆盖范围：

- Dense / Compact；
- Separate / Batched；
- 串行与并行编码（131,089 行）；
- 偏移切片和 NULL。

不共享时的 Dense 情况恰好达到 `12 × rows × inputs`。

契约文档见 [aggregate-window-contract.md](../aggregate-window-contract.md#global-aggregate-host-workspace-2026-12-06)。

## 筛选

- **问题**（采样前声明）：收紧上界后，8M / 256K 在 256 MiB / 64 MiB caps 下能否开到更大窗口，warm 耗时如何变化。
- **变体**：
  - 父版本是 main `7c4b694` 的二进制。它用默认窗口；即使给它 16，在原上界下 8M 也只能开到 2。
  - 候选是本分支，`--aggregate-window-requests 16`。
- **公共配置**：Windowed、MultiRow / Compact / Batched、profiling Off。
- **预算**：3 + 3 个新进程，各 first + 10 warm，共 66 样本，A/B 轮换。开始前 1 分钟负载为 3.95。
- **预热**：候选二进制先跑了 1 个预热进程，不计入样本。
- **有效性**：没有重试或剔除。

| | 父版本 | 候选（窗口 16） |
|---|---:|---:|
| warm p50（3 个进程） | 12.928 / 13.496 / 13.107 ms | 10.631 / 10.637 / 10.976 ms |
| warm p50 中位数 | 13.107 ms | **10.637 ms** |
| 配对变化 | | −17.8% / −21.2% / −16.3% |
| first | 155.0 / 130.0 / 129.6 ms | 137.0 / 131.1 / 132.6 ms |
| 实际窗口 | 2 | 16 |
| 读回调用 | 16 | 2 |
| host 峰值 | 186,673,944 B | 170,054,424 B |

32 个批次从 16 个窗口变成 2 个窗口，节省 14 次 GPU 往返，约 3.6 ms（[R3 归因](sql-r3-attribution.md)中每次约 260 µs），与实测的约 2.5 ms 量级一致。

## B 组其余项

| 项 | 处理 | 原因 |
|---|---|---|
| B1 Metal no-copy buffer | 不做 | `newBufferWithBytesNoCopy` 要求指针和长度都按页对齐，而 Arrow buffer 只有 64 字节对齐，切片后也不按页对齐。要做到，需要改 runtime 的所有权模型和分配方式。 |
| B2 跨窗口流水线（R4） | 暂缓 | 窗口 16 时，8M 只剩 2 个窗口，最多只能再省约 1 次往返，收益远小于其所有权和 drain 的复杂度。 |
| B4 扩展窗口改为默认 | 暂缓 | admission 在资源耗尽时**直接拒绝**，不会等待。如果默认开大窗口，一个流可能占满请求槽或 host headroom，让并发查询直接失败。需要先设计公平策略（例如给其他流预留余量）并补并发测试。 |

## 限制

- 筛选级证据（3 对），不是 F7 验收。
- 只测了 8M / 256K。1M / 256K 在原上界下已经能开到窗口 4（所有输入），不受影响。
- 候选用了显式的窗口 16，所以这个提升需要显式开启扩展窗口，默认配置下看不到。

## 证据

[sql-workspace-bound-2026-12-06/](sql-workspace-bound-2026-12-06/)：

- `evidence.tar.gz`：筛选的原始 CSV、stderr、命令和 `run.json`，以及预热进程的输出；
- `ws-bound-scale8m.summary.json`；
- `binaries.json`；
- `SHA256SUMS`。
