# R0：F6 后 Windowed 运行时归因（8M / 256K）

2026-12-06。机制归因，不是优化或 CPU 胜出研究；没有改动产品源码、策略或依赖。
承接 [下一阶段计划](../metal-performance-next-stage.md#4-第一工作包-r0下一步实际要做的事)。

## 结论

**当前 8M Windowed 查询受 host 侧串行往返支配，GPU 大部分时间空闲。**
在所选 warm 样本中，32 个有工作的 command buffer 的 GPU 区间并集只有 **1.69 ms**，
而 `sql_execute` 为 **21.2 / 20.5 ms**。每个工作 buffer 的 GPU 区间中位数约 **51 µs**，
从注册完成回调到回调触发的中位数约 **266 / 278 µs**。GPU 区间只是 command-buffer 执行墙钟，
不是 shader 忙碌时间；但把它当上界，GPU 执行也只占查询的一小部分。

每个两请求窗口（中位数约 1.25 ms）在单一 worker 线程上依次经过：

1. 编码请求 A、B：每个请求两次 1 MiB value 复制（Arrow → 对齐的 owned Bytes）和两次 validity 编码；
   每窗口约 **0.42–0.44 ms**，此时 GPU 没有工作。
2. runtime 写入 A：signal-only flush 后等待（约 10–20 µs），复制到 shared MTLBuffer，launch A 的两个 kernel。
3. runtime 写入 B：**flush 含 A kernel 的 encoder，并等待 A 完成**（`metal_write_wait`，每窗口中位数约
   **273 µs**），然后复制 B、launch B。
4. sync：flush B 并等待 B 完成（`client_sync_await`，约 **205–228 µs**）。
5. 批量读回：再提交一个 signal-only buffer 并等待（约 35 µs）。

所以每个窗口有 **两次** 完整 work 往返在关键路径上。第二次（写 B 等 A）不是为了读回 A 的结果，
而是锁定 CubeCL 的 create_tensors → write 会先 flush 并等待已排队的工作。
worker 在步骤 2–5 中阻塞，不会提前准备下一个窗口。

| 每查询累计，ms（sample 1 / 2） | 值 | 线程 |
|---|---:|---|
| 窗口编码 `window_submit` | 7.18 / 6.90 | worker |
| 　其中 value owned 复制（64 × 1 MiB） | 3.62 / 3.39 | worker |
| 　其中 validity 编码 | 1.93 / 1.92 | worker |
| 写入时等待已排队工作 `metal_write_wait` | 4.55 / 4.36 | runtime |
| 第二次复制到 MTLBuffer `metal_write_copy` | 2.10 / 1.97 | runtime |
| worker 等待 sync 完成 `client_sync_await` | 3.47 / 3.52 | worker |
| 读回 dispatch | 0.67 / 0.72 | worker |
| 有工作 buffer 的 GPU 区间并集 | 1.69 / 1.70 | GPU 时钟 |

各行属于不同线程或相互嵌套，**不能相加或从 Off 延迟中减去**，也不是可回收收益。
仅能说明：输入编码与两次往返都在单一串行关键路径上，GPU 区间远小于墙钟。

## 计数

每查询：17 个窗口调用（含 EOF），64 次 launch，16 次 sync，16 次读回（1152 B），
416 次 allocation，64 个 command buffer（32 个有工作 / 32 个 signal-only），64 次事件等待
（runtime 线程 48 次、worker 线程 16 次）。`has_null` 594 次、`input_describe` 66 次、
`pipeline_prepare` 66 次、`pipeline_estimate_host` 33 次，它们的累计耗时都低于 0.9 ms，
在本场景不是主要成本。Host journal 和 native 记录均没有丢弃或待完成事件。

## 协议与身份

- 场景：仅 `scale8m`（8M 行，256K session batch，20% NULL，阈值 50%，单分区），模式为
  MultiRow / Compact / Batched / Batched 读回 / Windowed，256 MiB host / 64 MiB device caps。
- 3 个进程 × (first + 2 warm) = 9 个样本：stock Off、stock Host、诊断 Host；顺序执行，没有重试或剔除。
  诊断进程是计划允许追加的一个 trace 进程。时间线预先选定 sample 1，同时保留 sample 0 和 2。
- Stock 二进制 SHA-256 `97638115…b95e`，即 F6 冻结可执行文件（源码 116d17f；产品 src/examples/tests/Cargo
  文件与 1b50bb1 相同）。诊断构建曾写入同一个 target 目录并覆盖 stock 二进制；
  之后用原命令从 1b50bb1 **bit-identical 重建**，再采样。见 [binaries.json](sql-post-f6-attribution-2026-12-06/binaries.json)。
- 诊断二进制 `69fc401a…11d6`：`scripts/post_f6_attribution/prepare.py` 对 1b50bb1 + CubeCL 5037c063
  打的补丁。补丁只增加 host 时钟 span 和既有完成回调的元数据，不增加 submit/read/sync。
- 三个进程的所有 9 个样本都通过了结果、模式、预算、host peak 和 plan（capture=0、timeline=false）校验。

Warm 端到端（ms）：stock Off 23.48 / 23.22，stock Host 22.17 / 22.77，诊断 Host 22.51 / 21.76。
两个 warm 样本不能给出稳定 p50 或诊断扰动量，也不支持任何 CPU 比较。

## 限制

- Host 与 GPU 时钟不对齐；`registered_ns`/`callback_ns` 是 host 时钟，GPU start/end 只用作时长。
- 回调延迟包含提交、调度、GPU 执行、完成通知与线程唤醒，没有拆分；也没有功耗状态/频率记录。
- 没有硬件 busy、带宽或寄存器溢出计数。
- 只观察了 8M；1M 使用相同窗口结构（4 个窗口），但未在本轮测量。

## 证据

[evidence.tar.gz](sql-post-f6-attribution-2026-12-06/evidence.tar.gz) 包含原始 stdout/stderr/命令/退出码、
`runtime.jsonl`、`runtime.native.jsonl`、补丁、构建日志和运行计划。
[summary.json](sql-post-f6-attribution-2026-12-06/summary.json) 由
`python3 scripts/post_f6_attribution/summarize.py <run> --out <summary.json>` 生成；其他文件见 SHA256SUMS。
