# Metal 输入零拷贝可行性评估（2026-12-08）

> 写于 2026-12-08，2026-12-29 才提交。正文和数据没有改，只改了链接。读的时候请对照另外两份报告：
>
> - [端到端实测](sql-cubecl-zero-copy.md)（8M，P = 8）：逐批包装比复制慢约 8%（11.26 对 10.47 ms），这里估算的是持平；加上跨查询缓存快约 21%（8.25 ms），这里估算的是约 15%。
> - 跨查询复用已经在 cuberel 里做成了[输入缓存](sql-input-cache.md)，没有改 CubeCL。
>
> 要重新编译探针，把 `probe/` 复制到仓库外，再放入提交 `c1c6d00` 的 `Cargo.lock`。

## 结论

- **技术上可行。** `newBufferWithBytesNoCopy` 可以直接包住 Arrow 的 value 内存，GPU 读到的数据正确。F6 fixture 的 3 行偏移切片、页内任意偏移都没问题。Arrow 内存的生命周期可以交给 Metal 管理：deallocator block 持有 Arrow owner，command buffer 默认会 retain 它引用的 buffer，所以 GPU 读完之前 Arrow 内存不会被释放（已实测）。
- **但它不是免费的。** 新包住的页在第一次被 GPU 使用时要做一次映射，耗时随大小线性增长。按低负载下的中位数，约 0.27 µs / 16 KiB 页，大致是 memcpy 成本的 1/2 到 1/3。只有当单个 plane 在 4 MiB 以上时才有可测的收益。
- **对当前场景收益很小。** 主场景每批 256K 行，每个 i32 plane 为 1 MiB。在这个大小上，memcpy 本身只要约 24 µs，而包装（约 6.5 µs）加上 64 页的映射（约 17 µs）几乎同样多，逐批零拷贝和今天的路径差距落在往返噪声内。8M / 256K 的 runtime 复制总共约 2 ms（[next-stage §R2](../metal-performance-next-stage.md)）。逐批零拷贝基本省不下来；按父 buffer 每次查询包一次，估计能省约 1 ms（12.9 ms 的约 7%）；只有跨查询缓存包装结果才能省掉约 2 ms（约 15%）。但跨查询缓存成立的前提是 MemTable 每次查询都复用同一块内存，本质上就是 host 端常驻，从 Parquet 扫描得到的新 batch 享受不到。
- **对 64K projection（仍慢 2.3 倍）和首次查询（慢 110–150 ms）没有帮助**，这两处的差距来自同步、launch 和初始化，与上传无关。
- **建议：现在不实现通用的逐批零拷贝。** 如果要做，应作为显式 opt-in 的“不可变 Arrow buffer 常驻”功能来做（见“如果要做”），并在报告中写明它依赖内存复用。下一阶段的重点仍应是计算更密集的算子。

这是一次可行性探针测量（独立程序，Apple M1，3 次低负载运行），不是 SQL 端到端的筛选或验收。

## 当前路径

Arrow value buffer 上传到 Metal 要经过：

1. cuberel 的 `Batch::value_bytes`（[src/input.rs](../../../src/input.rs)）。范围吻合时用 `Bytes::from_shared` 包住 Arrow `Buffer`，不复制（R2）。
2. CubeCL `client.create` → `initialize_memory` 从内存池预留一块 `newBufferWithLength(StorageModeShared)` 的 MTLBuffer。
3. `MetalServer::write`：先 flush 并同步等待当前 stream，再用 `write_pitched` 把数据 `copy_nonoverlapping` 到 MTLBuffer。**这一次 memcpy 就是剩下的那次复制。**

validity：Dense 模式在 host 端生成每行一个 u32 的 plane；Compact 模式在 host 端打包 bitmap，有 bit 偏移时还要移位。这两种都是 host 生成的新数据，零拷贝只能覆盖 value plane。只有 Compact 模式且 bit 偏移为 0 时，bitmap 也能被包住。

## 测量

探针程序在 [zero-copy-feasibility-2026-12-08/probe/](zero-copy-feasibility-2026-12-08/probe/)，使用与项目相同版本的 `objc2-metal 0.3.2` 和 `arrow-buffer 59.2.0`。环境为 Apple M1、16 GiB、macOS 15.5、16 KiB 页。正式数据在 1 分钟负载降到 6 以下后连续跑 3 次。另有一次高负载（约 50）下的运行，只作参考。

### A. Arrow 分配的对齐

每种大小分配 40 次，统计地址按 16 KiB 页对齐的比例：

| 大小 | `MutableBuffer` | `Int32Array::from(Vec)` |
|---|---:|---:|
| 4 KiB | 0–4 / 40 | 0–3 / 40 |
| 64 KiB – 32 MiB | 40 / 40 | 40 / 40 |

macOS 的 malloc 对 64 KiB 以上的分配会返回页对齐地址。但切片（例如 fixture 的 `slice(3)`）的地址仍有页内偏移，所以实现上必须统一按页向外取整，再用 binding 偏移定位数据。

### B. NoCopy 的约束

以下情况全部包装成功，且 GPU blit 读回的数据与源一致：页对齐 + 整页长度；非整页长度；12 字节；页内偏移 64 和 12；Arrow 64 KiB / 1 MiB / 4 MiB buffer 及其 `slice(12)`，按页取整后用偏移读取。

本机（macOS 15.5）的 Metal 实际上也接受非页对齐的指针，但 Apple 文档要求页对齐。所以设计上采用“按页取整 + binding 偏移”，不依赖这一未写入文档的行为。CubeCL 的 `Handle::offset_start` 已经支持 binding 偏移，cuberel 的 kernel 都是标量读取，4 字节对齐的偏移足够。

### C. 生命周期

包装时让 deallocator 计数：释放我们自己持有的 MTLBuffer 后，GPU 仍在执行时计数为 0；`waitUntilCompleted` 之后计数为 1。可见 command buffer 会持有 buffer 直到完成，Arrow owner 放在 deallocator block 里就能保证 GPU 读完之前内存有效。3 次运行结果一致。

### D. 每批成本（每次迭代都使用新的生产者内存）

中位数（µs），每格取 3 次运行中位数的中位数：

| plane 大小 | memcpy | memcpy + GPU 读 | 包装 | 包装 + GPU 读 | 已包装复用 + GPU 读 | 空往返基线 |
|---|---:|---:|---:|---:|---:|---:|
| 64 KiB | 1.5 | 206.7 | 6.8 | 201.2 | 213.5 | 201.3 |
| 256 KiB | 7.9 | 232.4 | 6.4 | 215.0 | 249.0 | 224.3 |
| 1 MiB | 24.3 | 213.0 | 6.5 | 195.8 | 220.8 | 201.8 |
| 4 MiB | 107.0 | 347.9 | 7.4 | 227.9 | 214.0 | 215.8 |
| 8 MiB | 257.7 | 494.2 | 8.8 | 314.7 | 196.2 | 200.6 |
| 32 MiB | 1518.0 | 1659.9 | 13.7 | 756.3 | 228.3 | 179.6 |

- “GPU 读”是一次 4 字节 blit 加上等待，用来触发第一次 GPU 使用时的映射。“空往返基线”是同样的 blit 读一个已常驻的 buffer。往返本身约 200 µs，噪声为几十 µs。
- 逐次配对的差值（memcpy + GPU 读 − 包装 + GPU 读），3 次运行：64 KiB 为 5 / 6 / 13，256 KiB 为 −1 / 17 / 24，1 MiB 为 9 / 17 / 42，4 MiB 为 65 / 120 / 206，8 MiB 为 180 / 218 / 268，32 MiB 为 894 / 935 / 936。
- 创建 NoCopy 对象本身只要 6–14 µs，成本主要在第一次 GPU 使用时：32 MiB 比基线多约 580 µs，即约 0.27 µs / 页。memcpy 32 MiB 新页约 1.1–1.5 ms。
- 已包装的 buffer 再次使用，与基线没有差别。

### E. 重复包装与 GPU 读带宽

| 大小 | 第 1 次包装 + 读 | 第 2 次 | 第 3 次 | 全量 blit：池内 buffer | 全量 blit：包装 buffer |
|---|---:|---:|---:|---:|---:|
| 1 MiB | 196.9 | 195.1 | 198.2 | 225.0 | 231.4 |
| 8 MiB | 310.8 | 272.3 | 297.8 | 543.2 | 514.4 |
| 32 MiB | 805.4 | 687.5 | 761.4 | 1357.8 | 1363.9 |

- 同一块内存释放后再次包装，仍要重新映射（32 MiB 仍比基线多约 500 µs）。所以不保留 MTLBuffer 就省不掉映射成本。
- GPU 从包装 buffer 和池内 buffer 读取的带宽相同，包装内存没有访问上的惩罚。

## 换算到 SQL 场景

F6 fixture 中每列是一个 `rows + 3` 行的父 buffer，所有 batch 都是它的切片，而且 MemTable 在 warm 查询之间复用同一块内存（[sql_acceptance.rs](../../../examples/support/sql_acceptance.rs)）。

| 方案 | 8M / 256K（每批 2 个 1 MiB value plane，共 64 个） | 适用范围 |
|---|---|---|
| 今天的 memcpy | 约 2 ms（runtime 复制） | 所有输入 |
| 逐批包装 | 每 plane 最多省 memcpy − 包装 ≈ 18 µs，再扣掉约 17 µs 映射，约为 0；即使映射为零，上限也只有 64 × 18 µs ≈ 1.1 ms | 所有输入 |
| 每次查询按父 buffer 包一次（2 × 32 MiB） | 约 2 × (14 + 580) µs ≈ 1.2 ms，比 memcpy 约省 0.8–1 ms | 需要同一查询内的切片共享父 buffer |
| 跨查询缓存包装结果 | 约 0 | 仅限复用同一块内存的不可变表（MemTable / 缓存） |

1M / 256K 只有 4 批，runtime 复制约 0.2 ms；64K 批次的 plane 只有 256 KiB。这两个场景都没有可测的收益。

## 如果要做

需要的改动，以及对应的风险：

- **CubeCL fork（`kingfolk/cubecl`）。**
  - `cubecl-runtime`：client 增加一个导入只读 host 内存的 API（例如 `import_host(Bytes) -> Handle`），`Server` trait 增加对应方法，默认实现退回 `initialize_memory` + `write`，CPU / CUDA / HIP 行为不变。
  - `cubecl-server`：内存管理增加一个“导入”池，类似 `DirectPool`：每个导入对应一个独立 storage，不按大小复用，handle 释放即 dealloc，不计入设备池的统计。导入的 handle 必须标记为只读，launch 的 write scope 遇到把它作为输出的情况要报错。graph capture 记录的是原始指针，第一版应禁止导入的 buffer 进入 capture。
  - `cubecl-metal`：storage 支持注册外部 MTLBuffer。按页向外取整后调用 `newBufferWithBytesNoCopy`，deallocator block 持有 `Bytes` owner，返回带 `offset_start` 的 handle。导入不需要 `write` 前的 flush / wait。
- **cuberel。**
  - 在 `value_bytes` 已能共享的路径上，当 plane ≥ 阈值（实测 ≥ 4 MiB）时改走导入；或者按父 buffer 去重，每次查询只导入一次。
  - 预算：导入的字节不占设备池，但会锁住 host 内存；当前 host cap 已经按父 buffer 计入，需要确认不会重复计算或漏算。
  - 测试：生命周期（drop 早于 GPU 完成）、偏移切片、非页对齐、只读保护、故障与 taint 路径、CPU 后端退回复制。
- **跨查询缓存（可选，显式 opt-in）。** 以 Arrow buffer 的身份（地址 + 长度 + owner）为键缓存 MTLBuffer，并设 LRU 和字节上限。缓存会延长 Arrow 内存寿命并占用 wired 内存，所以必须有上限并单独报告。基准对比时要写明开启了缓存，并说明收益依赖内存复用。

工作量估计为一个 fork PR 加一个 cuberel PR。按上表，在当前场景下预期的端到端收益约为 0–7%；开启跨查询缓存时约 15%。

## 限制

- 只测了 Apple M1。M3 / M4 的映射成本可能不同，结论在其他芯片上需要复测。
- 探针用 blit 触发 GPU 使用，没有测真实 kernel；SQL 端到端的收益仍需按筛选协议测量。
- 每格是 3 次运行，往返噪声为几十 µs，所以 1 MiB 以下的差值不能解读为收益或回退。

## 证据

[zero-copy-feasibility-2026-12-08/](zero-copy-feasibility-2026-12-08/)：`probe/`（源码与 manifest，用项目的 `Cargo.lock` 离线构建）、`runs-low-load.txt`（3 次低负载运行）、`run-high-load.txt`（高负载参考运行）、`host.txt`、`SHA256SUMS`。
