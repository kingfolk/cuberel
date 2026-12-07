# 现状分析与每批开销：状态平面分组分配、integer kernel id 驻留（2026-12-06）

## 一、B/C/D 叠加后与 CPU 的对比

- **问题**（采样前声明）：#85–#87 叠加后，五个场景下 Metal 与同一二进制中匹配的 DataFusion CPU plan 相比如何。
- **二进制**：msl-loops（#87）。
- **变体**：父版本为 `--parent-backend cpu`；候选为 Metal，`--aggregate-window-requests 16`。
- **配置**：256 MiB / 64 MiB caps；Windowed、MultiRow / Compact / Batched；profiling Off。
- **预算**：5 个 fixture × 3 对进程 × (first + 10 warm)，共 30 进程 / 330 样本，全部有效。每个场景开始前 1 分钟负载为 3.97–4.29。没有重试。
- **统计**：表中是 3 个进程 warm p50 的中位数（ms）；比值逐对计算后取中位数。

| 场景 | CPU | Metal | Metal / CPU | 范围 | Metal 区间更快且不重叠 | R2 报告（窗口 8） |
|---|---:|---:|---:|---:|:---:|---:|
| 1M / 256K | 3.392 | 2.151 | **0.634x** | 0.634–0.635x | 是 | 0.630x |
| 8M / 256K | 22.701 | 10.784 | **0.475x** | 0.474–0.486x | 是 | 0.571x |
| 1M / 64K | 3.461 | 3.419 | 1.001x | 0.983–1.001x | 否 | 1.023x |
| 1M / 256K，无 NULL | 2.027 | 2.084 | 1.020x | 0.988–1.042x | 否 | 0.950x |
| 64K projection | 0.545 | 1.063 | 1.950x | 1.905–2.080x | 否 | 2.276x |

Metal 的 first 为 64.6–204.7 ms，CPU 为 1.8–24.7 ms。

## 二、剩余时间花在哪里（Host 归因，每个场景 1 个进程，first + 2 warm）

| | prepare（SQL 规划） | execute | 其中主要部分 |
|---|---:|---:|---|
| 1M / 256K Metal | 0.85 ms | 1.33 ms | 完成同步 0.81 ms（4 批一个窗口）、上传 0.26 ms |
| 1M / 256K CPU | 0.85–0.91 ms | 2.50–2.64 ms | |
| 1M / 64K Metal | 0.86 ms | 2.46 ms | 提交 0.77 ms（每批约 48 µs，只有 2 次 launch）、完成同步 0.89 ms、预检 0.27 ms、准备 0.20 ms |
| 无 NULL Metal | 0.83 ms | 1.30 ms | 完成同步 0.79 ms |
| 无 NULL CPU | 0.88–0.94 ms | 1.16–1.39 ms | |

结论：

1. **SQL 规划两边相同**（约 0.85 ms），是 DataFusion 自身的固定成本，不是 cuberel 能省掉的部分。在 1M 场景里，它已经占 Metal 总耗时的 40%。
2. **设备线程是串行瓶颈**。CubeCL 的每次分配、上传、launch 都要在同一个设备线程上排队处理。用 `sample` 对 64K 进程采样，设备线程的工作中：
   - launch 处理约占 45%，其中过半是 cuberel 的开销：在设备线程上重新计算 integer kernel 的完整 id（包括表达式 identity）、对它做哈希、再释放；
   - 分配占约 28%：每批约 13 个状态平面，每个都要一次同步的 `empty`，而且排在窗口里之前的上传后面；
   - memcpy 约 20%。
3. **无 NULL 场景与 CPU 持平**：CPU 在没有 NULL 时快很多（execute 约 1.2 ms），Metal 主要被一次完成同步卡住，其中包括 GPU 往返和设备线程上的 memcpy。
4. **projection 仍慢约 2 倍**：一次 GPU 往返的固定延迟已经超过 CPU 的整个 execute（约 0.23 ms）。

## 三、本 PR 的两项改动

**E1：状态平面分组分配。**

- 每个 multi-row 整数请求的错误平面和各级状态字，在原生 CPU / Metal 上用一次 `empty_tensors` 分配到同一块 backing，每个平面按设备内存对齐。
- device 估算计入对齐填充，256K 下每请求为 2,176,512 B（原为 2,175,000 B）。`allocation_bytes` 按填充后的 backing 计；同一 backing 上有两个以上平面存活时，残留量按整块计。因此预算测试中“估算 = 分配 = 残留”的精确相等仍然成立。这一点最初就是被这些测试抓出来的。
- allocation 调用：8M 从 416 降到 64，1M / 64K 从 208 降到 32。

**E2：integer kernel id 驻留。**

- 完整 id 在提交请求的 worker 上构建一次，然后在进程级的表里精确映射为一个 `u64`，保留 kernel 类型、cube dim、地址类型和执行模式。设备线程只需克隆、哈希和释放这个小 id。
- 相同的完整 id 得到同一个序号，不同的不会相同；表是进程级的，所以共用同一个 client 的多个 executor 不会混淆。
- 也试过对 expression kernel 做同样的处理，但 projection 的首次查询稳定多出约 10 ms（第二次运行仍为 76–77 ms，对照只用 E1 / E2-integer 的二进制为 65–67 ms），warm 的结果又跨零，所以撤掉了。

64K 进程的采样对比：设备线程的忙碌采样从 721 降到 475，launch 处理从 326 降到 127，分配不再是热点。

测试：

- tile 扫描测试新增断言：每个请求的状态平面只用 1 次分配调用，分配字节等于估算的新增分配，残留量等于估算的 retained；
- `kernel_key` 单元测试：相同则相等，不同则不等，换成另一种 kernel 类型也不相等；
- `screen.py` 新增 `--parent-window-requests`，并有测试，CPU 父版本会被拒绝。

全部 release 测试通过（277 个），严格 Clippy 和 fmt 也通过。

## 四、筛选

- **默认窗口**（父版本 msl-loops，候选 kernel-key2；聚合路径的执行与 kernel-key 相同）：

| 场景 | 配对 p50 中位数 | 三对 |
|---|---:|---|
| 8M / 256K | −2.0% | −2.1 / −1.1 / −2.0% |
| 1M / 64K | −3.0% | −6.1 / +0.6 / −3.0%（跨零） |
| 64K projection（kernel-key2 含 expression 驻留，已撤） | −6.0% | −6.7 / −6.0 / +13.1%（跨零）；first 变慢 |

- **窗口 16**（父版本 msl-loops，候选 kernel-key，两边都用 `--aggregate-window-requests 16`）。每个场景 3 + 3 个进程 × (first + 10 warm)，开始前负载为 3.94 / 3.71：

| 场景 | 父版本 | 候选 | 配对 p50 中位数 | 范围 |
|---|---:|---:|---:|---:|
| 1M / 64K | 3.482 ms | 3.108 ms | **−11.6%** | −12.5…−6.8%，3/3 |
| 8M / 256K | 10.844 ms | 10.097 ms | **−7.4%** | −8.0…−5.6%，3/3 |

窗口越大，设备线程上排队的工作越多，每次分配和 launch 的等待也越长，所以收益在窗口 16 下更明显。参照第一部分的 CPU 数值（来自不同的进程，不能作为 CPU 胜出的结论），1M / 64K 大约到 0.9x，8M 大约到 0.44x。

## 五、下一步

| 候选 | 预期 | 说明 |
|---|---|---|
| 每批 prepare / 预检复用（`FusedPlan::prepare`、`estimate_pipeline_host` 每批各算一次，窗口路径算两次） | 64K 约 0.3–0.4 ms | 同一个流的计划只与 schema 和批大小有关，可以按行数缓存；需要证明估算不变 |
| OwnedKernel 在设备线程上的释放（采样约 23） | 小 | 让 worker 持有最后一个引用 |
| 无 NULL / 1M 的完成同步（memcpy 和往返） | 需要 runtime 改动 | 不改 CubeCL 的前提下，只能减少窗口数（已经是 1 个） |
| 扩展窗口默认化 | 大 | 需要先给并发流设计公平策略 |
| projection 的 GPU 往返 | 不能靠 cuberel 消除 | 0.3 ms 的固定延迟超过 CPU 的 execute |

## 限制

- 筛选级证据（3 对），不是 F7 验收。
- 窗口 16 是显式配置。
- 没有对 CubeCL 做任何改动。

## 证据

[sql-launch-overhead-2026-12-06/](sql-launch-overhead-2026-12-06/)：

- `evidence.tar.gz`：五场景 CPU 对比和全部筛选的原始 CSV、命令和 `run.json`，Host 归因 CSV，以及 `sample` 采样文本；
- 各次筛选的 `summary.json`；
- `binaries.json`；
- `SHA256SUMS`。
