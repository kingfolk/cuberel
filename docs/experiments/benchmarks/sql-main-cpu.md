# 合并 #84–#89 后的 Metal / CPU 对比与下一阶段计划（2026-12-07）

## 一、五场景对比（main `c45c931`）

- **问题**（采样前声明）：合并 #84–#89 后，在五个 F6 fixture 上，Metal（显式窗口 16）与同一二进制中匹配的 DataFusion CPU plan 相比如何。
- **二进制**：main `c45c931`，与 #89 分支源码相同，二进制 SHA-256 也相同。
- **配置**：
  - 父版本为 `--parent-backend cpu`；
  - 候选为 Metal：MultiRow / Compact / Batched / Windowed，`--aggregate-window-requests 16`，profiling Off；
  - caps 为 256 MiB host / 64 MiB device。
- **预算**：5 个 fixture × 3 对进程 × (first + 10 warm)，共 30 进程 / 330 样本，全部有效。各场景开始前 1 分钟负载为 4.23–4.73。没有重试或剔除。
- **统计**：表中为 3 个进程 warm p50 的中位数（ms）；比值逐对计算后取中位数。

| 场景 | CPU | Metal | Metal / CPU | 三对范围 | Metal 区间更快且不重叠 | #87 时 |
|---|---:|---:|---:|---:|:---:|---:|
| 8M / 256K | 22.661 | 9.202 | **0.406x** | 0.405–0.407x | 是 | 0.475x |
| 1M / 256K | 3.370 | 2.059 | **0.608x** | 0.598–0.611x | 是 | 0.634x |
| 1M / 64K | 3.411 | 2.640 | **0.768x** | 0.731–0.801x | 是 | 1.001x |
| 1M / 256K，无 NULL | 2.033 | 1.990 | 0.979x | 0.973–0.992x | 是 | 1.020x |
| 64K projection | 0.546 | 1.086 | 1.989x | 1.949–1.993x | 否 | 1.950x |

- Metal 的 first 为 64.7–316.1 ms。316 ms 是构建后的第一个进程，照实保留。CPU 的 first 为 1.8–24.1 ms。
- 这是筛选级的同二进制对比，不是 F7 验收。[F7](sql-f7-acceptance.md) 通过的是更早冻结的 `455798b`，用的是默认窗口 2；表中的数字依赖显式窗口 16 和一组非默认模式。

## 二、projection 规模诊断（单进程，各 first + 4 warm）

- **问题**：projection 在更大的输入上是否会转为 Metal 更快？
- **方法**：同一二进制，CPU 与 Metal 各 1 个进程；1M 和 8M 用 256K 批，64K 用单批。只是诊断，不是筛选样本。

| 行数 | CPU 总耗时（warm） | Metal 总耗时（warm） |
|---:|---:|---:|
| 64K | 0.64–0.73 ms | 1.10–1.85 ms |
| 1M | 3.96–4.41 ms | 7.32–8.40 ms |
| 8M | 27.1–31.0 ms | 48.6–56.2 ms |

三个规模下 CPU 都快约 1.7–2 倍。projection 输出与行数成正比，要上传输入、读回同样多的数据，还要导出 Arrow。CPU 版本本身受内存带宽限制，GPU 在这里没有计算优势。

## 三、仍然成立与需要修正的判断

1. **CPU 胜出目标已有充分证据**：较早冻结的候选通过了完整 F7，后续优化扩大了优势，但当前 main 没有重新做 F7。
2. **原来的主要问题已实质解决**，具体包括：
   - 窗口内先上传再 launch；
   - 共享 Arrow values；
   - 更大的窗口；
   - 分组分配；
   - 单次 prepare 和 kernel id 缓存。

   **还没解决的是**：host 到 Metal buffer 的复制仍在设备线程上，no-copy 受页对齐限制做不了；大窗口仍是可选项。
3. **剩余重点在设备线程、完成边界和首次查询**。`completion_sync` 是混合区间。8M first 约 90–96 ms，warm 约 9 ms。
4. **“kernel 已接近带宽极限”证据不足**，[R3 报告](sql-r3-attribution.md)已修正措辞。

## 四、下一阶段（G）

问题不在单个 kernel，而在已验证的快路径还不能被实际查询放心地采用：

- 整条快路径（MultiRow / Compact / Batched / Windowed）都是可选项；
- 大窗口缺少并发公平性，资源耗尽时 admission 会**直接拒绝**；
- 行输出的 fragment（filter / projection）在所有测量规模下都比 CPU 慢。

| 项 | 内容 | 验证 |
|---|---|---|
| G1 公平的窗口增长 | 窗口超过 2 个请求时，为其他活跃流各保留一个基本窗口（2 个请求），再为一个新来的流保留一个，按本流最大请求的 host / device 估算。这样一个流开大窗口时，不会让同时运行或随后到来的查询被拒绝。 | 并发测试：一个大窗口流运行时，另一个流可以正常完成；保留量的单元测试；单流筛选 |
| G2 行输出 fragment 的放置 | 新选项 `with_row_fragment_placement(Placement::Cpu)`：filter / projection 这类按行输出的 fragment 留在 CPU，聚合仍放到设备上。放置报告标为策略选择，`RequireCandidates` 不把它当作失败。 | 放置测试，CPU 结果一致；projection 场景与 CPU 持平 |
| G3 吞吐预设 | `AdapterOptions::throughput(executor)`，一次设好已验证的配置：MultiRow / Compact / Batched 输入（只在 CPU 和原生 Metal 上）/ Batched 读回 / Windowed / 窗口 16 / 行输出 fragment 留在 CPU。不改变 crate 的全局默认：Batched 上传只在 CPU 和原生 Metal 上验证过，改全局默认会影响直接调用 API 的用户。 | 五场景同二进制 CPU 对比（预设 vs CPU） |

暂不做的项：

- **设备线程上的复制和 launch、GPU 往返**：需要改 CubeCL runtime，按要求不做。
- **首次查询**：预编译在 harness 中测不出收益（[D 组记录](sql-runtime-loops.md)），持久化缓存要写用户目录并改 CubeCL。
- **shader 改写**：GPU 段约占 8M warm 的 20%，没有 DRAM 计数器之前不排在前面。

## 证据

[sql-main-cpu-2026-12-07/](sql-main-cpu-2026-12-07/)：

- `evidence.tar.gz`：五场景的原始 CSV、stderr、命令、`run.json`、运行脚本和日志；
- `projection-size.tar.gz`：projection 规模诊断的原始输出；
- 各场景的 `summary.json`；
- `binaries.json`；
- `SHA256SUMS`。
