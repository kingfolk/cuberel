# G23 — 跨查询复用不可变 Join build

G23 实现为可选的 `JoinBuildCache::new(max_host_bytes, max_device_bytes, max_entries)`，最多保留 1,024 个条目，通过 `with_join_build_cache` 接入。当前只考虑无状态的 CollectLeft 内连接、无 `JoinFilter`、build 键为普通列的计划。build 来源白名单为 MemorySource、同一 Engine 的 CubeExec、纯 Filter/Projection 与 Coalesce；任意 fetch 都是边界。缓存键表达式限 Column、Literal、Binary、InList，超出白名单的计划不缓存。

同一 adapter options 的克隆可跨查询命中；独立创建的 Engine 即使共享缓存也不命中。MemorySource 的投影通过投影后的 schema 与数组列序体现，不单独比较原始投影列表。缓存指纹关联 Engine 弱引用、schema、表达式、分区及批次顺序和源 `ArrayRef` 身份。源数组由缓存强 pin，保证键身份稳定并避免地址重用造成 ABA。缓存项仅持有这些源 pin、独立复制的 build Arrow 载荷和 `Arc<DeviceJoinTable>`；不保留 task、plan、stream lease 或 Engine 强引用。设备表中的 adaptive probe counters 是线程安全的性能统计，不包含可变的 join visited 状态。

Host、device 和条目数分别受 LRU 上限约束。插入前先检查额度并淘汰旧项，再复制独立载荷；单项超限则拒绝缓存，查询仍按正常路径执行；任一容量为 0 时不保留条目。缓存额度位于 `SharedResources` 之外；冷构建和命中查询仍按完整 table/payload 申请并准入。源 pin 可能延长调用方 Arrow owner 的生命周期。清空缓存会移除闲置项，不影响已经开始使用条目的读者。

## 验证与结果

完整库、SQL、join、selection、TPC-H、批处理大小/策略、生命周期与剖析回归共 278 项通过。CPU/Metal 专项覆盖跨任务命中、NULL/重复键、1/4 分区、改值与切片隔离、LRU、流进行中 clear、取消不发布、命中时 host/device 预算拒绝和 Engine 释放。独立 Rust 结果及 DataFusion oracle 对照通过。嵌套 List、NULL、带偏移切片和 StringView 载荷复制测试确认副本不再持有原缓冲区的资源租约。最初专项配置未放置设备 join、以及发现单批次 concat 保留原输出租约的失败日志均保留，修复后全量通过。

SF1、Metal、4 分区，父版为 G22 合并 4927b5e，双方开启 512 MiB InputCache，新版额外开启 128 MiB host/device build 缓存，最多 64 项。剖析关闭，按父/新/新/父/父/新交替，每版 3 个新进程，每进程 Q3 11 次，共 66 条。每次计时前分别预热 CPU 和适配器一次，计时包含 SQL 规划与 collect，结果核对在计时外。全部结果与同轮 DataFusion 一致。

| 查询/配置 | 父版中位 ms | G23 中位 ms | 父版/G23 约 P95 ms | 父版/G23 DataFusion ms |
|---|---:|---:|---|---|
| Q3，输入缓存均开启 | 31.8 | 30.0 | 39.5 / 34.8 | 19.2 / 21.9 |

汇总中位下降约 5.7%，但父版进程中位为 31.5/32.6/34.1、新版为 30.3/28.9/31.6，区间略有重叠；匹配 CPU 的时间也有漂移，因此未确认稳定收益，且仍慢于匹配 CPU。每组 n=33，P95 使用最近秩 ceil(0.95×n)。[全部 66 条样本](benchmarks/tpch-g23-build-cache.csv)保留，不因收益不明确而重复筛选。约每 1.5 秒检查负载，未发现 CPU 超过 5% 的并行 Rust 编译、测试或示例，不能保证设备独占。此处是预热后的 SQL 时间，不代表首次执行成本。

另一个新进程运行 Q3/Q7 的 Host 剖析，每条预热一次后记录一次，仅用于计数。Q3 的 customer build 命中，collect/table 计时均为 0，其他大 build 仍执行；该条后缓存占用 host 3,867,337 B、device 623,848 B、1 项。Q7 另有两个小 build 命中，该条后累计 host 4,085,322 B、device 641,656 B、3 项，无淘汰或拒绝。这些是缓存逻辑占用，额外计于共享限制之外；进程累计主机峰值预约分别 327,488,128 B 和 328,420,384 B，不是 RSS。

当前只接入 collect_build 的流式 build 路径，G9 的整条 row-id chain 直接构建设备表，不经过此缓存。包含其他 join、聚合或未知算子的 build 来源也不缓存。小维表复用只能去掉部分固定成本，不能消除 Q3/Q7 的主要探测扫描、请求拼接和最终收集开销。下一阶段 G24 处理有界、经过验证的 join 结果复用，并单列首次执行和命中代价。

合并前补齐零行 table 的 8 B 键 padding 与 4 B next 最小保留。CPU/Metal 生命周期两项再次通过，分别验证 19 B 共享设备额度在设备分配前拒绝、20 B 准确记账和释放；最终示例重新构建通过。66 条计时样本使用此前的 candidate；该修正不改变非空 build 的预留、请求或工作，未重跑 SF1 延迟。

临时原始日志、脚本、成功/失败测试及固定二进制保留在 /private/tmp/cuberel-g23。示例可用 TPCH_BUILD_CACHE_MIB 配置独立 host/device 缓存额度，默认关闭。数据与 metadata 为逻辑容量估算，不是对进程或后端分配器 RSS 的约束。
