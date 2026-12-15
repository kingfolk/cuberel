# G38 保留原生整数分组 DISTINCT

Q16 的 COUNT(DISTINCT ps_suppkey) 被 DataFusion 55.2 的 SingleDistinctToGroupBy 展开为两层分组，内层按两个字符串键、尺寸和供应商编号去重，产生约 119 万行。6 次诊断中的部分内层 FinalPartitioned 聚合耗时超过两秒；调用栈同时显示 GroupValuesColumn、字节视图分组和哈希扩容。此证据定位了需要避免的执行路径，未证明上游存在通用正确性缺陷。

吞吐预设现在保留单个内置 COUNT(DISTINCT Int32/Int64)，要求普通非空 GROUP BY 至少有一个 UTF8-family 键、单个 DISTINCT 参数、没有 FILTER/ORDER BY/null 修饰或 grouping sets。复用 DataFusion 原生分组 DISTINCT，实现、NULL、溢出和内存管理均由原生算子承担。其他形状继续委托原 SingleDistinctToGroupBy 规则。调用者的规则顺序和其余自定义规则保留，主动移除原规则时也不会重新添加。

基本选项及 planning_only 默认关闭该策略。吞吐预设启用，可用 with_native_grouped_distinct(false) 关闭。该策略改变逻辑计划，按结构校准的成本数据应使用相同规划设置重新准备。

Apple M1 16 GB Metal，SF10 Q16 单题同源 IPC，4 分区，compact=1，输入/build/result/device 为 512/128/256/1024 MiB，profiling 关闭。父版本 G37 与候选按 ABBAAB 启动，每版三个新进程，每个首次一次加十次重复。[全部 66 次记录](benchmarks/tpch-g38-q16.csv) 均通过同轮 DataFusion 且与 G28 的全部行逐字节相同。与输入导出重叠的首个中断进程未纳入正式数据。

| 版本 | 首次中位 ms | 重复中位 ms | 重复 P95 ms | 同轮 DF 重复 ms |
| --- | ---: | ---: | ---: | ---: |
| G37 | 2302.81 | 954.69 | 2655.15 | 761.02 |
| G38 | 345.56 | 38.81 | 39.92 | 1058.30 |

候选重复中位数约 38.81 ms，达到 130 ms 以内目标，三个新进程均稳定。纯 DataFusion 对照仍使用原逻辑规则，波动依然存在。父版本全部慢样本保留。两版重复都命中原连接输入缓存，主要收益来自减少宽键去重分组，而非增加缓存配额或缓存最终答案。

262 项回归通过，包括 190 项库、2 项 DISTINCT（每项含多种控制查询）、14 项分组、2 项查询成本、10 项结果缓存、44 项 TPC-H。控制覆盖重复值、NULL、全 NULL 组、Unicode、Int32/Int64 极值、多分区、非目标查询、选项关闭及用户优化规则列表。结果检查与计划形状检查分开。
