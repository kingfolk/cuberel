# TPC-H G19 半连接下推边界

G19 修正半连接键集合的推导与下推映射。对小侧 `FilterExec`，`small()` 在过滤后的投影域计算键；`push()` 将投影中的列索引映射回原节点，使下推谓词引用正确列。

规则在所有节点遇到 fetch 时停止，也不跨越带 fetch 的 join。无 fetch 的普通内连接仍可按列血缘传递精确键集合。

新增测试覆盖 1/4 分区、CPU/Metal 上 SQL 查询的独立结果计数，以及 Filter、CoalescePartitions、HashJoin 的 fetch 屏障。完整库、SQL、生命周期、批处理、剖析及全部 TPC-H 回归共 243 项通过。最终补充的 HashJoin fetch 断言专项测试通过。

SF1 Q7 的 1/4 分区结果与 DataFusion 一致，设备累计输入行数均保持 9,359,372。原错误三表 SQL 在 Metal 四分区下恢复正确结果。这里只确认修复后的结果与路径，不作新的性能主张。复查同时有构建运行，计时不作为性能验收数据。

G20–G28 的状态见 [后续路线](tpch-g19-g28-plan.md)。
