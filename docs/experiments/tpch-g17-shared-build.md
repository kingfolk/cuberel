# G17 — 同任务重叠执行的不可变构建共享

流式 CollectLeft inner join 可以在同一任务内复用另一个节点仍在使用的相同构建。每个引擎维护最多 64 个弱引用条目，不保持空闲构建或源快照的强引用。候选必须有相同的任务和引擎对象、构建键表达式和输出 schema，构建输入必须可追溯至不可变内存扫描。普通过滤片段要求物理表达式相同，批次、分区、行序、投影和所有源数组对象也必须相同。

共享的是只读构建批次和设备哈希表。带附加条件、Partitioned、外连接、半连接和反连接保持独立状态，避免共享匹配标记。等待构建完成仍使用原有 OnceCell。join_shared_builds 记录跨节点的命中次数，已有单节点的多探测分区共享继续生效。

原有本节点构建状态也增加任务对象身份检查。一个物理计划被不同任务同时执行时，每个任务使用自己的构建状态。不同源切片或不同参数不会通过相同快照证明。

专项测试创建两份独立物理计划，用同一 TaskContext 先构造两个流，再并发收集，确认第二份命中一次。第三份使用独立任务并保持隔离，三个结果都与独立 CPU 查询一致。完成后共享资源的 host_bytes 和 device_bytes 归零，同一计划再次执行会重新构建。

CPU、Metal 及 SQL 回归共 240 项通过，覆盖 1 和 4 分区下全部 22 条 TPC-H、生命周期和资源限制。

```sh
cargo test --release --locked --all-features --lib --test datafusion_fragments --test datafusion_join --test tpch --test datafusion_lifecycle --test datafusion_batch_policy --test datafusion_profiling --no-fail-fast -- --test-threads=1
```

这是重叠执行期间的共享。依次执行且前一个已释放的子查询会重新构建，G9 单分区链使用自己的构建路径，当前未接入这个共享表。没有据此声明 Q11 的端到端提速。后续若扩大为整个查询生命周期的强引用缓存，需另行验证主机和设备预算及取消释放。
