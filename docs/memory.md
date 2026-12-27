# 内存上限与并发

`QueryPool` 给一个或多个会话一个共同的内存上限，查询和所有缓存都从中扣除：

```rust
use cuberel::datafusion::{AdapterOptions, QueryPool, register};

let pool = QueryPool::new(4 << 30)             // 4 GB
    .with_max_queries(4)                       // 同时运行的查询数，默认 4
    .with_timeout(Duration::from_secs(60));    // 可选
let env = RuntimeEnvBuilder::new()
    .with_memory_pool(Arc::new(pool.clone()))
    .build_arc()?;
let builder = SessionStateBuilder::new_with_default_features().with_runtime_env(env);
let ctx = SessionContext::new_with_state(register(builder, options).build());
```

`register`、`enable_parquet` 和 `register_parquet` 会在会话的运行环境里找到它，不用再配置。`pool.stats()` 给出当前占用、峰值、淘汰量和重跑次数。

## 计入上限的内存

- DataFusion 算子和 Cuberel 的 CPU 算子申请的内存。能落盘的算子平分剩余部分，规则与 DataFusion 的 `FairSpillPool` 相同；另外限制外部排序归并时的占用，它会尽量多占，把其他排序饿死。
- 设备请求的主机和设备内存。它们不会被拒绝，但自身有上限：设备最多占总上限的 1/8，主机最多 1/4，且不超过 `SharedLimits`。
- 为设备做的后台准备，见[设备的选择](database.md)。查询和它一起占用超过一半上限，或者有查询需要独占时，它立即停止。
- 所有缓存。查询要内存时先淘汰缓存，从重建最便宜的开始：设备输入缓存、join 缓存、解码后的 Parquet 列。列最多占一半，正在被计划使用的不淘汰。

## 内存不够时

没有 `LIMIT` 的排序，以及要排到很后面的 `LIMIT` 和 `OFFSET`，由基数排序完成（[sort.rs](../src/datafusion/sort.rs)），它把所有行留在内存里。申请不到内存时，它把已经收集的行和剩下的输入一起交给 DataFusion 的排序，由后者落盘，查询不用重跑。

除此以外，查询不会拿着内存等内存，两条这样的查询会互相等死。做法是：

1. 查询先按原计划运行，同时运行的数量有上限，其余按先后顺序排队。
2. 内存不足时，放弃这次运行并释放内存，等到独占时重新规划：不用设备和 Cuberel 的算子，hash join 换成 sort-merge join（它的排序可以落盘），最多 4 个分区。排序和归并的输入先把文本复制到各批次自己的缓冲区，见下文。
3. 还不够，就用 2 个分区和更小的批次再试一次。
4. 仍然不够才报错。

这与路线图最初写的“执行前按计划峰值预留”不同。估计偏低仍会失败，偏高则白白排队；“真的用完了”才是准确的信号。代价是用完内存的查询要多跑一次。

重跑要求还没有向调用方交出过结果，所以前 16 MB 结果会先攒着。更晚才用完内存的查询直接报错。

### 重跑时的文本列

DataFusion 的排序按缓冲区的容量给每个批次记账，不看用了多少。重分区给每个批次新开一块文本缓冲区，大小逐批翻倍，直到 1 MB；从缓存的大数组切出来的批次则各计一整个数组。TPC-H Q18 重跑时，一个 707 行、`c_name` 每个 18 字节的批次计为 1.1 MB。当时 8 MB 的上限由 20 个能落盘的算子平分，每个只有 512 KB，排序手里没有可以落盘的行，只能报错，尽管还有 2.7 MB 没人用。

所以重跑的计划在排序和 `SortPreservingMergeExec` 下面加一个节点（`YieldExec: Compact`，[yields.rs](../src/datafusion/yields.rs)），复制每个批次实际用到的文本。重跑时也不把小批次拼起来排序：拼好再切开后，每一块又会计入全部文本。

### 落盘的重分区

内存池下的会话把 `max_spill_file_size_bytes` 设为 1，每个落盘的批次单独一个文件。DataFusion 55.2 的 `RepartitionExec` 在几个输入同时落盘时会打开几个文件，读的一方要等前一个文件写完，写的一方要等读的一方取走批次，查询就永远停住：4 个输入、2 个输出时 20 次里有 18 次。改后，SF0.5 的 22 题在 192 MB 和 40 MB 上限下打开的文件数没有明显增加。积压特别多时，每个没读的批次占一个文件描述符。

## 限制

- `INSERT` 和 `COPY` 不会自动重跑，因为可能已经写出一部分。
- `NOT IN` 和没有等值条件的 join 没有可落盘的计划，放不下就报错。
- 窗口函数留着的行不计入上限，DataFusion 的窗口算子也这样。窗口到分区末尾时，这可以是最大的一个分区。
- 上限太小时，每个排序连一个批次都放不下。测试数据（几千行）需要 2–8 MB；实际使用建议至少 512 MB。
- 第一次运行时字符串列会多计，几百行的查询也可能申请十几 MB。重跑时排序和归并不再这样。
- 重跑的计划仍占着它读的缓存列，最多到上限的一半。很宽的行因此可能在 12 MB 下报错。
- **进程实际内存会超过上限。** DataFusion 有一部分内存不记账（例如 hash join 合并 build 批次时的副本、算子之间传递的批次），系统分配器也会留着已释放的页。下面的并发测试里，上限 4.0 GiB，堆最多 4.8 GiB，进程 5.9 GiB。多条查询并发时，建议上限设为允许进程使用内存的 60% 左右。

## 测量

2026-12-20，Apple M1 16 GB，8 分区，TPC-H 从 Parquet 读取，机器上有其他负载。

|项目|结果|
|---|---|
|SF10，上限 4 GiB，逐题运行|22 题全部完成；只有 Q18 重跑（约 5 秒）；进程最多 3.8 GiB|
|SF10，上限 4 GiB，8 个会话各跑 22 题|176 次全部完成，结果与 DataFusion 逐行一致；12–15 次重跑，共约 160 秒|
|SF1，上限 10 GiB 对比不设上限|22 题几何平均慢 2.2%，同一配置两次运行本身相差 0.8%；单题最多慢约 2 毫秒|
|SF10，100 毫秒超时|被中止的 18 题最多晚 77 毫秒返回，251 毫秒内释放全部内存|

停止只能发生在查询交还线程的时候。DataFusion 在扫描每交出一定数量的批次后让出一次，但没有等值条件的 join 会把一批变成许多批，上面的聚合就一直占着线程。`src/datafusion/yields.rs` 在这类 join 上面加一个节点，每 10 毫秒让出一次。10 万行乘 10 万行的 join，两个线程，300 毫秒超时：加之前 25 秒才停，加之后 0.6 秒。剩下的延迟是这类 join 处理一批的时间，随 build 侧行数增长。

复现用 `examples/parquet_queries.rs` 的 `--memory-mib`、`--sessions` 和 `--timeout-ms`。

## 验证

- `tests/datafusion_memory.rs`：落盘、重跑、并发、淘汰、超时、几个输入同时落盘的重分区，以及同一调用方交替读两个结果。
- `tests/datafusion_parquet_queries.rs` 的 `tpch_queries_that_run_again_match_datafusion`：8 MB 上限下先占住大部分内存，直到查询开始重跑。第一次运行会不会用完内存取决于时机，这样每次都走重跑。
- 差分测试的 `tight` 设置：随机查询、TPC-H、ClickBench 和 DataFusion 的 SQL 用例在 3–32 MB 上限下与 DataFusion 比对，其中大量查询会走重跑。放不下而报错的查询单独计数。
