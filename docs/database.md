# 连接与查询

`cuberel::connect()` 打开一个内存中的数据库，不需要任何配置：

```rust,no_run
let db = cuberel::connect()?;
println!("{}", db.sql("SELECT count(*) FROM 'hits.parquet'")?.table()?);
# Ok::<(), cuberel::db::Error>(())
```

文件路径可以直接当表名，支持 Parquet、CSV 和 JSON，也支持 `'data/*.parquet'` 这样的通配。表用 `CREATE TABLE ... AS SELECT`、`CREATE EXTERNAL TABLE` 或 `Connection::register` 建立，`COPY ... TO` 写出文件。

`connect()` 的表只在内存里，连接关闭就没有了。`cuberel::open("my.db")` 打开磁盘上的数据库，表和视图会保留，每条语句是一个事务，见 [storage.md](storage.md)。

## 语句和结果

|方法|作用|
|---|---|
|`sql`|执行一条语句，阻塞线程。返回的 `Rows` 是批次的迭代器，边读边算|
|`sql_async`|同上，不阻塞线程，用 `Rows::next_batch` 读取，任何异步运行时都可以|
|`sql_with`|同 `sql`，为 `$1`、`$2` 或 `$name` 提供值；值不会被当成 SQL|
|`execute`|执行一段脚本，丢弃结果|
|`register`|把 Arrow 批次变成表，不复制数据；只属于这个连接，不会存盘|
|`explain`、`profile`|每个算子放在哪里、为什么；执行后的耗时和计数，见 [query-profile.md](query-profile.md)|
|`interrupt`|停止这个连接正在执行的全部查询|
|`context`|底层的 DataFusion `SessionContext`|

写入类语句在 `sql` 返回时已经生效，不必读取结果。丢弃 `Rows` 会停止查询。`Connection` 可以克隆后在多个线程里同时查询，共用表、缓存和内存上限。

## 默认设置

`Config` 可以改变每一项：

|设置|默认值|
|---|---|
|`threads`|处理器个数|
|`memory_limit`|内存的 60%；在容器里按容器的上限算。包括查询和全部缓存，见 [memory.md](memory.md)|
|`device`|有可用的 Metal 设备就用，但新查询先在 CPU 上跑；没有就用 CPU|
|`timeout`|不限|
|`spill_directory`|系统临时目录|
|`read_only`|否；只对磁盘上的数据库有意义|

带时区的时间默认用 UTC 显示，`SET datafusion.execution.time_zone = 'Europe/Berlin'` 改成别的时区。

连接打开后不能再改内存上限，`SET datafusion.runtime.memory_limit` 会报错。

**设备的选择看得到。** `Connection::device()` 给出选了什么和原因，例如 `metal`、`this machine has a Metal device`，或者 `cpu`、`no usable Metal device: ...`。要求必须有 Metal 时用 `DeviceChoice::Metal`，没有就连接失败，不会悄悄换成 CPU。没有设备时，执行的是 DataFusion 加上 Cuberel 的 CPU 改写，默认构建因此不含 CubeCL 的 CPU 运行时，也不需要 LLVM。

**自动选择时，新查询先在 CPU 上跑。** 在设备上第一次运行一条查询要多花几百毫秒到几秒：编译内核、读一遍各列求值域、编码并上传。所以默认设置下：

1. 没见过的查询在 CPU 上运行。只有常数不同的算同一条。
2. 连接空闲 50 ms 后，在后台用设备把它再跑一遍，丢掉结果。来了新语句就立刻让路，已经编译和上传的留着，下次空闲时继续。
3. 准备好以后，同样的查询才用设备。一直没有空闲的查询，在 CPU 上累计跑满 2 秒后直接用设备。
4. 在设备上连续两次明显慢于 CPU 的查询，以后都留在 CPU 上。

后台的工作计入内存上限，查询要用内存时停止，关闭连接或调用 `interrupt()` 时也停止。`EXPLAIN` 显示的是设备准备好之后的计划。要跳过这个准备过程、直接用设备，设 `DeviceChoice::Metal`（`--device metal`、`device="metal"`）。无论哪种设置，只读一张表的查询第一次用到磁盘表或 Parquet 文件里的大列时，[可能直接扫描文件](parquet.md#首次扫描)，那一次在 CPU 上。测量数据见[首次运行](experiments/first-run-2026-12-23.md)。

## 在 Mac 上

在程序里加两行，可以避开 macOS 分配器的停顿。没有它们，组很多或文本很长的聚合偶尔会慢十倍以上，见[测量](experiments/realloc-pauses-2026-12-29.md)。每条查询的规划也会快三分之一，见[小查询](experiments/small-queries-2026-12-31.md)：

```rust
#[global_allocator]
static ALLOCATOR: cuberel::Allocator = cuberel::Allocator;
```

一个程序只能有一个全局分配器，所以库不替你决定。停顿来自系统分配器，已经换了分配器的程序不需要它。命令行程序和 Python 包自带。

## 错误

`Error::kind()` 说明谁能处理：

|种类|含义|
|---|---|
|`User`|语句、数据或设置有问题：语法错误、没有这张表、除以零、文件损坏|
|`Resource`|内存、磁盘或时间不够，放宽上限可能有用|
|`Interrupted`|被 `interrupt` 停止|
|`Internal`|Cuberel 的缺陷，包括执行中的 panic|

内部错误的 `Error::report()` 给出版本、设置、语句和计划，用来写缺陷报告。语句和计划里可能有数据中的值，发出去之前请看一遍。
