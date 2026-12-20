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
|`device`|有可用的 Metal 设备就用，否则用 CPU|
|`timeout`|不限|
|`spill_directory`|系统临时目录|
|`read_only`|否；只对磁盘上的数据库有意义|

带时区的时间默认用 UTC 显示，`SET datafusion.execution.time_zone = 'Europe/Berlin'` 改成别的时区。

连接打开后不能再改内存上限，`SET datafusion.runtime.memory_limit` 会报错。

**设备的选择看得到。** `Connection::device()` 给出选了什么和原因，例如 `metal`、`this machine has a Metal device`，或者 `cpu`、`no usable Metal device: ...`。要求必须有 Metal 时用 `DeviceChoice::Metal`，没有就连接失败，不会悄悄换成 CPU。没有设备时，执行的是 DataFusion 加上 Cuberel 的 CPU 改写，默认构建因此不含 CubeCL 的 CPU 运行时，也不需要 LLVM。

## 错误

`Error::kind()` 说明谁能处理：

|种类|含义|
|---|---|
|`User`|语句、数据或设置有问题：语法错误、没有这张表、除以零、文件损坏|
|`Resource`|内存、磁盘或时间不够，放宽上限可能有用|
|`Interrupted`|被 `interrupt` 停止|
|`Internal`|Cuberel 的缺陷，包括执行中的 panic|

内部错误的 `Error::report()` 给出版本、设置、语句和计划，用来写缺陷报告。语句和计划里可能有数据中的值，发出去之前请看一遍。
