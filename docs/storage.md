# 磁盘上的数据库

`cuberel::open("my.db")`、`cuberel -d my.db` 和 Python 的 `cuberel.connect("my.db")` 打开一个目录，没有就新建。表和视图留在里面：

```text
my.db/
  manifest.json     最近一次提交的全部表和视图
  data/N.parquet    某张表的一部分行，写完后不再改变
  data/N-R.parquet  UPDATE 或 DELETE 之后代替 N 的文件
  lock              打开数据库的进程持有
```

数据是普通的 Parquet 文件，其他工具可以直接读。哪些文件属于哪张表、按什么顺序，以 `manifest.json` 为准：`data` 里可能有还没提交或即将删除的文件。改过名的列在旧文件里仍是原来的名字，对应关系也在清单里。

## 支持的语句

- **表：** `CREATE TABLE`（包括 `AS SELECT`、`IF NOT EXISTS`、`OR REPLACE`）、`DROP TABLE`、`INSERT INTO`、`INSERT OVERWRITE`。
- **改行：** `UPDATE`、`DELETE`，条件和新值里可以有子查询。
- **改表：** `ALTER TABLE`，见下。
- **视图：** `CREATE VIEW`、`DROP VIEW`。保存的是定义，每次使用时重新规划。
- **导出：** `COPY ... TO`。

`NOT NULL` 会检查。`DEFAULT` 存的是表达式，每次插入时计算。以下会报错，而不是接受后不起作用：`PRIMARY KEY`、`UNIQUE`、`CREATE SCHEMA`、`UPDATE ... FROM`、`DELETE ... USING`、`RETURNING`，以及读取连接内临时数据的视图。

`Connection::register` 和 `CREATE EXTERNAL TABLE` 建立的表只属于当前连接，不存盘。要留下数据，用 `CREATE TABLE ... AS SELECT`。

## 修改行

`UPDATE` 和 `DELETE` 先找出要改的行，再把含有这些行的文件各重写一份，放在原来的位置；其他文件不动。行的顺序不变，一行都不剩的文件直接去掉。

代价取决于碰到多少文件，而不是改了多少行：一个文件最大可以是一次写入的一个分区，改其中一行也要重写整个文件。大量零散的修改应合并成一条语句。

## ALTER TABLE

```sql
ALTER TABLE t ADD COLUMN c INT;
ALTER TABLE t ADD COLUMN d DATE NOT NULL DEFAULT DATE '2024-01-01';
ALTER TABLE t DROP COLUMN c, RENAME COLUMN d TO day;
ALTER TABLE t ALTER COLUMN day SET DEFAULT today();  -- 还有 DROP DEFAULT、DROP NOT NULL
ALTER TABLE t RENAME TO u;
```

- **只改清单，不碰数据：** 加没有默认值的列（已有的行是 NULL）、删列、改列名、改表名、改默认值。
- **重写整张表：** 加带默认值的列。默认值只算一次，已有的行都用它；每行不同的（如 `random()`）会报错，要先加列再 `UPDATE`。
- **删掉的列** 仍占着磁盘，直到它所在的文件被重写。
- **视图** 保存的是定义。它用到的表或列改了名，下次使用时报错。
- 改列的类型和 `SET NOT NULL` 还不支持。

## 事务

**每条语句是一个事务。** 语句返回成功时，数据已经落盘；失败、被停止或进程崩溃时，什么都不会留下。没有跨语句的事务。

提交的过程：

1. 新的行写入新文件，同步到磁盘。输入的每个分区并行写各自的文件，行的顺序随之保留。
2. 新的清单写入 `manifest.json.new`，同步到磁盘。
3. 改名替换 `manifest.json`。这一步就是提交。
4. 同步目录，然后语句才返回成功。

第 3 步之前崩溃，留下的是旧版本和几个没人引用的文件，下次打开时删除。万一第 4 步失败，无法断定断电后会看到哪个版本，这个连接便不再接受写入，需要重新打开。

**每条查询只看到一个版本。** 一条语句里的所有表都来自同一次提交，同时进行的写入不影响它。被替换或删除的文件，等最后一个读它的查询结束才真正删除。预处理语句每次执行时使用当前版本；表已被删除、重建或 `ALTER` 过的，会报错。

## 谁能打开

一个可写的连接，或者任意多个只读的连接（`Config::read_only`、`--read-only`、`read_only=True`）。同一进程里克隆的 `Connection` 算一个，可以在多个线程里同时读写。锁用的是操作系统的文件锁，进程意外退出后自动释放。关闭最后一个 `Connection` 会等正在停止的语句退出，返回后就能重新打开。不要放在锁不可靠的网络文件系统上。

## 同时写入

一个连接里的写入可以同时进行。`UPDATE`、`DELETE` 和 `ALTER TABLE` 彼此排队，后一条看得到前一条的结果；`INSERT` 不用等它们。一条 `UPDATE` 执行期间插入的行不会被它修改。如果表在语句执行期间被删除、重建、覆盖或 `ALTER`，这条语句报错，不留下任何改动。

## 格式版本

`manifest.json` 的 `format` 是能表达当前内容的最低版本：

|版本|内容|
|---|---|
|1|表和视图|
|2|另有默认值、改过名或删掉的列，或者 `N-R.parquet` 文件|

旧版本拒绝打开更高的格式，新版本能打开所有旧格式。

## 小批量写入

每条 `INSERT` 至少写一个文件，并等待磁盘同步，所以成批写入快得多。表末尾积累到 32 个小文件时，会自动合并成一个，行的顺序不变；合并后超过约一百万行或 64 MB 的不再合并。

## 测试

[崩溃测试](../src/db/store/tests.rs)在写入、修改和 `ALTER TABLE` 的每个步骤用 SIGKILL 杀掉进程，然后重新打开：内容必须与提交前或提交后完全一致，没有多余文件，并且能继续执行剩下的语句。它验证的是进程崩溃；断电依赖第 1、2、4 步的同步，没有实际断电测试。并发读写见 [tests/storage.rs](../tests/storage.rs)。
