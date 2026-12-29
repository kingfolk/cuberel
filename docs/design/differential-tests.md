# 差分测试

计划改写出错时通常不报错，只是结果不对。两个测试专门抓这类问题，都把 Cuberel 的结果与同版本、未注册适配器的 DataFusion 逐行比对：

- `tests/datafusion_fuzz.rs`：随机生成的表和 SQL。
- `tests/datafusion_slt.rs`：DataFusion 自带的 `.slt` 用例。

两者共用 `tests/support/settings.rs` 里的几组适配器设置。

## 基准自身的错误

DataFusion 56.1 有一条规则会让部分查询返回错误的行：排序键去重误删还需要的键。适配器注册时会修正它（`src/datafusion/fixes.rs`），所以作基准的 DataFusion 关掉这条规则（`settings::sound`），不带适配器的原版 DataFusion 仍会答错。升级 DataFusion 时，先去掉这些修正，看 `FOUND` 里的对应查询是否仍然失败。

## 设置

|名称|含义|
|---|---|
|`preset`|吞吐预设，原样|
|`cpu`|所有算子留在 CPU，所有计划改写打开，阈值降到小表也能触发|
|`host`|没有执行器，只有 CPU 改写和结果缓存，等同于不带 CubeCL 运行时的构建|
|`device`|所有支持的算子放到设备，改写同上|
|`cached`|在 `device` 上再打开输入、build 和结果缓存，每条查询运行两次|
|`tight`|在 `cached` 上设一个很小的 [`QueryPool`](../memory.md)，许多查询要落盘或重跑；随机查询 3 MB，TPC-H 与 ClickBench 8 MB，SQL 用例 32 MB，可用 `CUBEREL_TIGHT_MB` 修改|

## 随机查询

### 覆盖范围

- **表：** 三张表，0 到 5000 行，4 个分区，批次大小随机。含 NULL、空表、重复键、倾斜键、稀疏和乱序的 ID、已排序的键、空字符串、非 ASCII 文本，以及 NaN 和负零。
- **查询：** 过滤、最多四表的 inner、left、right 和 full join、带分组的派生表、`EXISTS`、`IN`、`NOT IN`、相关与不相关的标量子查询、分组聚合、`FILTER`、`HAVING`、`COUNT(DISTINCT)`、窗口函数，以及 `ORDER BY`、`LIMIT` 和 `OFFSET`。

生成的查询只有一个正确答案：不对浮点数求和或取最值，`LIMIT` 一定带全序，窗口函数旁边总是列出它依赖的所有列，算术不会溢出。

### 运行

CI 用固定种子跑默认规模。种子分给 6 个测试并行跑，每个测试各自汇报。更长的运行用环境变量控制：

```bash
CUBEREL_FUZZ_SEED=1000 CUBEREL_FUZZ_SETS=200 CUBEREL_FUZZ_QUERIES=100 CUBEREL_FUZZ_SETTINGS=cpu cargo test --locked --profile ci --features cpu --test all datafusion_fuzz:: -- --nocapture
```

`CUBEREL_FUZZ_VERBOSE=1` 会打印 DataFusion 自己拒绝的查询。`CUBEREL_FUZZ_SQL` 用给定的查询（分号分隔）代替随机查询，在种子对应的表上运行，适合逐步化简出错的查询。

### 失败时

报告包含种子、查询、差异和物理计划，并列出“单独关掉哪一项设置，结果就变正确”，通常直接指向出错的改写。用报告里的种子可以重现：把它设为 `CUBEREL_FUZZ_SEED`，`CUBEREL_FUZZ_SETS` 设为 1。

修复后，把缩小后的建表语句和查询加进同一文件的 `FOUND`，它在所有设置下固定运行，不依赖随机种子。

DataFusion 自己在不同分区数下结果不一致的查询会单独打印，不算失败。

## DataFusion 的 SQL 用例

每个文件的语句在有、无适配器的会话里各跑一遍，两边必须给出相同的行，或者都报错。比的是 DataFusion 本身而不是文件里的期望文本，所以这个构建没有带上的函数和格式不会误报，`EXPLAIN` 也可以不同。浮点列比较前 12 位有效数字，因为末位取决于求和顺序。

有意与 DataFusion 不同的语句逐条列在 `tests/datafusion_slt.rs` 的 `INTENDED` 里，并写明 Cuberel 应该给出什么，目前是九处整数溢出、一处 DataFusion 不支持的滑动窗口，一处排序和三处带 `LIMIT` 的排序：其中一些行的排序键全部相等，哪一行在前、留下哪几行都对；其余不同（包括别处的溢出）都算失败。溢出本身由 `tests/datafusion_checked_integers.rs` 用 128 位整数独立核对。

语句超过 60 秒算超时，并打印位置。`aggregate_memory_spill.slt` 的两条语句偶尔超时或报内存不足，不带适配器时也一样：各分区共用文件里设的小内存上限，先开始的分区占住内存，后面的就抢不到。DataFusion 55.2 在这种情况下落盘时还会死锁，56.0 已修复。所以适配器这边内存不足或超时的查询，用同样的设置把文件再跑最多三次，每次都不一致才算失败，匹配上的单独计数。行不同的结果不重跑。

用例需要同版本的 DataFusion 仓库：

```bash
scripts/run_datafusion_slt.sh
```

脚本把需要的目录下载到 `target/datafusion-<版本>`，再运行测试。`CUBEREL_SLT_FILES=joins,subquery` 只跑路径含这些词的文件，`CUBEREL_SLT_SETTINGS` 选择设置，`CUBEREL_SLT_VERBOSE=1` 列出 DataFusion 自己就拒绝的语句。没有设置 `CUBEREL_SLT_DIR` 时，直接运行 `cargo test` 会跳过这个测试。
