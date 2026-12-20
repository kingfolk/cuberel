# 随机差分测试

`tests/datafusion_fuzz.rs` 随机生成表和 SQL，把 Cuberel 的结果与同版本、未注册适配器的 DataFusion 逐行比对。计划改写出错时通常不报错，只是结果不对，这个测试就是为了抓住这类问题。

## 覆盖范围

- **表：** 三张表，0 到 5000 行，4 个分区，批次大小随机。含 NULL、空表、重复键、倾斜键、稀疏和乱序的 ID、已排序的键、空字符串、非 ASCII 文本，以及 NaN 和负零。
- **查询：** 过滤、最多四表的 inner、left、right 和 full join、带分组的派生表、`EXISTS`、`IN`、`NOT IN`、相关与不相关的标量子查询、分组聚合、`FILTER`、`HAVING`、`COUNT(DISTINCT)`，以及 `ORDER BY` 和 `LIMIT`。
- **设置：**

|名称|含义|
|---|---|
|`preset`|吞吐预设，原样|
|`cpu`|所有算子留在 CPU，所有计划改写打开，阈值降到小表也能触发|
|`device`|所有支持的算子放到设备，改写同上|
|`cached`|在 `device` 上再打开输入、build 和结果缓存，每条查询运行两次|

生成的查询只有一个正确答案：不对浮点数求和，`LIMIT` 一定带全序，算术不会溢出。

## 运行

CI 用固定种子跑默认规模。更长的运行用环境变量控制：

```bash
CUBEREL_FUZZ_SEED=1000 CUBEREL_FUZZ_SETS=200 CUBEREL_FUZZ_QUERIES=100 CUBEREL_FUZZ_SETTINGS=cpu cargo test --locked --profile ci --features datafusion --test datafusion_fuzz -- --nocapture
```

`CUBEREL_FUZZ_VERBOSE=1` 会打印 DataFusion 自己拒绝的查询。

## 失败时

报告包含种子、查询、差异和物理计划，并列出“单独关掉哪一项设置，结果就变正确”，通常直接指向出错的改写。用报告里的种子可以重现：把它设为 `CUBEREL_FUZZ_SEED`，`CUBEREL_FUZZ_SETS` 设为 1。

修复后，把缩小后的建表语句和查询加进同一文件的 `FOUND`，它在所有设置下固定运行，不依赖随机种子。

DataFusion 自己在不同分区数下结果不一致的查询会单独打印，不算失败。
