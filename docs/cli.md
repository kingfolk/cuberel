# 命令行

安装后的命令叫 `cuberel`：

```sh
cargo install --locked --path . --features cli
cuberel "SELECT count(*) FROM 'data/*.parquet'"
```

语句可以来自参数、文件、管道或提示符：

```sh
cuberel -c "CREATE TABLE t AS SELECT * FROM 'a.csv'" -c "SELECT sum(x) FROM t"
cuberel -f report.sql
cat report.sql | cuberel -o csv > out.csv
cuberel
```

- **输出：** `-o table|csv|json|jsonl`。后三种边算边写，可以输出任意多行；表格要先把显示的行放在内存里，提示符下默认最多显示 100 行（`--max-rows`）。
- **计时和进度：** `--timing` 在标准错误里写行数和耗时。在终端上，超过 0.7 秒的语句显示已用的时间；直接从文件扫描时还显示读了多少。
- **计划：** `EXPLAIN SELECT ...` 在计划之后写出使用的设备和原因，有 Metal 时还列出每个聚合和 join 放在哪里、为什么。`.profile FILE` 把下一条查询的完整记录写成 JSON，用 `scripts/query_profile.py` 变成网页，见 [query-profile.md](query-profile.md)。
- **停止：** Ctrl-C 停止正在执行的语句。提示符下只停止这一条；否则命令也结束。
- **保存：** `-d 目录` 打开或新建磁盘上的数据库，不加则只在内存里；`--read-only` 只读打开。见 [storage.md](storage.md)。
- **资源：** `--memory-limit 4GB`、`--threads`、`--device auto|cpu|metal`、`--timeout`，默认值见 [database.md](database.md)。
- **退出状态：** 0 成功，1 语句失败，2 参数错误，130 被 Ctrl-C 停止。脚本里第一条失败的语句之后不再执行。

提示符支持多行语句、历史（`~/.cuberel_history`）和行编辑。以点开头的行是命令，`.help` 列出全部。

`tests/cli.rs` 从外面运行这个命令：各种输出、脚本、错误、提前关闭的管道、Ctrl-C 和终端上的一次会话。
