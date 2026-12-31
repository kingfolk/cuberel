# Parquet 表

打开 `parquet` 特性后，Cuberel 能直接查询 Parquet 文件：

```rust
use cuberel::datafusion::{ColumnCache, enable_parquet, register_parquet};

let cache = ColumnCache::new(8 << 30);
// CREATE EXTERNAL TABLE … STORED AS PARQUET，以及 SELECT … FROM 'x.parquet'
let ctx = enable_parquet(ctx, &cache);
// 或者只注册一张表：单个文件、目录或通配路径
register_parquet(&ctx, "hits", "data/hits/", &cache).await?;
```

`CREATE TABLE t AS SELECT * FROM 'x.parquet'` 把文件载入普通内存表。

## 原理

值域证明、行数估计、字典和各种缓存都依赖“不可变、比查询活得久的 Arrow 数组”。普通文件扫描每次都解码出新数组，这些优化全部失效。所以查询反复用到的列只解码一次，放进有上限的 `ColumnCache`，之后按内存表来规划，现有优化原样生效。只用一次的大列不值得这样做，见[首次扫描](#首次扫描)。

- **身份：** 一列属于某个文件的某个版本（路径、大小、修改时间、ETag）。每次扫描都重新列目录，文件换了就重新解码，旧列随即淘汰。文件在解码过程中被替换时，查询报错，不会混用两个版本。
- **值域：** 来自解码后的数据本身，不信任文件里的统计信息。统计写错的文件不会让结果出错。
- **计划持有数据：** 已经生成的计划继续用它规划时的版本，不受淘汰或文件变化影响。
- **窄列：** 只喂给融合聚合的扫描（过滤、投影，然后是组数少的 `COUNT`、`SUM`、`AVG`、`MIN`、`MAX`），列按实际的值存成最窄的整数，取值少的字符串存成一字节代码。SQL 类型不变。TPC-H Q1 的列因此从约 6 GB 降到 0.7 GB，见 [CPU 窄列存储](experiments/cpu-narrow-columns-2026-12-23.md)。连接只是带着走的 `DECIMAL` 列也这样存，条件是有些行在用到它之前会被过滤或连接丢掉，见[连接下面的窄列](experiments/narrow-payloads-2026-12-30.md)。
- **并发：** 解码按 row group 并行；同一时刻只有一条查询在解码，其他查询等它完成后直接命中。

## 首次扫描

把整列解码进内存，比边读边算慢得多：内存全是新申请的，也剪不掉用不到的 row group。所以整条查询只扫描一张表一次，而要解码的列预计达到 16 MiB 时，**第一条**用到它们的查询直接扫描文件，**第二条**才解码并留下来。

两种查询仍然第一次就缓存：

- **连接和子查询。** 值域、唯一性和字典给连接带来的好处，常常超过解码的代价。
- **组数少的聚合。** 它们用[窄列](#原理)，解码和存放都便宜。

`EXPLAIN` 也算一条用到这些列的查询。首次扫描没有不可变的列，因此不会上设备。

## 只取几行的宽查询

`SELECT * FROM t WHERE … ORDER BY … LIMIT 10` 要读全部列，最后只显示 10 行。这些列多半放不进缓存，整张表却要每次重新解码。这样的查询分两步：

1. **先找行。** 只用过滤和排序的列，从内存里找出前几行的位置。这几列第一次就缓存，即使是大列。
2. **再取列。** 其余的列只从文件里读这几行，跳过不相关的页。已经缓存的列从内存取。

条件是：

- `ORDER BY` 带 `LIMIT`，与表之间只隔着过滤、投影和别名；
- 过滤和排序的表达式里没有整数运算、子查询和 `random()` 一类的函数；
- 过滤和排序的列放得进缓存；
- 其余还没缓存的列预计解码后达到 16 MiB，而且按 `LIMIT` 估计，要解码的页不超过它们的四分之三。

`EXPLAIN` 里是 `TopRowsExec`，它写明几列要从文件读。文件在规划之后被替换时，查询报错。

## 何时直接扫描文件

首次扫描和[只取几行的宽查询](#只取几行的宽查询)之外，以下情况也改用 DataFusion 自己的扫描，有谓词下推和 row group 剪枝，但没有上面那些优化：

- 查询需要的列预计放不进缓存；
- 带 `LIMIT` 且列还没缓存；
- 列是嵌套类型；
- 表有分区列，或声明了 `WITH ORDER`；
- 查询用到 `file_row_index()` 或 `input_file_name()`（需要 `enable_parquet`）；
- `ColumnCache::new(0)`。

`ColumnCache::stats()` 给出命中、未命中、淘汰和直接扫描的次数。

缓存的一批数据最多 65,536 行，不会跨 row group。row group 小、又想让设备一次处理更多行时，用 `ColumnCache::with_array_rows` 把相邻的批次拼起来，会话的 `batch_size` 也要相应调大。

## 没有标注的文本

有些文件不注明哪些字节列是文本（例如 ClickBench），`SET datafusion.execution.parquet.binary_as_string = true` 把它们当文本读。DataFusion 自己的扫描不检查这些字节是不是 UTF-8；Cuberel 两种扫描都检查，不是就报错。[只取几行的宽查询](#只取几行的宽查询)只检查读到的行。

## 限制

- 缓存的是解码后的数据，除窄列外通常是文件的数倍：TPC-H SF10 的 `lineitem` 前七列约 6 GB。工作集明显大于内存时，多数查询会落到直接扫描。
- 列放进缓存时要解码整列，即使谓词能剪掉大部分 row group。
- 没有设 [`QueryPool`](memory.md) 时，缓存容量要自己定。

## 验证

- `tests/datafusion_parquet.rs`：缓存、淘汰、文件替换、缺列、列默认值、SQL 入口、不是 UTF-8 的文本。首次扫描的规则在 `src/datafusion/parquet.rs` 里测，只取几行的宽查询在 `src/datafusion/parquet/top_rows.rs` 里测。
- `tests/datafusion_parquet_queries.rs`：TPC-H 22 题和 ClickBench 43 题（合成数据），所有适配器设置，缓存和直接扫描各一遍，与 DataFusion 逐行比对。
- `scripts/run_datafusion_slt.sh`：DataFusion 的全部 SQL 用例，外部 Parquet 表都经过列缓存。

## 性能基线

2026-12-20，Apple M1 16 GB，8 分区，吞吐预设加 1 GiB 输入缓存，文件由 DuckDB 1.5.5 以 ZSTD 写出，操作系统文件缓存是热的。“首次”从空列缓存开始，“重复”取之后几次中最快的一次。测量时机器上还有其他负载，只适合看量级。

|Cuberel 用时 / 对方用时（22 题几何平均）|首次|重复|
|---|---:|---:|
|SF1，DuckDB|1.13|0.38|
|SF1，DataFusion|0.98|0.30|
|SF10，DuckDB|1.38|0.33|
|SF10，DataFusion|0.94|0.24|

重复查询快，主要因为 DuckDB 和 DataFusion 每次都重新解码文件，而 Cuberel 用缓存的列，不是同等条件下算子更快。SF10 打开设备分组后，Q1、Q6、Q15 从 Parquet 读也都在 GPU 上执行，重复一次分别约 47、37 和 43 毫秒。

复现：

```bash
scripts/bench_parquet.py export tpch.duckdb data/tpch
```

```bash
cargo build --release --locked --features parquet,metal --example parquet_queries
```

```bash
scripts/bench_parquet.py tpch data/tpch
```

ClickBench 的查询和建表语句在 `benchmarks/clickbench/`，用 `scripts/bench_parquet.py clickbench hits.parquet` 运行。没有真实数据时，`benchmarks/clickbench/synthetic.py hits.parquet` 生成 1000 万行列类型相同的合成数据（需要 duckdb 包）。

**真实数据**（官方分片的前 1000 万行，2026-12-23）：43 题的结果全部与 DuckDB 一致。重复执行是 DuckDB 用时的 0.38 倍。首次执行原来是 2.1 到 2.2 倍，[先扫描再缓存](experiments/first-scan-2026-12-23.md)之后是 0.83 倍。用 `benchmarks/clickbench/verify.py` 核对结果，测量见[报告](experiments/clickbench-real-2026-12-23.md)。

SSB（星型模型基准）的 13 条查询在 `benchmarks/ssb/`。数据由 `scripts/bench_parquet.py ssb-export` 从 TPC-H 的 Parquet 文件派生，再用 `scripts/bench_parquet.py ssb DATA` 运行，派生方法和它与官方生成器的差别见 [benchmarks/ssb](../benchmarks/ssb/README.md)。

`benchmarks/heldout/` 是 58 条没有针对性优化过的查询，用 TPC-H 的数据。`scripts/bench_parquet.py heldout DATA --check` 在任何一条慢于原版 DataFusion 或结果不同时失败，改动计划的 PR 合并前要运行，见[报告](experiments/heldout-2026-12.md)。

上面的“重复”对各引擎并不对等：DuckDB 和 DataFusion 每次都重新解码 Parquet，Cuberel 用的是缓存的列。`--resident` 换成数据常驻的测法，也是 Sirius 和 gpudb 报告成绩的方式：各引擎先把查询用到的列读进内存（DuckDB 和 gpudb 建内存表，DataFusion 和 Cuberel 共用一张 `MemTable`），不计时；每题先预热 3 次，再取 5 次的中位数。`--engines` 可以加上 `gpudb`（`duckdb-gpudb` 包）。在 SSB 上，常驻时 Cuberel 与 DuckDB 持平，见 [SSB 常驻测量](experiments/ssb-2026-12-21.md)。
