# SQL、类型与限制

语法和函数来自 DataFusion 56.1，接近 PostgreSQL。函数清单见 [DataFusion 文档](https://datafusion.apache.org/user-guide/sql/index.html)，`SHOW FUNCTIONS` 也能列出。

## 查询

支持各种连接、相关子查询、`WITH`（含递归）、窗口函数、`QUALIFY`、`GROUP BY ALL`、`ROLLUP`、`CUBE`、`GROUPING SETS`、`FILTER`、`DISTINCT ON`、`SELECT * EXCLUDE / REPLACE`、`unnest`。

`ASOF JOIN` 给左表的每一行配上右表里时间最近的一行，找不到时右边的列是 NULL：

```sql
SELECT * FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.at >= q.at) ON t.symbol = q.symbol;
```

`MATCH_CONDITION` 是左右两列之间的一个 `<`、`<=`、`>` 或 `>=`，`ON`（或 `USING`）里只能有等式，也可以省略。左边永远保留；只要配上的行，再加 `WHERE q.at IS NOT NULL`。

`WITH x AS MATERIALIZED (...)` 只算一次 `x`，要先 `SET datafusion.sql_parser.dialect = 'postgres'`。

**不支持：** `PIVOT`、`TABLESAMPLE`、`FETCH ... WITH TIES`、JSON 函数和 `->` 运算符，以及引用外层列的 `LATERAL` 子查询（部分能改写成连接的除外）。

## 文件

引号里的路径就是表：`'a.parquet'`、`'data/*.parquet'`、`'a.csv'`、`'a.csv.gz'`、`'a.json'`（每行一个对象）。按扩展名判断格式；其他扩展名或需要选项时用 `CREATE EXTERNAL TABLE`，例如制表符分隔的文件：

```sql
CREATE EXTERNAL TABLE t STORED AS CSV LOCATION 't.tsv' OPTIONS ('format.delimiter' E'\t');
```

`COPY 表或查询 TO 'a.parquet'` 导出，也支持 CSV、JSON 和 `PARTITIONED BY`。

## 修改数据

|语句|内存中|[磁盘上](storage.md)|
|---|---|---|
|`CREATE TABLE`、`AS SELECT`、`OR REPLACE`、`IF NOT EXISTS`、`DROP TABLE`|✓|✓|
|`CREATE VIEW`、`DROP VIEW`|✓|✓|
|`INSERT INTO`|✓|✓|
|`INSERT OVERWRITE`|用 `CREATE OR REPLACE TABLE t AS SELECT ...`|✓|
|`UPDATE`、`DELETE`（没有 `LIMIT`）|✓|✓|
|列的 `DEFAULT`|✓|✓|
|`ALTER TABLE`：加列、删列、改名、改默认值|—|[✓](storage.md#alter-table)|
|`NOT NULL`|✓|✓|
|`PRIMARY KEY`、`UNIQUE`、`CHECK`、外键、生成列、`COLLATE`|—|—|
|`BEGIN`、`COMMIT`、`CREATE INDEX`、`TRUNCATE`|—|—|

不支持的语句一律报错，不会接受后不起作用。`VARCHAR(n)` 的长度例外：与 DuckDB 一样不检查。

由查询建的表，所有列都允许 NULL；要 `NOT NULL`，先声明列再 `INSERT`。

## 类型

支持布尔、8 到 64 位有符号和无符号整数、`REAL`、`DOUBLE`、最多 76 位的 `DECIMAL`、`VARCHAR`、`BYTEA`、`DATE`、`TIME`、`TIMESTAMP`（带或不带时区）、`INTERVAL`、数组和结构。`INTERVAL` 不能存盘。没有枚举、UUID 和 JSON 类型，它们是文本。

几处容易出错的行为：

- **整数溢出会报错。** `+`、`-`、`*`、取负和 `sum` 都是，例如 `9223372036854775807 + 1`。`sum` 精确累加，只看最后的总和，所以报不报错与行的顺序无关。
- **`sum(BIGINT)` 的结果还是 `BIGINT`。** 总和超出范围就报错；DuckDB 会放宽成 `HUGEINT`，不报错。可能超出时写 `sum(x::DECIMAL(38, 0))`。
- **溢出可能来自最终不会输出的行。** 同一个 `WHERE` 里各条件的求值顺序没有保证，`a < 100 AND a * a < 50` 仍可能在 `a` 很大的行上报错；除以零也是这样。要保证顺序就用 `CASE`。
- **整数相除得整数，** `7 / 2` 是 3。除以零报错；浮点数除以零得 `inf`。
- **`TIMESTAMP` 字面量是纳秒精度，** 只能表示 1677 到 2262 年。更早或更晚的用 `arrow_cast(..., 'Timestamp(Microsecond, None)')`。
- **行的顺序** 只有 `ORDER BY` 能保证。
- **文本按字节比较，** `'ä' > 'z'`。

## 在哪里执行

全部语句都能在 CPU 上执行。部分全局聚合、分组和连接可以放到 Metal 设备上，是否划算由代价模型决定；结果不随设备改变。`EXPLAIN` 和 [查询剖析](query-profile.md) 说明每个算子放在哪里、为什么。设备支持的类型见 [设备语义](design/sql-semantics.md)。
