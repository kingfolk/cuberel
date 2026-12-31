# Changelog

## Compatibility

Cuberel follows semantic versioning. While the version is 0.x, the second number
changes when something below does, and this file says what to do about it.

- **Databases on disk:** a version opens every database that an earlier release
  made. Older versions refuse a database of a newer format instead of misreading
  it. The tables are Parquet files that other programs can read in any case.
- **The interface** of `cuberel::connect`, `cuberel::open` and `cuberel::db`, the
  options and output formats of the command, and the Python package. The modules
  below them (`cuberel::datafusion`, `cuberel::arrow` and the query compiler) may
  change in any version.
- **SQL** is that of the pinned DataFusion version, named in each release. An
  upgrade of it counts as a change.
- **Arrow types** in the Rust interface belong to the pinned Arrow version.
  `cuberel::db` users who pass batches need the same one.

## Unreleased: 0.1.0

The first version. DataFusion 56.1, Arrow 60.3, Rust 1.95 or newer.

- `cuberel::connect()` and `Connection`: SQL over Parquet, CSV, JSON and Arrow
  data, with one memory limit for queries and caches, a time limit, interrupts,
  and errors that say who can act on them.
- `cuberel::open()`: tables and views in a directory. One statement is one
  transaction, and queries see one version. `UPDATE` and `DELETE` write only the
  files anew that have rows to change. `ALTER TABLE` adds, drops and renames
  columns, renames tables and changes defaults.
- The `cuberel` command: a prompt, scripts, and output as tables, CSV or JSON.
- A Python package for pandas, Polars and pyarrow.
- The first query of a single table that reads large columns of a file scans it.
  The second one keeps them in memory, decoded.
- `SELECT *` with `ORDER BY` and a small `LIMIT` finds its rows by the columns it
  filters and sorts by, and reads the others from the files for these rows only.
- `GROUP BY` strings of a joined table adds up by the key of the join first, and
  fast cores take rows from slow ones.
- `DISTINCT ON` and `first_value` with many groups sort the rows once, and
  `string_agg` with `GROUP BY` allocates its results once.
- `WITH RECURSIVE` whose recursive term filters, computes and joins runs without
  a new plan for each level, and reads the tables that it joins once.
- `avg`, `stddev` and variances with many groups run twice as fast.
- `cuberel::Allocator` avoids the long pauses of macOS when several threads grow
  large buffers, as in a `string_agg` with many groups. The command and the Python
  package use it; other programs choose it with two lines. It also uses small
  blocks again, which takes a third off the time to plan a query on a Mac.
- Filters on numbers and times skip the parts of a table in memory whose least
  and greatest values rule them out. `ORDER BY` with a `LIMIT` skips those that
  come too late, and filters the few rows that are left. All threads share what
  they know of the last row wanted if a filter keeps few rows.
- Bytes that a Parquet file does not call text are checked to be UTF-8 when they
  are read as text, where DataFusion takes them as they are.
- Metal on a Mac where it is faster. The first run of a query is on the CPU
  while the device gets ready in the background.
- Rewrites of joins and aggregates on the CPU everywhere. Subqueries that a
  query repeats are computed once, within `Config::shared_subplan_limit`.
- Joins with small tables are computed inside the aggregate above them, in one
  pass over the large table: on the CPU, or on Metal where a cost model expects
  that to be faster.
- `ORDER BY` without `LIMIT` or with a large `OFFSET`, and the sorts of window
  functions, are a radix sort on all threads, with no merge at the end.
- Window functions work on whole columns instead of row by row, with frames of
  `ROWS` and of `RANGE`, such as the last 30 days: `sum`, `avg`, `count`, `min`,
  `max`, `first_value`, `last_value`, `nth_value`, `lag`, `lead`, `ntile`,
  `row_number` and the ranks.
- Integer `+`, `-`, `*`, unary `-` and `sum` fail when they overflow, where
  DataFusion wraps. `sum(BIGINT)` stays a `BIGINT`; cast its argument to
  `DECIMAL(38, 0)` for larger totals.
- Unlike DataFusion, a connection refuses statements that it would accept and
  ignore, such as `PRIMARY KEY` and `TABLESAMPLE`.

### From earlier revisions

- `DeviceChoice::Auto` no longer uses the device for the first run of a query.
  `DeviceChoice::Metal` does.
- DataFusion 56.1 and Arrow 60.3, before 55.2 and 59.2. `ASOF JOIN` and `NOT IN`
  of several columns are new. `DELETE ... LIMIT` is an error now. A time without
  a zone that is compared with one that has a zone is a time of the session's
  zone, and `date_bin` refuses strides that are not positive.
- Columns that left the cache free their memory, and dictionaries of strings
  count against the memory limit. Before, they filled it over time, and later
  queries read their files again on every run.
- `UPDATE` and `DELETE` of tables in memory no longer leave out conditions.
  `DELETE ... WHERE false` and conditions with subqueries changed too
  many rows, `EXPLAIN` changed them as well, and a statement that failed could
  leave the table half changed.
- Databases whose tables have a `DEFAULT`, updated or deleted rows, or renamed
  or dropped columns have format 2, which earlier revisions refuse to open.
  Others keep format 1.
- `AdapterOptions` registers checked integer arithmetic too.
  `with_checked_integers(false)` keeps DataFusion's.
- The default feature is `database`, not `cpu`. Code that runs kernels on
  CubeCL's CPU runtime has to enable `cpu`.
- `docs/` holds what users need. Design notes are in `docs/design`, measurements
  and plans in `docs/experiments`.
