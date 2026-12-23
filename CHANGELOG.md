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

The first version. DataFusion 55.2, Arrow 59.2, Rust 1.95 or newer.

- `cuberel::connect()` and `Connection`: SQL over Parquet, CSV, JSON and Arrow
  data, with one memory limit for queries and caches, a time limit, interrupts,
  and errors that say who can act on them.
- `cuberel::open()`: tables and views in a directory. One statement is one
  transaction, and queries see one version.
- The `cuberel` command: a prompt, scripts, and output as tables, CSV or JSON.
- A Python package for pandas, Polars and pyarrow.
- Metal on a Mac where it is faster, and rewrites of joins and aggregates on the
  CPU everywhere.
- Integer `+`, `-`, `*`, unary `-` and `sum` fail when they overflow, where
  DataFusion wraps. `sum(BIGINT)` stays a `BIGINT`; cast its argument to
  `DECIMAL(38, 0)` for larger totals.
- Unlike DataFusion, a connection refuses statements that it would accept and
  ignore, such as `PRIMARY KEY` and `TABLESAMPLE`.

### From earlier revisions

- `AdapterOptions` registers checked integer arithmetic too.
  `with_checked_integers(false)` keeps DataFusion's.
- The default feature is `database`, not `cpu`. Code that runs kernels on
  CubeCL's CPU runtime has to enable `cpu`.
- `docs/` holds what users need. Design notes are in `docs/design`, measurements
  and plans in `docs/experiments`.
