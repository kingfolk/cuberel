# Cuberel

An embedded analytical SQL database in Rust. It queries Parquet, CSV and JSON
files where they are, keeps tables in a directory or in memory, and runs inside
your program: no server, no settings. On a Mac some queries use the GPU.

```rust,no_run
let db = cuberel::connect()?;
println!("{}", db.sql("SELECT count(*) FROM 'data/*.parquet'")?.table()?);
# Ok::<(), cuberel::db::Error>(())
```

The version is 0.1: it is tested against DataFusion and DuckDB, but few have
used it yet. See [what may change](CHANGELOG.md#compatibility).

## Use it

Nothing is published yet, so all of this builds from source. It needs Rust 1.95
or newer, and on a Mac the Xcode Command Line Tools.

**Rust**

```toml
[dependencies]
cuberel = { git = "https://github.com/kingfolk/cuberel" }
```

```rust,no_run
use cuberel::db::ScalarValue;

let db = cuberel::open("my.db")?; // a directory; connect() keeps tables in memory
db.execute("CREATE TABLE IF NOT EXISTS people AS SELECT * FROM 'people.csv'")?;
for batch in db.sql_with("SELECT * FROM people WHERE age > $1", vec![ScalarValue::from(30)])? {
    println!("{} rows", batch?.num_rows()); // Arrow batches, while they are computed
}
# Ok::<(), cuberel::db::Error>(())
```

On a Mac, also make [`cuberel::Allocator`](docs/database.md#在-mac-上) the global
allocator of the program: without it, large aggregates can pause for seconds.

**Command line**

```sh
cargo install --git https://github.com/kingfolk/cuberel --features cli
cuberel "SELECT * FROM 'people.csv' LIMIT 5"   # or cuberel -d my.db for a prompt
```

**Python**

```sh
pip install maturin && maturin build --release --manifest-path python/Cargo.toml
```

```python
import cuberel
cuberel.sql("SELECT * FROM 'people.csv'").df()   # pandas; also .pl(), .arrow()
```

**Browser** (a prototype, with WebGPU)

```js
const db = await connect();
await db.addParquet("people", file);
const bytes = await db.query("SELECT * FROM people");   // Arrow IPC
```

[How to build it](docs/web.md), in Chinese, and [its interface](web/npm/README.md).

## What it does

- **SQL** of DataFusion: joins, window functions, CTEs, subqueries, nested types. See [SQL, types and limits](docs/sql.md).
- **Files and Arrow data** without loading them first: Parquet, CSV, JSON, Arrow batches, pandas and Polars. See [Parquet](docs/parquet.md).
- **Databases on disk** as plain Parquet files. A statement takes effect as a whole or not at all, and a query sees one version. One process writes. See [storage](docs/storage.md).
- **One memory limit** for queries and caches, 60% of the machine by default; larger queries use the disk. See [memory](docs/memory.md).
- **Speed:** all processors, rewrites of joins and aggregates that DataFusion does not have, and Metal for some aggregates. See [how it compares](docs/experiments/duckdb-2.0-2026-12-30.md) with DuckDB 2.0 and where it loses, and [an earlier comparison](docs/experiments/tpch-compare-2026-12-19.md) with DataFusion and a GPU database.

It is not a server and has no transactions over several statements. `UPDATE` and
`DELETE` write each file of a table anew that has a row to change, so many small
changes belong in one statement.

## Documentation

- [Connection, settings and errors](docs/database.md), [command line](docs/cli.md), [Python](python/README.md)
- [SQL, types and limits](docs/sql.md), [storage](docs/storage.md), [memory](docs/memory.md), [Parquet](docs/parquet.md)
- [Why a query is slow, and what ran on the GPU](docs/query-profile.md)
- [Changes and compatibility](CHANGELOG.md), [roadmap](docs/roadmap-database.md)
- [All documents](docs/README.md), with the design and the experiments behind it. Many are in Chinese.

## Work on it

```sh
cargo test --features cpu,cli        # everything, on CubeCL's CPU runtime (builds LLVM)
cargo test --test all database::     # the database alone
scripts/test_metal.sh                # everything, on the GPU of a Mac
```

All files of `tests/` build into one binary: list a new file in `tests/all.rs`.
Add `--profile ci` for a faster build: dependencies are fully optimized, this
crate is a little, and a rebuild is incremental. The script for the GPU uses it already.
Older documents write `--test NAME` for what is now `--test all NAME::`.

To try a performance idea, use `--profile quick` instead of `--release`: it
recompiles in seconds after a change. Some queries run slower than with
`--release`, so compare it only with itself, and publish numbers of `--release`.

In a new worktree, run `scripts/seed_target.sh` before the first build. It copies
the compiled dependencies of another worktree, at almost no cost in disk space.
`scripts/seed_target.sh quick` does so for that profile.

CI has no usable GPU: run the last one before merging changes to device code.
[The layers below the database](docs/design/compiler.md) describes the query
compiler and the DataFusion adapter; the test against DataFusion and its own SQL
tests is in [differential tests](docs/design/differential-tests.md).

## License

Licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or
the [MIT license](LICENSE-MIT), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
