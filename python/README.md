# cuberel

An embedded analytical SQL database. Query Parquet, CSV and JSON files, and
data from pyarrow, Polars or pandas, without a server or any settings.

```python
import cuberel

print(cuberel.sql("SELECT count(*) FROM 'hits.parquet'"))

db = cuberel.connect("my.db")  # a directory; in memory without a path
db.register("people", polars_or_pandas_or_pyarrow_data)
rows = db.sql("SELECT name FROM people WHERE age > $1", [30])
rows.df()  # or .pl(), .arrow(), .fetchall()
```

- **Results** are computed while they are read, and can be read once. Any
  library that takes the Arrow PyCapsule interface reads them without a copy:
  `pyarrow.RecordBatchReader.from_stream(db.sql(...))`.
- **Statements that write** (`CREATE TABLE`, `INSERT`, `COPY`) have taken
  effect when `sql` returns.
- **Limits:** `connect(memory_limit="4GB")`. Queries and caches stay under `memory_limit` together, 60% of the
  memory by default. Queries that need more use the disk.
- **Device:** on a Mac with a usable GPU some queries run there, though not
  their first run: the GPU gets ready while the connection is idle.
  `db.device` says what was chosen and why; `device="cpu"` turns it off.
- **Errors:** `UserError` for the statement or the data, `ResourceError` for
  memory, disk or time, `InternalError` for a bug. Ctrl-C stops a query.

- **On disk,** tables are Parquet files in the directory of the database. Each
  statement takes effect as a whole or not at all, also if the machine fails.
  One process can write, or many can read with `read_only=True`.

## Build

```sh
pip install maturin
maturin build --release --manifest-path python/Cargo.toml
```
