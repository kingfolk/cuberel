# cuberel

An embedded analytical SQL database. Query Parquet, CSV and JSON files, and
data from pyarrow, Polars or pandas, without a server or any settings.

```python
import cuberel

print(cuberel.sql("SELECT count(*) FROM 'hits.parquet'"))

db = cuberel.connect(memory_limit="4GB")
db.register("people", polars_or_pandas_or_pyarrow_data)
rows = db.sql("SELECT name FROM people WHERE age > $1", [30])
rows.df()  # or .pl(), .arrow(), .fetchall()
```

- **Results** are computed while they are read, and can be read once. Any
  library that takes the Arrow PyCapsule interface reads them without a copy:
  `pyarrow.RecordBatchReader.from_stream(db.sql(...))`.
- **Statements that write** (`CREATE TABLE`, `INSERT`, `COPY`) have taken
  effect when `sql` returns.
- **Limits:** queries and caches stay under `memory_limit` together, 60% of the
  memory by default. Queries that need more use the disk.
- **Device:** on a Mac with a usable GPU some queries run there.
  `db.device` says what was chosen and why; `device="cpu"` turns it off.
- **Errors:** `UserError` for the statement or the data, `ResourceError` for
  memory, disk or time, `InternalError` for a bug. Ctrl-C stops a query.

Tables are kept in memory and are gone with the connection.

## Build

```sh
pip install maturin
maturin build --release --manifest-path python/Cargo.toml
```
