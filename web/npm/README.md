# cuberel

An analytical SQL database in the browser. It queries Parquet files and Arrow
tables on the page, and uses the GPU through WebGPU where there is one.

```js
import { connect } from "cuberel";
import { tableFromIPC, tableToIPC } from "apache-arrow";

const db = await connect();
await db.addParquet("trips", "https://example.com/trips.parquet"); // or a File
await db.addArrow("zones", tableToIPC(zones));
const rows = tableFromIPC(await db.query("SELECT zone, count(*) AS n FROM trips GROUP BY zone"));
```

- **Queries** run in a worker, one after the other. `query(sql, { signal })`
  stops with an `AbortSignal`.
- **Parameters:** `query("SELECT * FROM trips WHERE zone = $1", { parameters: [zone] })`,
  or `$zone` with `{ parameters: { zone } }`. Values are never read as SQL, so
  use them for whatever comes from a user.
- **Files** are not read as a whole: a query reads the columns it needs, from a
  URL with range requests. Another site must allow them (CORS).
- **Tables that stay:** `connect("name")` opens a database whose tables are kept
  in the browser as Parquet files, and are there the next time.
- **Results and tables** are in the Arrow IPC format. The package itself has no
  dependencies.
- **GPU:** the first run of a query is on the CPU. While nothing else is to be
  done, the database gets the GPU ready for it, and later runs use what was
  faster. `query(sql, { gpu: true })` always uses the GPU, and `gpu: false`
  never. `db.gpuError` says why there is none.
- **Serving:** the files must come from the page's own site, as browsers start
  no worker from another one. They are large, so serve them compressed.
