// What index.d.ts promises, tried on a small table.
import { connect } from "./index.js";

const same = (a, b) => a.length === b.length && a.every((byte, i) => byte === b[i]);

async function fails(promise, message) {
  try {
    await promise;
  } catch (error) {
    if (error.message.includes(message)) return;
    throw new Error(`"${error.message}" instead of "${message}"`);
  }
  throw new Error(`no error instead of "${message}"`);
}

function check(holds, what) {
  if (!holds) throw new Error(what);
}

export async function checkApi() {
  const db = await connect();
  const rows = await db.query(`
    SELECT CAST(value AS INT) AS id, CASE WHEN value % 3 <> 0 THEN 'name ' || (value % 5) END AS name
    FROM generate_series(1, 50000)`);
  const columns = await db.addArrow("t", rows);
  check(columns.join() === "id Int32,name Utf8", `columns ${columns}`);
  check(same(await db.query("SELECT * FROM t"), rows), "a table is not what was added");

  const sql = "SELECT name, count(*) AS n, sum(id) AS ids FROM t WHERE id > 100 GROUP BY name ORDER BY name";
  const [cpu, either] = await Promise.all([db.query(sql, { gpu: false }), db.query(sql)]);
  check(same(cpu, either), "the CPU and the GPU return other rows");

  await fails(db.query("SELECT * FROM missing"), "missing");
  await fails(db.query("CREATE TABLE u AS SELECT 1"), "not supported");
  await fails(db.addArrow("t", new Uint8Array([1, 2, 3])), "");
  await fails(db.addParquet("t", new Blob(["not Parquet"])), "");
  check(same(await db.query("SELECT * FROM t"), rows), "a file that is not one replaced a table");
  await fails(db.query(sql, { signal: AbortSignal.abort(new Error("not started")) }), "not started");
  const stop = new AbortController();
  const slow = db.query("SELECT count(*) FROM t a, t b WHERE a.id * b.id % 7 = 1", { signal: stop.signal });
  setTimeout(() => stop.abort(new Error("stopped")), 100);
  await fails(slow, "stopped");
  check(same(await db.query(sql), cpu), "another result after a stopped query");

  await db.remove("t");
  await fails(db.query("SELECT * FROM t"), "t' not found");
  const last = db.query("SELECT 1");
  db.close();
  await fails(last, "closed");
  await fails(db.query("SELECT 1"), "closed");
}
