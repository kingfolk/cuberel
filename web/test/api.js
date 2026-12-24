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
  const [cpu, gpu] = await Promise.all([db.query(sql, { gpu: false }), db.query(sql, { gpu: db.gpuError === undefined })]);
  check(same(cpu, gpu), "the CPU and the GPU return other rows");

  // Without `gpu`, the first run is on the CPU, and the next ones wherever.
  for (const wait of [0, 1, 400, 0]) {
    await new Promise((done) => setTimeout(done, wait));
    check(same(cpu, await db.query(sql)), "a later run returns other rows");
  }
  await db.addArrow("t", await db.query("SELECT id + 1 AS id, name FROM t"));
  check(!same(cpu, await db.query(sql)), "the rows of the table before");
  await db.addArrow("t", rows);
  check(same(cpu, await db.query(sql)), "not the rows of the new table");

  const plan = await db.query(`EXPLAIN ANALYZE ${sql}`);
  check(new TextDecoder().decode(plan).includes("output_rows"), "EXPLAIN ANALYZE without metrics");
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
  await checkStorage(rows);
}

/** As a browser that was killed during a write does. */
async function leaveHalfAFile(database) {
  let directory = await navigator.storage.getDirectory();
  for (const part of ["cuberel", encodeURIComponent(database)]) directory = await directory.getDirectoryHandle(part);
  const file = await (await directory.getFileHandle("half.parquet.tmp", { create: true })).createWritable();
  await file.write("PAR1");
  await file.close();
}

async function checkStorage(rows) {
  const name = `check ${crypto.randomUUID()}`;
  let db = await connect(name);
  await db.addArrow("Kept / 表", rows);
  await db.addArrow("gone", rows);
  await db.remove("gone");
  await fails(db.addParquet("new", new Blob(["not Parquet"])), "");
  await fails(db.addParquet("Kept / 表", new Blob(["not Parquet"])), "");
  await fails(connect(name), "open in another page");
  db.close();
  await leaveHalfAFile(name);

  db = await connect(name);
  check((await db.tables()).join() === "Kept / 表", `tables ${await db.tables()}`);
  check(same(await db.query('SELECT * FROM "Kept / 表"'), rows), "another table after opening again");
  await db.remove("Kept / 表");
  db.close();
  db = await connect(name);
  check((await db.tables()).length === 0, "a removed table is back");
  db.close();
}
