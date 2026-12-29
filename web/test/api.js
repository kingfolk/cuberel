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

  await checkParameters(db, sql, cpu);
  await checkRecursion(db);
  await db.remove("t");
  await fails(db.query("SELECT * FROM t"), "t' not found");
  await checkDoubles(db);
  const last = db.query("SELECT 1");
  db.close();
  await fails(last, "closed");
  await fails(db.query("SELECT 1"), "closed");
  await checkStorage(rows);
}

/** From row 1 of `t` to every seventh after it, in as many levels. */
async function checkRecursion(db) {
  const sql = `
    WITH RECURSIVE r(id) AS (SELECT 1 UNION ALL SELECT t.id + 7 FROM r JOIN t ON t.id = r.id)
    SELECT count(*) AS n, max(id) AS id, sum(id) AS ids FROM r`;
  const expected = await db.query(`
    SELECT count(*) AS n, max(id) AS id, sum(id) AS ids
    FROM (SELECT value * 7 + 1 AS id FROM generate_series(0, 7143))`);
  check(same(await db.query(sql), expected), "a recursive query returns other rows");
  const plan = new TextDecoder().decode(await db.query(`EXPLAIN ${sql}`));
  check(plan.includes("RecursionExec"), "a plan for each level of a recursive query");
}

/** `sql` reads `t` and has the rows `expected`. */
async function checkParameters(db, sql, expected) {
  const gpu = db.gpuError === undefined;
  const is = async (parameters, query, literal) => {
    const [given, meant] = [await db.query(query, { parameters }), await db.query(literal)];
    check(same(given, meant), `${query} is not ${literal}`);
  };
  const types = "SELECT $1 AS v, arrow_typeof($1) AS t";
  const day = new Date("2024-02-29T12:34:56.789Z");
  for (const [value, literal] of [
    [null, "NULL"],
    [true, "true"],
    [7, "CAST(7 AS BIGINT)"],
    [-7n, "CAST(-7 AS BIGINT)"],
    [2 ** 53 - 1, "CAST(9007199254740991 AS BIGINT)"],
    [2n ** 64n - 1n, "CAST(18446744073709551615 AS BIGINT UNSIGNED)"],
    [0.5, "CAST(0.5 AS DOUBLE)"],
    [-0, "CAST('-0' AS DOUBLE)"],
    [1e300, "CAST('1e300' AS DOUBLE)"],
    [NaN, "CAST('NaN' AS DOUBLE)"],
    ["it's; DROP TABLE t; -- $2", "'it''s; DROP TABLE t; -- $2'"],
    [day, "arrow_cast('2024-02-29T12:34:56.789', 'Timestamp(Millisecond, Some(\"UTC\"))')"],
    [new Uint8Array([0, 255]), "arrow_cast(X'00FF', 'Binary')"],
  ]) {
    await is([value], types, types.replaceAll("$1", () => literal));
  }
  await is({ low: 10, name: "name 1" }, "SELECT * FROM t WHERE name = $name AND id > $low AND id < $low * 9",
    "SELECT * FROM t WHERE name = 'name 1' AND id > 10 AND id < 90");
  await is([2, 3], "SELECT $2 - $1 AS n", "SELECT CAST(3 AS BIGINT) - CAST(2 AS BIGINT) AS n");

  // The same plan as with a constant, and the same choice of where to run.
  const query = sql.replace("100", "$1");
  const plan = await db.query(`EXPLAIN ${query}`, { gpu, parameters: [100] });
  check(!gpu || new TextDecoder().decode(plan).includes("CubeGroupAggregateExec"), "a parameter keeps a query from the GPU");
  for (const options of [{ gpu: false }, { gpu }, {}, {}, {}]) {
    check(same(await db.query(query, { ...options, parameters: [100] }), expected), "another result with a parameter");
    await new Promise((done) => setTimeout(done, options.gpu === undefined ? 400 : 0));
  }
  check(!same(await db.query(query, { parameters: [40000] }), expected), "the parameter of an earlier query");

  // Those at the time of the call.
  const changing = [1];
  const first = db.query("SELECT $1 AS n", { parameters: changing });
  changing[0] = 2;
  check(same(await first, await db.query("SELECT $1 AS n", { parameters: [1] })), "a parameter changed after the call");

  for (const [parameters, message] of [
    [undefined, "$1"],
    [[], "$1"],
    [{ other: 1 }, "$1"],
    [[undefined], "$1 cannot be undefined"],
    [[[1]], "$1 cannot be Array"],
    [[2n ** 64n], "$1 does not fit into 64 bits"],
    [[new Date(NaN)], "$1 is an invalid Date"],
    ["7", "an array or an object"],
    [[() => 7], "could not be cloned"],
  ]) {
    await fails(db.query("SELECT $1 AS n", { parameters }), message);
  }
}

/** WebGPU has no 64-bit floats: it compares integers of the same order. */
async function checkDoubles(db) {
  const special = ["NULL", "'NaN'", "'-NaN'", "'Infinity'", "'-Infinity'", "'-0'", "'0'", "'5e-324'", "'-5e-324'", "'1.5'", "'-1.5'"];
  const cases = special.map((value, i) => `WHEN ${i} THEN CAST(${value} AS DOUBLE)`).join(" ");
  await db.addArrow("d", await db.query(`
    SELECT CAST(value AS INT) AS id, CASE value % 23 ${cases} ELSE (value * 7919 % 2000 - 1000) / 8.0 END AS x,
      CASE value % 29 ${cases} ELSE (value * 104729 % 2000 - 1000) / 8.0 END AS y
    FROM generate_series(1, 50000)`));
  const tests = ["x < 1.5", "x >= -0.0", "x = 0", "x > 'Infinity'", "x <= '-Infinity'", "x BETWEEN -3.25 AND 80", "x < y", "x = y",
    "x <> y", "x IS DISTINCT FROM y", "x IS NULL", "id > 100.5", "id % 7 <= 2.0"];
  for (const test of tests) {
    const sql = `SELECT count(*) AS n, sum(id) AS ids FROM d WHERE ${test}`;
    const [cpu, gpu] = [await db.query(sql, { gpu: false }), await db.query(sql, { gpu: db.gpuError === undefined })];
    check(same(cpu, gpu), `the CPU and the GPU disagree on ${test}`);
    const plan = await db.query(`EXPLAIN ${sql}`, { gpu: db.gpuError === undefined });
    check(db.gpuError !== undefined || new TextDecoder().decode(plan).includes("CubeAggregateExec"), `${test} is not on the GPU`);
  }
  await db.remove("d");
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
