// The database in a thread of its own, so that the page keeps responding.
// The page sends [id, method, ...arguments] and gets [id, result] or
// [id, undefined, message of the error].
import init, { Database, Place } from "./cuberel_web.js";
import { Storage } from "./storage.js";

let database;
/** Where the tables stay, if they do. */
let storage;

/**
 * Add a table, and keep what `data` returns as its file. Afterwards the table
 * is the kept one: the new, or if anything fails the one from before.
 */
async function keep(table, add, data) {
  try {
    const columns = await add();
    await storage.write(table, await data());
    return columns;
  } finally {
    const file = await storage.read(table);
    if (file) await database.add_parquet(table, file); else database.remove(table);
  }
}

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: status ${response.status}`);
  return response.body;
}

/** `answer` as a plain object, which can be sent. */
function plain(answer) {
  const { columns, cells, rows, milliseconds, plan, gpu, kernel_launches, uploaded_bytes, read_bytes } = answer;
  return { columns, cells, rows, milliseconds, plan, gpu, kernel_launches, uploaded_bytes, read_bytes };
}

async function answered(sql, place) {
  const answer = await database.sql(sql, place);
  try {
    return plain(answer);
  } finally {
    answer.free();
  }
}

const methods = {
  /** Why there is no GPU, or undefined. With a name, tables stay in the browser. */
  async open(name) {
    await init();
    if (name !== undefined) storage = await Storage.open(name);
    database = await Database.open();
    for (const [table, file] of await storage?.tables() ?? []) await database.add_parquet(table, file);
    return database.gpu_error;
  },
  addSales: (rows) => database.add_sales(rows),
  addTrips: (rows) => database.add_trips(rows),
  /** `source` is a File, another Blob, or a URL. */
  addParquet(name, source) {
    const add = () => database.add_parquet(name, source);
    return storage ? keep(name, add, () => source instanceof Blob ? source : download(source)) : add();
  },
  /** `bytes` is an Arrow IPC stream or file. */
  addArrow(name, bytes) {
    const add = () => database.add_arrow(name, bytes);
    return storage ? keep(name, add, () => database.parquet(name)) : add();
  },
  async remove(name) {
    await storage?.remove(name);
    database.remove(name);
  },
  tables: () => database.tables(),
  /** The rows of the query as an Arrow IPC stream. */
  arrow: (sql, gpu, parameters) =>
    database.arrow(sql, gpu === undefined ? Place.Best : gpu ? Place.GpuResident : Place.Cpu, parameters),
  /** The table as a Parquet file. */
  parquet: (name) => database.parquet(name),
  /** The query in one place: "cpu", or "gpu" with the columns kept there. */
  run: (sql, place) => answered(sql, place === "gpu" ? Place.GpuResident : Place.Cpu),
  /** The query where earlier runs of it were faster. */
  best: (sql) => answered(sql, Place.Best),
  /** The query on the CPU and, if there is one, twice on the GPU. */
  async everywhere(sql) {
    const places = database.gpu_error === undefined
      ? { cpu: Place.Cpu, gpu: Place.Gpu, resident: Place.GpuResident }
      : { cpu: Place.Cpu };
    const answers = {};
    try {
      for (const [name, place] of Object.entries(places)) answers[name] = await database.sql(sql, place);
      if (Object.values(answers).some((a) => !a.equals(answers.cpu))) throw new Error("CPU 和 GPU 的结果不同");
      return Object.fromEntries(Object.entries(answers).map(([name, a]) => [name, plain(a)]));
    } finally {
      for (const answer of Object.values(answers)) answer.free();
    }
  },
  async measure(rows, runs) {
    return (await database.measure(rows, runs)).map(({ workload, cpu, gpu, gpu_first, upload, equal }) =>
      ({ workload, cpu, gpu, gpu_first, upload, equal }));
  },
  /** An OffscreenCanvas, on which `draw` shows its points. */
  setCanvas: (canvas) => database.set_canvas(canvas),
  /** A point for each row of a query with two numeric columns. `ends` are those of the axes. */
  async draw(sql, ends) {
    const drawing = await database.draw(sql, ends);
    const { columns, bounds, rows, milliseconds, direct, read_bytes } = drawing;
    drawing.free();
    return { columns, bounds: [...bounds], rows, milliseconds, direct, read_bytes };
  },
  /** Makes the running query fail. */
  cancel: () => database.cancel(),
};

/** Methods that run. Without any for so many ms, the GPU gets ready for the next. */
let busy = 0;
const IDLE = 30;
let idle;
let preparing = false;

async function prepare() {
  if (preparing) return;
  preparing = true;
  try {
    while (!busy && await database?.prepare());
  } catch (error) {
    console.warn(error);
  }
  preparing = false;
}

onmessage = async ({ data: [id, method, ...rest] }) => {
  busy++;
  clearTimeout(idle);
  try {
    const result = await methods[method](...rest);
    postMessage([id, result], result instanceof Uint8Array ? [result.buffer] : []);
  } catch (error) {
    postMessage([id, undefined, error.message ?? String(error)]);
  }
  if (--busy === 0) idle = setTimeout(prepare, IDLE);
};
