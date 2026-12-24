// The database in a thread of its own, so that the page keeps responding.
// The page sends [id, method, ...arguments] and gets [id, result] or
// [id, undefined, message of the error].
import init, { Database, Place } from "./cuberel_web.js";

let database;

/** `answer` as a plain object, which can be sent. */
function plain(answer) {
  const { columns, cells, rows, milliseconds, plan, kernel_launches, uploaded_bytes, read_bytes } = answer;
  return { columns, cells, rows, milliseconds, plan, kernel_launches, uploaded_bytes, read_bytes };
}

const methods = {
  /** Why there is no GPU, or undefined. */
  async open() {
    await init();
    database = await Database.open();
    return database.gpu_error;
  },
  addSales: (rows) => database.add_sales(rows),
  /** `source` is a File, another Blob, or a URL. */
  addParquet: (name, source) => database.add_parquet(name, source),
  /** `bytes` is an Arrow IPC stream or file. */
  addArrow: (name, bytes) => database.add_arrow(name, bytes),
  remove: (name) => database.remove(name),
  /** The rows of the query as an Arrow IPC stream. */
  arrow: (sql, gpu) => database.arrow(sql, gpu ? Place.GpuResident : Place.Cpu),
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
  /** A point for each row of a query with two numeric columns. */
  async draw(sql) {
    const drawing = await database.draw(sql);
    const { columns, bounds, rows, milliseconds, direct, read_bytes } = drawing;
    drawing.free();
    return { columns, bounds: [...bounds], rows, milliseconds, direct, read_bytes };
  },
  /** Makes the running query fail. */
  cancel: () => database.cancel(),
};

onmessage = async ({ data: [id, method, ...rest] }) => {
  try {
    const result = await methods[method](...rest);
    postMessage([id, result], result instanceof Uint8Array ? [result.buffer] : []);
  } catch (error) {
    postMessage([id, undefined, error.message ?? String(error)]);
  }
};
