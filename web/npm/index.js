// The database runs in a worker of its own, so that the page keeps responding.
// See index.d.ts for what each method does.

export async function connect(name) {
  const connection = new Connection();
  try {
    await connection.open(name);
  } catch (error) {
    connection.close();
    throw error;
  }
  return connection;
}

export class Connection {
  gpuError;
  #worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  #calls = new Map();
  #last = 0;
  #closed;
  /** The database does one thing at a time. */
  #idle = Promise.resolve();

  constructor() {
    this.#worker.onmessage = ({ data: [id, result, error] }) => {
      const call = this.#calls.get(id);
      this.#calls.delete(id);
      if (error === undefined) call?.resolve(result); else call?.reject(new Error(error));
    };
    this.#worker.onerror = (event) => this.#end(event.message ?? "the worker did not load");
  }

  async open(name) {
    this.gpuError = await this.#next("open", name);
  }

  addParquet(name, source) {
    // A worker has the address of its script, not that of the page.
    const file = source instanceof Blob ? source : new URL(source, document.baseURI).href;
    return this.#next("addParquet", name, file);
  }

  addArrow(name, bytes) {
    return this.#next("addArrow", name, bytes);
  }

  tables() {
    return this.#next("tables");
  }

  remove(name) {
    return this.#next("remove", name);
  }

  async query(sql, { parameters, gpu, signal } = {}) {
    // It may have to wait, and the caller may change them.
    const values = structuredClone(parameters);
    const run = async () => {
      signal?.throwIfAborted();
      const stop = () => this.#call("cancel");
      signal?.addEventListener("abort", stop);
      try {
        return await this.#call("arrow", sql, gpu, values);
      } catch (error) {
        signal?.throwIfAborted();
        throw error;
      } finally {
        signal?.removeEventListener("abort", stop);
      }
    };
    return this.#after(run);
  }

  close() {
    this.#worker.terminate();
    this.#end("the connection is closed");
  }

  #next(...message) {
    return this.#after(() => this.#call(...message));
  }

  #after(work) {
    const result = this.#idle.then(work);
    this.#idle = result.catch(() => {});
    return result;
  }

  #call(...message) {
    return new Promise((resolve, reject) => {
      if (this.#closed) return reject(new Error(this.#closed));
      this.#calls.set(++this.#last, { resolve, reject });
      this.#worker.postMessage([this.#last, ...message]);
    });
  }

  #end(message) {
    this.#closed = message;
    for (const { reject } of this.#calls.values()) reject(new Error(message));
    this.#calls.clear();
  }
}
