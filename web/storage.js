// Tables that stay in the browser: Parquet files in a directory of the site's
// private file system, one for each table.

const SUFFIX = ".parquet";
const fileName = (table) => encodeURIComponent(table) + SUFFIX;

export class Storage {
  #directory;

  /** The database `name`, which one page at a time can have open. */
  static async open(name) {
    const lock = `cuberel/${name}`;
    // Held until the worker ends. That of a connection just closed may take a moment.
    const patience = AbortSignal.timeout(2000);
    await new Promise((resolve, reject) => {
      navigator.locks.request(lock, { signal: patience }, () => {
        resolve();
        return new Promise(() => {});
      }).catch((error) => reject(
        patience.aborted ? new Error(`the database ${name} is open in another page`) : error,
      ));
    });
    const storage = new Storage();
    let directory = await navigator.storage.getDirectory();
    for (const part of ["cuberel", encodeURIComponent(name)]) {
      directory = await directory.getDirectoryHandle(part, { create: true });
    }
    storage.#directory = directory;
    return storage;
  }

  /** The name and the file of each table. */
  async tables() {
    const tables = [];
    for await (const [name, handle] of this.#directory.entries()) {
      // A browser that ends during a write can leave its temporary file here.
      if (!name.endsWith(SUFFIX)) continue;
      const file = await handle.getFile();
      // Empty if the first write did not succeed.
      if (file.size > 0) tables.push([decodeURIComponent(name.slice(0, -SUFFIX.length)), file]);
    }
    return tables;
  }

  /** The file of `table`, if there is one. */
  async read(table) {
    return (await this.tables()).find(([name]) => name === table)?.[1];
  }

  /** Make `data`, a Blob, a stream or bytes, the file of `table`: all of it or nothing. */
  async write(table, data) {
    const handle = await this.#directory.getFileHandle(fileName(table), { create: true });
    const file = await handle.createWritable();
    try {
      if (data instanceof ReadableStream) {
        await data.pipeTo(file);
      } else {
        await file.write(data);
        await file.close();
      }
    } catch (error) {
      await file.abort().catch(() => {});
      throw error;
    }
  }

  async remove(table) {
    await this.#directory.removeEntry(fileName(table)).catch((error) => {
      if (error.name !== "NotFoundError") throw error;
    });
  }
}
