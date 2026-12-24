/** Start a database. It has no tables yet. */
export function connect(): Promise<Connection>;

/** An SQL database in a worker. It does one thing at a time, in order. */
export interface Connection {
  /** Why queries cannot use the GPU, or undefined if they can. */
  readonly gpuError: string | undefined;

  /**
   * Make a Parquet file the table `name`, instead of an earlier table of that
   * name. Queries read only the parts of it that they need.
   *
   * @param source A `File`, another `Blob`, or a URL.
   * @returns The name and type of each column.
   */
  addParquet(name: string, source: Blob | string | URL): Promise<string[]>;

  /**
   * Make a copy of the rows the table `name`.
   *
   * @param bytes An Arrow IPC stream or file, such as `tableToIPC(table)` of
   *   the package `apache-arrow` returns.
   * @returns The name and type of each column.
   */
  addArrow(name: string, bytes: Uint8Array): Promise<string[]>;

  /** Forget the table `name`. */
  remove(name: string): Promise<void>;

  /**
   * Run one query. Statements that write, such as `CREATE TABLE`, fail.
   *
   * @returns The rows as an Arrow IPC stream, which `tableFromIPC` of the
   *   package `apache-arrow` reads.
   */
  query(sql: string, options?: QueryOptions): Promise<Uint8Array>;

  /** Stop the worker and free its memory. What still runs fails. */
  close(): void;
}

export interface QueryOptions {
  /** Whether the GPU does the operators that it can. By default, if there is one. */
  gpu?: boolean;
  /** Stops the query, which then fails with the signal's reason. */
  signal?: AbortSignal;
}
