/**
 * Start a database.
 *
 * @param name Its tables stay in the browser, in the private file system of the
 *   site, and are there again the next time. One page at a time can have it
 *   open. Without a name, the tables are gone when the connection closes.
 */
export function connect(name?: string): Promise<Connection>;

/** An SQL database in a worker. It does one thing at a time, in order. */
export interface Connection {
  /** Why queries cannot use the GPU, or undefined if they can. */
  readonly gpuError: string | undefined;

  /**
   * Make a Parquet file the table `name`, instead of an earlier table of that
   * name. Queries read only the parts of it that they need. A database with a
   * name keeps a copy of the whole file.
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

  /** The names of all tables. */
  tables(): Promise<string[]>;

  /** Forget the table `name`, and delete what the browser kept of it. */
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

/**
 * A value for a parameter of a query. A `number` without a fraction is a
 * `BIGINT` like a `bigint`, any other a `DOUBLE`. A `Date` is a `TIMESTAMP` in
 * UTC and a `Uint8Array` a `BINARY`. Give a decimal or a date as a `string`.
 */
export type Parameter = null | boolean | number | bigint | string | Date | Uint8Array;

export interface QueryOptions {
  /**
   * Values for `$1` and `$2` in an array, or for `$name` and `$other` in an
   * object. They are never read as SQL.
   */
  parameters?: readonly Parameter[] | Readonly<Record<string, Parameter>>;
  /**
   * Whether the GPU does the operators that it can. By default, a query runs on
   * the CPU the first time, and later where it is faster. While the connection
   * has nothing to do, it tries the query on the GPU and gets that ready.
   */
  gpu?: boolean;
  /** Stops the query, which then fails with the signal's reason. */
  signal?: AbortSignal;
}
