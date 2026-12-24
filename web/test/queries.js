// Random aggregates, GROUP BYs, joins and filters over the page's tables `sales`
// and `products`, each on the CPU and the GPU.

/** A function that returns the next query. `wide` adds 64-bit integers. */
export function queries(seed, wide = false) {
  let state = seed >>> 0 || 1;
  const random = (n) => {
    state ^= state << 13; state >>>= 0; state ^= state >>> 17; state ^= state << 5; state >>>= 0;
    return state % n;
  };
  const pick = (xs) => xs[random(xs.length)];
  const some = (xs, n) => xs.map((x) => [random(1e6), x]).sort((a, b) => a[0] - b[0]).slice(0, n).map((x) => x[1]);
  const SALES = ["id", "day", "amount", "fee", "product"], PRODUCTS = ["product_id", "category", "cost"];
  const value = (columns, large = wide) => {
    const c = pick(columns);
    if (large && random(2)) {
      const literal = pick([1, 3, 7, 1000, 65537, 5000000000, -4, -3000000000]);
      switch (random(7)) {
        case 0: return `${c} * ${literal}`;
        case 1: return `CAST(${c} AS BIGINT) * ${pick(columns)}`;
        case 2: return `(${c} - 5000) * (${pick(columns)} - 77) + ${literal}`;
        case 3: return `CASE WHEN CAST(${pick(columns)} AS BIGINT) * ${literal} < ${pick(columns)} - ${literal} THEN ${c} ELSE ${literal} END`;
        case 4: return `nullif(CAST(${c} AS BIGINT) - ${pick(columns)}, ${random(9)})`;
        case 5: return `CAST(${c} AS INT) * CAST(${pick(columns)} - ${pick([50, 200, 5000])} AS INT)`;
        default: return `${c} - ${literal}`;
      }
    }
    switch (random(6)) {
      case 0: return `${c} + ${pick(columns)}`;
      case 1: return `${c} - ${pick(columns)}`;
      case 2: return `CASE WHEN ${pick(columns)} < ${random(300)} THEN ${c} ELSE ${pick(columns)} END`;
      case 3: return `nullif(${c}, ${pick(columns)})`;
      default: return c;
    }
  };
  const test = (columns) => wide && random(3) === 0
    ? `${value(columns)} ${pick(["<", ">", "<=", ">=", "<>", "="])} ${pick([0, 90, -5000, 1000000, 20000000000, -3])}`
    : `${pick(columns)} ${pick(["<", ">", "<=", ">=", "<>"])} ${pick([50, 90, 180, 1000, 5000, 9000])}`;
  const where = (columns) => {
    const tests = Array.from({ length: random(4) }, () => test(columns));
    return tests.length ? ` WHERE ${tests.join(pick([" AND ", " AND ", " OR "]))}` : "";
  };
  const aggregate = (columns) => {
    const name = pick(["sum", "min", "max", "count", "avg", "count(*)"]);
    // DataFusion adds F64s for avg: how it rounds large ones depends on the batches.
    return name === "count(*)" ? name : `${name}(${value(columns, wide && name !== "avg")})`;
  };
  const aggregates = (columns) => Array.from({ length: 1 + random(4) }, (_, i) => `${aggregate(columns)} AS a${i}`).join(", ");
  return () => {
    const kind = random(wide ? 10 : 8);
    if (kind > 7) return `SELECT id, ${value(SALES)} AS a, ${value(SALES)} AS b FROM sales WHERE ${test(SALES)}`;
    if (kind < 2) return `SELECT ${aggregates(SALES)} FROM sales${where(SALES)}`;
    if (kind < 5) {
      const keys = some(["day", "fee", "product", "city", "id", "day + fee", "nullif(fee, 7)"], 1 + random(2)).join(", ");
      return `SELECT ${keys}, ${aggregates(SALES)} FROM sales${where(SALES)} GROUP BY ${keys}`;
    }
    const all = [...SALES, ...PRODUCTS];
    if (kind === 5) {
      return `SELECT category, ${aggregates(all)} FROM sales JOIN products ON product = product_id${where(all)} GROUP BY category`;
    }
    if (kind === 6) {
      const join = pick(["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"]);
      const [from, to] = pick([["sales", "products"], ["products", "sales"]]);
      return `SELECT id, amount, cost FROM ${from} ${join} (SELECT * FROM ${to} WHERE ${test(to === "sales" ? SALES : PRODUCTS)}) t ON product = product_id AND ${pick(["1 = 1", "category = fee", "category = fee"])} WHERE coalesce(id, 0) < 50000`;
    }
    const not = pick(["", "NOT "]);
    return random(2)
      ? `SELECT id, amount FROM sales WHERE ${test(SALES)} AND ${not}EXISTS (SELECT * FROM products WHERE product = product_id AND ${test(PRODUCTS)}${pick(["", " AND cost > amount"])})`
      : `SELECT * FROM products WHERE ${not}EXISTS (SELECT * FROM sales WHERE product = product_id AND ${test(SALES)}${pick(["", " AND cost > amount"])})`;
  };
}

/** Plans that a browser runs in another way than other systems do. */
const SPECIAL = [
  "SELECT id FROM sales WHERE day < 9 UNION ALL SELECT cost FROM products",
  "SELECT a, count(*) AS n FROM (SELECT fee AS a FROM sales UNION ALL SELECT category FROM products) GROUP BY a",
  "SELECT city, count(DISTINCT product) AS n FROM sales GROUP BY city",
  "SELECT DISTINCT product, fee FROM sales",
  "SELECT count(DISTINCT id) AS n FROM sales WHERE day < 200",
  "SELECT fee, count(DISTINCT id) AS n FROM sales GROUP BY fee",
  "SELECT count(DISTINCT city) AS n FROM sales",
  "SELECT city, fee, amount, id FROM sales ORDER BY city, fee DESC, amount, id",
  "SELECT a.city, b.city AS other, count(*) AS n, sum(amount) AS s FROM sales a JOIN (SELECT id AS i, city FROM sales WHERE fee < 9) b ON a.product = i GROUP BY a.city, b.city",
  "SELECT category, count(*) AS n, sum(amount) AS s FROM sales JOIN products ON product = product_id WHERE day >= 40 AND fee > 3 GROUP BY category",
  "SELECT count(*) AS n, sum(amount) AS s, min(cost) AS c FROM sales JOIN products ON product = product_id WHERE category = 3 AND day > 20",
  "SELECT count(*) AS n, sum(amount) AS s FROM sales WHERE EXISTS (SELECT * FROM products WHERE product = product_id AND cost < 900)",
  "SELECT count(*) AS n FROM sales WHERE day > 50 AND NOT EXISTS (SELECT * FROM products WHERE product = product_id AND cost < 900)",
  "SELECT product, count(*) AS n, sum(amount) AS s FROM sales GROUP BY product ORDER BY s DESC, product LIMIT 10",
  "SELECT product, max(id) AS m FROM sales GROUP BY product ORDER BY m, product LIMIT 7",
  "SELECT id, fee, sum(amount) AS s FROM sales WHERE day < 200 GROUP BY id, fee ORDER BY s, id LIMIT 12 OFFSET 3",
  "SELECT id % 100 AS r, count(*) AS n, sum(day / 30) AS s FROM sales WHERE id % 7 <> 3 GROUP BY r",
  "SELECT fee > 50 AS dear, count(*) AS n, sum(amount) AS s FROM sales GROUP BY dear",
  "SELECT sum((CAST(id AS BIGINT) - 500000) * 1000003 % 86400000) AS a, sum((CAST(id AS BIGINT) - 500000) * 1000003 / 977) AS b FROM sales",
];

/** Runs `count` queries, or fewer in `limitMs`. `call` sends the worker a message. */
export async function run(call, count, seed, limitMs = 25000, wide = false) {
  const next = queries(seed, wide), start = performance.now();
  const summary = { queries: 0, onGpu: 0, operators: {}, overflow: 0, differ: [], failed: {} };
  while (summary.queries < count && performance.now() - start < limitMs) {
    const sql = SPECIAL[summary.queries++] ?? next();
    try {
      const { gpu, resident } = await call("everywhere", sql);
      if (gpu.kernel_launches && resident.kernel_launches) summary.onGpu++;
      for (const [name] of resident.plan.matchAll(/Cube\w+Exec/g)) summary.operators[name] = (summary.operators[name] ?? 0) + 1;
    } catch (error) {
      const text = error.message;
      if (text.includes("结果不同")) summary.differ.push(sql);
      else if (text.includes("Arithmetic overflow")) summary.overflow++; // The CPU comes first, and fails.
      else (summary.failed[text.slice(0, 160)] ??= []).push(sql);
    }
  }
  summary.seconds = (performance.now() - start) / 1000;
  return summary;
}
