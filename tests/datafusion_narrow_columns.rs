//! Columns of Parquet tables kept in fewer bytes for fused aggregates and for
//! joins that take them along: the same rows as DataFusion's own scan, whatever
//! the widths are and whichever operator reads them, and no more memory than
//! they need.
#![cfg(feature = "parquet")]
use cuberel::datafusion::{AdapterOptions, ColumnCache, register, register_parquet};
use datafusion::{
    arrow::{
        array::{
            ArrayRef, BooleanArray, Date32Array, Decimal128Array, Int32Array, Int64Array,
            RecordBatch, StringArray,
        },
        util::pretty::pretty_format_batches,
    },
    execution::session_state::SessionStateBuilder,
    parquet::{arrow::ArrowWriter, file::properties::WriterProperties},
    physical_plan::{ExecutionPlan, collect, displayable, execution_plan::reset_plan_states},
    prelude::{ParquetReadOptions, SessionConfig, SessionContext},
};
use std::{fs::File, path::PathBuf, sync::Arc};

/// A directory of its own, removed at the end.
struct Directory(PathBuf);

impl Directory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("cuberel-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, batch: &RecordBatch, group_rows: usize) {
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(group_rows))
            .build();
        let file = File::create(self.0.join(name)).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(properties)).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    fn url(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Rows of the first file: more than two decoded arrays of a row group.
const ROWS: i64 = 200_000;
const FEW: i64 = 5_000;

fn random(i: i64) -> i64 {
    (i.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64) >> 20).rem_euclid(1 << 40)
}

fn rows(start: i64, rows: i64) -> RecordBatch {
    let range = || start..start + rows;
    let some = |i: i64| random(i) % 11 != 0;
    let decimals = |precision: u8, scale: i8, value: &dyn Fn(i64) -> Option<i128>| -> ArrayRef {
        let array: Decimal128Array = range().map(value).collect();
        Arc::new(array.with_precision_and_scale(precision, scale).unwrap())
    };
    let texts = |value: &dyn Fn(i64) -> Option<String>| -> ArrayRef {
        Arc::new(range().map(value).collect::<StringArray>())
    };
    let dates = |value: &dyn Fn(i64) -> Option<i32>| -> ArrayRef {
        Arc::new(range().map(value).collect::<Date32Array>())
    };
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "flag",
            texts(&|i| Some(["A", "N", "R"][(random(i) % 3) as usize].into())),
        ),
        (
            "status",
            texts(&|i| some(i).then(|| format!("a status of some length {}", i % 2))),
        ),
        // The same in every array but one.
        (
            "name",
            texts(&|i| {
                Some(format!(
                    "name {}",
                    if i / 65_536 == 1 { i % 300 } else { i % 5 }
                ))
            }),
        ),
        (
            "text",
            texts(&|i| Some(format!("text {}", random(i) % 50_000))),
        ),
        (
            "b",
            Arc::new(range().map(|i| Some(i % 3 == 0)).collect::<BooleanArray>()),
        ),
        ("id", Arc::new(range().map(Some).collect::<Int64Array>())),
        (
            "k",
            Arc::new(
                range()
                    .map(|i| some(i).then_some((random(i) % 9) as i32 - 4))
                    .collect::<Int32Array>(),
            ),
        ),
        (
            "j",
            Arc::new(range().map(|i| Some(i % 40 + 1000)).collect::<Int64Array>()),
        ),
        (
            "none",
            Arc::new(Int64Array::from(vec![None; rows as usize])),
        ),
        // Of one byte and of two; the other way around further down.
        (
            "early",
            dates(&|i| Some((random(i) % 100) as i32 + if i < 70_000 { 0 } else { 100 })),
        ),
        (
            "ship",
            dates(&|i| Some((random(i + 1) % 100) as i32 + if i < 70_000 { 90 } else { 0 })),
        ),
        (
            "commit",
            dates(&|i| some(i + 2).then_some((random(i + 7) % 2500) as i32 + 8000)),
        ),
        (
            "quantity",
            decimals(15, 2, &|i| Some(i128::from(random(i) % 50 + 1) * 100)),
        ),
        (
            "price",
            decimals(15, 2, &|i| Some(i128::from(random(i + 1) % 10_000_000))),
        ),
        (
            "discount",
            decimals(15, 2, &|i| Some(i128::from(random(i + 2) % 11))),
        ),
        (
            "tax",
            decimals(15, 2, &|i| some(i).then_some(i128::from(random(i + 3) % 9))),
        ),
        // One byte, then eight, then more than a word holds.
        (
            "mixed",
            decimals(38, 2, &|i| {
                Some(match i / 65_536 {
                    0 => i128::from(i % 100) - 50,
                    1 => i128::from(i) << 30,
                    _ => i128::from(i - ROWS / 2) << (i % 80),
                })
            }),
        ),
    ];
    RecordBatch::try_from_iter_with_nullable(columns.into_iter().map(|(name, array)| {
        let nullable = !matches!(name, "flag" | "id" | "price");
        (name, array, nullable)
    }))
    .unwrap()
}

/// Two files, one of them with small row groups.
fn files(name: &str) -> Directory {
    let directory = Directory::new(name);
    directory.write("a.parquet", &rows(0, ROWS), 150_000);
    directory.write("b.parquet", &rows(ROWS, FEW), 1_000);
    directory
}

async fn oracle(files: &Directory) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(4);
    let ctx = SessionContext::new_with_config(config);
    ctx.register_parquet("t", files.url(), ParquetReadOptions::default())
        .await
        .unwrap();
    ctx
}

async fn context(
    files: &Directory,
    options: AdapterOptions,
    cache: &ColumnCache,
) -> SessionContext {
    partitioned(files, options, cache, 4).await
}

async fn partitioned(
    files: &Directory,
    options: AdapterOptions,
    cache: &ColumnCache,
    partitions: usize,
) -> SessionContext {
    let builder = SessionStateBuilder::new_with_default_features()
        .with_config(SessionConfig::new().with_target_partitions(partitions));
    let ctx = SessionContext::new_with_state(register(builder, options).build());
    register_parquet(&ctx, "t", files.url(), cache)
        .await
        .unwrap();
    ctx
}

fn fused() -> AdapterOptions {
    AdapterOptions::planning_only().with_fused_aggregates(1)
}

async fn plan(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let frame = ctx.sql(sql).await.unwrap_or_else(|e| panic!("{e}\n{sql}"));
    frame.create_physical_plan().await.unwrap()
}

fn shown(plan: &Arc<dyn ExecutionPlan>) -> String {
    displayable(plan.as_ref()).indent(true).to_string()
}

async fn result(ctx: &SessionContext, plan: Arc<dyn ExecutionPlan>) -> String {
    let text = shown(&plan);
    let batches = collect(plan, ctx.task_ctx())
        .await
        .unwrap_or_else(|e| panic!("{e}\n{text}"));
    let table = pretty_format_batches(&batches).unwrap().to_string();
    let mut lines: Vec<&str> = table.lines().collect();
    lines.sort_unstable();
    lines.join("\n")
}

async fn query(ctx: &SessionContext, sql: &str) -> String {
    result(ctx, plan(ctx, sql).await).await
}

fn is_narrow(plan: &str) -> bool {
    plan.contains("DataSourceExec: partitions=4, narrow")
}

/// The rows the fused aggregates of `plan` computed in words, and others.
fn computed(plan: &Arc<dyn ExecutionPlan>) -> (usize, usize) {
    let mut sums = (0, 0);
    if plan.name() == "FusedAggregateExec" {
        let metrics = plan.metrics().unwrap();
        let of = |name| metrics.sum_by_name(name).map_or(0, |v| v.as_usize());
        sums = (of("native_rows"), of("wide_rows"));
    }
    for child in plan.children() {
        let (native, wide) = computed(child);
        sums = (sums.0 + native, sums.1 + wide);
    }
    sums
}

const Q1: &str = "count(*), count(tax), sum(quantity), sum(price), sum(price * (1 - discount)), \
     sum(price * (1 - discount) * (1 + tax)), avg(quantity), avg(price), avg(discount), avg(tax)";
const OTHERS: &str = "count(none), sum(none), min(none), sum(mixed), min(mixed), max(mixed), \
     sum(mixed * discount), min(early), max(ship), min(commit), max(k), sum(id), \
     sum(id * 3 - k), sum(j), avg(k), count(status), count(k)";

/// Every filter with every second list of keys and one of aggregates.
fn queries() -> Vec<String> {
    let filters = [
        "true",
        "early < ship",
        "early = ship OR k > j - 1003",
        "commit >= DATE '1993-01-01' AND ship <= commit AND early <> ship",
        "commit >= DATE '1993-01-01' AND commit < DATE '1994-01-01' \
         AND discount BETWEEN 0.05 AND 0.07 AND quantity < 24",
        "flag IN ('A', 'R')",
        "status LIKE '%1'",
        "status IS NULL AND flag <> 'N'",
        "status IS NOT NULL AND name > 'name 3'",
        "text LIKE '%7' AND b",
        "mixed > 0 AND mixed < 100000000",
        "k = 3 AND 1010 < j AND status LIKE '%0'",
        "none = 1",
        "none IS NULL AND price > 5000",
    ];
    let keys = ["", "flag, status", "k", "b, j", "name", "early", "quantity"];
    let mut queries = vec![];
    for (what, aggregates) in [Q1, OTHERS].into_iter().enumerate() {
        for (f, filter) in filters.iter().enumerate() {
            for (k, keys) in keys.iter().enumerate() {
                if (f + k) % 2 != what {
                    continue;
                }
                queries.push(match *keys {
                    "" => format!("SELECT {aggregates} FROM t WHERE {filter}"),
                    _ => {
                        format!("SELECT {keys}, {aggregates} FROM t WHERE {filter} GROUP BY {keys}")
                    }
                });
            }
        }
    }
    queries.extend([
        // A projection and names of its own between them.
        "SELECT f, sum(x), count(*) FROM (SELECT flag AS f, price * (1 - discount) AS x, k AS y \
         FROM t AS u WHERE quantity < 10) AS v WHERE y > 0 GROUP BY f"
            .to_owned(),
        "SELECT (SELECT max(price) FROM t) - (SELECT min(price) FROM t WHERE flag = 'A')"
            .to_owned(),
        // Too many groups for the fused aggregate: DataFusion's reads them.
        "SELECT early, ship, j, count(*), sum(price), min(mixed) FROM t GROUP BY early, ship, j"
            .to_owned(),
        "SELECT flag, count(*) FROM t GROUP BY flag UNION ALL SELECT status, sum(k) FROM t \
         WHERE status IS NOT NULL GROUP BY status"
            .to_owned(),
    ]);
    queries
}

#[tokio::test]
async fn same_rows_as_datafusion() {
    let files = files("narrow-rows");
    let plain = oracle(&files).await;
    let queries = queries();
    let cache = ColumnCache::new(1 << 30);
    let ours = context(&files, fused(), &cache).await;
    // Of two entries, only one of which holds a column at a time.
    let small = ColumnCache::new(3_000_000);
    let tight = context(&files, fused(), &small).await;
    let (mut narrow, mut in_one_pass, mut others) = (0, 0, 0);
    for sql in &queries {
        let plan = plan(&ours, sql).await;
        let text = shown(&plan);
        let expected = query(&plain, sql).await;
        assert_eq!(result(&ours, plan).await, expected, "{sql}\n{text}");
        assert_eq!(query(&tight, sql).await, expected, "{sql}");
        if is_narrow(&text) {
            narrow += 1;
            if text.contains("FusedAggregateExec") {
                in_one_pass += 1;
            } else {
                others += 1;
            }
        }
    }
    assert!(
        narrow >= 60 && in_one_pass >= 50 && others >= 1,
        "{narrow} {in_one_pass} {others}"
    );
    let stats = small.stats();
    assert!(
        stats.bytes <= stats.capacity_bytes && stats.evictions > 0,
        "{stats:?}"
    );
    // Each form of a column from the other one, and both kept.
    let wide = [
        "SELECT * FROM t WHERE id % 1001 = 7",
        "SELECT name, early, count(DISTINCT flag), max(status) FROM t GROUP BY name, early",
        "SELECT a.k, sum(b.mixed) FROM t a JOIN t b ON a.id = b.id WHERE a.j = 1007 GROUP BY a.k",
    ];
    let summary = format!("SELECT flag, status, {Q1} FROM t GROUP BY flag, status");
    let mut from_narrow = vec![summary.as_str()];
    from_narrow.extend(wide);
    let from_wide = from_narrow.iter().rev().copied().collect();
    for sqls in [from_narrow, from_wide] {
        let cache = ColumnCache::new(1 << 30);
        let ours = context(&files, fused(), &cache).await;
        let mut entries = vec![];
        for sql in sqls {
            let plan = plan(&ours, sql).await;
            assert_eq!(is_narrow(&shown(&plan)), sql == summary, "{}", shown(&plan));
            assert_eq!(result(&ours, plan).await, query(&plain, sql).await, "{sql}");
            entries.push(cache.stats().entries);
        }
        assert!(entries.last() > entries.first(), "{entries:?}");
    }
}

/// What it is for: fewer bytes, and every row computed from them.
#[tokio::test]
async fn columns_take_the_bytes_they_need() {
    let files = files("narrow-bytes");
    let plain = oracle(&files).await;
    let sql = format!(
        "SELECT flag, status, {Q1} FROM t WHERE commit <= DATE '1998-09-02' GROUP BY flag, status"
    );
    let bytes = |cache: &ColumnCache| cache.stats().bytes as f64 / (ROWS + FEW) as f64;
    let cache = ColumnCache::new(1 << 30);
    let ours = context(&files, fused(), &cache).await;
    let first = plan(&ours, &sql).await;
    assert!(is_narrow(&shown(&first)), "{}", shown(&first));
    let expected = query(&plain, &sql).await;
    assert_eq!(result(&ours, first.clone()).await, expected);
    assert_eq!(computed(&first), ((ROWS + FEW) as usize, 0));
    // Two strings of a byte, a date and a quantity of two, a price of four,
    // two rates of one, and the NULLs of some.
    assert_eq!(cache.stats().entries, 14);
    assert!((12.0..13.5).contains(&bytes(&cache)), "{}", bytes(&cache));
    let misses = cache.stats().misses;
    assert_eq!(query(&ours, &sql).await, expected);
    assert_eq!(cache.stats().misses, misses);
    // As wide as their types without it.
    let wide = ColumnCache::new(1 << 30);
    let without = context(&files, fused().with_fused_aggregates(0), &wide).await;
    assert_eq!(query(&without, &sql).await, expected);
    assert!(bytes(&wide) > 95.0, "{}", bytes(&wide));
    // A cache that holds the narrow columns only.
    let tight = ColumnCache::new(4_000_000);
    let ours = context(&files, fused(), &tight).await;
    let plan = plan(&ours, &sql).await;
    assert!(is_narrow(&shown(&plan)), "{}", shown(&plan));
    assert_eq!(result(&ours, plan).await, expected);
}

#[tokio::test]
async fn other_scans_keep_their_types() {
    let files = files("narrow-others");
    let plain = oracle(&files).await;
    let cache = ColumnCache::new(1 << 30);
    let sum = "SELECT flag, sum(price) FROM t GROUP BY flag";
    let rows = (ROWS + FEW) as u64;
    for (options, partitions, narrow) in [
        (fused(), 4, true),
        (fused().with_fused_aggregates(rows), 4, true),
        (fused().with_fused_aggregates(rows + 1), 4, false),
        (fused().with_fused_aggregates(0), 4, false),
        // The aggregate is not split into two there.
        (fused(), 1, false),
    ] {
        let ctx = partitioned(&files, options, &cache, partitions).await;
        let plan = plan(&ctx, sum).await;
        let text = shown(&plan);
        assert_eq!(text.contains("narrow"), narrow, "{text}");
        assert_eq!(result(&ctx, plan).await, query(&plain, sum).await);
    }
    let ctx = context(&files, fused(), &cache).await;
    for sql in [
        "SELECT text, count(*) FROM t GROUP BY text",
        "SELECT id, sum(price) FROM t GROUP BY id",
        "SELECT count(DISTINCT flag) FROM t",
        "SELECT sum(price) FILTER (WHERE k > 1) FROM t",
        "SELECT upper(flag), sum(price) FROM t GROUP BY 1",
        "SELECT sum(price / 7) FROM t",
        // Its tests can fail, or are not known.
        "SELECT sum(price) FROM t WHERE k > j - 1003",
        "SELECT sum(price) FROM t WHERE 10 / (k + 5) > 2",
        "SELECT round(stddev(k), 6) FROM t",
        "SELECT max(flag) FROM t",
        "SELECT avg(mixed) FROM t",
        "SELECT sum(price) FROM t WHERE length(flag) = 1",
        "SELECT price FROM t ORDER BY id LIMIT 3",
        "SELECT a.flag, sum(b.price) FROM t a JOIN t b ON a.id = b.id GROUP BY a.flag",
        "SELECT flag, sum(price) OVER (PARTITION BY flag) FROM t WHERE id < 100",
    ] {
        let plan = plan(&ctx, sql).await;
        let text = shown(&plan);
        assert!(!text.contains("narrow"), "{sql}\n{text}");
        assert_eq!(result(&ctx, plan).await, query(&plain, sql).await, "{sql}");
    }
}

/// Joins read narrow columns, and test their keys in the scan.
fn joined() -> AdapterOptions {
    AdapterOptions::planning_only()
        .with_collected_builds(1 << 30)
        .with_key_bitmaps(1)
        .with_balanced_scans(1)
        .with_filter_order(1)
        .with_narrow_payloads(1)
}

/// Joins of `t` with few of its own rows, whose decimals they only take along.
const CARRIED: [&str; 14] = [
    // The keys of a filter that is tested in the scan, before another filter
    // and without one.
    "SELECT b.flag, sum(b.price), sum(b.mixed), count(b.tax) FROM t a JOIN t b ON a.id = b.id \
     WHERE a.j = 1007 AND b.k > 0 GROUP BY b.flag",
    "SELECT b.id, b.price, b.mixed, b.tax FROM t a JOIN t b ON a.id = b.id WHERE a.j = 1007",
    // Only the columns that are stored narrow, and none of the rows.
    "SELECT sum(b.price * (1 - b.discount)) FROM t a JOIN t b ON a.id = b.id WHERE a.id = -1",
    // Hardly a row is dropped.
    "SELECT sum(b.price), min(b.mixed), max(b.mixed) FROM t a JOIN t b ON a.id = b.id \
     WHERE a.id > 10 AND b.id < 204000",
    // Filters on the build side, of one stage and of several.
    "SELECT a.price, a.mixed, b.id FROM t a JOIN t b ON a.id = b.id WHERE a.k = 3 AND a.j = 1012",
    "SELECT sum(a.price), sum(b.mixed) FROM t a JOIN t b ON a.id = b.id \
     WHERE a.text LIKE '%77' AND a.k > 1 AND a.commit < DATE '1994-01-01' AND b.b",
    // Rows without a partner, on either side.
    "SELECT a.id, a.tax, b.price, b.mixed FROM (SELECT * FROM t WHERE k = 2) a \
     LEFT JOIN (SELECT * FROM t WHERE j = 1003) b ON a.id = b.id WHERE a.id % 7 = 0",
    "SELECT sum(b.price), sum(b.mixed), count(*) FROM (SELECT * FROM t WHERE k = 2) a \
     FULL JOIN (SELECT * FROM t WHERE j = 1003) b ON a.id = b.id",
    "SELECT id, price, mixed, tax FROM t WHERE k = 1 AND id IN (SELECT id FROM t WHERE j = 1021)",
    "SELECT sum(price), sum(mixed) FROM t WHERE k = 1 \
     AND id NOT IN (SELECT id FROM t WHERE j = 1021)",
    "SELECT sum(mixed) FROM t u WHERE EXISTS (SELECT 1 FROM t v WHERE v.id = u.id AND v.k IS NULL)",
    // Keys that are NULL, and two joins above one scan.
    "SELECT sum(c.price), sum(c.mixed), count(*) FROM (SELECT DISTINCT k FROM t WHERE k > 2) a \
     JOIN t c ON a.k = c.k JOIN (SELECT id FROM t WHERE j = 1001) d ON d.id = c.id",
    // No condition a hash join takes.
    "SELECT sum(a.price), max(b.mixed) FROM t a JOIN t b ON a.id < b.id \
     WHERE a.id > 204900 AND b.id > 204950",
    // Of every row the greatest first.
    "SELECT b.price, b.id, b.mixed FROM t a JOIN t b ON a.id = b.id WHERE a.b \
     ORDER BY b.price DESC, b.id LIMIT 20",
];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn joins_take_narrow_columns_along() {
    let files = files("narrow-joins");
    let plain = oracle(&files).await;
    let cache = ColumnCache::new(1 << 30);
    let wide = ColumnCache::new(1 << 30);
    // Of a few entries.
    let small = ColumnCache::new(5_000_000);
    let contexts = [
        context(&files, joined(), &cache).await,
        context(&files, joined().with_fused_aggregates(1), &cache).await,
        // Every filter is DataFusion's, and no scan is shared.
        context(
            &files,
            AdapterOptions::planning_only().with_narrow_payloads(1),
            &cache,
        )
        .await,
        context(&files, joined(), &small).await,
        context(&files, joined().with_narrow_payloads(0), &wide).await,
    ];
    let (mut tested, mut untested) = (0, 0);
    for sql in CARRIED {
        let expected = query(&plain, sql).await;
        for (i, ctx) in contexts.iter().enumerate() {
            let first = plan(ctx, sql).await;
            let text = shown(&first);
            // The small cache may not have room for the columns.
            if i != 3 {
                assert_eq!(is_narrow(&text), i != 4, "{sql}\n{text}");
            }
            assert_eq!(result(ctx, first.clone()).await, expected, "{sql}\n{text}");
            // A plan that runs again has its filters where they were.
            let again = reset_plan_states(first).unwrap();
            if i != 3 {
                assert_eq!(shown(&again), text);
            }
            assert_eq!(result(ctx, again).await, expected, "{sql}\n{text}");
            tested += usize::from(text.contains("KeyFilterExec: keys=[id"));
            untested += usize::from(text.contains("KeyFilterExec: keys=[],"));
            // No filter has every row of a narrow scan widened for it.
            if i < 2 {
                let lines: Vec<&str> = text.lines().map(str::trim_start).collect();
                let widened = lines.windows(3).any(|l| {
                    l[0].starts_with("FilterExec")
                        && l[1].starts_with("BalancedScanExec")
                        && l[2].contains("narrow")
                });
                assert!(!widened, "{sql}\n{text}");
            }
        }
    }
    assert!(tested >= 12 && untested >= 8, "{tested} {untested}");
    assert!(small.stats().evictions > 0, "{:?}", small.stats());
}

/// The bytes of each column a query reads, in the cache.
#[tokio::test]
async fn only_decimals_that_are_taken_along_are_narrow() {
    let files = files("narrow-carried");
    let plain = oracle(&files).await;
    let rows = (ROWS + FEW) as u64;
    let aggregate = |keys: &str| {
        format!(
            "SELECT b.flag, sum(b.price), (SELECT max(s) FROM (SELECT sum(price) AS s FROM t \
             GROUP BY {keys})) FROM t a JOIN t b ON a.id = b.id WHERE a.j = 1007 GROUP BY b.flag"
        )
    };
    let carried = "SELECT sum(b.price) FROM t a JOIN t b ON a.id = b.id WHERE a.j = 1007";
    let with = |min_rows| {
        joined()
            .with_fused_aggregates(1)
            .with_narrow_payloads(min_rows)
    };
    for (sql, options, partitions, narrow) in [
        (carried.to_owned(), with(1), 4, 1),
        (carried.to_owned(), with(rows), 4, 1),
        (carried.to_owned(), with(rows + 1), 4, 0),
        (carried.to_owned(), with(1), 1, 0),
        // No row is dropped before its price is needed.
        (
            "SELECT sum(b.price) FROM t a JOIN t b ON a.id = b.id".to_owned(),
            with(1),
            4,
            0,
        ),
        (
            "SELECT sum(b.price) FROM t b LEFT JOIN t a ON a.id = b.id AND a.j = 1007".to_owned(),
            with(1),
            4,
            0,
        ),
        // Except those of the other side.
        (
            "SELECT sum(b.price) FROM t a LEFT JOIN t b ON a.id = b.id WHERE a.j = 1007".to_owned(),
            with(1),
            4,
            1,
        ),
        // Compared by a filter, by a join, and by a subquery of another kind.
        (format!("{carried} AND b.price > 5000"), with(1), 4, 0),
        (
            format!("{carried} AND a.price < b.price + 1"),
            with(1),
            4,
            0,
        ),
        (
            format!(
                "{carried} AND b.k > (SELECT count(DISTINCT id) - 90000 FROM t WHERE price > 50000)"
            ),
            with(1),
            4,
            0,
        ),
        // An aggregate of the same query reads it narrow as well, unless it has
        // too many groups.
        (
            format!("{carried} AND b.k > (SELECT min(k) FROM t WHERE price > 50)"),
            with(1),
            4,
            2,
        ),
        (aggregate("flag"), with(1), 4, 2),
        (aggregate("id"), with(1), 4, 0),
        // Not a decimal.
        (
            "SELECT sum(b.k) FROM t a JOIN t b ON a.id = b.id WHERE a.j = 1007".to_owned(),
            with(1),
            4,
            0,
        ),
    ] {
        let cache = ColumnCache::new(1 << 30);
        let ctx = partitioned(&files, options, &cache, partitions).await;
        let plan = plan(&ctx, &sql).await;
        let text = shown(&plan);
        assert_eq!(text.matches(", narrow").count(), narrow, "{sql}\n{text}");
        assert_eq!(result(&ctx, plan).await, query(&plain, &sql).await, "{sql}");
    }
    // Four bytes instead of sixteen, of each row.
    let bytes = |cache: &ColumnCache| cache.stats().bytes / rows;
    let (narrow, wide) = (ColumnCache::new(1 << 30), ColumnCache::new(1 << 30));
    for (cache, min_rows) in [(&narrow, 1), (&wide, 0)] {
        query(&context(&files, with(min_rows), cache).await, carried).await;
    }
    assert_eq!(bytes(&wide) - bytes(&narrow), 12);
}

/// Sums that do not fit fail, as they do without it.
#[tokio::test]
async fn overflow_is_an_error() {
    let files = Directory::new("narrow-overflow");
    let column = |value: i64| -> ArrayRef { Arc::new(Int64Array::from(vec![value; 100_000])) };
    let batch = RecordBatch::try_from_iter([("a", column(i64::MAX / 1000)), ("b", column(1000))]);
    files.write("a.parquet", &batch.unwrap(), 50_000);
    let ctx = context(&files, fused(), &ColumnCache::new(1 << 30)).await;
    for (sql, fails) in [
        ("SELECT sum(a) FROM t", true),
        ("SELECT max(a * b) FROM t", false),
        ("SELECT max(a * (b + 1)) FROM t", true),
        ("SELECT sum(b) FROM t WHERE a > 5", false),
    ] {
        let plan = plan(&ctx, sql).await;
        // The other column needs all of its bits.
        assert_eq!(
            is_narrow(&shown(&plan)),
            sql.contains('b'),
            "{}",
            shown(&plan)
        );
        assert_eq!(collect(plan, ctx.task_ctx()).await.is_err(), fails, "{sql}");
    }
}

/// Aggregates over narrow columns on a device.
#[cfg(any(feature = "cpu", feature = "metal"))]
mod device {
    use super::*;
    use cuberel::{
        Executor,
        datafusion::{AggregateCompletionMode, CostModel, InputCache, Placement},
    };

    fn aggregates(executor: &Executor) -> AdapterOptions {
        AdapterOptions::with_executor(executor.clone())
            .with_fused_aggregates(1)
            .with_group_aggregate_placement(Placement::Device)
    }

    fn on_device(plan: &str) -> bool {
        plan.contains("CubeGroupAggregateExec") || plan.contains("CubeAggregateExec")
    }

    /// Placement takes them off the CPU although they are fused there, and
    /// the columns are uploaded as they are stored.
    pub(super) async fn same_rows(executor: Executor, name: &str) {
        let files = files(&format!("narrow-device-{name}"));
        let plain = oracle(&files).await;
        let cache = ColumnCache::new(1 << 30);
        let inputs = InputCache::new(1 << 30);
        let streamed = context(&files, aggregates(&executor), &cache).await;
        let options = aggregates(&executor)
            .with_input_cache(inputs.clone())
            .with_aggregate_completion_mode(AggregateCompletionMode::Windowed)
            .with_aggregate_request_rows(1 << 16);
        let resident = context(&files, options, &cache).await;
        let (mut placed, mut kept) = (0, 0);
        for sql in queries() {
            let expected = query(&plain, &sql).await;
            for ctx in [&streamed, &resident] {
                let plan = plan(ctx, &sql).await;
                let text = shown(&plan);
                assert_eq!(result(ctx, plan).await, expected, "{sql}\n{text}");
                if is_narrow(&text) && on_device(&text) {
                    placed += 1;
                } else {
                    kept += 1;
                }
            }
        }
        // The others compute with values the device has no type for.
        assert!(placed >= 50 && kept >= 10, "{placed} {kept}");
        // Uploaded once, for this query and the ones like it.
        let sql = "SELECT flag, sum(price), count(*) FROM t WHERE quantity < 20 GROUP BY flag";
        query(&resident, sql).await;
        let misses = inputs.stats().misses;
        let again = "SELECT flag, sum(price), count(*) FROM t WHERE quantity < 30 GROUP BY flag";
        assert_eq!(query(&resident, again).await, query(&plain, again).await);
        assert_eq!(inputs.stats().misses, misses);
    }

    /// The narrow columns are the CPU's too: what it takes to read them
    /// decides, and neither side is out of reach.
    pub(super) async fn cheaper_side(executor: Executor, name: &str) {
        let files = files(&format!("narrow-routes-{name}"));
        let plain = oracle(&files).await;
        let cache = ColumnCache::new(1 << 30);
        let queries = [
            "SELECT flag, sum(price), avg(discount) FROM t GROUP BY flag",
            "SELECT sum(price * discount), count(*) FROM t WHERE quantity < 24",
        ];
        for (cost, device) in [(0.0, false), (1e6, true)] {
            let mut model = CostModel::default();
            let sides = model.group.iter_mut().map(|point| &mut point.sides);
            for sides in sides.chain([&mut model.snapshot_global]) {
                sides.narrow.fixed_ms = cost;
                sides.narrow.per_million = [cost; 3];
                // Not what wide columns cost.
                sides.cpu.fixed_ms = 1e6 - cost;
            }
            let options = aggregates(&executor).with_cost_model(Some(model));
            let ours = context(&files, options, &cache).await;
            for sql in queries {
                let plan = plan(&ours, sql).await;
                let text = shown(&plan);
                assert!(is_narrow(&text), "{text}");
                assert_eq!(on_device(&text), device, "{text}");
                assert_eq!(text.contains("FusedAggregateExec"), !device, "{text}");
                assert_eq!(result(&ours, plan).await, query(&plain, sql).await);
            }
        }
    }
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cpu_device_reads_narrow_columns() {
    let executor = cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap();
    device::same_rows(executor.clone(), "cpu").await;
    device::cheaper_side(executor, "cpu").await;
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metal_device_reads_narrow_columns() {
    let device = cubecl::Device::metal(Default::default()).unwrap();
    let executor = cuberel::Executor::new(device.client()).unwrap();
    device::same_rows(executor.clone(), "metal").await;
    device::cheaper_side(executor, "metal").await;
}
