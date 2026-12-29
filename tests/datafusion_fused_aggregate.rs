//! The fused CPU aggregate: same rows as DataFusion's filter, projection and
//! partial aggregate it replaces, over key and argument types, NULLs, values
//! that need more than 64 bits, tests in any order, many groups, inputs that
//! are not snapshots, errors and repeated executions.
#![cfg(feature = "datafusion")]
use arrow_array::{
    ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int8Array, Int16Array,
    Int32Array, Int64Array, LargeStringArray, RecordBatch, StringArray, StringViewArray,
};
use arrow_schema::DataType;
use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const ROWS: i64 = 60_000;
const PARTITIONS: usize = 4;

fn random(i: i64) -> i64 {
    (i.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64) >> 20).rem_euclid(1 << 40)
}

fn decimals(precision: u8, scale: i8, value: impl Fn(i64) -> Option<i128>) -> ArrayRef {
    let array: Decimal128Array = (0..ROWS).map(value).collect();
    Arc::new(array.with_precision_and_scale(precision, scale).unwrap())
}

/// `line`, like the columns of TPC-H lineitem, and others that are harder.
fn columns() -> Vec<(&'static str, ArrayRef)> {
    let rows = || 0..ROWS;
    let flag = |i: i64| ["A", "N", "R"][(random(i) % 3) as usize];
    let long = |i: i64| match random(i) % 6 {
        0 => None,
        1 => Some(""),
        2 => Some("twelve bytes"),
        3 => Some("thirteen byte"),
        4 => Some("a much longer string than that"),
        _ => Some("a much longer string than this"),
    };
    let some = |i: i64| random(i) % 11 != 0;
    vec![
        (
            "flag",
            Arc::new(StringViewArray::from_iter_values(rows().map(flag))),
        ),
        (
            "status",
            Arc::new(StringArray::from_iter_values(
                rows().map(|i| ["F", "O"][i as usize % 2]),
            )),
        ),
        (
            "long",
            Arc::new(rows().map(long).collect::<StringViewArray>()),
        ),
        (
            "large",
            Arc::new(rows().map(long).collect::<LargeStringArray>()),
        ),
        (
            "b",
            Arc::new(
                rows()
                    .map(|i| some(i).then_some(i % 3 == 0))
                    .collect::<BooleanArray>(),
            ),
        ),
        (
            "i8",
            Arc::new(Int8Array::from_iter_values(
                rows().map(|i| (i % 256 - 128) as i8),
            )),
        ),
        (
            "i16",
            Arc::new(
                rows()
                    .map(|i| some(i).then_some((random(i) % 7) as i16 - 3))
                    .collect::<Int16Array>(),
            ),
        ),
        (
            "i32",
            Arc::new(Int32Array::from_iter_values(
                rows().map(|i| (random(i) >> 8) as i32),
            )),
        ),
        (
            "i64",
            Arc::new(
                rows()
                    .map(|i| some(i + 1).then_some(random(i) - (1 << 39)))
                    .collect::<Int64Array>(),
            ),
        ),
        // Sums of these wrap.
        (
            "huge",
            Arc::new(Int64Array::from_iter_values(rows().map(|i| i64::MAX - i))),
        ),
        (
            "ship",
            Arc::new(Date32Array::from_iter_values(
                rows().map(|i| (random(i) % 2500) as i32),
            )),
        ),
        (
            "commit",
            Arc::new(
                rows()
                    .map(|i| some(i + 2).then_some((random(i + 7) % 2500) as i32))
                    .collect::<Date32Array>(),
            ),
        ),
        (
            "quantity",
            decimals(15, 2, |i| Some(i128::from(random(i) % 50 + 1) * 100)),
        ),
        (
            "price",
            decimals(15, 2, |i| Some(i128::from(random(i + 1) % 10_000_000))),
        ),
        (
            "discount",
            decimals(15, 2, |i| Some(i128::from(random(i + 2) % 11))),
        ),
        (
            "tax",
            decimals(15, 2, |i| some(i).then_some(i128::from(random(i + 3) % 9))),
        ),
        (
            "scale4",
            decimals(12, 4, |i| {
                Some(i128::from(random(i + 4) % 100_000) - 50_000)
            }),
        ),
        // Fits a word in most blocks only.
        (
            "rare",
            decimals(38, 2, |i| {
                Some(if i % 9001 == 9000 {
                    i128::from(i) << 70
                } else {
                    i128::from(i)
                })
            }),
        ),
        (
            "wide",
            decimals(38, 0, |i| Some((i128::from(random(i)) - (1 << 39)) << 60)),
        ),
        // NULLs over values that fit neither the precision nor a word.
        (
            "under",
            Arc::new(
                Decimal128Array::new(
                    rows()
                        .map(|i| if i % 3 == 0 { i128::MAX } else { i.into() })
                        .collect::<Vec<_>>()
                        .into(),
                    Some(rows().map(|i| i % 3 != 0).collect::<Vec<_>>().into()),
                )
                .with_data_type(DataType::Decimal128(15, 2)),
            ),
        ),
        (
            "none",
            Arc::new(Int64Array::from(vec![None; ROWS as usize])),
        ),
        ("many", Arc::new(Int64Array::from_iter_values(rows()))),
        // Few groups where the sample looks, many further down.
        (
            "late",
            Arc::new(Int64Array::from_iter_values(
                rows().map(|i| if i % 1875 < 1100 { i % 3 } else { i }),
            )),
        ),
        (
            "f",
            Arc::new(Float64Array::from_iter_values(
                rows().map(|i| i as f64 / 8.0),
            )),
        ),
    ]
}

/// In batches of 1875 rows, so that blocks end inside and at their ends.
fn table() -> MemTable {
    let batch = RecordBatch::try_from_iter_with_nullable(columns().into_iter().map(|(name, a)| {
        let nullable = a.null_count() > 0;
        (name, a, nullable)
    }))
    .unwrap();
    let mut parts = vec![vec![]; PARTITIONS];
    for (i, start) in (0..batch.num_rows()).step_by(1875).enumerate() {
        parts[i % PARTITIONS].push(batch.slice(start, 1875.min(batch.num_rows() - start)));
    }
    MemTable::try_new(batch.schema(), parts).unwrap()
}

fn context(options: Option<AdapterOptions>, partitions: usize) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(partitions);
    let ctx = match options {
        Some(options) => SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                options,
            )
            .build(),
        ),
        None => SessionContext::new_with_config(config),
    };
    ctx.register_table("line", Arc::new(table())).unwrap();
    ctx
}

/// Integers wrap, as in the DataFusion these tests compare with.
fn fused() -> AdapterOptions {
    checked(1).with_checked_integers(false)
}

fn checked(fused: u64) -> AdapterOptions {
    AdapterOptions::planning_only().with_fused_aggregates(fused)
}

async fn plan(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let frame = ctx.sql(sql).await.unwrap_or_else(|e| panic!("{e}\n{sql}"));
    frame.create_physical_plan().await.unwrap()
}

fn shown(plan: &Arc<dyn ExecutionPlan>) -> String {
    displayable(plan.as_ref()).indent(true).to_string()
}

fn operators(plan: &Arc<dyn ExecutionPlan>, name: &str) -> Vec<Arc<dyn ExecutionPlan>> {
    let mut found: Vec<_> = (plan.children().into_iter())
        .flat_map(|child| operators(child, name))
        .collect();
    if plan.name() == name {
        found.push(plan.clone());
    }
    found
}

/// The rows of every fused aggregate computed in words, and by DataFusion.
fn computed(plan: &Arc<dyn ExecutionPlan>) -> (usize, usize) {
    let mut sums = (0, 0);
    for fused in operators(plan, "FusedAggregateExec") {
        let metrics = fused.metrics().unwrap();
        let of = |name| metrics.sum_by_name(name).map_or(0, |v| v.as_usize());
        sums = (sums.0 + of("native_rows"), sums.1 + of("wide_rows"));
    }
    sums
}

async fn rows(ctx: &SessionContext, plan: Arc<dyn ExecutionPlan>) -> String {
    let schema = plan.schema();
    let text = shown(&plan);
    let batches = collect(plan, ctx.task_ctx())
        .await
        .unwrap_or_else(|e| panic!("{e}\n{text}"));
    for batch in &batches {
        assert_eq!(batch.schema().fields(), schema.fields());
    }
    sorted(&batches)
}

fn sorted(batches: &[RecordBatch]) -> String {
    let table = pretty_format_batches(batches).unwrap().to_string();
    let mut lines: Vec<&str> = table.lines().collect();
    lines.sort_unstable();
    lines.join("\n")
}

const AGGREGATES: &str = "count(*), count(tax), sum(quantity), sum(price), \
     sum(price * (1 - discount)), sum(price * (1 - discount) * (1 + tax)), \
     avg(quantity), avg(price), avg(discount), avg(tax)";
const EXTREMES: &str = "min(ship), max(ship), min(i8), max(i16), min(i32), max(i64), \
     min(price - discount), max(tax), min(under), max(wide), min(rare), count(long)";
const INTEGERS: &str = "sum(i64), sum(i8), sum(i16 + i32), sum(i8 * i8 - i8), sum(i64 * 3 - i32), avg(i8), \
     avg(i16), avg(i32), count(none), sum(none), min(none), avg(under), sum(under)";

const Q1: &str = "ship <= DATE '1970-01-01' + INTERVAL '2460' DAY";
const Q6: &str = "ship >= DATE '1971-01-01' AND ship < DATE '1972-01-01' \
                  AND discount BETWEEN 0.05 AND 0.07 AND quantity < 24";

#[tokio::test]
async fn same_rows_as_datafusion() {
    let filters = [
        "true",
        Q1,
        Q6,
        "ship < commit",
        "ship = commit OR i8 > i16 + 100",
        "commit <> DATE '1971-01-01' AND 5 >= i16 AND ship >= commit",
        "long LIKE '%that' AND ship < DATE '1971-01-01'",
        "ship < DATE '1970-02-01' AND flag IN ('A', 'R') AND tax IS NOT NULL",
        "i64 > 0 AND i64 <> 17 AND 0 < price AND i32 <> 5",
        "quantity = 7 AND discount > 0.02 AND discount > 0.03 AND tax < 0.05",
        "rare > 100 AND wide < 0",
        "b AND i16 = i16",
        // None.
        "quantity > 1000",
        "ship IS NULL AND price > 5",
    ];
    let keys = [
        "",
        "flag, status",
        "long",
        "large, b",
        "i16",
        "i16, flag, b, status",
        "quantity",
    ];
    let (ours, plain) = (
        context(Some(fused()), PARTITIONS),
        context(None, PARTITIONS),
    );
    let mut queries = vec![];
    for (what, aggregates) in [AGGREGATES, EXTREMES, INTEGERS].into_iter().enumerate() {
        for (f, filter) in filters.iter().enumerate() {
            for (k, keys) in keys.iter().enumerate() {
                // Every pair of the three lists, not every triple.
                if what > 0 && (f + k) % 3 != what {
                    continue;
                }
                queries.push(match *keys {
                    "" => format!("SELECT {aggregates} FROM line WHERE {filter}"),
                    _ => format!(
                        "SELECT {keys}, {aggregates} FROM line WHERE {filter} GROUP BY {keys}"
                    ),
                });
            }
        }
    }
    // Rows are counted without looking at any.
    for counts in ["count(*)", "count(*), count(tax)", "count(i32)"] {
        queries.extend((filters.iter()).map(|f| format!("SELECT {counts} FROM line WHERE {f}")));
    }
    let mut fused = 0;
    for sql in queries {
        let plan = plan(&ours, &sql).await;
        let text = shown(&plan);
        fused += operators(&plan, "FusedAggregateExec").len();
        let expected = rows(&plain, self::plan(&plain, &sql).await).await;
        assert_eq!(rows(&ours, plan).await, expected, "{sql}\n{text}");
    }
    // The others have more groups, or few rows in the sample.
    assert!(fused >= 100, "{fused}");
}

/// The queries it is for run in it, in words.
#[tokio::test]
async fn covers_tpch_q1_and_q6() {
    let ctx = context(Some(fused()), PARTITIONS);
    let sql = format!("SELECT flag, status, {AGGREGATES} FROM line WHERE {Q1} GROUP BY 1, 2");
    let q1 = plan(&ctx, &sql).await;
    let text = shown(&q1);
    assert_eq!(operators(&q1, "FusedAggregateExec").len(), 1, "{text}");
    assert!(operators(&q1, "FilterExec").is_empty(), "{text}");
    rows(&ctx, q1.clone()).await;
    assert_eq!(computed(&q1), (ROWS as usize, 0));

    let q6 = plan(
        &ctx,
        &format!("SELECT sum(price * discount) FROM line WHERE {Q6}"),
    )
    .await;
    let text = shown(&q6);
    assert_eq!(operators(&q6, "FusedAggregateExec").len(), 1, "{text}");
    assert!(operators(&q6, "FilterExec").is_empty(), "{text}");
    let first = rows(&ctx, q6.clone()).await;
    assert_eq!(computed(&q6), (ROWS as usize, 0));
    // The same plan twice at once, in one task and in two.
    let (a, b) = tokio::join!(rows(&ctx, q6.clone()), rows(&ctx, q6.clone()));
    assert_eq!((&a, &b), (&first, &first));
    let task = ctx.task_ctx();
    let (a, b) = tokio::join!(
        collect(q6.clone(), task.clone()),
        collect(q6.clone(), task.clone())
    );
    assert_eq!(a.unwrap(), b.unwrap());
    assert_eq!(computed(&q6), (5 * ROWS as usize, 0));
}

/// Only the blocks that need more than 64 bits leave the words.
#[tokio::test]
async fn wide_values_are_computed_by_datafusion() {
    let (ours, plain) = (
        context(Some(fused()), PARTITIONS),
        context(None, PARTITIONS),
    );
    for (sum, some, all) in [
        ("sum(rare), min(discount)", true, false),
        ("sum(rare * discount)", true, false),
        ("sum(wide), min(discount)", true, true),
        // Wraps at 32 bits.
        ("sum(i32 * i32)", true, true),
        ("sum(price * price * price)", true, true),
        ("sum(huge), min(huge)", true, true),
        // Its bound does not, though its values would.
        ("sum(huge - 9000000000000000000)", true, true),
        // NULLs do not count, whatever is under them.
        ("sum(under), min(discount)", false, false),
        ("sum(under * discount)", false, false),
    ] {
        for (filter, group) in [("true", ""), ("quantity < 9", "GROUP BY flag")] {
            let sql = format!("SELECT {sum} FROM line WHERE {filter} {group}");
            let plan = plan(&ours, &sql).await;
            assert_eq!(operators(&plan, "FusedAggregateExec").len(), 1, "{sql}");
            let expected = rows(&plain, self::plan(&plain, &sql).await).await;
            assert_eq!(rows(&ours, plan.clone()).await, expected, "{sql}");
            let (native, wide) = computed(&plan);
            assert_eq!(native + wide, ROWS as usize, "{sql}");
            assert_eq!(
                (wide > 0, native == 0),
                (some, all),
                "{sql}: {native} {wide}"
            );
        }
    }
}

/// One aggregate of a plain column costs little already.
#[tokio::test]
async fn single_aggregates_of_plain_columns_are_left() {
    let ctx = context(Some(fused()), PARTITIONS);
    for (what, times) in [
        ("count(*)", 0),
        ("avg(discount)", 0),
        ("max(i64), count(*)", 0),
        ("sum(price * discount)", 1),
        ("sum(price), max(i64)", 1),
    ] {
        let sql = format!("SELECT {what} FROM line WHERE quantity < 9");
        let plan = plan(&ctx, &sql).await;
        assert_eq!(operators(&plan, "FusedAggregateExec").len(), times, "{sql}");
    }
}

/// Integer arithmetic and sums fail where they overflow, on the rows that pass
/// the filters only, and exactly as without the operator.
#[tokio::test]
async fn overflow_fails_as_without_it() {
    let (ours, plain) = (
        context(Some(checked(1)), PARTITIONS),
        context(Some(checked(0)), PARTITIONS),
    );
    let (mut failed, mut passed) = (0, 0);
    for what in [
        "sum(i64), min(i8)",
        "sum(i64 * 3 - i32), avg(i8), max(i64 - 1)",
        "sum(i8), sum(i16 + i32), min(i8 * i8 - i8)",
        "sum(i32 * i32)",
        "sum(huge), min(i8)",
        // The two parts alone do not fit.
        "sum(huge - 9000000000000000000), count(*)",
        "sum(huge + many)",
        "min(huge + 100)",
        "sum(CAST(huge AS DECIMAL(19, 0)))",
        "sum(price * (1 - discount))",
        "sum(none), min(i8)",
    ] {
        for filter in ["true", "many < 200", "many > 200 AND i8 = 4", "i8 > 200"] {
            for group in ["", " GROUP BY flag, status"] {
                let sql = format!("SELECT {what} FROM line WHERE {filter}{group}");
                let (plan, other) = (plan(&ours, &sql).await, plan(&plain, &sql).await);
                let text = shown(&plan);
                assert_eq!(operators(&plan, "FusedAggregateExec").len(), 1, "{text}");
                let ours = collect(plan, ours.task_ctx()).await;
                match (ours, collect(other, plain.task_ctx()).await) {
                    (Ok(ours), Ok(expected)) => {
                        assert_eq!(sorted(&ours), sorted(&expected), "{sql}\n{text}");
                        passed += 1;
                    }
                    (Err(error), Err(_)) => {
                        let error = error.to_string().to_lowercase();
                        let expected = ["overflow", "out of range"];
                        assert!(expected.iter().any(|e| error.contains(e)), "{sql}: {error}");
                        failed += 1;
                    }
                    (ours, expected) => panic!("{sql}\n{ours:?}\n{expected:?}"),
                }
            }
        }
    }
    assert!(failed >= 10 && passed >= 40, "{failed} {passed}");
}

/// A sample can miss the groups: they are output early, more than once.
#[tokio::test]
async fn more_groups_than_the_sample_showed() {
    let (ours, plain) = (
        context(Some(fused()), PARTITIONS),
        context(None, PARTITIONS),
    );
    let sql = "SELECT late, count(*), sum(price), min(ship) FROM line GROUP BY late";
    let late = plan(&ours, sql).await;
    assert_eq!(
        operators(&late, "FusedAggregateExec").len(),
        1,
        "{}",
        shown(&late)
    );
    let expected = rows(&plain, plan(&plain, sql).await).await;
    assert_eq!(rows(&ours, late).await, expected);
    // The sample shows these.
    let many = plan(
        &ours,
        "SELECT many, count(*), sum(price) FROM line GROUP BY many",
    )
    .await;
    assert!(operators(&many, "FusedAggregateExec").is_empty());
}

#[tokio::test]
async fn unsupported_aggregates_keep_their_plan() {
    let (ours, plain) = (
        context(Some(fused()), PARTITIONS),
        context(None, PARTITIONS),
    );
    for sql in [
        "SELECT sum(f), count(*) FROM line",
        "SELECT count(DISTINCT i16), sum(DISTINCT i8) FROM line",
        "SELECT sum(price) FILTER (WHERE i8 > 3) FROM line",
        "SELECT sum(CASE WHEN i8 > 3 THEN price ELSE 0 END) FROM line",
        "SELECT flag, sum(price) FROM line GROUP BY GROUPING SETS ((flag), ())",
        "SELECT upper(flag), sum(price) FROM line GROUP BY 1",
        "SELECT sum(price / 3) FROM line",
        "SELECT sum(price) FROM line WHERE ship > commit + 1000",
        "SELECT stddev(i32) FROM line WHERE i8 = 1",
        // A test that can fail has to wait for the ones before it.
        "SELECT sum(price) FROM line WHERE i16 <> 0 AND 10 / (i16 * i16 + 1) > 2",
    ] {
        let plan = plan(&ours, sql).await;
        assert!(
            operators(&plan, "FusedAggregateExec").is_empty(),
            "{sql}\n{}",
            shown(&plan)
        );
        let expected = rows(&plain, self::plan(&plain, sql).await).await;
        assert_eq!(rows(&ours, plan).await, expected, "{sql}");
    }
    // Off by default, and for inputs known to be smaller.
    for options in [AdapterOptions::planning_only(), checked(ROWS as u64 + 1)] {
        let plan = plan(
            &context(Some(options), PARTITIONS),
            "SELECT sum(price) FROM line",
        )
        .await;
        assert!(operators(&plan, "FusedAggregateExec").is_empty());
    }
}

/// Inputs that are no snapshots, and what else reads the same plan.
#[tokio::test]
async fn joins_shared_subplans_and_one_partition() {
    let options = AdapterOptions::throughput_cpu()
        .with_fused_aggregates(1)
        .with_checked_integers(false)
        .with_shared_subplans(64 << 20);
    let plain = context(None, PARTITIONS);
    for sql in [
        "SELECT sum(a.price * b.discount), count(*) FROM line a JOIN line b ON a.many = b.many \
         WHERE a.i8 > b.i16",
        "WITH t AS (SELECT flag, sum(price) AS s FROM line GROUP BY flag) \
         SELECT flag, s FROM t WHERE s = (SELECT max(s) FROM t)",
        "SELECT x + 1, y FROM (SELECT count(*) AS x, sum(i8) AS y FROM line WHERE i8 > 5) t",
        "SELECT sum(price) FROM (SELECT * FROM line ORDER BY many LIMIT 1000) t",
        "SELECT sum(price) FROM (SELECT * FROM line LIMIT 1000000) t",
        "SELECT count(*) FROM line WHERE i8 > 5 UNION ALL SELECT sum(i8) FROM line",
    ] {
        let expected = rows(&plain, plan(&plain, sql).await).await;
        for partitions in [1, PARTITIONS] {
            let ours = context(Some(options.clone()), partitions);
            let plan = plan(&ours, sql).await;
            let text = shown(&plan);
            assert_eq!(rows(&ours, plan).await, expected, "{sql}\n{text}");
        }
    }
}
