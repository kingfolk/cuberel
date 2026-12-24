//! Comparisons of DOUBLE columns on the device, against DataFusion alone:
//! NaN of both signs, infinities, zeros of both signs, subnormal numbers and
//! NULL. Also integers compared with a float, as SQL makes of `x < 1.5`.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, InputCache, Placement, register},
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const ROWS: usize = 20_000;
const SPECIAL: [f64; 14] = [
    f64::NAN,
    -f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    0.0,
    -0.0,
    f64::MIN_POSITIVE,
    -f64::MIN_POSITIVE,
    5e-324,
    -5e-324,
    f64::MAX,
    f64::MIN,
    1.5,
    -1.5,
];

fn batch() -> RecordBatch {
    let mut state = 88_172_645_463_325_252_u64;
    let mut below = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 1) % n
    };
    let mut float = || match below(4) {
        0 => SPECIAL[below(14) as usize],
        1 => f64::from_bits(below(u64::MAX >> 1) << 1),
        _ => (below(2_000) as f64 - 1_000.0) / 8.0,
    };
    let f: Float64Array = (0..ROWS).map(|r| (r % 7 != 0).then(&mut float)).collect();
    let g: Float64Array = (0..ROWS).map(|_| Some(float())).collect();
    let i: Int32Array = (0..ROWS)
        .map(|r| (r % 9 != 0).then_some(r as i32 % 21 - 10))
        .collect();
    let l: Int64Array = (0..ROWS)
        .map(|r| Some((r as i64 % 23 - 11) * 1_000_000_007))
        .collect();
    let x: Int32Array = (0..ROWS).map(|r| Some((r * 7 % 1_000) as i32)).collect();
    let columns: [(&str, ArrayRef, bool); 5] = [
        ("f", Arc::new(f), true),
        ("g", Arc::new(g), false),
        ("i", Arc::new(i), true),
        ("l", Arc::new(l), false),
        ("x", Arc::new(x), false),
    ];
    RecordBatch::try_from_iter_with_nullable(columns).unwrap()
}

fn context(options: Option<AdapterOptions>, batch: &RecordBatch) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(1);
    let mut builder = SessionStateBuilder::new_with_default_features().with_config(config);
    if let Some(options) = options {
        builder = register(builder, options);
    }
    let ctx = SessionContext::new_with_state(builder.build());
    let table = MemTable::try_new(batch.schema(), vec![vec![batch.clone()]]).unwrap();
    ctx.register_table("t", Arc::new(table)).unwrap();
    ctx
}

async fn run(ctx: &SessionContext, sql: &str) -> (String, String) {
    let plan = ctx.sql(sql).await.unwrap();
    let plan = plan.create_physical_plan().await.unwrap();
    let shown = displayable(plan.as_ref()).indent(false).to_string();
    let batches = collect(plan, ctx.task_ctx()).await.unwrap();
    (shown, pretty_format_batches(&batches).unwrap().to_string())
}

async fn exercise(executor: Executor) {
    let batch = batch();
    let cpu = context(None, &batch);
    let options = AdapterOptions::with_executor(executor)
        .with_group_aggregate_placement(Placement::Device)
        .with_join_placement(Placement::Device);
    let device = context(Some(options.clone()), &batch);
    let kept = context(
        Some(options.with_input_cache(InputCache::new(1 << 28))),
        &batch,
    );
    let mut wrong = Vec::new();
    let mut tests = Vec::new();
    for op in ["<", "<=", ">", ">=", "=", "<>"] {
        tests.push(format!("f {op} g"));
        for value in [
            "0.0",
            "-0.0",
            "1.5",
            "CAST('NaN' AS DOUBLE)",
            "CAST('-inf' AS DOUBLE)",
        ] {
            tests.push(format!("f {op} {value}"));
        }
        for (column, value) in [
            ("i", "2.5"),
            ("i", "-3.0"),
            ("i", "-0.0"),
            ("l", "1500000000.25"),
        ] {
            if value.ends_with(".0") || !["=", "<>"].contains(&op) {
                tests.push(format!("{column} {op} {value}"));
                tests.push(format!("{value} {op} {column}"));
            }
        }
    }
    for test in [
        "f IS NULL OR f > 100",
        "f BETWEEN -10 AND 10.5",
        "f IS DISTINCT FROM g",
        "coalesce(f, g) < 0",
        "CASE WHEN i > 0 THEN f ELSE g END >= 1.5",
    ] {
        tests.push(test.into());
    }
    let mut queries: Vec<_> = tests
        .iter()
        .map(|test| format!("SELECT count(*), count(f), sum(x) FROM t WHERE {test}"))
        .collect();
    queries.push("SELECT i, count(f), sum(x) FROM t WHERE g > -5 GROUP BY i ORDER BY i".into());
    queries.push("SELECT f > 0 AS p, count(*) FROM t GROUP BY 1 ORDER BY 1".into());
    queries.push("SELECT f, g, x FROM t WHERE f < g AND x < 90".into());
    // A float is an integer of the same order there, so nothing may compute
    // with it or return it. These may stay on the CPU.
    let device_queries = queries.len();
    for query in [
        "SELECT f, count(*), sum(x) FROM t GROUP BY f ORDER BY f",
        "SELECT i, min(f), max(f), sum(g), avg(g) FROM t WHERE x < 500 GROUP BY i ORDER BY i",
        "SELECT min(f), max(f), min(g) FROM t",
        "SELECT CASE WHEN i > 0 THEN f ELSE g END AS c, x FROM t WHERE x < 90",
        "SELECT nullif(f, 1.5) AS c, coalesce(f, g) AS d FROM t WHERE x < 90",
        "SELECT count(*), sum(x) FROM t WHERE f + 1 > g",
        "SELECT count(*), sum(x) FROM t WHERE -f > g",
        "SELECT count(*), sum(x) FROM t WHERE TRY_CAST(f AS BIGINT) > 5 AND abs(f) < 100",
        "SELECT count(*), sum(x) FROM t WHERE f IN (1.5, 2.0, -1.5)",
        "SELECT count(*), sum(a.x) FROM t a JOIN (SELECT DISTINCT g AS k FROM t WHERE x < 50) b ON a.f = b.k",
        "SELECT x, f FROM t WHERE f > 0 ORDER BY f DESC, x LIMIT 20",
        "SELECT count(DISTINCT f) FROM t",
        "SELECT count(*), sum(x) FROM t WHERE f IN (0.0, 1.5, 2.5, 3)",
        "SELECT count(*), sum(x) FROM t WHERE f NOT IN (-0.0, 1.5)",
        "SELECT count(*), sum(x) FROM t WHERE nullif(f, 0.0) IS NULL",
        "SELECT count(*), sum(x) FROM t WHERE CASE f WHEN 0.0 THEN 1 WHEN 1.5 THEN 2 ELSE 3 END < 3",
    ] {
        queries.push(query.into());
    }
    for (at, sql) in queries.into_iter().enumerate() {
        let (_, expected) = run(&cpu, &sql).await;
        for ctx in [&device, &kept, &kept] {
            let (plan, actual) = run(ctx, &sql).await;
            if at < device_queries && !plan.contains("Cube") {
                wrong.push(format!("on the CPU: {sql}\n{plan}"));
                break;
            }
            if actual != expected {
                wrong.push(format!("{sql}\n{expected}\n{actual}"));
                break;
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_float_comparisons_match() {
    let client = cubecl::Device::cpu().unwrap().client();
    exercise(Executor::new(client).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_float_comparisons_match() {
    let device = cubecl::Device::metal(Default::default()).unwrap();
    exercise(Executor::new(device.client()).unwrap()).await;
}
