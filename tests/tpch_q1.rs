//! TPC-H Q1 at L2 (`docs/experiments/tpch-plan.md`, B4 + C2 on top of B1 -> B2 -> C1):
//! scan, Date32 filter, the decimal expression chain, exact wide SUMs, decimal
//! AVGs and the two dictionary string keys run in one device GROUP BY, and the
//! results equal DataFusion's CPU results exactly. Related shapes cover
//! decimal AVG semantics and the fallback when an inlined projection cannot
//! be placed.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]

use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, register},
};
use datafusion::{
    arrow::{
        array::{Decimal128Array, Int32Array, RecordBatch},
        datatypes::{DataType, Field, Schema},
        util::pretty::pretty_format_batches,
    },
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::{Arc, OnceLock};
use tpchgen::generators::LineItemGenerator;
use tpchgen_arrow::LineItemArrow;

const Q1: &str = include_str!("../benchmarks/tpch/q01.sql");

/// TPC-H scale. The CubeCL CPU runtime is slow, so it runs a smaller
/// lineitem (~6k rows) than the native Metal runtime (~60k rows).
#[derive(Clone, Copy, PartialEq)]
enum Scale {
    Sf0001,
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    Sf001,
}

type Table = (Arc<Schema>, Vec<RecordBatch>);

fn lineitem(scale: Scale) -> &'static Table {
    static SMALL: OnceLock<Table> = OnceLock::new();
    static FULL: OnceLock<Table> = OnceLock::new();
    let (cell, sf, batch_size) = match scale {
        Scale::Sf0001 => (&SMALL, 0.001, 1024),
        Scale::Sf001 => (&FULL, 0.01, 8192),
    };
    cell.get_or_init(|| {
        let batches: Vec<_> = LineItemArrow::new(LineItemGenerator::new(sf, 1, 1))
            .with_batch_size(batch_size)
            .map(|b| b.expect("tpchgen batch"))
            .collect();
        (batches[0].schema(), batches)
    })
}

fn session(partitions: usize, options: Option<AdapterOptions>) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(partitions);
    match options {
        Some(options) => SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                options,
            )
            .build(),
        ),
        None => SessionContext::new_with_config(config),
    }
}

/// `name` over `table`, its batches round-robined over the partitions.
fn context(
    name: &str,
    (schema, batches): &Table,
    partitions: usize,
    options: Option<AdapterOptions>,
) -> SessionContext {
    let ctx = session(partitions, options);
    let mut parts = vec![Vec::new(); partitions];
    for (i, b) in batches.iter().enumerate() {
        parts[i % partitions].push(b.clone());
    }
    ctx.register_table(
        name,
        Arc::new(MemTable::try_new(schema.clone(), parts).unwrap()),
    )
    .unwrap();
    ctx
}

/// Run `sql` on the CPU and with the adapter on 1 and 4 partitions; results
/// (rows in order, and the schema) must be identical. Returns the adapter's
/// indented physical plans.
async fn same_result(name: &str, table: &Table, options: &AdapterOptions, sql: &str) -> String {
    let mut plans = String::new();
    for partitions in [1, 4] {
        let expected = context(name, table, partitions, None)
            .sql(sql)
            .await
            .unwrap()
            .collect()
            .await;
        let ctx = context(name, table, partitions, Some(options.clone()));
        let plan = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let text = displayable(plan.as_ref()).indent(true).to_string();
        let actual = collect(plan, ctx.task_ctx()).await;
        match (expected, actual) {
            (Ok(expected), Ok(actual)) => {
                let shown = |b: &[RecordBatch]| pretty_format_batches(b).unwrap().to_string();
                assert_eq!(
                    shown(&actual),
                    shown(&expected),
                    "{sql} ({partitions} partitions)\n{text}"
                );
                if let (Some(a), Some(e)) = (actual.first(), expected.first()) {
                    assert_eq!(a.schema(), e.schema(), "{sql}");
                }
            }
            (Err(_), Err(_)) => {}
            (expected, actual) => panic!(
                "{sql} ({partitions} partitions): CPU {:?}, adapter {:?}\n{text}",
                expected.map(|_| ()),
                actual.map(|_| ())
            ),
        }
        plans.push_str(&text);
    }
    plans
}

fn grouped(executor: &Executor) -> AdapterOptions {
    AdapterOptions::with_executor(executor.clone())
        .with_group_aggregate_placement(Placement::Device)
}

async fn q1(scale: Scale, executor: Executor) {
    for options in [
        grouped(&executor),
        // The throughput paths; the test scales are below the Metal preset's
        // small-input threshold, and its cost model would keep them on CPU.
        AdapterOptions::throughput(executor.clone())
            .with_min_device_rows(0)
            .with_cost_model(None)
            .with_group_aggregate_placement(Placement::Device),
        grouped(&executor).with_group_fusion(false),
    ] {
        let plan = same_result("lineitem", lineitem(scale), &options, Q1).await;
        // L2: scan -> filter -> projection -> GROUP BY is one device operator.
        assert!(plan.contains("CubeGroupAggregateExec"), "{plan}");
        assert!(plan.contains("keys=2, string_keys=2"), "{plan}");
        assert!(!plan.contains("FilterExec"), "{plan}");
        assert!(!plan.contains("__common_expr"), "{plan}");
        assert!(!plan.contains("AggregateExec: mode"), "{plan}");
    }
}

/// Decimal AVG: truncation toward zero (negative values), NULL for no rows,
/// the global path, wide decimal arguments and exact integer AVG.
async fn avg(executor: Executor) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int32, false),
        Field::new("d", DataType::Decimal128(10, 2), true),
        Field::new("small", DataType::Decimal128(4, 1), false),
        Field::new("i", DataType::Int32, false),
    ]));
    let g: Vec<i32> = (0..300).map(|r| r % 7).collect();
    // Negative and positive values whose averages need truncation, and NULLs.
    let d: Vec<Option<i128>> = (0..300)
        .map(|r| (r % 11 != 0).then_some(((r * 7919) % 20011) as i128 - 10_000))
        .collect();
    let small: Vec<i128> = (0..300).map(|r| (r % 97) as i128 - 48).collect();
    let i: Vec<i32> = (0..300).map(|r| r * 3 - 400).collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(g)),
            Arc::new(
                Decimal128Array::from(d)
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(
                Decimal128Array::from(small)
                    .with_precision_and_scale(4, 1)
                    .unwrap(),
            ),
            Arc::new(Int32Array::from(i)),
        ],
    )
    .unwrap();
    let table = (schema, vec![batch.slice(0, 150), batch.slice(150, 150)]);
    let options = grouped(&executor);
    for (sql, device) in [
        (
            "select g, avg(d), count(d) from t group by g order by g",
            true,
        ),
        ("select avg(d), sum(d), count(*) from t", true),
        (
            "select g, avg(d) from t where d > 100000 group by g order by g",
            true,
        ),
        ("select avg(d) from t where d > 100000", true),
        (
            "select g, avg(d * CAST(3 AS DECIMAL(3, 0)) - d) from t group by g order by g",
            true,
        ),
        // Decimal(32, 2): DataFusion sums this AVG in Decimal256; the device
        // total is exact and the result is checked against the target
        // precision, so it is placed too.
        ("select avg(d * 3 - 1) from t", true),
        // Integer AVG is AVG(CAST(x AS Float64)): placed when every partial
        // sum is proven below 2^53.
        ("select g, avg(i) from t group by g order by g", true),
        ("select avg(small) from t", true),
    ] {
        let plan = same_result("t", &table, &options, sql).await;
        assert_eq!(plan.contains("Cube"), device, "{sql}\n{plan}");
    }
}

/// A computed projection shared by two aggregates (DataFusion's common
/// subexpression) is inlined when its arithmetic is provably exact, and stays
/// on CPU as the region's input when it is not.
async fn inlining(executor: Executor) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int32, false),
        Field::new("x", DataType::Int32, false),
        Field::new("big", DataType::Int32, false),
    ]));
    let rows = 400;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(
                (0..rows).map(|r| r % 5).collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from(
                (0..rows).map(|r| r - 100).collect::<Vec<_>>(),
            )),
            // Near i32::MAX: `big + 7` cannot be proven not to wrap.
            Arc::new(Int32Array::from(
                (0..rows).map(|r| i32::MAX - 500 + r).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let table = (schema, vec![batch]);
    let options = grouped(&executor);
    let plan = same_result(
        "t",
        &table,
        &options,
        "select g, count(x * CAST(2 AS INT) + CAST(1 AS INT)), min(x * CAST(2 AS INT) + CAST(1 AS INT)), \
         max(x * CAST(2 AS INT) + CAST(1 AS INT)) from t group by g order by g",
    )
    .await;
    assert!(plan.contains("CubeGroupAggregateExec"), "{plan}");
    assert!(!plan.contains("__common_expr"), "inlined:\n{plan}");
    let plan = same_result(
        "t",
        &table,
        &options,
        "select g, min(big + CAST(7 AS INT)), max(big + CAST(7 AS INT)) from t group by g order by g",
    )
    .await;
    assert!(plan.contains("CubeGroupAggregateExec"), "{plan}");
}

#[cfg(feature = "cpu")]
mod cpu {
    fn executor() -> cuberel::Executor {
        cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn q1() {
        super::q1(super::Scale::Sf0001, executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn avg() {
        super::avg(executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn inlining() {
        super::inlining(executor()).await;
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
mod metal {
    fn executor() -> cuberel::Executor {
        cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn q1() {
        super::q1(super::Scale::Sf001, executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn avg() {
        super::avg(executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn inlining() {
        super::inlining(executor()).await;
    }
}
