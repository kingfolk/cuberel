//! TPC-H Q6 at L2 (`docs/tpch-plan.md`, B1 -> B2 -> C1): scan, Date32 and
//! decimal filters and the decimal SUM run in one device aggregate region, and
//! every result equals DataFusion's CPU result exactly. Related shapes cover
//! grouped and Int64 wide sums, decimal rescaling and unprovable ranges.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]

use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, register},
};
use datafusion::{
    arrow::{
        array::{Decimal128Array, RecordBatch},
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

const Q6: &str = "select sum(l_extendedprice * l_discount) as revenue from lineitem \
    where l_shipdate >= date '1994-01-01' \
    and l_shipdate < date '1994-01-01' + interval '1' year \
    and l_discount between 0.06 - 0.01 and 0.06 + 0.01 \
    and l_quantity < 24";

/// TPC-H scale. The CubeCL CPU runtime is slow in debug builds, so it runs a
/// smaller lineitem (~6k rows) than the native Metal runtime (~60k rows).
#[derive(Clone, Copy, PartialEq)]
enum Scale {
    Sf0001,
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

fn context(scale: Scale, partitions: usize, options: Option<AdapterOptions>) -> SessionContext {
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
    let (schema, batches) = lineitem(scale);
    // Round-robin the batches over the partitions, as a partitioned scan.
    let mut parts = vec![Vec::new(); partitions];
    for (i, b) in batches.iter().enumerate() {
        parts[i % partitions].push(b.clone());
    }
    ctx.register_table(
        "lineitem",
        Arc::new(MemTable::try_new(schema.clone(), parts).unwrap()),
    )
    .unwrap();
    ctx
}

/// Run `sql` on the CPU and with the adapter; the results must be identical.
/// Returns the adapter's indented physical plan.
async fn same_result(
    scale: Scale,
    executor: &Executor,
    options: AdapterOptions,
    sql: &str,
) -> String {
    let mut plans = String::new();
    for partitions in [1, 4] {
        let cpu = context(scale, partitions, None).sql(sql).await.unwrap();
        let expected = cpu.collect().await.unwrap();
        let ctx = context(scale, partitions, Some(options.clone()));
        let plan = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let actual = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        let text = displayable(plan.as_ref()).indent(true).to_string();
        let sorted = |b: &[RecordBatch]| {
            let mut lines: Vec<String> = pretty_format_batches(b)
                .unwrap()
                .to_string()
                .lines()
                .map(String::from)
                .collect();
            lines.sort();
            lines
        };
        assert_eq!(
            sorted(&actual),
            sorted(&expected),
            "{sql} ({partitions} partitions, executor {:?})\n{text}",
            executor.cube_size()
        );
        assert_eq!(
            actual[0].schema().fields()[0].data_type(),
            expected[0].schema().fields()[0].data_type()
        );
        plans.push_str(&text);
    }
    plans
}

async fn q6(scale: Scale, executor: Executor) {
    let options = AdapterOptions::with_executor(executor.clone());
    let plan = same_result(scale, &executor, options, Q6).await;
    // L2: the whole scan -> filter -> SUM region is one device aggregate.
    assert!(plan.contains("CubeAggregateExec"), "{plan}");
    assert!(!plan.contains("FilterExec"), "{plan}");
    assert!(!plan.contains("AggregateExec: mode"), "{plan}");
    // The throughput paths (MultiRow, Compact, Batched, windows) run Q6 too;
    // the test scales are below the Metal preset's small-input threshold.
    let throughput = AdapterOptions::throughput(executor.clone()).with_min_device_rows(0);
    let plan = same_result(scale, &executor, throughput, Q6).await;
    assert!(plan.contains("CubeAggregateExec"), "{plan}");
    if scale != Scale::Sf001 {
        return;
    }
    // A known value: SF 0.01, computed by DataFusion.
    let batches = context(scale, 1, None)
        .sql(Q6)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let revenue = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .unwrap();
    assert_eq!(revenue.value(0), 11_930_532_253);
}

async fn related(scale: Scale, executor: Executor) {
    let grouped = AdapterOptions::with_executor(executor.clone())
        .with_group_aggregate_placement(Placement::Device);
    // Grouped wide sums: decimal products, Int64 keys, a decimal column, with a
    // rescaled decimal subtraction (1 - l_discount) as in Q1.
    let plan = same_result(
        scale,
        &executor,
        grouped.clone(),
        "select l_linenumber, sum(l_extendedprice * (1 - l_discount)), sum(l_orderkey), \
         sum(l_quantity), count(*) from lineitem where l_shipdate <= date '1998-09-02' \
         group by l_linenumber",
    )
    .await;
    assert!(plan.contains("CubeGroupAggregateExec"), "{plan}");
    // Int64 comparisons and Int64 SUM, plus COUNT of a decimal argument.
    let plan = same_result(
        scale,
        &executor,
        grouped.clone(),
        "select sum(l_suppkey), count(l_tax), sum(l_tax + l_discount) from lineitem \
         where l_orderkey > 1000 and l_partkey <> 7",
    )
    .await;
    assert!(plan.contains("CubeAggregateExec"), "{plan}");
    // An empty selection: SUM over no rows is NULL.
    let plan = same_result(
        scale,
        &executor,
        grouped.clone(),
        "select sum(l_extendedprice) from lineitem where l_quantity > 1000",
    )
    .await;
    assert!(plan.contains("CubeAggregateExec"), "{plan}");
}

/// Decimals whose values or products cannot be proven to fit I64 stay on CPU;
/// a proven argument whose sum exceeds I64 is still summed exactly (128-bit).
async fn unproven(executor: Executor) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("big", DataType::Decimal128(38, 0), false),
        Field::new("small", DataType::Decimal128(10, 2), false),
    ]));
    let big = Decimal128Array::from(vec![i128::from(i64::MAX) + 5, 1])
        .with_precision_and_scale(38, 0)
        .unwrap();
    let small = Decimal128Array::from(vec![i128::from(i64::MAX) / 2, 3])
        .with_precision_and_scale(10, 2)
        .unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(big), Arc::new(small)]).unwrap();
    for (sql, device) in [
        ("select sum(big) from t", false),
        ("select sum(small * small) from t", false),
        ("select sum(small * 100) from t", false),
        ("select sum(small + small), sum(small) from t", true),
    ] {
        let mut results = Vec::new();
        for options in [None, Some(AdapterOptions::with_executor(executor.clone()))] {
            let config = SessionConfig::new().with_target_partitions(1);
            let ctx = match options {
                Some(o) => SessionContext::new_with_state(
                    register(
                        SessionStateBuilder::new_with_default_features().with_config(config),
                        o,
                    )
                    .build(),
                ),
                None => SessionContext::new_with_config(config),
            };
            ctx.register_table(
                "t",
                Arc::new(MemTable::try_new(schema.clone(), vec![vec![batch.clone()]]).unwrap()),
            )
            .unwrap();
            let plan = ctx
                .sql(sql)
                .await
                .unwrap()
                .create_physical_plan()
                .await
                .unwrap();
            let text = displayable(plan.as_ref()).indent(true).to_string();
            if results.len() == 1 {
                assert_eq!(text.contains("CubeAggregateExec"), device, "{sql}\n{text}");
            }
            let out = collect(plan, ctx.task_ctx()).await;
            results.push(
                out.map(|b| pretty_format_batches(&b).unwrap().to_string())
                    .ok(),
            );
        }
        assert_eq!(results[0], results[1], "{sql}");
    }
}

#[cfg(feature = "cpu")]
mod cpu {
    const SCALE: super::Scale = super::Scale::Sf0001;
    fn executor() -> cuberel::Executor {
        cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn q6() {
        super::q6(SCALE, executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn related() {
        super::related(SCALE, executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn unproven() {
        super::unproven(executor()).await;
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
mod metal {
    const SCALE: super::Scale = super::Scale::Sf001;
    fn executor() -> cuberel::Executor {
        cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn q6() {
        super::q6(SCALE, executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn related() {
        super::related(SCALE, executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn unproven() {
        super::unproven(executor()).await;
    }
}
