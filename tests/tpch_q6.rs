//! TPC-H Q6 at L2 (`docs/experiments/tpch-plan.md`, B1 -> B2 -> C1): scan, Date32 and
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
        array::{Decimal128Array, Int64Array, RecordBatch},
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
    let throughput = AdapterOptions::throughput(executor.clone())
        .with_min_device_rows(0)
        .with_cost_model(None);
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

/// Q1's aggregates over an integer key (its string keys are B4/C2), and
/// global AVG / MIN / MAX of decimal, Date32 and Int64 arguments.
async fn aggregates(scale: Scale, executor: Executor) {
    let grouped = AdapterOptions::with_executor(executor.clone())
        .with_group_aggregate_placement(Placement::Device);
    // DataFusion projects the common `l_extendedprice * (1 - l_discount)`
    // below the aggregate; the region absorbs that computed projection.
    let q1 = "select l_linenumber, sum(l_quantity) as sum_qty, \
        sum(l_extendedprice) as sum_base_price, \
        sum(l_extendedprice * (1 - l_discount)) as sum_disc_price, \
        sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) as sum_charge, \
        avg(l_quantity) as avg_qty, avg(l_extendedprice) as avg_price, \
        avg(l_discount) as avg_disc, count(*) as count_order from lineitem \
        where l_shipdate <= date '1998-12-01' - interval '90' day \
        group by l_linenumber order by l_linenumber";
    let plan = same_result(scale, &executor, grouped.clone(), q1).await;
    assert!(plan.contains("CubeGroupAggregateExec"), "{plan}");
    assert!(!plan.contains("FilterExec"), "{plan}");
    // The same aggregates without a key, and MIN / MAX / AVG of other types.
    let global = "select sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)), \
        avg(l_quantity), avg(l_discount), avg(l_linenumber), avg(l_orderkey), \
        min(l_shipdate), max(l_shipdate), min(l_extendedprice), max(l_discount), \
        min(l_orderkey), max(l_partkey), min(l_linenumber) from lineitem \
        where l_shipdate <= date '1998-12-01' - interval '90' day";
    let plan = same_result(scale, &executor, grouped.clone(), global).await;
    assert!(plan.contains("CubeAggregateExec"), "{plan}");
    assert!(!plan.contains("FilterExec"), "{plan}");
    let plan = same_result(
        scale,
        &executor,
        grouped.clone(),
        "select l_linenumber, min(l_receiptdate), max(l_extendedprice), avg(l_suppkey) \
         from lineitem group by l_linenumber",
    )
    .await;
    assert!(plan.contains("CubeGroupAggregateExec"), "{plan}");
    // No rows: AVG, MIN and MAX are NULL.
    let plan = same_result(
        scale,
        &executor,
        grouped,
        "select avg(l_quantity), avg(l_orderkey), min(l_shipdate), max(l_tax) \
         from lineitem where l_quantity > 1000",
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
        Field::new("wide", DataType::Int64, false),
    ]));
    let big = Decimal128Array::from(vec![i128::from(i64::MAX) + 5, 1])
        .with_precision_and_scale(38, 0)
        .unwrap();
    let small = Decimal128Array::from(vec![i128::from(i64::MAX) / 2, 3])
        .with_precision_and_scale(10, 2)
        .unwrap();
    let wide = Int64Array::from(vec![i64::MAX / 2, -5]);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(big), Arc::new(small), Arc::new(wide)],
    )
    .unwrap();
    for (sql, device) in [
        ("select sum(big) from t", false),
        ("select sum(small * small) from t", false),
        ("select sum(small * 100) from t", false),
        ("select sum(small + small), sum(small) from t", true),
        // Float AVG needs partial sums below 2^53; MIN/MAX a span below 2^32.
        ("select avg(wide) from t", false),
        ("select min(wide) from t", false),
        ("select max(small) from t", false),
        // Both sides fail: the average exceeds Decimal(14, 6).
        ("select avg(small) from t", true),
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

async fn selective_residency(scale: Scale, executor: Executor) {
    use cuberel::datafusion::InputCache;
    let rows: usize = lineitem(scale).1.iter().map(RecordBatch::num_rows).sum();
    // Whole narrow columns take 9 bytes a row: with 2, each year uploads
    // its prefiltered rows (1.3 bytes a row) rather than most columns.
    let cache = InputCache::new(rows as u64 * 2);
    let options = AdapterOptions::throughput(executor)
        .with_min_device_rows(0)
        .with_cost_model(None)
        .with_aggregate_request_rows(2048)
        .with_input_cache(cache.clone());
    let cpu = context(scale, 4, None);
    let ctx = context(scale, 4, Some(options));
    for year in ["1994", "1995", "2004"] {
        let sql = Q6.replace("1994", year);
        let expected = cpu.sql(&sql).await.unwrap().collect().await.unwrap();
        for repeat in [false, true] {
            let before = cache.stats();
            let actual = ctx.sql(&sql).await.unwrap().collect().await.unwrap();
            assert_eq!(actual, expected, "{year}");
            let after = cache.stats();
            assert!(after.bytes <= after.capacity_bytes);
            if repeat {
                assert!(after.hits > before.hits, "{year}: {after:?}");
                assert_eq!(after.misses, before.misses);
            } else {
                assert_eq!(after.hits, before.hits);
                assert!(after.misses > before.misses, "{year}: {after:?}");
            }
        }
    }
}

/// Global aggregates gather source batches into larger requests, narrowing
/// decimals to I64 as they concatenate: NULL decimals, an empty batch, and
/// requests that end mid-input and at a remainder all match DataFusion. The
/// grouped path concatenates its requests the same way.
async fn gathered(executor: Executor) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("price", DataType::Decimal128(15, 2), true),
        Field::new("qty", DataType::Decimal128(15, 2), false),
    ]));
    let batches: Vec<RecordBatch> = [0usize, 7, 0, 5, 9, 1, 12]
        .iter()
        .scan(0i32, |base, &rows| {
            let start = *base;
            *base += rows as i32;
            let ids: Vec<i32> = (start..start + rows as i32).collect();
            let price = Decimal128Array::from(
                ids.iter()
                    .map(|&i| (i % 4 != 1).then(|| i128::from(i) * 1_234 - 9_000))
                    .collect::<Vec<_>>(),
            )
            .with_precision_and_scale(15, 2)
            .unwrap();
            let qty = Decimal128Array::from(
                ids.iter()
                    .map(|&i| i128::from(i % 9) * 100)
                    .collect::<Vec<_>>(),
            )
            .with_precision_and_scale(15, 2)
            .unwrap();
            Some(
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(datafusion::arrow::array::Int32Array::from(
                            ids.iter().map(|i| i % 3).collect::<Vec<_>>(),
                        )),
                        Arc::new(price),
                        Arc::new(qty),
                    ],
                )
                .unwrap(),
            )
        })
        .collect();
    let queries = [
        (
            "select sum(price), count(price), count(*), sum(price * qty) from t where qty < 6",
            false,
        ),
        ("select min(price), max(price), avg(price) from t", false),
        (
            "select k, sum(price), count(price), sum(qty) from t group by k order by k",
            true,
        ),
    ];
    for request_rows in [1, 3, 8, 1 << 17] {
        for (sql, grouped) in queries {
            let mut results = Vec::new();
            for device in [false, true] {
                let config = SessionConfig::new().with_target_partitions(1);
                let ctx = if device {
                    let options = AdapterOptions::throughput(executor.clone())
                        .with_min_device_rows(0)
                        .with_cost_model(None)
                        .with_aggregate_request_rows(request_rows)
                        .with_group_aggregate_placement(Placement::Device);
                    SessionContext::new_with_state(
                        register(
                            SessionStateBuilder::new_with_default_features().with_config(config),
                            options,
                        )
                        .build(),
                    )
                } else {
                    SessionContext::new_with_config(config)
                };
                ctx.register_table(
                    "t",
                    Arc::new(MemTable::try_new(schema.clone(), vec![batches.clone()]).unwrap()),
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
                if device {
                    let node = if grouped {
                        "CubeGroupAggregateExec"
                    } else {
                        "CubeAggregateExec"
                    };
                    assert!(text.contains(node), "{sql}\n{text}");
                }
                let out = collect(plan, ctx.task_ctx()).await.unwrap();
                results.push(pretty_format_batches(&out).unwrap().to_string());
            }
            assert_eq!(
                results[0], results[1],
                "{sql} (request rows {request_rows})"
            );
        }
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
    async fn aggregates() {
        super::aggregates(SCALE, executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn unproven() {
        super::unproven(executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn selective_residency() {
        super::selective_residency(SCALE, executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn gathered() {
        super::gathered(executor()).await;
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
    async fn aggregates() {
        super::aggregates(SCALE, executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn unproven() {
        super::unproven(executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn selective_residency() {
        super::selective_residency(SCALE, executor()).await;
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn gathered() {
        super::gathered(executor()).await;
    }
}
