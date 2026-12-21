//! Star Schema Benchmark: the 13 queries in `benchmarks/ssb/queries` return
//! DataFusion's exact results under Cuberel, with the throughput preset the
//! benchmarks use and with every device placement on. The tables are derived
//! from TPC-H SF 0.05 by `benchmarks/ssb/from_tpch.sql`, the same text the
//! benchmark's export runs on DuckDB. 1 and 4 partitions.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
#[path = "../examples/support/tpch.rs"]
mod tpch;

use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, register},
};
use datafusion::{
    arrow::{array::RecordBatch, datatypes::SchemaRef},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    prelude::{SessionConfig, SessionContext},
};
use std::sync::{Arc, OnceLock};

const SCALE: f64 = 0.05;
const DERIVE: &str = include_str!("../benchmarks/ssb/from_tpch.sql");
const TABLES: [&str; 5] = ["lineorder", "customer", "supplier", "part", "dwdate"];
const QUERIES: [(&str, &str); 13] = [
    ("q1.1", include_str!("../benchmarks/ssb/queries/q1.1.sql")),
    ("q1.2", include_str!("../benchmarks/ssb/queries/q1.2.sql")),
    ("q1.3", include_str!("../benchmarks/ssb/queries/q1.3.sql")),
    ("q2.1", include_str!("../benchmarks/ssb/queries/q2.1.sql")),
    ("q2.2", include_str!("../benchmarks/ssb/queries/q2.2.sql")),
    ("q2.3", include_str!("../benchmarks/ssb/queries/q2.3.sql")),
    ("q3.1", include_str!("../benchmarks/ssb/queries/q3.1.sql")),
    ("q3.2", include_str!("../benchmarks/ssb/queries/q3.2.sql")),
    ("q3.3", include_str!("../benchmarks/ssb/queries/q3.3.sql")),
    ("q3.4", include_str!("../benchmarks/ssb/queries/q3.4.sql")),
    ("q4.1", include_str!("../benchmarks/ssb/queries/q4.1.sql")),
    ("q4.2", include_str!("../benchmarks/ssb/queries/q4.2.sql")),
    ("q4.3", include_str!("../benchmarks/ssb/queries/q4.3.sql")),
];

/// The SSB tables: name, schema and batches, derived once on DataFusion.
fn tables() -> &'static [(String, SchemaRef, Vec<RecordBatch>)] {
    static TABLES_: OnceLock<Vec<(String, SchemaRef, Vec<RecordBatch>)>> = OnceLock::new();
    TABLES_.get_or_init(|| {
        std::thread::spawn(|| tokio::runtime::Runtime::new().unwrap().block_on(derive()))
            .join()
            .unwrap()
    })
}

async fn derive() -> Vec<(String, SchemaRef, Vec<RecordBatch>)> {
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(4));
    ctx.sql("CREATE SCHEMA tpch")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    for t in tpch::generate(SCALE, 4, 8192) {
        let table = MemTable::try_new(t.schema.clone(), t.partitions.clone()).unwrap();
        ctx.register_table(format!("tpch.{}", t.name).as_str(), Arc::new(table))
            .unwrap();
    }
    let text: Vec<&str> = DERIVE
        .lines()
        .filter(|l| !l.trim_start().starts_with("--"))
        .collect();
    for statement in text.join("\n").split(';').filter(|s| !s.trim().is_empty()) {
        ctx.sql(statement).await.unwrap().collect().await.unwrap();
    }
    let mut out = Vec::new();
    for name in TABLES {
        let frame = ctx.table(name).await.unwrap();
        let schema = frame.schema().inner().clone();
        out.push((name.to_string(), schema, frame.collect().await.unwrap()));
    }
    out
}

fn context(partitions: usize, options: Option<AdapterOptions>) -> SessionContext {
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
    for (name, schema, batches) in tables() {
        let mut parts = vec![Vec::new(); partitions];
        for (i, batch) in batches.iter().enumerate() {
            parts[i % partitions].push(batch.clone());
        }
        let table = MemTable::try_new(schema.clone(), parts).unwrap();
        ctx.register_table(name.as_str(), Arc::new(table)).unwrap();
    }
    ctx
}

async fn check(executor: Executor) {
    let rows: usize = tables()[0].2.iter().map(RecordBatch::num_rows).sum();
    assert!(rows > 50_000, "lineorder has {rows} rows");
    let presets = [
        ("throughput", AdapterOptions::throughput(executor.clone())),
        (
            "every device placement",
            AdapterOptions::with_executor(executor)
                .with_group_aggregate_placement(Placement::Device)
                .with_join_placement(Placement::Device),
        ),
    ];
    for (name, sql) in QUERIES {
        for partitions in [1, 4] {
            let expected = tpch::run(&context(partitions, None), sql)
                .await
                .unwrap_or_else(|e| panic!("{name} DataFusion, {partitions} partitions: {e}"));
            let expected = tpch::canonical(&expected.plan, &expected.batches);
            // At this scale only Q3.4 (one month, two cities) finds no rows.
            assert!(
                expected.len() > 1 || name == "q3.4",
                "{name} returned no rows"
            );
            for (preset, options) in &presets {
                let actual = tpch::run(&context(partitions, Some(options.clone())), sql)
                    .await
                    .unwrap_or_else(|e| panic!("{name} with {preset}, {partitions}: {e}"));
                let plan = tpch::indent(&actual.plan);
                let actual = tpch::canonical(&actual.plan, &actual.batches);
                if let Some(diff) = tpch::first_difference(&expected, &actual) {
                    panic!("{name} with {preset}, {partitions} partitions: {diff}\n{plan}");
                }
            }
        }
    }
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_queries_match_datafusion() {
    check(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_queries_match_datafusion() {
    check(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await;
}
