//! TPC-H L0: all 22 queries return DataFusion's exact results with every
//! device placement enabled (`docs/experiments/tpch-plan.md`). SF 0.01, 1 and 4 partitions.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
#[path = "../examples/support/tpch.rs"]
mod tpch;

use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, ProfiledQuery, register},
};
use datafusion::{
    execution::session_state::SessionStateBuilder,
    prelude::{SessionConfig, SessionContext},
};
use std::sync::OnceLock;

const SCALE: f64 = 0.01;

fn tables(partitions: usize) -> &'static [tpch::Table] {
    static ONE: OnceLock<Vec<tpch::Table>> = OnceLock::new();
    static FOUR: OnceLock<Vec<tpch::Table>> = OnceLock::new();
    match partitions {
        1 => ONE.get_or_init(|| tpch::generate(SCALE, 1, 8192)),
        4 => FOUR.get_or_init(|| tpch::generate(SCALE, 4, 8192)),
        _ => unreachable!(),
    }
}

/// Every device placement on: filter/project fragments, global and grouped
/// aggregates, inner hash joins.
fn options(executor: Executor) -> AdapterOptions {
    AdapterOptions::with_executor(executor)
        .with_group_aggregate_placement(Placement::Device)
        .with_join_placement(Placement::Device)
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
    tpch::register_tables(&ctx, tables(partitions)).unwrap();
    ctx
}

async fn query(executor: Executor, n: usize) {
    let sql = tpch::QUERIES[n - 1];
    for partitions in [1, 4] {
        let expected = tpch::run(&context(partitions, None), sql)
            .await
            .unwrap_or_else(|e| panic!("Q{n} DataFusion, {partitions} partitions: {e}"));
        let expected = tpch::canonical(&expected.plan, &expected.batches);
        let actual =
            ProfiledQuery::plan(&context(partitions, Some(options(executor.clone()))), sql)
                .await
                .unwrap()
                .analyze()
                .await
                .unwrap_or_else(|e| panic!("Q{n} with Cuberel, {partitions} partitions: {e}"));
        let plan = tpch::indent(&actual.plan);
        let doc = actual.profile.json();
        assert_eq!(doc["output_rows"], expected.len() - 1);
        assert_eq!(doc["trace"]["sealed"], true);
        let nodes = doc["nodes"].as_array().unwrap();
        let mut pending = vec![&actual.plan];
        for node in nodes {
            let physical = pending.pop().unwrap();
            pending.extend(physical.children().into_iter().rev());
            assert_eq!(node["name"], physical.name());
            let device = physical.is::<cuberel::datafusion::CubeExec>()
                || physical.is::<cuberel::datafusion::CubeAggregateExec>()
                || physical.is::<cuberel::datafusion::CubeGroupAggregateExec>()
                || physical.is::<cuberel::datafusion::CubeHashJoinExec>();
            assert_eq!(node["placement"], if device { "device" } else { "cpu" });
            if device {
                assert_eq!(node["reason"], "accepted", "Q{n}: {node}");
            } else if matches!(
                physical.name(),
                "AggregateExec" | "ProjectionExec" | "FilterExec" | "HashJoinExec"
            ) {
                assert_ne!(node["reason"], "native_operator", "Q{n}: {node}");
            }
        }
        assert!(pending.is_empty());
        if n == 21 {
            fn hits(plan: &std::sync::Arc<dyn datafusion::physical_plan::ExecutionPlan>) -> usize {
                plan.metrics()
                    .and_then(|m| m.sum_by_name("filter_reuse_partitions"))
                    .map_or(0, |v| v.as_usize())
                    + plan.children().into_iter().map(hits).sum::<usize>()
            }
            assert_eq!(hits(&actual.plan), partitions, "{plan}");
        }
        let actual = tpch::canonical(&actual.plan, &actual.batches);
        if let Some(diff) = tpch::first_difference(&expected, &actual) {
            panic!("Q{n}, {partitions} partitions: {diff}\n{plan}");
        }
        assert!(expected.len() > 1, "Q{n} returned no rows");
    }
}

macro_rules! queries {
    ($($name:ident = $n:literal),*) => {
        #[cfg(feature = "cpu")]
        mod cpu {
            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    super::query(cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap(), $n).await;
                }
            )*
        }
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        mod metal {
            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    super::query(cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap(), $n).await;
                }
            )*
        }
    };
}
queries!(
    q01 = 1,
    q02 = 2,
    q03 = 3,
    q04 = 4,
    q05 = 5,
    q06 = 6,
    q07 = 7,
    q08 = 8,
    q09 = 9,
    q10 = 10,
    q11 = 11,
    q12 = 12,
    q13 = 13,
    q14 = 14,
    q15 = 15,
    q16 = 16,
    q17 = 17,
    q18 = 18,
    q19 = 19,
    q20 = 20,
    q21 = 21,
    q22 = 22
);
