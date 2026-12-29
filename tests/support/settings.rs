//! Adapter settings whose thresholds are low enough for small tables to reach
//! every rewrite, shared by the tests that compare against DataFusion.
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, InputCache, JoinBuildCache, JoinResultCache, Placement, QueryPool,
    },
};
use datafusion::{
    execution::{runtime_env::RuntimeEnvBuilder, session_state::SessionStateBuilder},
    optimizer::Optimizer,
    physical_optimizer::optimizer::PhysicalOptimizer,
    physical_plan::ExecutionPlan,
};
use std::{collections::HashSet, sync::Arc};

pub type Set = fn(AdapterOptions) -> AdapterOptions;

/// The preset's rewrites, with thresholds small tables reach.
fn rewrites(options: AdapterOptions) -> AdapterOptions {
    options
        .with_cost_model(None)
        .with_min_device_rows(0)
        .with_key_bitmaps(1)
        .with_late_columns(1)
        .with_early_groups(1)
        .with_balanced_scans(1)
        .with_key_filtered_builds(1)
        .with_radix_aggregates(1)
        .with_radix_sorts(1)
        .with_filter_order(1)
        .with_direct_join_density(0.01)
        .with_clustered_aggregates(true)
        .with_shared_subplans(64 << 20)
}

/// Every operator on CPU: only the rewrites differ from DataFusion.
fn cpu(options: AdapterOptions) -> AdapterOptions {
    rewrites(options)
        .with_join_placement(Placement::Cpu)
        .with_group_aggregate_placement(Placement::Cpu)
        .with_row_fragment_placement(Placement::Cpu)
        .with_min_device_rows(u64::MAX)
}

/// No executor at all, as in a build without a CubeCL runtime.
fn host(_: AdapterOptions) -> AdapterOptions {
    rewrites(AdapterOptions::throughput_cpu())
        .with_join_result_cache(JoinResultCache::new(64 << 20, 64))
}

/// Every supported operator on the device.
fn device(options: AdapterOptions) -> AdapterOptions {
    rewrites(options)
        .with_join_placement(Placement::Device)
        .with_group_aggregate_placement(Placement::Device)
        .with_row_fragment_placement(Placement::Device)
        .with_partitioned_joins(true)
        .with_scan_semi_joins(true)
        .with_max_device_groups(0)
}

fn cached(options: AdapterOptions) -> AdapterOptions {
    device(options)
        .with_input_cache(InputCache::new(64 << 20))
        .with_join_build_cache(JoinBuildCache::new(64 << 20, 64 << 20, 64))
        .with_join_result_cache(JoinResultCache::new(64 << 20, 64))
}

/// The throughput preset as it ships.
fn preset(options: AdapterOptions) -> AdapterOptions {
    options
}

pub const SETTINGS: &[(&str, Set)] = &[
    ("preset", preset),
    ("cpu", cpu),
    ("host", host),
    ("device", device),
    ("cached", cached),
    ("tight", cached),
];

/// `builder` with the memory limit of the setting `name`: too little for many
/// queries, which then spill.
pub fn limited(name: &str, megabytes: u64, builder: SessionStateBuilder) -> SessionStateBuilder {
    if name != "tight" {
        return builder;
    }
    let megabytes = std::env::var("CUBEREL_TIGHT_MB").map_or(megabytes, |mb| mb.parse().unwrap());
    let pool = Arc::new(QueryPool::new(megabytes << 20));
    let env = RuntimeEnvBuilder::new().with_memory_pool(pool);
    builder.with_runtime_env(env.build_arc().unwrap())
}

/// One setting turned off at a time, to find which one changes an answer.
pub const OFF: &[(&str, Set)] = &[
    ("key_bitmaps", |o| o.with_key_bitmaps(0)),
    ("late_columns", |o| o.with_late_columns(0)),
    ("early_groups", |o| o.with_early_groups(0)),
    ("balanced_scans", |o| o.with_balanced_scans(0)),
    ("key_filtered_builds", |o| o.with_key_filtered_builds(0)),
    ("radix_aggregates", |o| o.with_radix_aggregates(0)),
    ("radix_sorts", |o| o.with_radix_sorts(0)),
    ("direct_windows", |o| o.with_direct_windows(false)),
    ("filter_order", |o| o.with_filter_order(0)),
    ("direct_join_density", |o| o.with_direct_join_density(0.0)),
    ("clustered_aggregates", |o| {
        o.with_clustered_aggregates(false)
    }),
    ("shared_subplans", |o| o.with_shared_subplans(0)),
    ("magic_sets", |o| o.with_magic_sets(false)),
    ("semi_join_pushdown", |o| o.with_semi_join_pushdown(false)),
    ("collected_builds", |o| o.with_collected_builds(0)),
    ("join_chains", |o| o.with_join_chains(false)),
    ("group_fusion", |o| o.with_group_fusion(false)),
    ("native_grouped_distinct", |o| {
        o.with_native_grouped_distinct(false)
    }),
    ("scalar_subquery_joins", |o| {
        o.with_scalar_subquery_joins(false)
    }),
    ("device joins", |o| o.with_join_placement(Placement::Cpu)),
    ("device groups", |o| {
        o.with_group_aggregate_placement(Placement::Cpu)
    }),
    ("device rows", |o| {
        o.with_row_fragment_placement(Placement::Cpu)
    }),
];

pub fn executors() -> Vec<(&'static str, Executor)> {
    vec![
        #[cfg(feature = "cpu")]
        (
            "cpu",
            Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap(),
        ),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        (
            "metal",
            Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap(),
        ),
    ]
}

/// DataFusion without the rules that answer some queries wrongly
/// (`src/datafusion/fixes.rs`).
pub fn sound(builder: SessionStateBuilder) -> SessionStateBuilder {
    let rules = Optimizer::new()
        .rules
        .into_iter()
        .filter(|rule| rule.name() != "eliminate_duplicated_expr");
    let physical = PhysicalOptimizer::new()
        .rules
        .into_iter()
        .filter(|rule| !rule.name().starts_with("FilterPushdown"));
    builder
        .with_optimizer_rules(rules.collect())
        .with_physical_optimizer_rules(physical.collect())
}

/// No operator may be in a plan twice: repartitions, joins and caches of one
/// node hand out each partition once. Sources have no such state.
pub fn assert_distinct(plan: &Arc<dyn ExecutionPlan>) {
    fn walk(plan: &Arc<dyn ExecutionPlan>, seen: &mut HashSet<*const ()>) {
        for child in plan.children() {
            walk(child, seen);
        }
        assert!(
            plan.children().is_empty() || seen.insert(Arc::as_ptr(plan).cast()),
            "{} is in the plan twice",
            plan.name()
        );
    }
    walk(plan, &mut HashSet::new());
}
