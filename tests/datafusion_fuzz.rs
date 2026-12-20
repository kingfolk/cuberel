//! Random queries over random tables against DataFusion without the adapter
//! (`docs/differential-tests.md`).
//!
//! Plan rewrites that go wrong return wrong rows rather than errors, and the
//! other tests only cover the shapes they were written for. Every query runs
//! under several adapter settings whose thresholds are low enough for small
//! tables to reach every rewrite. A mismatch is run again with one setting
//! turned off at a time, to name the one at fault.
//!
//! `CUBEREL_FUZZ_SEED` (first seed), `CUBEREL_FUZZ_SETS` (table sets, one seed
//! each) and `CUBEREL_FUZZ_QUERIES` (queries per set) select longer runs.
//! `CUBEREL_FUZZ_SETTINGS` picks settings by name, separated by commas.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
#[path = "support/query_gen.rs"]
mod query_gen;

use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, InputCache, JoinBuildCache, JoinResultCache, Placement, SharedResources,
        register,
    },
};
use datafusion::{
    arrow::{
        record_batch::RecordBatch,
        util::display::{ArrayFormatter, FormatOptions},
    },
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use query_gen::{Generator, Table};
use std::{collections::BTreeMap, time::Duration};

const PARTITIONS: usize = 4;
const TIMEOUT: Duration = Duration::from_secs(120);

/// Column names and types, then the rows (sorted unless the query orders them).
type Answer = (Vec<String>, Vec<String>);
type Set = fn(AdapterOptions) -> AdapterOptions;

/// The preset's rewrites, with thresholds small tables reach.
fn rewrites(options: AdapterOptions) -> AdapterOptions {
    options
        .with_cost_model(None)
        .with_min_device_rows(0)
        .with_key_masks(1)
        .with_key_filtered_builds(1)
        .with_radix_aggregates(1)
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

const SETTINGS: &[(&str, Set)] = &[
    ("preset", preset),
    ("cpu", cpu),
    ("device", device),
    ("cached", cached),
];

/// One setting turned off at a time, to find which one changes an answer.
const OFF: &[(&str, Set)] = &[
    ("key_masks", |o| o.with_key_masks(0)),
    ("key_filtered_builds", |o| o.with_key_filtered_builds(0)),
    ("radix_aggregates", |o| o.with_radix_aggregates(0)),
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

fn executors() -> Vec<(&'static str, Executor)> {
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

fn context(tables: &[Table], partitions: usize, options: Option<AdapterOptions>) -> SessionContext {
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
    for table in tables {
        ctx.register_table(table.name, table.provider()).unwrap();
    }
    ctx
}

fn answer(batches: &[RecordBatch], ordered: bool) -> Result<Vec<String>, String> {
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in batches {
        let columns = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        for row in 0..batch.num_rows() {
            let cells: Vec<_> = columns
                .iter()
                .map(|c| match c.value(row).to_string() {
                    // MIN and MAX may keep either zero.
                    zero if zero == "-0.0" => "0.0".into(),
                    cell => cell,
                })
                .collect();
            rows.push(cells.join("|"));
        }
    }
    if !ordered {
        rows.sort_unstable();
    }
    Ok(rows)
}

/// Run `sql` in a task of its own: a panic is an error like any other.
async fn run(ctx: &SessionContext, sql: &str, ordered: bool) -> Result<Answer, String> {
    let (ctx, sql) = (ctx.clone(), sql.to_string());
    let work = tokio::spawn(async move {
        let plan = ctx
            .sql(&sql)
            .await
            .map_err(|e| e.to_string())?
            .create_physical_plan()
            .await
            .map_err(|e| e.to_string())?;
        let schema = plan
            .schema()
            .fields()
            .iter()
            .map(|f| format!("{}:{}", f.name(), f.data_type()))
            .collect();
        let batches = collect(plan, ctx.task_ctx())
            .await
            .map_err(|e| e.to_string())?;
        Ok((schema, answer(&batches, ordered)?))
    });
    match tokio::time::timeout(TIMEOUT, work).await {
        Ok(Ok(result)) => result,
        Ok(Err(join)) => Err(format!("panicked: {join}")),
        Err(_) => Err("timed out".into()),
    }
}

async fn plan(ctx: &SessionContext, sql: &str) -> String {
    match ctx.sql(sql).await {
        Ok(frame) => match frame.create_physical_plan().await {
            Ok(plan) => displayable(plan.as_ref()).indent(false).to_string(),
            Err(e) => e.to_string(),
        },
        Err(e) => e.to_string(),
    }
}

fn difference(expected: &Answer, actual: &Result<Answer, String>) -> String {
    let actual = match actual {
        Ok(actual) => actual,
        Err(e) => return format!("failed: {e}"),
    };
    if expected.0 != actual.0 {
        return format!("schema {:?}, expected {:?}", actual.0, expected.0);
    }
    let count = |rows: &[String]| {
        let mut counts = BTreeMap::<String, i64>::new();
        rows.iter()
            .for_each(|r| *counts.entry(r.clone()).or_default() += 1);
        counts
    };
    let (want, got) = (count(&expected.1), count(&actual.1));
    let only = |a: &BTreeMap<String, i64>, b: &BTreeMap<String, i64>| {
        a.iter()
            .filter(|(row, n)| **n > b.get(*row).copied().unwrap_or(0))
            .map(|(row, _)| row.clone())
            .take(5)
            .collect::<Vec<_>>()
    };
    format!(
        "{} rows, expected {}; missing {:?}, unexpected {:?}",
        actual.1.len(),
        expected.1.len(),
        only(&want, &got),
        only(&got, &want)
    )
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |v| v.parse().expect(name))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn random_queries_match_datafusion() {
    let first = number("CUBEREL_FUZZ_SEED", 1);
    let sets = number("CUBEREL_FUZZ_SETS", 6);
    let queries = number("CUBEREL_FUZZ_QUERIES", 25);
    let picked = std::env::var("CUBEREL_FUZZ_SETTINGS").ok();
    let picked = |name: &str| {
        picked
            .as_deref()
            .is_none_or(|p| p.split(',').any(|p| p == name))
    };
    let executors = executors();
    let (mut checked, mut rejected, mut ambiguous, mut nonempty) = (0u64, 0u64, 0u64, 0u64);
    let mut failures = Vec::new();
    for seed in first..first + sets {
        let mut generator = Generator::new(seed);
        let tables = generator.tables(PARTITIONS);
        let oracle = context(&tables, PARTITIONS, None);
        let options = |executor: &Executor| {
            AdapterOptions::throughput_with_resources(executor.clone(), SharedResources::default())
        };
        let mut subjects = Vec::new();
        for (backend, executor) in &executors {
            for (name, set) in SETTINGS.iter().filter(|(name, _)| picked(name)) {
                let ctx = context(&tables, PARTITIONS, Some(set(options(executor))));
                subjects.push((*backend, executor, *name, *set, ctx));
            }
        }
        for index in 0..queries {
            let query = generator.query();
            let expected = match run(&oracle, &query.sql, query.ordered).await {
                Ok(expected) => expected,
                Err(e) => {
                    rejected += 1;
                    if std::env::var_os("CUBEREL_FUZZ_VERBOSE").is_some() {
                        eprintln!("rejected: {e}\n  {}", query.sql);
                    }
                    continue;
                }
            };
            nonempty += u64::from(!expected.1.is_empty());
            for (backend, executor, name, set, ctx) in &subjects {
                // A second run reads what the first one cached.
                for _ in 0..if *name == "cached" { 2 } else { 1 } {
                    checked += 1;
                    let actual = run(ctx, &query.sql, query.ordered).await;
                    if actual.as_ref() == Ok(&expected) {
                        continue;
                    }
                    // DataFusion's own answer may depend on the partitioning.
                    let single = context(&tables, 1, None);
                    if run(&single, &query.sql, query.ordered).await.as_ref() != Ok(&expected) {
                        ambiguous += 1;
                        eprintln!("DataFusion disagrees with itself: {}", query.sql);
                        break;
                    }
                    let mut fixes = Vec::new();
                    for (off, unset) in OFF {
                        let ctx = context(&tables, PARTITIONS, Some(unset(set(options(executor)))));
                        if run(&ctx, &query.sql, query.ordered).await.as_ref() == Ok(&expected) {
                            fixes.push(*off);
                        }
                    }
                    failures.push(format!(
                        "seed {seed} query {index} on {backend}, setting {name}: {}\n\
                         correct without any one of: {fixes:?}\n{}\n{}",
                        difference(&expected, &actual),
                        query.sql,
                        plan(ctx, &query.sql).await
                    ));
                    eprintln!("{}\n", failures.last().unwrap());
                    break;
                }
            }
        }
    }
    eprintln!(
        "checked {checked} runs over seeds {first}..{}: {rejected} queries rejected by \
         DataFusion, {ambiguous} ambiguous, {nonempty} with rows, {} mismatches",
        first + sets,
        failures.len()
    );
    assert!(failures.is_empty(), "{} mismatches", failures.len());
    let total = sets * queries;
    assert!(
        rejected * 5 <= total && nonempty * 2 >= total,
        "the generator no longer produces useful queries"
    );
}
