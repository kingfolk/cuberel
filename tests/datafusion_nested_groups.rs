//! `DISTINCT` on the device, and aggregates over its groups (`count(DISTINCT
//! x)`) that read the inner table there.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{ArrayRef, Date32Array, Int32Array, Int64Array, RecordBatch, StringArray};
use cuberel::{
    Executor, InputValidityMode, ResourceBudget,
    datafusion::{
        AdapterOptions, AggregateCompletionMode, InputCache, Placement::Device, register,
    },
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

/// Rows of the table, in three batches.
const ROWS: i64 = 6000;

fn table() -> MemTable {
    let batch = |part: i64| {
        let rows = part * ROWS / 3..(part + 1) * ROWS / 3;
        let int = |null: i64, value: fn(i64) -> i32| -> ArrayRef {
            let values = rows.clone().map(|r| (r % null != 0).then_some(value(r)));
            Arc::new(Int32Array::from_iter(values))
        };
        let long = |null: i64, value: fn(i64) -> i64| -> ArrayRef {
            let values = rows.clone().map(|r| (r % null != 0).then_some(value(r)));
            Arc::new(Int64Array::from_iter(values))
        };
        let ids = rows.clone().map(|r| r as i32 / 3 + 5);
        let days = rows
            .clone()
            .map(|r| (r % 17 != 0).then_some((r % 40) as i32));
        let names = rows
            .clone()
            .map(|r| (r % 13 != 0).then(|| format!("name {}", r % 7)));
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("k", int(11, |r| (r % 6) as i32 - 3)),
            ("id", Arc::new(Int32Array::from_iter_values(ids))),
            ("u", int(19, |r| (r * 7919 % 1500) as i32)),
            // The words that mark an empty slot and the ends of the range.
            (
                "m",
                int(23, |r| [-1, i32::MIN, i32::MAX, 0, 1][r as usize % 5]),
            ),
            ("v", long(29, |r| 5_000_000_000 + r * 31 % 900)),
            (
                "w",
                long(31, |r| [i64::MAX, i64::MIN, -1, 7][r as usize % 4]),
            ),
            ("d", Arc::new(Date32Array::from_iter(days))),
            ("s", Arc::new(StringArray::from_iter(names))),
        ];
        RecordBatch::try_from_iter_with_nullable(
            columns.into_iter().map(|(n, c)| (n, c, n != "id")),
        )
        .unwrap()
    };
    let batches: Vec<_> = (0..3).map(batch).collect();
    MemTable::try_new(batches[0].schema(), vec![batches]).unwrap()
}

fn context(options: Option<AdapterOptions>) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(1);
    let mut builder = SessionStateBuilder::new_with_default_features().with_config(config);
    if let Some(options) = options {
        builder = register(builder, options);
    }
    let ctx = SessionContext::new_with_state(builder.build());
    ctx.register_table("t", Arc::new(table())).unwrap();
    ctx
}

async fn planned(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let query = ctx.sql(sql).await.unwrap();
    query.create_physical_plan().await.unwrap()
}

/// The rows in some fixed order.
fn table_rows(batches: &[RecordBatch]) -> Vec<String> {
    let table = pretty_format_batches(batches).unwrap().to_string();
    let mut rows: Vec<String> = table.lines().map(str::to_string).collect();
    rows.sort();
    rows
}

/// The sum of a metric over the plan.
fn counter(plan: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
    let own = plan.metrics().and_then(|m| m.sum_by_name(name));
    let below: usize = plan.children().iter().map(|c| counter(c, name)).sum();
    own.map_or(0, |v| v.as_usize()) + below
}

/// The plan and the rows.
async fn run(ctx: &SessionContext, sql: &str) -> (String, Vec<String>) {
    let plan = planned(ctx, sql).await;
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    let batches = collect(plan.clone(), ctx.task_ctx()).await;
    let batches = batches.unwrap_or_else(|e| panic!("{sql}: {e}\n{shown}"));
    let nested = shown.matches("input=groups_on_device").count();
    assert_eq!(counter(&plan, "nested_groups"), nested, "{sql}\n{shown}");
    (shown, table_rows(&batches))
}

/// The query, how many aggregates run on the device, and how many of those
/// read their input there.
const QUERIES: &[(&str, usize, usize)] = &[
    ("SELECT DISTINCT u FROM t", 1, 0),
    ("SELECT DISTINCT m FROM t", 1, 0),
    ("SELECT DISTINCT w FROM t", 1, 0),
    ("SELECT DISTINCT s, d FROM t", 1, 0),
    ("SELECT DISTINCT u + 1 FROM t WHERE k > 0", 1, 0),
    ("SELECT DISTINCT u FROM t WHERE u > 100000", 1, 0),
    ("SELECT count(DISTINCT u) FROM t", 2, 1),
    ("SELECT count(DISTINCT m) FROM t", 2, 1),
    ("SELECT count(DISTINCT v) FROM t", 2, 1),
    ("SELECT count(DISTINCT d) FROM t WHERE k = 1", 2, 1),
    ("SELECT count(DISTINCT s) FROM t", 2, 1),
    ("SELECT count(DISTINCT u) FROM t WHERE u > 100000", 2, 1),
    ("SELECT count(DISTINCT id) FROM t", 2, 1),
    (
        "SELECT s, count(DISTINCT id), min(id) FROM t GROUP BY s",
        2,
        0,
    ),
    (
        "SELECT d, count(DISTINCT id) FROM t WHERE id > 100 GROUP BY d",
        2,
        1,
    ),
    ("SELECT k, count(DISTINCT u) FROM t GROUP BY k", 2, 1),
    ("SELECT d, count(DISTINCT u) FROM t GROUP BY d", 2, 1),
    ("SELECT d, count(DISTINCT v) FROM t GROUP BY d", 2, 1),
    ("SELECT s, count(DISTINCT u) FROM t GROUP BY s", 2, 1),
    ("SELECT u, count(DISTINCT s) FROM t GROUP BY u", 2, 1),
    ("SELECT s, k, count(DISTINCT u) FROM t GROUP BY s, k", 2, 1),
    (
        "SELECT min(u), max(u), count(*), sum(u) FROM (SELECT DISTINCT u FROM t)",
        2,
        1,
    ),
    (
        "SELECT min(v), max(v), sum(v) FROM (SELECT DISTINCT v FROM t)",
        2,
        1,
    ),
    (
        "SELECT count(*) FROM (SELECT DISTINCT k, d FROM t) WHERE d > '1970-01-20'",
        2,
        1,
    ),
    (
        "SELECT u % 8, count(*) FROM (SELECT DISTINCT u FROM t) GROUP BY 1",
        2,
        1,
    ),
    (
        "SELECT abs(u) % 8, count(*) FROM (SELECT DISTINCT u FROM t) GROUP BY 1",
        1,
        0,
    ),
    (
        "SELECT k, count(*) FROM (SELECT DISTINCT k, d, u FROM t) GROUP BY k",
        2,
        1,
    ),
    // A key of several words can hold a group twice.
    ("SELECT count(DISTINCT w) FROM t", 2, 0),
    ("SELECT k, count(DISTINCT w) FROM t GROUP BY k", 2, 0),
    // Sums have two words.
    ("SELECT count(DISTINCT u), sum(k) FROM t", 2, 0),
    (
        "SELECT n, count(*) FROM (SELECT u, count(*) AS n FROM t GROUP BY u) GROUP BY n",
        2,
        0,
    ),
];

async fn check(executor: Executor) {
    let expected = context(None);
    let on_device = |executor: Executor| {
        AdapterOptions::with_executor(executor).with_group_aggregate_placement(Device)
    };
    let windowed = on_device(executor.clone())
        .with_aggregate_completion_mode(AggregateCompletionMode::Windowed)
        .with_input_cache(InputCache::new(1 << 24));
    let contexts = [
        context(Some(on_device(executor.clone()))),
        context(Some(windowed)),
    ];
    for &(sql, aggregates, nested) in QUERIES {
        let (_, rows) = run(&expected, sql).await;
        for ctx in &contexts {
            // The second time, the input can be in the cache.
            for _ in 0..2 {
                let (plan, found) = run(ctx, sql).await;
                assert_eq!(found, rows, "{sql}\n{plan}");
                assert_eq!(
                    plan.matches("input=groups_on_device").count(),
                    nested,
                    "{sql}\n{plan}"
                );
                let grouped = plan.matches("CubeGroupAggregateExec").count();
                let global = plan.matches("CubeAggregateExec").count();
                assert_eq!(grouped + global, aggregates, "{sql}\n{plan}");
            }
        }
    }
    // No room for every group of the inner table: the others go to the host.
    let limit = ResourceBudget::UNLIMITED;
    let few_rows = ResourceBudget {
        max_output_rows: 1024,
        ..limit
    };
    let few_bytes = ResourceBudget {
        max_device_bytes: 60_000,
        ..limit
    };
    let executor = executor.with_input_validity_mode(InputValidityMode::Compact);
    for (budget, sql) in [
        (
            few_rows,
            "SELECT count(*) FROM (SELECT DISTINCT k, d, u FROM t)",
        ),
        (few_bytes, "SELECT k, count(DISTINCT u) FROM t GROUP BY k"),
        (few_bytes, "SELECT s, count(DISTINCT u) FROM t GROUP BY s"),
    ] {
        let small = context(Some(on_device(executor.clone().with_budget(budget))));
        let (_, rows) = run(&expected, sql).await;
        let plan = planned(&small, sql).await;
        let batches = collect(plan.clone(), small.task_ctx()).await.unwrap();
        assert_eq!(table_rows(&batches), rows, "{sql}");
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        assert!(counter(&plan, "group_spills") > 0, "{sql}\n{shown}");
        assert_eq!(counter(&plan, "nested_groups"), 0, "{sql}");
    }
}

/// More slots than one request reads.
async fn check_many(executor: Executor) {
    let options = AdapterOptions::with_executor(executor).with_group_aggregate_placement(Device);
    let ctx = context(Some(options));
    let rows = 0..2_200_000;
    let columns: [(&str, ArrayRef); 2] = [
        (
            "k",
            Arc::new(Int32Array::from_iter_values(rows.clone().map(|r| r % 5))),
        ),
        ("u", Arc::new(Int32Array::from_iter_values(rows))),
    ];
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let table = MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap();
    ctx.register_table("many", Arc::new(table)).unwrap();
    let count =
        |values: &[&str]| -> Vec<String> { values.iter().map(|v| format!("| {v} |")).collect() };
    for (sql, expected) in [
        (
            "SELECT count(DISTINCT u) AS n FROM many",
            count(&["2200000"]),
        ),
        (
            "SELECT k, count(DISTINCT u) AS n FROM many GROUP BY k",
            count(&[
                "0 | 440000",
                "1 | 440000",
                "2 | 440000",
                "3 | 440000",
                "4 | 440000",
            ]),
        ),
    ] {
        let (plan, rows) = run(&ctx, sql).await;
        assert!(plan.contains("input=groups_on_device"), "{plan}");
        let is_value = |row: &&String| row.contains("000");
        let rows: Vec<_> = rows.iter().filter(is_value).cloned().collect();
        assert_eq!(rows, expected, "{sql}");
    }
}

#[cfg(feature = "cpu")]
#[tokio::test]
async fn groups_of_groups_cpu() {
    let executor = Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap();
    tokio::join!(check(executor.clone()), check_many(executor));
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test]
async fn groups_of_groups_metal() {
    let device = cubecl::Device::metal(Default::default()).unwrap();
    let executor = Executor::new(device.client()).unwrap();
    tokio::join!(check(executor.clone()), check_many(executor));
}
