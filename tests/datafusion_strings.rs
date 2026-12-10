//! Multi-column GROUP BY keys (C2) and dictionary-coded string columns (B4)
//! against DataFusion's own execution.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{
    ArrayRef, Int32Array, LargeStringArray, RecordBatch, StringArray, StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, CubeAggregateExec, CubeGroupAggregateExec, Placement, register},
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, aggregates::AggregateExec, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

fn schema(string: &DataType) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("flag", string.clone(), true),
        Field::new("status", string.clone(), false),
        Field::new("name", string.clone(), true),
        Field::new("k", DataType::Int32, false),
        Field::new("j", DataType::Int32, true),
        Field::new("q", DataType::Int32, true),
        Field::new("ship", DataType::Int32, false),
    ]))
}

fn strings(string: &DataType, values: Vec<Option<String>>) -> ArrayRef {
    match string {
        DataType::Utf8 => Arc::new(StringArray::from(values)),
        DataType::LargeUtf8 => Arc::new(LargeStringArray::from(values)),
        _ => Arc::new(StringViewArray::from(values)),
    }
}

/// A lineitem-like table: low-cardinality flag (with NULLs) and status,
/// 1000 names (some long enough to live out of line in a view), Int32 keys
/// and values with NULLs.
fn batches(string: &DataType, rows: usize, per_batch: usize, seed: u64) -> Vec<RecordBatch> {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = Vec::new();
    let mut start = 0;
    while start < rows {
        let n = per_batch.min(rows - start);
        let mut columns: [Vec<Option<String>>; 3] = Default::default();
        let mut ints: [Vec<Option<i32>>; 4] = Default::default();
        for _ in 0..n {
            let r = next();
            columns[0].push(match r % 7 {
                0 => None,
                1 | 2 => Some("A".into()),
                3 => Some("N".into()),
                _ => Some("R".into()),
            });
            columns[1].push(Some(if (r >> 8) % 3 == 0 { "F" } else { "O" }.into()));
            columns[2].push(((r >> 12) % 41 != 0).then(|| {
                let i = (r >> 16) % 1000;
                if i % 3 == 0 {
                    format!("n{i} with a name past the inline view length")
                } else {
                    format!("n{i}")
                }
            }));
            ints[0].push(Some(((r >> 24) % 5) as i32));
            ints[1].push(((r >> 28) % 9 != 0).then(|| ((r >> 32) % 4) as i32 - 1));
            ints[2].push(((r >> 36) % 10 != 0).then(|| ((r >> 40) % 5000) as i32 - 100));
            ints[3].push(Some(((r >> 44) % 1000) as i32));
        }
        let [flag, status, name] = columns;
        let [k, j, q, ship] = ints;
        out.push(
            RecordBatch::try_new(
                schema(string),
                vec![
                    strings(string, flag),
                    strings(string, status),
                    strings(string, name),
                    Arc::new(Int32Array::from(k)),
                    Arc::new(Int32Array::from(j)),
                    Arc::new(Int32Array::from(q)),
                    Arc::new(Int32Array::from(ship)),
                ],
            )
            .unwrap(),
        );
        start += n;
    }
    out
}

fn context(
    string: &DataType,
    parts: Vec<Vec<RecordBatch>>,
    partitions: usize,
    executor: Option<Executor>,
    fusion: bool,
) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(partitions);
    let ctx = match executor {
        Some(executor) => SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                AdapterOptions::with_executor(executor)
                    .with_group_aggregate_placement(Placement::Device)
                    .with_group_fusion(fusion),
            )
            .build(),
        ),
        None => SessionContext::new_with_config(config),
    };
    ctx.register_table(
        "l",
        Arc::new(MemTable::try_new(schema(string), parts).unwrap()),
    )
    .unwrap();
    ctx
}

fn find<T: ExecutionPlan + 'static>(
    plan: &Arc<dyn ExecutionPlan>,
) -> Option<Arc<dyn ExecutionPlan>> {
    if plan.is::<T>() {
        return Some(plan.clone());
    }
    plan.children().into_iter().find_map(find::<T>)
}

async fn run(ctx: &SessionContext, sql: &str) -> (Arc<dyn ExecutionPlan>, String) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let batches = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
    (plan, pretty_format_batches(&batches).unwrap().to_string())
}

/// Same rows as DataFusion alone; returns the placed device operator.
async fn check<T: ExecutionPlan + 'static>(
    executor: &Executor,
    string: &DataType,
    parts: Vec<Vec<RecordBatch>>,
    partitions: usize,
    fusion: bool,
    sql: &str,
) -> Arc<dyn ExecutionPlan> {
    let (_, expected) = run(
        &context(string, parts.clone(), partitions, None, fusion),
        sql,
    )
    .await;
    let (plan, actual) = run(
        &context(string, parts, partitions, Some(executor.clone()), fusion),
        sql,
    )
    .await;
    let exec = find::<T>(&plan).unwrap_or_else(|| {
        panic!(
            "{string} {sql}: not placed:\n{}",
            displayable(plan.as_ref()).indent(true)
        )
    });
    assert!(
        find::<AggregateExec>(&plan).is_none(),
        "{}",
        displayable(plan.as_ref()).indent(true)
    );
    assert_eq!(actual, expected, "{string} {sql}");
    exec
}

fn metric(plan: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
    plan.metrics()
        .map(|metrics| {
            metrics
                .iter()
                .filter(|metric| metric.value().name() == name)
                .map(|metric| metric.value().as_usize())
                .sum()
        })
        .unwrap_or(0)
}

const STRING_TYPES: [DataType; 3] = [DataType::Utf8, DataType::Utf8View, DataType::LargeUtf8];

/// Q1's shape on Int32 columns: two string keys, a filter, several
/// aggregates (DECIMAL, DATE and AVG are not on the device yet).
const Q1: &str = "SELECT flag, status, sum(q) AS sum_qty, count(q) AS valid, min(q) AS lo, \
    max(q) AS hi, count(*) AS count_order FROM l WHERE ship <= CAST(900 AS INT) \
    GROUP BY flag, status ORDER BY flag, status";

async fn grouped(executor: Executor) {
    for string in &STRING_TYPES {
        let data = batches(string, 20_000, 3001, 7);
        for partitions in [1, 4] {
            let parts = vec![data[..3].to_vec(), data[3..].to_vec()];
            for fusion in [true, false] {
                let exec = check::<CubeGroupAggregateExec>(
                    &executor,
                    string,
                    parts.clone(),
                    partitions,
                    fusion,
                    Q1,
                )
                .await;
                let shown = displayable(exec.as_ref()).one_line().to_string();
                assert!(shown.contains("keys=2, string_keys=2"), "{shown}");
                // Every source array is a snapshot array: cached codes.
                assert_eq!(metric(&exec, "dictionary_misses"), 0, "{shown}");
                assert!(metric(&exec, "output_groups") >= 8, "{shown}");
            }
            for sql in [
                "SELECT status, count(*) FROM l GROUP BY status ORDER BY status",
                "SELECT name, count(*), sum(q) FROM l GROUP BY name ORDER BY name",
                "SELECT k, j, count(*), sum(q), min(q) FROM l GROUP BY k, j ORDER BY k, j",
                "SELECT j, flag, k, max(q) FROM l GROUP BY j, flag, k ORDER BY j, flag, k",
                "SELECT count(*), flag FROM l GROUP BY flag ORDER BY flag",
                // String predicates next to string keys.
                "SELECT flag, status, count(*) FROM l WHERE name LIKE 'n1%' GROUP BY flag, status ORDER BY flag, status",
            ] {
                check::<CubeGroupAggregateExec>(
                    &executor,
                    string,
                    parts.clone(),
                    partitions,
                    true,
                    sql,
                )
                .await;
            }
        }
        // Empty input.
        check::<CubeGroupAggregateExec>(&executor, string, vec![vec![]], 1, true, Q1).await;
    }
}

async fn predicates(executor: Executor) {
    for string in &STRING_TYPES {
        let data = vec![batches(string, 12_000, 2500, 11)];
        for predicate in [
            "flag = 'R'",
            "flag <> 'R'",
            "flag IN ('A', 'N')",
            "flag NOT IN ('A', 'Z')",
            // Literals outside the dictionary.
            "flag = 'Z'",
            "flag <> 'Z'",
            "flag < 'N'",
            "flag >= 'B'",
            "NOT (flag = 'A')",
            "flag IS NULL OR flag = 'R'",
            "flag IS NOT NULL AND flag <> 'N'",
            "status = 'O' AND q > CAST(10 AS INT)",
            "name LIKE 'n1%'",
            "name NOT LIKE 'n9%'",
            "name || '!' = 'n12!'",
            "flag ILIKE 'r'",
            "substr(name, 1, 2) = 'n1'",
            "substr(flag, 1, 1) IN ('A', 'R')",
            "name = 'n1 with a name past the inline view length'",
        ] {
            let grouped = format!(
                "SELECT k, count(*), sum(q) FROM l WHERE {predicate} GROUP BY k ORDER BY k"
            );
            check::<CubeGroupAggregateExec>(&executor, string, data.clone(), 2, true, &grouped)
                .await;
            // Global aggregates read the same dictionary codes.
            let global = format!("SELECT count(q), sum(q), min(k) FROM l WHERE {predicate}");
            check::<CubeAggregateExec>(&executor, string, data.clone(), 1, true, &global).await;
        }
    }
}

async fn placement(executor: Executor) {
    let string = &DataType::Utf8;
    let data = vec![batches(string, 3000, 1000, 5)];
    // Dispersed matches now use a bitmap and must execute on the device.
    check::<CubeGroupAggregateExec>(
        &executor,
        string,
        data.clone(),
        1,
        true,
        "SELECT k, count(*) FROM l WHERE name LIKE '%7' GROUP BY k ORDER BY k",
    )
    .await;
    for sql in [
        // Two string columns in one predicate.
        "SELECT k, count(*) FROM l WHERE flag = status GROUP BY k",
        // A computed string key.
        "SELECT flag || status, count(*) FROM l GROUP BY flag || status",
        // String aggregate arguments.
        "SELECT k, min(flag) FROM l GROUP BY k",
        // Grouping sets.
        "SELECT k, j, count(*) FROM l GROUP BY ROLLUP(k, j)",
    ] {
        let ctx = context(string, data.clone(), 1, Some(executor.clone()), true);
        let (plan, _) = run(&ctx, sql).await;
        assert!(
            find::<CubeGroupAggregateExec>(&plan).is_none(),
            "{sql}: {}",
            displayable(plan.as_ref()).indent(true)
        );
        assert!(find::<AggregateExec>(&plan).is_some(), "{sql}");
    }
}

macro_rules! backends {
    ($($name:ident),*) => {
        #[cfg(feature = "cpu")]
        mod cpu {
            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    super::$name(cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
                }
            )*
        }
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        mod metal {
            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    super::$name(cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()).await;
                }
            )*
        }
    };
}
backends!(grouped, predicates, placement);
