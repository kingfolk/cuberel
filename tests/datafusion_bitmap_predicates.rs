//! Dictionary string predicates with many disjoint code ranges.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]

use arrow_array::{ArrayRef, Int32Array, RecordBatch, StringArray, StringViewArray};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, CubeAggregateExec, CubeExec, CubeGroupAggregateExec, Placement,
        placement_report, register,
    },
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, aggregates::AggregateExec, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const TYPES: [DataType; 2] = [DataType::Utf8, DataType::Utf8View];

fn schema(ty: &DataType) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("s", ty.clone(), true),
        Field::new("x", DataType::Int32, false),
    ]))
}

fn strings(ty: &DataType, values: Vec<Option<String>>) -> ArrayRef {
    match ty {
        DataType::Utf8 => Arc::new(StringArray::from(values)),
        DataType::Utf8View => Arc::new(StringViewArray::from(values)),
        _ => unreachable!(),
    }
}

/// Values are in bytewise alternating LIKE classes; repeated values keep the
/// dictionary small relative to sampled rows. NULL and empty strings exercise
/// SQL's three-valued predicate behavior and the empty nonmatching value.
fn data(ty: &DataType) -> Vec<RecordBatch> {
    let mut values = Vec::new();
    let mut ints = Vec::new();
    let mut ids = Vec::new();
    for i in 0..128 {
        for repeat in 0..40 {
            ids.push(ids.len() as i32);
            values.push(Some(format!(
                "v{i:03}_{}",
                if i % 2 == 0 { "even" } else { "odd" }
            )));
            ints.push((i % 17) - 8 + (repeat % 3));
        }
    }
    for repeat in 0..256 {
        ids.push(ids.len() as i32);
        values.push(if repeat % 2 == 0 {
            None
        } else {
            Some(String::new())
        });
        ints.push((repeat % 19) - 9);
    }
    let schema = schema(ty);
    let full = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)),
            strings(ty, values),
            Arc::new(Int32Array::from(ints)),
        ],
    )
    .unwrap();
    let mut batches = Vec::new();
    let mut start = 0;
    while start < full.num_rows() {
        let len = 733.min(full.num_rows() - start);
        batches.push(full.slice(start, len));
        start += len;
    }
    batches
}

fn context(
    ty: &DataType,
    parts: Vec<Vec<RecordBatch>>,
    executor: Option<Executor>,
    fusion: bool,
) -> (SessionContext, Option<AdapterOptions>) {
    let config = SessionConfig::new().with_target_partitions(parts.len());
    let (ctx, options) = match executor {
        Some(executor) => {
            let options = AdapterOptions::with_executor(executor)
                .with_group_aggregate_placement(Placement::Device)
                .with_group_fusion(fusion);
            let state = register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                options.clone(),
            )
            .build();
            (SessionContext::new_with_state(state), Some(options))
        }
        None => (SessionContext::new_with_config(config), None),
    };
    ctx.register_table("t", Arc::new(MemTable::try_new(schema(ty), parts).unwrap()))
        .unwrap();
    (ctx, options)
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

async fn compare<T: ExecutionPlan + 'static>(
    executor: &Executor,
    ty: &DataType,
    parts: Vec<Vec<RecordBatch>>,
    fusion: bool,
    sql: &str,
) -> Arc<dyn ExecutionPlan> {
    let (oracle, _) = context(ty, parts.clone(), None, fusion);
    let (ctx, options) = context(ty, parts, Some(executor.clone()), fusion);
    compare_in_context::<T>(&ctx, options.as_ref().unwrap(), &oracle, ty, sql).await
}

async fn compare_in_context<T: ExecutionPlan + 'static>(
    ctx: &SessionContext,
    options: &AdapterOptions,
    oracle: &SessionContext,
    ty: &DataType,
    sql: &str,
) -> Arc<dyn ExecutionPlan> {
    let (_, expected) = run(oracle, sql).await;
    let (plan, actual) = run(ctx, sql).await;
    let report = placement_report(plan.clone(), options).unwrap();
    let node = find::<T>(&plan).unwrap_or_else(|| {
        panic!(
            "{ty} {sql}: expected placed device node:\n{}\n{report}",
            displayable(plan.as_ref()).indent(true)
        )
    });
    assert!(
        find::<AggregateExec>(&plan).is_none(),
        "{}",
        displayable(plan.as_ref()).indent(true)
    );
    assert!(
        report
            .decisions
            .iter()
            .any(|d| d.placement == Placement::Device),
        "{ty} {sql}: no device placement: {report}"
    );
    assert_eq!(actual, expected, "{ty} {sql}");
    node
}

async fn predicates_and_aggregates(executor: Executor) {
    for ty in &TYPES {
        let batches = data(ty);
        let parts = vec![batches[..4].to_vec(), batches[4..].to_vec()];
        for (pattern, neg_pattern) in [("%even%", "%odd%"), ("%odd%", "%even%")] {
            // Boolean projection retains NULLs and checks TRUE/FALSE/NULL,
            // NOT semantics, and predicate replacement on the same source.
            let (oracle, _) = context(ty, parts.clone(), None, true);
            let (device, options) = context(ty, parts.clone(), Some(executor.clone()), true);
            let options = options.unwrap();
            // Reuse one device session and the same source arrays while
            // changing the lookup predicate twice; a cached bitmap must not
            // retain the prior predicate's membership table.
            for pattern in [pattern, neg_pattern, pattern] {
                let projection = format!(
                    "SELECT id, s LIKE '{pattern}' AS matched, s LIKE '%absent%' AS never, \
                     NOT (s LIKE '{pattern}') AS inverted FROM t ORDER BY id"
                );
                compare_in_context::<CubeExec>(&device, &options, &oracle, ty, &projection).await;
            }
            let null_true =
                format!("SELECT id, s FROM t WHERE s IS NULL OR s LIKE '{pattern}' ORDER BY id");
            compare::<CubeExec>(&executor, ty, parts.clone(), true, &null_true).await;
            let null_false = format!(
                "SELECT id, s FROM t WHERE s IS NOT NULL AND s LIKE '{pattern}' ORDER BY id"
            );
            compare::<CubeExec>(&executor, ty, parts.clone(), true, &null_false).await;
            let filtered = format!("SELECT id, s, x FROM t WHERE s LIKE '{pattern}' ORDER BY id");
            compare::<CubeExec>(&executor, ty, parts.clone(), true, &filtered).await;

            let global = format!(
                "SELECT count(*) AS n, count(x) AS valid, sum(x) AS total FROM t WHERE s LIKE '{pattern}'"
            );
            compare::<CubeAggregateExec>(&executor, ty, vec![batches.clone()], true, &global).await;
            let grouped = format!(
                "SELECT s, count(*) AS n, sum(x) AS total FROM t WHERE s LIKE '{pattern}' GROUP BY s ORDER BY s"
            );
            for fusion in [true, false] {
                compare::<CubeGroupAggregateExec>(&executor, ty, parts.clone(), fusion, &grouped)
                    .await;
            }
        }
    }
}

macro_rules! backends {
    ($name:ident) => {
        #[cfg(feature = "cpu")]
        #[tokio::test(flavor = "multi_thread")]
        async fn cpu_bitmap_predicates() {
            $name(cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
        }

        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        #[tokio::test(flavor = "multi_thread")]
        async fn metal_bitmap_predicates() {
            $name(
                cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client())
                    .unwrap(),
            )
            .await;
        }
    };
}

backends!(predicates_and_aggregates);
