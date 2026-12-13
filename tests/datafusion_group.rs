//! SQL GROUP BY on the device (GB2) against DataFusion's own aggregation.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor, ResourceBudget,
    datafusion::{AdapterOptions, CubeAggregateExec, CubeGroupAggregateExec, Placement, register},
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{
        ExecutionPlan, aggregates::AggregateExec, collect, displayable, execute_stream,
    },
    prelude::{SessionConfig, SessionContext},
};
use futures::StreamExt;
use std::{sync::Arc, time::Duration};

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("x", DataType::Int32, true),
    ]))
}

/// Deterministic batches: `distinct` keys (1/50 NULL), values with NULLs and
/// extremes so SUM carries and MIN/MAX hit both ends.
fn batches(rows: usize, per_batch: usize, distinct: u32, seed: u64) -> Vec<RecordBatch> {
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
        let (mut keys, mut values) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for _ in 0..n {
            let r = next();
            keys.push((r % 50 != 0).then(|| {
                (((r >> 8) % u64::from(distinct)) as i32)
                    .wrapping_mul(7919)
                    .wrapping_sub(3)
            }));
            values.push(match (r >> 40) % 10 {
                0 => None,
                1 => Some(i32::MAX),
                2 => Some(i32::MIN),
                _ => Some((next() % 2_000_001) as i32 - 1_000_000),
            });
        }
        out.push(
            RecordBatch::try_new(
                schema(),
                vec![
                    Arc::new(Int32Array::from(keys)),
                    Arc::new(Int32Array::from(values)),
                ],
            )
            .unwrap(),
        );
        start += n;
    }
    out
}

fn context(
    parts: Vec<Vec<RecordBatch>>,
    partitions: usize,
    executor: Option<Executor>,
) -> SessionContext {
    context_with(parts, partitions, executor, true)
}

fn context_with(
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
    ctx.register_table("t", Arc::new(MemTable::try_new(schema(), parts).unwrap()))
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

/// Same SQL on DataFusion alone and with the adapter: identical sorted rows,
/// and the grouped region runs as one `CubeGroupAggregateExec`.
async fn check(
    executor: &Executor,
    parts: Vec<Vec<RecordBatch>>,
    partitions: usize,
    sql: &str,
) -> Arc<dyn ExecutionPlan> {
    check_with(executor, parts, partitions, sql, true).await
}

async fn check_with(
    executor: &Executor,
    parts: Vec<Vec<RecordBatch>>,
    partitions: usize,
    sql: &str,
    fusion: bool,
) -> Arc<dyn ExecutionPlan> {
    let (_, expected) = run(&context(parts.clone(), partitions, None), sql).await;
    let (plan, actual) = run(
        &context_with(parts, partitions, Some(executor.clone()), fusion),
        sql,
    )
    .await;
    let exec = find::<CubeGroupAggregateExec>(&plan).unwrap_or_else(|| {
        panic!(
            "no device GROUP BY: {}",
            displayable(plan.as_ref()).indent(true)
        )
    });
    assert!(
        find::<AggregateExec>(&plan).is_none(),
        "{}",
        displayable(plan.as_ref()).indent(true)
    );
    assert_eq!(actual, expected, "{sql}");
    exec
}

const ALL: &str = "SELECT k, count(*) AS n, count(x) AS valid, sum(x) AS total, min(x) AS lo, max(x) AS hi FROM t GROUP BY k ORDER BY k";

async fn semantics(executor: Executor) {
    let data = batches(20_000, 3001, 300, 7);
    for partitions in [1, 4] {
        // One or several source partitions, Single or Final <- Partial.
        let parts = vec![data[..3].to_vec(), data[3..].to_vec()];
        let exec = check(&executor, parts, partitions, ALL).await;
        let shown = displayable(exec.as_ref()).one_line().to_string();
        assert!(
            shown.contains("CubeGroupAggregateExec: keys=1, string_keys=0, aggregates=5"),
            "{shown}"
        );
        for sql in [
            "SELECT k, count(*) FROM t GROUP BY k ORDER BY k",
            "SELECT k, sum(x) FROM t WHERE x >= CAST(0 AS INT) GROUP BY k ORDER BY k",
            "SELECT k, max(x), count(x) FROM t WHERE x <> CAST(5 AS INT) AND k > CAST(10 AS INT) GROUP BY k ORDER BY k",
            "SELECT min(x), k FROM t GROUP BY k ORDER BY k",
            // A selection that keeps nothing.
            "SELECT k, count(*) FROM t WHERE x > CAST(2147483647 AS INT) GROUP BY k ORDER BY k",
        ] {
            check(&executor, vec![data.clone()], partitions, sql).await;
        }
    }
    // Empty input: no rows at all (unlike a global aggregate).
    check(&executor, vec![vec![]], 1, ALL).await;
    // Every row in one group; extremes force I64 SUM carries.
    check(&executor, vec![batches(50_000, 8192, 1, 3)], 2, ALL).await;
}

async fn spills(executor: Executor) {
    // A 1024-group table: 5000 keys spill to the host and merge exactly.
    let small = executor.clone().with_budget(ResourceBudget {
        max_output_rows: 1024,
        ..ResourceBudget::UNLIMITED
    });
    let data = batches(40_000, 4096, 5000, 11);
    let exec = check(&small, vec![data.clone()], 1, ALL).await;
    let shown = displayable(exec.as_ref()).one_line().to_string();
    assert!(shown.contains("max_groups=1024"), "{shown}");
    // The default table holds them all.
    let exec = check(&executor, vec![data], 4, ALL).await;
    let shown = displayable(exec.as_ref()).one_line().to_string();
    assert!(shown.contains("max_groups=40000"), "{shown}");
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

async fn grows(executor: Executor) {
    // More rows than the initial table: ~260K groups grow it on the device
    // and requests split to fit the cap (no host spill); still exact.
    let data = batches(600_000, 8192, 300_000, 13);
    let exec = check(&executor, vec![data], 1, ALL).await;
    let shown = displayable(exec.as_ref()).one_line().to_string();
    assert!(shown.contains("initial_groups=262144"), "{shown}");
    assert!(metric(&exec, "group_grows") >= 1, "{shown}");
    assert_eq!(metric(&exec, "group_spills"), 0);
    // Few groups over several requests: later requests pre-aggregate in
    // shared memory on a GPU (adaptive local plan); nothing grows.
    let data = batches(600_000, 8192, 10, 17);
    let exec = check(&executor, vec![data], 2, ALL).await;
    assert_eq!(metric(&exec, "group_grows"), 0);
    assert_eq!(metric(&exec, "output_groups"), 11);
}

async fn fusion(executor: Executor) {
    // Filters, key and arguments run in the hash kernel by default (one
    // launch per request); the unfused path gives the same rows.
    let data = batches(50_000, 4096, 500, 19);
    for sql in [
        ALL,
        "SELECT k, sum(x), count(x) FROM t WHERE x >= CAST(0 AS INT) GROUP BY k ORDER BY k",
        "SELECT k, max(x), min(x) FROM t WHERE x <> CAST(5 AS INT) AND k > CAST(10 AS INT) GROUP BY k ORDER BY k",
        "SELECT k, count(*) FROM t WHERE x > CAST(2147483647 AS INT) GROUP BY k ORDER BY k",
    ] {
        for fusion in [true, false] {
            let exec = check_with(&executor, vec![data.clone()], 2, sql, fusion).await;
            let shown = displayable(exec.as_ref()).one_line().to_string();
            let fused = metric(&exec, "group_fused_batches");
            if fusion {
                assert!(shown.contains("fusion=hash_kernel"), "{shown}");
                // A filter no row passes drops them all on the host, before
                // any request (each of the two partitions filters its own).
                let dropped = metric(&exec, "host_filtered_rows");
                assert!(fused >= 1 || dropped == 50_000, "{sql}: {shown}");
            } else {
                assert!(shown.contains("fusion=off"), "{shown}");
                assert_eq!(fused, 0, "{sql}");
            }
        }
    }
}

async fn pipeline(executor: Executor) {
    // The next request is gathered while one runs. Input batches smaller or
    // larger than a request (split, with partial slices carried over) give
    // exact rows either way.
    for per_batch in [1000, 400_000] {
        let data = batches(600_000, per_batch, 2000, 29);
        let exec = check(&executor, vec![data], 1, ALL).await;
        assert_eq!(metric(&exec, "output_groups"), 2001);
    }
    // A source error after several requests surfaces (once the request in
    // flight has completed) instead of a result.
    let mut data = batches(600_000, 8192, 300, 31);
    data.push(
        RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(Int32Array::from(vec![Some(999_999)])),
                Arc::new(Int32Array::from(vec![Some(1)])),
            ],
        )
        .unwrap(),
    );
    let ctx = context(vec![data], 1, Some(executor.clone()));
    // DataFusion's wrapping `-` keeps the projection on CPU, where the last
    // batch divides by zero.
    let sql = "SELECT k, sum(one) FROM (SELECT k, CAST(1 AS INT) / (k - CAST(999999 AS INT)) AS one FROM t) GROUP BY k";
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert!(
        find::<CubeGroupAggregateExec>(&plan).is_some(),
        "{}",
        displayable(plan.as_ref()).indent(true)
    );
    let error = collect(plan, ctx.task_ctx()).await.unwrap_err();
    assert!(error.to_string().contains("Divide by zero"), "{error}");
    // Dropping the stream mid-way cancels it; the next query runs normally.
    let data = batches(600_000, 8192, 300, 37);
    let ctx = context(vec![data.clone()], 1, Some(executor.clone()));
    let plan = ctx
        .sql(ALL)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let mut stream = execute_stream(plan, ctx.task_ctx()).unwrap();
    let _ = tokio::time::timeout(Duration::from_millis(2), stream.next()).await;
    drop(stream);
    check(&executor, vec![data], 1, ALL).await;
}

async fn placement(executor: Executor) {
    let data = vec![batches(1000, 500, 10, 5)];
    for sql in [
        // Grouping sets stay on CPU (several keys are placed: see
        // `datafusion_strings.rs`; Int64, Date32 and decimal keys:
        // `datafusion_group_keys.rs`).
        "SELECT k, count(*) FROM t GROUP BY ROLLUP(k)",
        // DataFusion's I32 `+` wraps; it is placed only when the snapshot
        // range proves it cannot overflow, which this constant prevents.
        "SELECT k + CAST(2147483647 AS INT), count(*) FROM t GROUP BY k + CAST(2147483647 AS INT)",
    ] {
        let ctx = context(data.clone(), 1, Some(executor.clone()));
        let (plan, _) = run(&ctx, sql).await;
        assert!(find::<CubeGroupAggregateExec>(&plan).is_none(), "{sql}");
        assert!(find::<AggregateExec>(&plan).is_some(), "{sql}");
    }
    // COUNT(DISTINCT) groups twice: the inner two-key aggregate stays on CPU,
    // and the outer one, bounded by the inner one's input rows (D0), runs on
    // the device.
    let sql = "SELECT k, count(DISTINCT x) FROM t GROUP BY k ORDER BY k";
    let (_, expected) = run(&context(data.clone(), 1, None), sql).await;
    let (plan, actual) = run(&context(data.clone(), 1, Some(executor.clone())), sql).await;
    assert!(find::<CubeGroupAggregateExec>(&plan).is_some(), "{sql}");
    assert!(find::<AggregateExec>(&plan).is_some(), "{sql}");
    assert_eq!(actual, expected, "{sql}");
    // Opt-in: the default adapter keeps GROUP BY on CPU.
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features(),
            AdapterOptions::with_executor(executor.clone()),
        )
        .build(),
    );
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(schema(), data.clone()).unwrap()),
    )
    .unwrap();
    let (plan, _) = run(&ctx, ALL).await;
    assert!(find::<CubeGroupAggregateExec>(&plan).is_none());
    assert!(find::<AggregateExec>(&plan).is_some());
    // Global aggregates keep their own operator (COUNT(*) alone is
    // answered from statistics).
    let ctx = context(data, 1, Some(executor));
    let (plan, _) = run(
        &ctx,
        "SELECT count(x), min(k) FROM t WHERE x > CAST(0 AS INT)",
    )
    .await;
    assert!(find::<CubeAggregateExec>(&plan).is_some());
    assert!(find::<CubeGroupAggregateExec>(&plan).is_none());
}

async fn host_filter(executor: Executor) {
    // Four partitions of 100K rows prepare their own requests. A filter that
    // keeps few rows is applied on the host too; one that keeps most is
    // dropped after the sampled rows. The device applies both either way.
    let data = batches(400_000, 8192, 500, 23);
    let mut parts = vec![Vec::new(); 4];
    for (i, batch) in data.into_iter().enumerate() {
        parts[i % 4].push(batch);
    }
    let selective =
        "SELECT k, count(*), sum(x) FROM t WHERE x > CAST(900000 AS INT) GROUP BY k ORDER BY k";
    let exec = check(&executor, parts.clone(), 4, selective).await;
    assert!(metric(&exec, "host_filtered_rows") > 300_000);
    let broad =
        "SELECT k, count(*), sum(x) FROM t WHERE x > CAST(-900000 AS INT) GROUP BY k ORDER BY k";
    let exec = check(&executor, parts.clone(), 4, broad).await;
    let dropped = metric(&exec, "host_filtered_rows");
    assert!(dropped > 0 && dropped < 100_000, "{dropped}");
    // A global aggregate over the same partitions, gathering requests as
    // the throughput preset does.
    let gathered = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features()
                .with_config(SessionConfig::new().with_target_partitions(4)),
            AdapterOptions::throughput(executor.clone()).with_min_device_rows(0),
        )
        .build(),
    );
    gathered
        .register_table(
            "t",
            Arc::new(MemTable::try_new(schema(), parts.clone()).unwrap()),
        )
        .unwrap();
    for sql in [
        "SELECT count(*), count(x), sum(x), min(x), max(x) FROM t WHERE x > CAST(900000 AS INT)",
        "SELECT count(*), sum(x) FROM t WHERE x > CAST(-900000 AS INT) AND k <> CAST(4 AS INT)",
    ] {
        let (_, expected) = run(&context(parts.clone(), 4, None), sql).await;
        let (plan, actual) = run(&gathered, sql).await;
        let exec = find::<CubeAggregateExec>(&plan)
            .unwrap_or_else(|| panic!("{}", displayable(plan.as_ref()).indent(true)));
        assert_eq!(actual, expected, "{sql}");
        assert!(metric(&exec, "host_filtered_rows") > 0, "{sql}");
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
backends!(
    semantics,
    spills,
    grows,
    fusion,
    pipeline,
    placement,
    host_filter
);
