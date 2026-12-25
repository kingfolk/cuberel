//! Phase 4 of `docs/experiments/roadmap-2026-12.md`: a global aggregate over an immutable
//! snapshot uploads its columns in narrow storage, so the input cache keeps
//! whole columns and a changed literal reuses them (TPC-H Q6 shape).
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Date32Array, Decimal128Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, InputCache, SharedResources, register},
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const BATCHES: usize = 64;
const BATCH_ROWS: usize = 8192;
const REQUEST_ROWS: usize = 65536;
/// Days since 1970-01-01 of 1992-01-01; ship dates span seven years.
const FIRST_DAY: i32 = 8035;

fn decimal(values: impl Iterator<Item = i128>) -> Decimal128Array {
    Decimal128Array::from_iter_values(values)
        .with_precision_and_scale(15, 2)
        .unwrap()
}

/// Lines with ship dates, prices (100.00 to 10000.00), discounts (0.00 to
/// 0.10) and quantities (1.00 to 50.00): 2 + 4 + 1 + 2 bytes stored.
fn batches() -> Vec<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ship", DataType::Date32, false),
        Field::new("price", DataType::Decimal128(15, 2), false),
        Field::new("disc", DataType::Decimal128(15, 2), false),
        Field::new("qty", DataType::Decimal128(15, 2), false),
    ]));
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..BATCHES)
        .map(|_| {
            let rows: Vec<[u64; 4]> = (0..BATCH_ROWS)
                .map(|_| [next(), next(), next(), next()])
                .collect();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Date32Array::from_iter_values(
                        rows.iter().map(|r| FIRST_DAY + (r[0] % 2557) as i32),
                    )),
                    Arc::new(decimal(
                        rows.iter().map(|r| 10_000 + (r[1] % 990_001) as i128),
                    )),
                    Arc::new(decimal(rows.iter().map(|r| (r[2] % 11) as i128))),
                    Arc::new(decimal(
                        rows.iter().map(|r| 100 * (1 + (r[3] % 50) as i128)),
                    )),
                ],
            )
            .unwrap()
        })
        .collect()
}

fn query(year: u32, disc: &str, qty: u32) -> String {
    format!(
        "SELECT sum(price * disc) AS revenue, count(*) FROM line \
         WHERE ship >= date '{year}-01-01' AND ship < date '{year}-01-01' + interval '1' year \
         AND disc BETWEEN {disc} - 0.01 AND {disc} + 0.01 AND qty < {qty}"
    )
}

fn register_line(ctx: &SessionContext, batches: &[RecordBatch]) {
    let table = MemTable::try_new(batches[0].schema(), vec![batches.to_vec()]).unwrap();
    ctx.register_table("line", Arc::new(table)).unwrap();
}

async fn rows(ctx: &SessionContext, sql: &str) -> (String, Vec<String>) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let shown = displayable(plan.as_ref()).indent(false).to_string();
    let batches = collect(plan, ctx.task_ctx()).await.unwrap();
    let options = FormatOptions::default().with_null("NULL");
    let mut out = Vec::new();
    for batch in &batches {
        let columns: Vec<_> = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap())
            .collect();
        for row in 0..batch.num_rows() {
            out.push(
                columns
                    .iter()
                    .map(|c| c.value(row).to_string())
                    .collect::<Vec<_>>()
                    .join("|"),
            );
        }
    }
    (shown, out)
}

/// Runs the base query, then two changed literals, each twice, against
/// DataFusion; returns the cache hits of each changed literal's first run.
async fn exercise(executor: &Executor, partitions: usize, capacity: u64) -> Vec<u64> {
    let batches = batches();
    let reference =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(partitions));
    register_line(&reference, &batches);
    let cache = InputCache::new(capacity);
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features()
                .with_config(SessionConfig::new().with_target_partitions(partitions)),
            AdapterOptions::throughput_with_resources(executor.clone(), SharedResources::default())
                // On the device, whichever side is faster at this size.
                .with_cost_model(None)
                .with_min_device_rows(0)
                .with_aggregate_request_rows(REQUEST_ROWS)
                .with_input_cache(cache.clone()),
        )
        .build(),
    );
    register_line(&ctx, &batches);
    let mut first_hits = Vec::new();
    for (i, sql) in [
        query(1994, "0.06", 24),
        query(1996, "0.03", 25),
        query(1993, "0.05", 30),
    ]
    .iter()
    .enumerate()
    {
        let (_, expected) = rows(&reference, sql).await;
        assert_ne!(expected, ["0|0"], "{sql}");
        for run in 0..2 {
            let before = cache.stats().hits;
            let (plan, actual) = rows(&ctx, sql).await;
            assert!(plan.contains("CubeAggregateExec"), "{plan}");
            assert_eq!(actual, expected, "{sql} run {run}");
            if i > 0 && run == 0 {
                first_hits.push(cache.stats().hits - before);
            }
        }
    }
    first_hits
}

async fn cases(executor: Executor) {
    let requests = (BATCHES * BATCH_ROWS / REQUEST_ROWS) as u64;
    let row_bytes = (2 + 4 + 1 + 2) as u64;
    let whole = (BATCHES * BATCH_ROWS) as u64 * row_bytes;
    for partitions in [1, 4] {
        // The cache holds all but one request of whole columns: one changed
        // literal uploads less that way than its one year of seven
        // prefiltered, so the columns stay resident and later literals hit.
        let hits = exercise(&executor, partitions, whole - whole / requests / 2).await;
        assert_eq!(
            hits,
            [requests - 1, requests - 1],
            "{partitions} partitions"
        );
        // A cache of a fifth of the columns: each literal uploads its
        // prefiltered year, which no other literal can reuse.
        let hits = exercise(&executor, partitions, whole / 5).await;
        assert_eq!(hits, [0, 0], "{partitions} partitions");
    }
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cpu_global_aggregate_keeps_whole_narrow_columns() {
    cases(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metal_global_aggregate_keeps_whole_narrow_columns() {
    cases(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await;
}
