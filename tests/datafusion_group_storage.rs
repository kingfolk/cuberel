//! GROUP BY inputs stored as U8 / U16 (gpudb roadmap 8b) against DataFusion
//! alone. Each column's snapshot range picks a storage edge case: a base of
//! zero or not, spans of exactly 255 / 65535 / 65536, negative and NULL
//! values, decimals, dates and dictionary codes.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor, InputValidityMode,
    datafusion::{AdapterOptions, CubeGroupAggregateExec, Placement, register},
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const ROWS: usize = 40_000;
const PER_BATCH: usize = 3_001;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        // Days 8000..=10500: U16 with base 8000; NULLs.
        Field::new("d", DataType::Date32, true),
        // Unscaled 100..=5000: U16 without a base.
        Field::new("q", DataType::Decimal128(15, 2), false),
        // Unscaled -100..=100: U8 with base -100.
        Field::new("s", DataType::Decimal128(15, 2), false),
        // 0..=255: U8 without a base (both ends present).
        Field::new("t", DataType::Int32, false),
        // 300..=555: span 255, U8 with base 300.
        Field::new("u", DataType::Int32, true),
        // -40000..=25535: span 65535, U16 with a negative base.
        Field::new("v", DataType::Int64, false),
        // 0..=65536: span 65536 stays a plain I32 payload.
        Field::new("w", DataType::Int32, false),
        // 3 strings: U8 dictionary codes; 300 strings: U16 codes.
        Field::new("f", DataType::Utf8, false),
        Field::new("g", DataType::Utf8, true),
    ]))
}

fn batches() -> Vec<RecordBatch> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = Vec::new();
    let mut start = 0;
    while start < ROWS {
        let n = PER_BATCH.min(ROWS - start);
        let mut d = Vec::with_capacity(n);
        let mut q = Vec::with_capacity(n);
        let mut s = Vec::with_capacity(n);
        let mut t = Vec::with_capacity(n);
        let mut u = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        let mut f = Vec::with_capacity(n);
        let mut g = Vec::with_capacity(n);
        for row in start..start + n {
            let r = next();
            // The first rows pin every range end.
            let pick = |lo: i64, hi: i64, r: u64| match row {
                0 => lo,
                1 => hi,
                _ => lo + (r % (hi - lo + 1) as u64) as i64,
            };
            d.push((r % 17 != 3 || row < 2).then(|| pick(8000, 10500, r >> 3) as i32));
            q.push(i128::from(pick(100, 5000, r >> 7)));
            s.push(i128::from(pick(-100, 100, r >> 11)));
            t.push(pick(0, 255, r >> 13) as i32);
            u.push((r % 13 != 5 || row < 2).then(|| pick(300, 555, r >> 17) as i32));
            v.push(pick(-40_000, 25_535, r >> 19));
            w.push(pick(0, 65_536, r >> 23) as i32);
            f.push(["A", "N", "R"][pick(0, 2, r >> 29) as usize].to_string());
            g.push((r % 11 != 7).then(|| format!("g{:03}", pick(0, 299, r >> 31))));
        }
        out.push(
            RecordBatch::try_new(
                schema(),
                vec![
                    Arc::new(Date32Array::from(d)),
                    Arc::new(
                        Decimal128Array::from(q)
                            .with_precision_and_scale(15, 2)
                            .unwrap(),
                    ),
                    Arc::new(
                        Decimal128Array::from(s)
                            .with_precision_and_scale(15, 2)
                            .unwrap(),
                    ),
                    Arc::new(Int32Array::from(t)),
                    Arc::new(Int32Array::from(u)),
                    Arc::new(Int64Array::from(v)),
                    Arc::new(Int32Array::from(w)),
                    Arc::new(StringArray::from(f)),
                    Arc::new(StringArray::from(g)),
                ],
            )
            .unwrap(),
        );
        start += n;
    }
    out
}

fn context(executor: Option<&Executor>) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(1);
    let ctx = match executor {
        Some(executor) => SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                // Compact validity: an all-valid column uploads no plane.
                AdapterOptions::with_executor(
                    executor
                        .clone()
                        .with_input_validity_mode(InputValidityMode::Compact),
                )
                .with_group_aggregate_placement(Placement::Device),
            )
            .build(),
        ),
        None => SessionContext::new_with_config(config),
    };
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(schema(), vec![batches()]).unwrap()),
    )
    .unwrap();
    ctx
}

fn find(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
    if plan.is::<CubeGroupAggregateExec>() {
        return Some(plan.clone());
    }
    plan.children().into_iter().find_map(find)
}

fn metric(plan: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
    plan.metrics().map_or(0, |metrics| {
        metrics
            .iter()
            .filter(|m| m.value().name() == name)
            .map(|m| m.value().as_usize())
            .sum()
    })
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

/// Same rows as DataFusion alone; returns the device GROUP BY node.
async fn check(executor: &Executor, sql: &str) -> Arc<dyn ExecutionPlan> {
    let (_, expected) = run(&context(None), sql).await;
    let (plan, actual) = run(&context(Some(executor)), sql).await;
    assert_eq!(actual, expected, "{sql}");
    find(&plan).unwrap_or_else(|| {
        panic!(
            "no device GROUP BY: {}",
            displayable(plan.as_ref()).indent(true)
        )
    })
}

async fn stored(executor: Executor) {
    // Every stored column as a key, an argument and a filter operand.
    for sql in [
        "SELECT f, count(*) AS n, sum(q) AS sq, sum(s) AS ss, min(s) AS lo, max(s) AS hi, \
         sum(t) AS st, min(t) AS tlo, max(t) AS thi, sum(u) AS su, count(u) AS cu, \
         min(u) AS ulo, max(u) AS uhi, sum(v) AS sv, min(v) AS vlo, max(v) AS vhi, \
         sum(w) AS sw, min(d) AS dlo, max(d) AS dhi, count(d) AS cd \
         FROM t GROUP BY f ORDER BY f",
        "SELECT f, sum(q * (1 - s)) AS disc, sum(q * (1 - s) * (1 + s)) AS charge, \
         avg(q) AS aq, avg(s) AS a_s FROM t \
         WHERE d <= DATE '1997-06-01' GROUP BY f ORDER BY f",
        "SELECT g, count(*) AS n, sum(v) AS sv, max(u) AS mu FROM t GROUP BY g ORDER BY g",
        "SELECT t, count(*) AS n, sum(q) AS sq FROM t GROUP BY t ORDER BY t",
        "SELECT u, count(*) AS n, min(v) AS mv FROM t WHERE v < 0 GROUP BY u ORDER BY u",
        "SELECT d, count(*) AS n FROM t WHERE u > 400 GROUP BY d ORDER BY d",
        "SELECT f, sum(v + t) AS a, sum(u - t) AS b FROM t WHERE w > 1000 AND s >= 0 \
         GROUP BY f ORDER BY f",
    ] {
        check(&executor, sql).await;
    }
    // Bytes: `t` (U8) and `q` (U16, a decimal that would otherwise be eight
    // bytes, or four narrowed) are three bytes per row, with no validity.
    let exec = check(
        &executor,
        "SELECT t, count(*) AS n, sum(q) AS sq FROM t GROUP BY t ORDER BY t",
    )
    .await;
    assert_eq!(metric(&exec, "observed_upload_bytes"), ROWS * 3);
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
backends!(stored);
