#![cfg(all(
    feature = "datafusion",
    any(feature = "cpu", all(feature = "metal", target_os = "macos"))
))]

//! Batches at or above the parallel-encode threshold (131_072 rows) must give
//! the same results and profiling byte counts as the serial path. Expected
//! values are computed directly from the generated vectors.

use arrow_array::{Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    AggregateReadbackMode, AggregateReductionMode, Executor, InputUploadMode, InputValidityMode,
    datafusion::{AdapterOptions, AggregateCompletionMode, ProfilingMode, register},
};
use datafusion::{
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const ROWS: usize = 300_000;
const BATCH: usize = 131_072;
const THRESHOLD: i32 = 500;

fn generate() -> (Vec<i32>, Vec<Option<i32>>, Vec<Option<i32>>) {
    let id: Vec<i32> = (0..ROWS as i32).collect();
    // Row 0 is filtered out; its values make both ranges too wide for
    // narrow storage, so x and y reach the device as 4-byte values.
    let x = (0..ROWS as i32)
        .map(|i| {
            (i % 5 != 1).then_some(if i == 0 {
                1 << 20
            } else {
                i.wrapping_mul(7919) % 1000
            })
        })
        .collect();
    let y = (0..ROWS as i32)
        .map(|i| {
            (i % 5 != 3).then_some(if i == 0 {
                1 << 20
            } else {
                (i * 31) % 10_007 - 5_000
            })
        })
        .collect();
    (id, x, y)
}

fn table(id: &[i32], x: &[Option<i32>], y: &[Option<i32>]) -> RecordBatch {
    // Three padding rows then slice, to force nonzero value and bitmap offsets.
    let pad = |v: &[Option<i32>]| {
        let mut p = vec![Some(-1), None, Some(-2)];
        p.extend_from_slice(v);
        Int32Array::from(p).slice(3, v.len())
    };
    let mut ids = vec![-7, -8, -9];
    ids.extend_from_slice(id);
    let ids = Int32Array::from(ids).slice(3, id.len());
    let nullable = |name| Field::new(name, DataType::Int32, true);
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            nullable("x"),
            nullable("y"),
        ])),
        vec![Arc::new(ids), Arc::new(pad(x)), Arc::new(pad(y))],
    )
    .unwrap()
}

fn find_cube(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    if plan.name().contains("Cube") {
        return plan.clone();
    }
    plan.children()
        .into_iter()
        .find_map(|c| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| find_cube(c))).ok())
        .unwrap_or_else(|| {
            panic!(
                "missing Cube node: {}",
                displayable(plan.as_ref()).indent(true)
            )
        })
}

fn metric(plan: &Arc<dyn ExecutionPlan>, name: &str) -> Option<usize> {
    let values: Vec<_> = plan
        .metrics()?
        .iter()
        .filter(|m| m.value().name() == name)
        .map(|m| m.value().as_usize())
        .collect();
    (!values.is_empty()).then(|| values.into_iter().sum())
}

async fn exercise(executor: Executor) {
    let (id, x, y) = generate();
    let kept: Vec<Option<i32>> = x
        .iter()
        .zip(&y)
        .filter(|(x, _)| x.is_some_and(|x| x < THRESHOLD))
        .map(|(_, y)| *y)
        .collect();
    let valid: Vec<i32> = kept.iter().flatten().copied().collect();
    let expected = (
        valid.iter().map(|&v| i64::from(v)).sum::<i64>(),
        kept.len() as i64,
        valid.len() as i64,
        *valid.iter().min().unwrap(),
        *valid.iter().max().unwrap(),
    );
    assert!(valid.len() < kept.len() && kept.len() < ROWS);

    let executor = executor
        .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow)
        .with_aggregate_readback_mode(AggregateReadbackMode::Batched)
        .with_input_upload_mode(InputUploadMode::Batched)
        .with_input_validity_mode(InputValidityMode::Compact);
    let options = AdapterOptions::with_executor(executor)
        .with_aggregate_completion_mode(AggregateCompletionMode::Windowed)
        .with_profiling_mode(ProfilingMode::Host);
    let state = register(
        SessionStateBuilder::new_with_default_features().with_config(
            SessionConfig::new()
                .with_target_partitions(1)
                .with_batch_size(BATCH),
        ),
        options,
    )
    .build();
    let ctx = SessionContext::new_with_state(state);
    ctx.register_batch("t", table(&id, &x, &y)).unwrap();
    let sql =
        format!("SELECT sum(y), count(*), count(y), min(y), max(y) FROM t WHERE x < {THRESHOLD}");
    let plan = ctx
        .sql(&sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let node = find_cube(&plan);
    let out = collect(plan, ctx.task_ctx()).await.unwrap();
    assert_eq!(out.len(), 1);
    let col = |i: usize| out[0].column(i).clone();
    let i64v = |i: usize| {
        let c = col(i);
        let a = c.as_any().downcast_ref::<Int64Array>().unwrap();
        assert!(a.is_valid(0));
        a.value(0)
    };
    let i32v = |i: usize| {
        let c = col(i);
        let a = c.as_any().downcast_ref::<Int32Array>().unwrap();
        assert!(a.is_valid(0));
        a.value(0)
    };
    assert_eq!(
        (i64v(0), i64v(1), i64v(2), i32v(3), i32v(4)),
        expected,
        "{}",
        displayable(node.as_ref()).indent(true)
    );

    // Only x and y are uploaded (id is unreferenced); every input row of every
    // batch (131_072 + 131_072 + 37_856) is encoded as 4-byte values before the
    // device filter runs, so the total is independent of batching.
    assert_eq!(
        metric(&node, "profile_value_encode_bytes"),
        Some(ROWS * 4 * 2)
    );
    assert!(metric(&node, "profile_value_encode_ns").unwrap() > 0);
    assert!(metric(&node, "profile_validity_encode_bytes").unwrap() > 0);
}

#[cfg(feature = "cpu")]
#[tokio::test]
async fn cpu_parallel_input_encoding_matches_oracle_and_profile_bytes() {
    exercise(Executor::with_cube_size(cubecl::Device::cpu().unwrap().client(), 8).unwrap()).await;
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[tokio::test]
async fn metal_parallel_input_encoding_matches_oracle_and_profile_bytes() {
    exercise(
        Executor::with_cube_size(
            cubecl::Device::metal(Default::default()).unwrap().client(),
            64,
        )
        .unwrap(),
    )
    .await;
}
