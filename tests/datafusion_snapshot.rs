#![cfg(feature = "datafusion")]
use arrow_schema::{DataType, Field, Schema};
use cuberel::datafusion::{SnapshotMetadata, execution_snapshot};
use datafusion::physical_expr::{PhysicalExpr, expressions::Column};
use datafusion::physical_plan::{ExecutionPlan, empty::EmptyExec, projection::ProjectionExec};
use std::{sync::Arc, time::Duration};

fn metadata(result: &str) -> SnapshotMetadata<'_> {
    SnapshotMetadata {
        backend: "test",
        sql: "SELECT x FROM t",
        logical_plan: "Projection: t.x",
        original_plan: "original plan",
        result,
        query_wall: Duration::ZERO,
    }
}
#[test]
fn planning_export_is_bounded_and_refuses_overwriting() {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
    let mut plan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(schema));
    let snapshot = execution_snapshot(&plan, metadata("not executed")).unwrap();
    let value: serde_json::Value = serde_json::from_str(snapshot.json()).unwrap();
    assert_eq!(value["format"], "cuberel-execution-v1");
    assert_eq!(value["nodes"][0]["name"], "EmptyExec");
    assert_eq!(value["fragments"].as_array().unwrap().len(), 0);
    let folder = std::env::temp_dir().join(format!("cuberel-snapshot-{}", std::process::id()));
    std::fs::create_dir(&folder).unwrap();
    let path = folder.join("capture.json");
    snapshot.write_new(&path).unwrap();
    assert_eq!(
        snapshot.write_new(&path).unwrap_err().kind(),
        std::io::ErrorKind::AlreadyExists
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), snapshot.json());
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(folder).unwrap();
    let mut large_time = metadata("not executed");
    large_time.query_wall = Duration::from_nanos(1u64 << 53);
    assert!(execution_snapshot(&plan, large_time).is_err());
    let long_text = "x".repeat(2 * 1024 * 1024 + 1);
    assert!(execution_snapshot(&plan, metadata(&long_text)).is_err());
    for _ in 0..129 {
        plan = Arc::new(
            ProjectionExec::try_new(
                vec![(
                    Arc::new(Column::new("x", 0)) as Arc<dyn PhysicalExpr>,
                    "x".into(),
                )],
                plan,
            )
            .unwrap(),
        );
    }
    assert!(
        execution_snapshot(&plan, metadata("not executed"))
            .unwrap_err()
            .to_string()
            .contains("depth/node")
    );
}

#[cfg(any(feature = "cpu", all(feature = "metal", target_os = "macos")))]
mod runtime {
    use super::metadata;
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use cuberel::{
        Executor,
        datafusion::{AdapterOptions, SharedResources, execution_snapshot, register},
    };
    use datafusion::{
        common::ScalarValue,
        datasource::MemTable,
        execution::session_state::SessionStateBuilder,
        logical_expr::Operator,
        physical_expr::{
            PhysicalExpr,
            expressions::{BinaryExpr, Column, Literal},
        },
        physical_plan::{ExecutionPlan, collect, projection::ProjectionExec},
        prelude::{SessionConfig, SessionContext},
    };
    use std::{sync::Arc, time::Instant};
    async fn exercise(executor: Executor) {
        let resources = SharedResources::default();
        let options = AdapterOptions::with_resources(executor.clone(), resources.clone())
            .with_stage_graph_capture(8);
        let state = register(
            SessionStateBuilder::new_with_default_features()
                .with_config(SessionConfig::new().with_target_partitions(2)),
            options,
        )
        .build();
        let ctx = SessionContext::new_with_state(state);
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let make = |values| {
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(values))]).unwrap()
        };
        ctx.register_table(
            "t",
            Arc::new(
                MemTable::try_new(
                    schema.clone(),
                    vec![
                        vec![make(vec![Some(30), None])],
                        vec![make(vec![Some(40), Some(50)])],
                    ],
                )
                .unwrap(),
            ),
        )
        .unwrap();
        let plan = ctx
            .sql("SELECT x AS value FROM t WHERE x >= 30")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let before = executor.stats();
        let before_resources = resources.snapshot();
        let unexecuted = execution_snapshot(&plan, metadata("not executed")).unwrap();
        let raw: serde_json::Value = serde_json::from_str(unexecuted.json()).unwrap();
        assert!(
            raw["fragments"]
                .as_array()
                .unwrap()
                .iter()
                .all(|f| f["captures"].as_array().unwrap().is_empty())
        );
        assert_eq!(before, executor.stats());
        assert_eq!(before_resources, resources.snapshot());
        let result = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        assert_eq!(result.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
        drop(result);
        let before = executor.stats();
        let snapshot = execution_snapshot(&plan, metadata("success: three rows")).unwrap();
        assert_eq!(before, executor.stats());
        let raw: serde_json::Value = serde_json::from_str(snapshot.json()).unwrap();
        let fragments = raw["fragments"].as_array().unwrap();
        assert_eq!(fragments.len(), 1);
        let captures = fragments[0]["captures"].as_array().unwrap();
        assert_eq!(
            captures
                .iter()
                .map(|c| c["partition"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert!(
            captures
                .iter()
                .all(|c| c["requests"].as_array().unwrap().len() == 1)
        );

        // Explicit checked arithmetic fails after successful kernel submission.
        // Capture must preserve that submitted graph without asserting success.
        ctx.register_batch("overflow", make(vec![Some(i32::MAX)]))
            .unwrap();
        let source = ctx
            .sql("SELECT * FROM overflow")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let checked: Arc<dyn PhysicalExpr> = Arc::new(
            BinaryExpr::new(
                Arc::new(Column::new("x", 0)),
                Operator::Plus,
                Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
            )
            .with_fail_on_overflow(true),
        );
        let original: Arc<dyn ExecutionPlan> =
            Arc::new(ProjectionExec::try_new(vec![(checked, "value".into())], source).unwrap());
        let state = ctx.state();
        let rule = state
            .physical_optimizers()
            .iter()
            .find(|r| r.name() == "cuberel")
            .unwrap();
        let failing = rule.optimize(original, state.config_options()).unwrap();
        let start = Instant::now();
        let error = collect(failing.clone(), ctx.task_ctx()).await.unwrap_err();
        let summary = format!("failed: {error}");
        let mut context = metadata(&summary);
        context.query_wall = start.elapsed();
        let before = executor.stats();
        let failed = execution_snapshot(&failing, context).unwrap();
        assert_eq!(before, executor.stats());
        let raw: serde_json::Value = serde_json::from_str(failed.json()).unwrap();
        assert!(raw["result"].as_str().unwrap().starts_with("failed:"));
        assert_eq!(
            raw["fragments"][0]["captures"][0]["requests"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let live = resources.snapshot();
        assert_eq!(live.active_requests, 0);
        assert_eq!(live.active_streams, 0);
        assert_eq!(live.host_bytes, 0);
        assert_eq!(live.device_bytes, 0);
    }
    #[cfg(feature = "cpu")]
    #[tokio::test(flavor = "multi_thread")]
    async fn cpu_export_preserves_partitions_failures_and_work() {
        exercise(Executor::with_cube_size(cubecl::Device::cpu().unwrap().client(), 8).unwrap())
            .await;
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn metal_export_preserves_partitions_failures_and_work() {
        exercise(
            Executor::with_cube_size(
                cubecl::Device::metal(Default::default()).unwrap().client(),
                64,
            )
            .unwrap(),
        )
        .await;
    }
}
