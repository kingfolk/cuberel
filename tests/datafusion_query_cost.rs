#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int32Array, Int64Array, RecordBatch};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, CubeExec, Placement, QueryCostModel, placement_report, register},
};
use datafusion::{
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;
fn count(p: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(p.is::<CubeExec>()) + p.children().into_iter().map(count).sum::<usize>()
}
async fn exercise(executor: Executor) {
    let cpu = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    let model = QueryCostModel::new(8);
    let options =
        AdapterOptions::with_executor(executor.clone()).with_query_cost_model(model.clone());
    let device = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features()
                .with_config(SessionConfig::new().with_target_partitions(1)),
            options.clone(),
        )
        .build(),
    );
    let batch = RecordBatch::try_from_iter([
        (
            "k",
            Arc::new(Int64Array::from(vec![7, 8, 9])) as arrow_array::ArrayRef,
        ),
        ("x", Arc::new(Int32Array::from(vec![1, 3, 4]))),
    ])
    .unwrap();
    let table = Arc::new(MemTable::try_new(batch.schema(), vec![vec![batch.clone()]]).unwrap());
    cpu.register_table("t", table.clone()).unwrap();
    device.register_table("t", table).unwrap();
    let sql = "SELECT k FROM t WHERE x > 2";
    let original = cpu
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert!(!model.record(&original, &[0], &[1]));
    assert!(!model.record(&original, &[1], &[]));
    let before = device
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(count(&before), 1);
    assert!(model.record(&original, &[10, 11, 12], &[50, 51, 52]));
    assert_eq!(model.choice(&original).unwrap().cpu_ns, 11);
    use cuberel::datafusion::QueryCostPhase;
    let first = model.for_phase(QueryCostPhase::First);
    let cached = model.for_phase(QueryCostPhase::Cached);
    assert!(first.choice(&original).is_none() && cached.choice(&original).is_none());
    assert!(first.record(&original, &[12], &[80]));
    assert!(cached.record(&original, &[12, 15, 20], &[5, 6, 8]));
    assert_eq!(first.choice(&original).unwrap().placement, Placement::Cpu);
    assert_eq!(
        cached.choice(&original).unwrap().placement,
        Placement::Device
    );
    assert_eq!(model.choice(&original).unwrap().cpu_ns, 11);
    // A cold adapter costs 30 more, then saves 10 on every steady call.
    // Four calls tie. Cached timings must not substitute for steady timings.
    let measured_runs = QueryCostModel::new(4);
    let runs = |n| measured_runs.for_executions(std::num::NonZeroU32::new(n).unwrap());
    let initial = measured_runs.for_phase(QueryCostPhase::First);
    assert!(initial.record(&original, &[20], &[50]));
    assert!(
        measured_runs
            .for_phase(QueryCostPhase::Cached)
            .record(&original, &[50], &[1])
    );
    assert_eq!(runs(1).choice(&original).unwrap().placement, Placement::Cpu);
    assert!(runs(2).choice(&original).is_none());
    assert!(!runs(4).record(&original, &[1], &[2]));
    assert!(measured_runs.record(&original, &[15], &[5]));
    for (n, expected, cpu_ns, adapter_ns) in
        [(4, Placement::Cpu, 65, 65), (5, Placement::Device, 80, 70)]
    {
        let view = runs(n);
        let config =
            AdapterOptions::with_executor(executor.clone()).with_query_cost_model(view.clone());
        let ctx = SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features()
                    .with_config(SessionConfig::new().with_target_partitions(1)),
                config.clone(),
            )
            .build(),
        );
        ctx.register_batch("t", batch.clone()).unwrap();
        let plan = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let placed = view.applied_choice(&plan).unwrap();
        assert_eq!(
            (placed.placement, placed.cpu_ns, placed.adapter_ns),
            (expected, cpu_ns, adapter_ns)
        );
        assert_eq!(count(&plan), usize::from(expected == Placement::Device));
        if expected == Placement::Cpu {
            assert!(
                placement_report(plan.clone(), &config)
                    .unwrap()
                    .decisions
                    .iter()
                    .any(|d| d.reason.detail.contains("total over 4"))
            );
        }
        let rows = collect(plan, ctx.task_ctx()).await.unwrap();
        let got: Vec<_> = rows
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(got, [8, 9]);
    }
    assert!(measured_runs.record(&original, &[u64::MAX], &[1]));
    assert!(runs(2).choice(&original).is_none());
    assert!(runs(3).choice(&original).is_none());
    assert!(measured_runs.record(&original, &[15], &[5]));
    let bounded = QueryCostModel::new(1);
    assert!(bounded.record(&original, &[12], &[15]));
    assert!(
        bounded
            .for_phase(QueryCostPhase::First)
            .record(&original, &[1], &[2])
    );
    assert!(bounded.choice(&original).is_none());
    assert!(
        bounded
            .for_executions(std::num::NonZeroU32::new(2).unwrap())
            .choice(&original)
            .is_none()
    );
    let chosen = device
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(count(&chosen), 0);
    assert_eq!(
        model.applied_choice(&chosen).unwrap().placement,
        Placement::Cpu
    );
    assert!(model.applied_choice(&original).is_none());
    let report = placement_report(chosen.clone(), &options).unwrap();
    assert!(
        report
            .decisions
            .iter()
            .any(|d| d.reason.detail.contains("measured query costs"))
    );
    let actual = collect(chosen, device.task_ctx()).await.unwrap();
    let values: Vec<_> = actual
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(values, vec![8, 9]);
    assert!(model.record(&original, &[50, 51, 52], &[10, 11, 12]));
    assert_eq!(
        model.choice(&original).unwrap().placement,
        Placement::Device
    );
    assert_eq!(
        count(
            &device
                .sql(sql)
                .await
                .unwrap()
                .create_physical_plan()
                .await
                .unwrap()
        ),
        1
    );
    let measured = device
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(
        model.applied_choice(&measured).unwrap().placement,
        Placement::Device
    );
    // Capture before an executed join updates its runtime filter state.
    let joined_sql = "SELECT a.k FROM t a JOIN t b ON a.k=b.k WHERE b.x>2";
    let before_execution = cpu
        .sql(joined_sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let key = model.prepare(&before_execution).unwrap();
    let refs = Arc::strong_count(batch.column(0));
    drop(collect(before_execution, cpu.task_ctx()).await.unwrap());
    let refs_after_execution = Arc::strong_count(batch.column(0));
    assert!(model.record_key(&key, &[10, 11, 12], &[50, 51, 52]));
    assert_eq!(Arc::strong_count(batch.column(0)), refs_after_execution);
    let fresh = cpu
        .sql(joined_sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(model.choice(&fresh).unwrap().placement, Placement::Cpu);
    let chosen = device
        .sql(joined_sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(count(&chosen), 0);
    drop(collect(chosen.clone(), device.task_ctx()).await.unwrap());
    let report = placement_report(chosen, &options).unwrap();
    assert!(
        report
            .decisions
            .iter()
            .any(|d| d.reason.detail.contains("measured query costs"))
    );
    let _ = refs;
    // A different literal and a separately allocated but equal snapshot miss.
    let changed = cpu
        .sql("SELECT k FROM t WHERE x > 3")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert!(model.choice(&changed).is_none());
    assert!(runs(5).choice(&changed).is_none());
    let equal = RecordBatch::try_from_iter([
        (
            "k",
            Arc::new(Int64Array::from(vec![7, 8, 9])) as arrow_array::ArrayRef,
        ),
        ("x", Arc::new(Int32Array::from(vec![1, 3, 4]))),
    ])
    .unwrap();
    cpu.deregister_table("t").unwrap();
    cpu.register_table(
        "t",
        Arc::new(MemTable::try_new(equal.schema(), vec![vec![equal]]).unwrap()),
    )
    .unwrap();
    let other = cpu
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert!(model.choice(&other).is_none());
    assert!(runs(5).choice(&other).is_none());
}
#[cfg(feature = "cpu")]
#[tokio::test]
async fn cpu_measured_query_choice() {
    exercise(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test]
async fn metal_measured_query_choice() {
    exercise(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await
}
