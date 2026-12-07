#![cfg(feature = "datafusion")]
#[path = "../examples/support/sql_acceptance_limits.rs"]
mod limits;
#[path = "../examples/support/sql_acceptance.rs"]
mod support;
use cuberel::datafusion::{AdapterOptions, CubeAggregateExec, CubeExec, SharedResources, register};
use datafusion::{
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;
use support::{Case, Fixture, Workload, compare};

fn cases() -> Vec<Case> {
    // Pairwise coverage around both CPU/Metal tiles, exact empty/all-NULL semantics,
    // selection extremes, sliced buffers and single/multi-batch/partition plans.
    [0, 1, 7, 8, 9, 63, 64, 65, 257, 1024, 65, 65]
        .into_iter()
        .enumerate()
        .map(|(i, rows)| Case {
            rows,
            pass: [100, 0, 50, 1, 100, 50, 0, 100, 50, 1, 100, 100][i],
            nulls: [0, 20, 100, 0, 20, 0, 20, 20, 20, 0, 100, 0][i],
            batches: if i % 2 == 0 { 1 } else { 3 },
            partitions: if i % 3 == 0 { 2 } else { 1 },
        })
        .collect()
}
fn cubes(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<CubeExec>() || plan.is::<CubeAggregateExec>())
        + plan.children().into_iter().map(cubes).sum::<usize>()
}
fn has_global(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<CubeAggregateExec>() || plan.children().into_iter().any(has_global)
}
async fn exercise(executor: Option<cuberel::Executor>) {
    let executor =
        executor.map(|e| e.with_aggregate_readback_mode(cuberel::AggregateReadbackMode::Batched));
    let modes = if executor.is_some() {
        vec![
            cuberel::datafusion::AggregateCompletionMode::PerBatch,
            cuberel::datafusion::AggregateCompletionMode::Windowed,
        ]
    } else {
        vec![cuberel::datafusion::AggregateCompletionMode::PerBatch]
    };
    for completion in modes {
        for case in cases() {
            let f = Fixture::new(case).unwrap();
            for w in [Workload::Project, Workload::Aggregate, Workload::Mixed] {
                let resources = SharedResources::default();
                let options = executor
                    .as_ref()
                    .map(|e| AdapterOptions::with_resources(e.clone(), resources.clone()))
                    .unwrap_or_default()
                    .with_aggregate_completion_mode(completion);
                let config = SessionConfig::new().with_target_partitions(case.partitions);
                let ctx = SessionContext::new_with_state(
                    register(
                        SessionStateBuilder::new_with_default_features().with_config(config),
                        options,
                    )
                    .build(),
                );
                f.register(&ctx).unwrap();
                let sql = w.sql(case.pass);
                let plan = ctx
                    .sql(&sql)
                    .await
                    .unwrap()
                    .create_physical_plan()
                    .await
                    .unwrap();
                assert_eq!(
                    cubes(&plan) > 0,
                    executor.is_some(),
                    "{sql}: {}",
                    displayable(plan.as_ref()).indent(true)
                );
                if executor.is_some() && w == Workload::Aggregate {
                    assert!(
                        has_global(&plan),
                        "global aggregate must execute on the selected backend"
                    );
                }
                let out = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
                compare(
                    &plan.schema(),
                    &out,
                    &f.expected(w).unwrap(),
                    w == Workload::Project && case.partitions > 1,
                )
                .unwrap_or_else(|e| panic!("{case:?} {sql}: {e}"));
                drop(out);
                let s = resources.snapshot();
                assert_eq!(
                    (
                        s.active_requests,
                        s.active_streams,
                        s.host_bytes,
                        s.device_bytes
                    ),
                    (0, 0, 0, 0)
                );
                assert!(!s.poisoned);
            }
        }
    }
}
#[tokio::test]
async fn datafusion_cpu_acceptance_oracle() {
    exercise(None).await;
}
#[cfg(feature = "cpu")]
#[tokio::test]
async fn cubecl_cpu_acceptance() {
    exercise(Some(
        cuberel::Executor::with_cube_size(cubecl::Device::cpu().unwrap().client(), 8).unwrap(),
    ))
    .await;
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test]
async fn native_metal_acceptance() {
    exercise(Some(
        cuberel::Executor::with_cube_size(
            cubecl::Device::metal(Default::default()).unwrap().client(),
            64,
        )
        .unwrap(),
    ))
    .await;
}
#[test]
fn independent_expected_values_and_schema_rejections() {
    use arrow_array::{Int32Array, Int64Array, RecordBatch};
    assert_eq!(Workload::parse("project").unwrap(), Workload::Project);
    assert!(Workload::parse("invalid").is_err());
    let f = Fixture::new(Case {
        rows: 4,
        pass: 50,
        nulls: 0,
        batches: 1,
        partitions: 1,
    })
    .unwrap();
    let p = f.expected(Workload::Project).unwrap();
    assert_eq!(
        p.column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .as_ref(),
        &[0, 1, 3]
    );
    let a = f.expected(Workload::Aggregate).unwrap();
    assert_eq!(
        a.column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        -2876
    );
    assert_eq!(
        a.column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        3
    );
    let wrong = RecordBatch::try_new(
        a.schema(),
        vec![
            Arc::new(Int64Array::from(vec![None::<i64>])),
            a.column(1).clone(),
            a.column(2).clone(),
            a.column(3).clone(),
            a.column(4).clone(),
        ],
    )
    .unwrap();
    assert!(compare(&a.schema(), &[wrong], &a, false).is_err());
    assert!(compare(&p.schema(), std::slice::from_ref(&a), &a, false).is_err());
    assert!(
        Fixture::new(Case {
            rows: 1,
            pass: 101,
            nulls: 0,
            batches: 1,
            partitions: 1
        })
        .is_err()
    );
}

#[test]
fn measurement_budget_flags_are_explicit_and_checked() {
    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }
    let defaults = limits::shared_limits(&[]).unwrap();
    assert_eq!(defaults.max_host_bytes, 512 * 1024 * 1024);
    let limits = limits::shared_limits(&args(&[
        "--shared-device-bytes",
        "4096",
        "--shared-host-bytes",
        "8192",
    ]))
    .unwrap();
    assert_eq!(
        (limits.max_device_bytes, limits.max_host_bytes),
        (4096, 8192)
    );
    assert_eq!(limits.max_requests, defaults.max_requests);
    let slots = limits::shared_limits(&args(&["--shared-requests", "34"])).unwrap();
    assert_eq!(
        (slots.max_requests, slots.max_device_bytes),
        (34, defaults.max_device_bytes)
    );
    for invalid in [
        vec!["--shared-requests", "0"],
        vec!["--shared-requests", "1", "--shared-requests", "2"],
        vec!["--shared-host-bytes"],
        vec!["--shared-host-bytes", "0"],
        vec!["--shared-device-bytes", "-1"],
        vec!["--shared-host-bytes", "18446744073709551616"],
        vec!["--host-bytes", "1"],
        vec!["--shared-host-bytes", "1", "--shared-host-bytes", "2"],
    ] {
        assert!(
            limits::shared_limits(&args(&invalid)).is_err(),
            "{invalid:?}"
        );
    }
}

#[test]
fn measurement_profiling_flags_are_explicit_and_checked() {
    use cuberel::datafusion::ProfilingMode;
    let flags = |values: &[&str]| values.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(limits::profiling_mode(&[]).unwrap(), ProfilingMode::Off);
    for (name, expected) in [
        ("off", ProfilingMode::Off),
        ("host", ProfilingMode::Host),
        ("device", ProfilingMode::Device),
    ] {
        let args = flags(&["--shared-host-bytes", "8192", "--profiling", name]);
        assert_eq!(limits::profiling_mode(&args).unwrap(), expected);
        assert_eq!(limits::shared_limits(&args).unwrap().max_host_bytes, 8192);
    }
    for invalid in [
        vec!["--profiling"],
        vec!["--profiling", "gpu"],
        vec!["--profiling", "host", "--profiling", "device"],
    ] {
        assert!(limits::profiling_mode(&flags(&invalid)).is_err());
        assert!(limits::shared_limits(&flags(&invalid)).is_err());
    }
}

#[test]
fn input_upload_cli_modes_are_explicit_and_checked() {
    use cuberel::InputUploadMode;
    let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(
        limits::input_upload_mode(&[]).unwrap(),
        InputUploadMode::Separate
    );
    for (value, expected) in [
        ("separate", InputUploadMode::Separate),
        ("batched", InputUploadMode::Batched),
    ] {
        assert_eq!(
            limits::input_upload_mode(&args(&["--input-upload", value])).unwrap(),
            expected
        );
    }
    for values in [
        vec!["--input-upload"],
        vec!["--input-upload", "auto"],
        vec!["--input-upload", "batched", "--input-upload", "separate"],
    ] {
        assert!(limits::input_upload_mode(&args(&values)).is_err());
    }
}

#[test]
fn input_validity_cli_modes_are_explicit_and_checked() {
    use cuberel::InputValidityMode;
    let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(
        limits::input_validity_mode(&[]).unwrap(),
        InputValidityMode::Dense
    );
    for (value, expected) in [
        ("dense", InputValidityMode::Dense),
        ("compact", InputValidityMode::Compact),
    ] {
        assert_eq!(
            limits::input_validity_mode(&args(&["--input-validity", value])).unwrap(),
            expected
        );
    }
    for values in [
        vec!["--input-validity"],
        vec!["--input-validity", "auto"],
        vec!["--input-validity", "compact", "--input-validity", "dense"],
    ] {
        assert!(limits::input_validity_mode(&args(&values)).is_err());
    }
}

#[test]
fn aggregate_reduction_cli_modes_are_explicit_and_checked() {
    use cuberel::AggregateReductionMode;
    let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(
        limits::aggregate_reduction_mode(&[]).unwrap(),
        AggregateReductionMode::Pairwise
    );
    for (value, expected) in [
        ("pairwise", AggregateReductionMode::Pairwise),
        ("multirow", AggregateReductionMode::MultiRow),
    ] {
        assert_eq!(
            limits::aggregate_reduction_mode(&args(&["--aggregate-reduction", value])).unwrap(),
            expected
        );
    }
    for values in [
        vec!["--aggregate-reduction"],
        vec!["--aggregate-reduction", "auto"],
        vec![
            "--aggregate-reduction",
            "multirow",
            "--aggregate-reduction",
            "pairwise",
        ],
    ] {
        assert!(limits::aggregate_reduction_mode(&args(&values)).is_err());
    }
}

#[test]
fn aggregate_completion_cli_modes_are_explicit_and_checked() {
    use cuberel::datafusion::AggregateCompletionMode;
    let args = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert_eq!(
        limits::aggregate_completion_mode(&[]).unwrap(),
        AggregateCompletionMode::PerBatch
    );
    for (name, expected) in [
        ("per-batch", AggregateCompletionMode::PerBatch),
        ("windowed", AggregateCompletionMode::Windowed),
    ] {
        assert_eq!(
            limits::aggregate_completion_mode(&args(&["--aggregate-completion", name])).unwrap(),
            expected
        );
    }
    for flags in [
        vec!["--aggregate-completion"],
        vec!["--aggregate-completion", "auto"],
        vec![
            "--aggregate-completion",
            "windowed",
            "--aggregate-completion",
            "per-batch",
        ],
    ] {
        assert!(limits::aggregate_completion_mode(&args(&flags)).is_err());
    }
}

#[test]
fn aggregate_window_requests_cli_is_bounded_and_checked() {
    let args = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert_eq!(limits::aggregate_window_requests(&[]).unwrap(), None);
    for requests in [2, 8, cuberel::datafusion::MAX_WINDOW_REQUESTS] {
        let value = requests.to_string();
        assert_eq!(
            limits::aggregate_window_requests(&args(&["--aggregate-window-requests", &value]))
                .unwrap(),
            Some(requests)
        );
    }
    let over = (cuberel::datafusion::MAX_WINDOW_REQUESTS + 1).to_string();
    for flags in [
        vec!["--aggregate-window-requests"],
        vec!["--aggregate-window-requests", "1"],
        vec!["--aggregate-window-requests", over.as_str()],
        vec!["--aggregate-window-requests", "many"],
        vec![
            "--aggregate-window-requests",
            "4",
            "--aggregate-window-requests",
            "8",
        ],
    ] {
        assert!(limits::aggregate_window_requests(&args(&flags)).is_err());
    }
}
#[test]
fn row_fragments_cli_is_checked() {
    use cuberel::datafusion::Placement;
    let args = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert_eq!(limits::row_fragment_placement(&[]).unwrap(), None);
    for (name, expected) in [("device", Placement::Device), ("cpu", Placement::Cpu)] {
        assert_eq!(
            limits::row_fragment_placement(&args(&["--row-fragments", name])).unwrap(),
            Some(expected)
        );
    }
    for flags in [
        vec!["--row-fragments"],
        vec!["--row-fragments", "gpu"],
        vec!["--row-fragments", "cpu", "--row-fragments", "device"],
    ] {
        assert!(limits::row_fragment_placement(&args(&flags)).is_err());
    }
}
#[test]
fn min_device_rows_cli_is_checked() {
    let args = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert_eq!(limits::min_device_rows(&[]).unwrap(), None);
    for (value, expected) in [("0", 0), ("524288", 524_288)] {
        assert_eq!(
            limits::min_device_rows(&args(&["--min-device-rows", value])).unwrap(),
            Some(expected)
        );
    }
    for flags in [
        vec!["--min-device-rows"],
        vec!["--min-device-rows", "-1"],
        vec!["--min-device-rows", "many"],
        vec!["--min-device-rows", "1", "--min-device-rows", "2"],
    ] {
        assert!(limits::min_device_rows(&args(&flags)).is_err());
    }
}
#[test]
fn preset_cli_is_checked() {
    let args = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert!(!limits::throughput_preset(&[]).unwrap());
    assert!(limits::throughput_preset(&args(&["--preset", "throughput"])).unwrap());
    for flags in [
        vec!["--preset"],
        vec!["--preset", "fast"],
        vec!["--preset", "throughput", "--preset", "throughput"],
    ] {
        assert!(limits::throughput_preset(&args(&flags)).is_err());
    }
}
