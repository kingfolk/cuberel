#![cfg(feature = "datafusion")]
use arrow_array::{Int32Array, RecordBatch};
use cuberel::datafusion::{AdapterOptions, ProfiledQuery, QueryPool, register};
use datafusion::{
    execution::{runtime_env::RuntimeEnvBuilder, session_state::SessionStateBuilder},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

fn context(options: AdapterOptions) -> SessionContext {
    let builder = SessionStateBuilder::new_with_default_features()
        .with_config(SessionConfig::new().with_target_partitions(1));
    let ctx = SessionContext::new_with_state(register(builder, options).build());
    let batch = RecordBatch::try_from_iter([(
        "x",
        Arc::new(Int32Array::from(vec![Some(1), None, Some(3)])) as arrow_array::ArrayRef,
    )])
    .unwrap();
    ctx.register_batch("t", batch).unwrap();
    ctx
}

#[tokio::test]
async fn read_only_scoped_and_single_execution() {
    let ctx = context(AdapterOptions::planning_only());
    assert!(ProfiledQuery::plan(&ctx, "DROP TABLE t").await.is_err());
    assert!(
        ProfiledQuery::plan(&SessionContext::new(), "SELECT 1")
            .await
            .is_err()
    );
    let (first, second) = tokio::join!(
        ProfiledQuery::plan(&ctx, "SELECT x FROM t"),
        ProfiledQuery::plan(&ctx, "SELECT x FROM t WHERE x IS NOT NULL")
    );
    let first = first.unwrap().analyze().await.unwrap();
    let second = second.unwrap().analyze().await.unwrap();
    let a = first.profile.json();
    let b = second.profile.json();
    assert_eq!(a["output_rows"], 3);
    assert_eq!(b["output_rows"], 2);
    assert_ne!(a["trace"]["query_id"], b["trace"]["query_id"]);
    assert_eq!(a["nodes"][0]["reason"], "planning_only");
    assert!(a["shared_after"].is_null());
    assert_eq!(b["trace"]["sealed"], true);
    let path = std::env::temp_dir().join(format!(
        "cuberel-n1-{}-{}.json",
        std::process::id(),
        a["trace"]["query_id"]
    ));
    first.profile.write_new(&path).unwrap();
    assert_eq!(
        second.profile.write_new(&path).unwrap_err().kind(),
        std::io::ErrorKind::AlreadyExists
    );
    assert_eq!(
        &serde_json::from_slice::<serde_json::Value>(&std::fs::read(&path).unwrap()).unwrap(),
        a
    );
    std::fs::remove_file(path).unwrap();
}

#[cfg(any(feature = "cpu", feature = "metal"))]
async fn placement(executor: cuberel::Executor) {
    use cuberel::datafusion::{
        InputCache, JoinBuildCache, JoinResultCache, Placement, SharedLimits, SharedResources,
    };
    let base = AdapterOptions::with_executor(executor.clone())
        .with_join_placement(Placement::Device)
        .with_input_cache(InputCache::new(1024 * 1024))
        .with_join_build_cache(JoinBuildCache::new(1024 * 1024, 1024 * 1024, 8))
        .with_join_result_cache(JoinResultCache::new(1024 * 1024, 8));
    let ctx = context(base.clone());
    let sql = "SELECT x FROM t WHERE x > CAST(1 AS INT)";
    let before = executor.stats();
    let explain = ProfiledQuery::plan(&ctx, sql).await.unwrap().explain_gpu();
    assert_eq!(before, executor.stats());
    assert!(explain.json()["collect_ns"].is_null());
    assert_eq!(
        explain.json()["nodes"][0]["reason"],
        "accepted",
        "{explain}"
    );
    assert!(
        explain.json()["nodes"][0]["metrics"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    let actual = ProfiledQuery::plan(&ctx, sql)
        .await
        .unwrap()
        .analyze()
        .await
        .unwrap();
    let doc = actual.profile.json();
    assert_eq!(doc["output_rows"], 1);
    assert_eq!(doc["nodes"][0]["placement"], "device");
    assert_eq!(doc["nodes"][0]["reason"], "accepted");
    assert!(
        doc["nodes"][0]["metrics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["name"] == "observed_launches" && m["value"].as_u64().unwrap() > 0)
    );
    for cache in ["input", "build", "result"] {
        assert!(doc["shared_after"][cache]["hits"].is_number());
    }
    let policy = context(base.with_min_device_rows(100));
    let report = ProfiledQuery::plan(&policy, sql)
        .await
        .unwrap()
        .explain_gpu();
    assert_eq!(report.json()["nodes"][0]["reason"], "below_min_rows");
    let unsupported = ProfiledQuery::plan(&ctx, "SELECT MEDIAN(x) FROM t")
        .await
        .unwrap()
        .explain_gpu();
    assert!(
        unsupported.json()["decisions"]
            .as_object()
            .unwrap()
            .values()
            .any(|d| d["reason"] == "unsupported_aggregate"),
        "{unsupported}"
    );
    let room = SharedLimits {
        max_streams: 64,
        ..Default::default()
    };
    let (mut few_streams, mut little_host, mut little_device) = (room, room, room);
    few_streams.max_streams = 1;
    little_host.max_host_bytes = 1;
    little_device.max_device_bytes = 1;
    for (limits, key, reason) in [
        (few_streams, "streams", "stream_budget_exceeded"),
        (little_host, "host_bytes", "host_budget_exceeded"),
        (little_device, "device_bytes", "device_budget_exceeded"),
    ] {
        let limited_ctx = context(
            AdapterOptions::with_resources(executor.clone(), SharedResources::new(limits))
                .with_join_placement(Placement::Device),
        );
        let report = ProfiledQuery::plan(&limited_ctx, "SELECT a.x FROM t a JOIN t b ON a.x=b.x")
            .await
            .unwrap()
            .explain_gpu();
        let join = report.json()["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["name"] == "HashJoinExec")
            .unwrap_or_else(|| panic!("{report}"));
        assert_eq!(join["reason"], reason, "{report}");
        assert!(
            join["detail"]["required"][key].as_u64().unwrap()
                > join["detail"]["available"][key].as_u64().unwrap()
        );
    }
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_placement() {
    placement(cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_placement() {
    placement(
        cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client())
            .unwrap(),
    )
    .await;
}

#[tokio::test]
async fn profiles_show_the_plan_that_ran_under_a_memory_limit() {
    let pool = Arc::new(QueryPool::new(1 << 30));
    let env = RuntimeEnvBuilder::new().with_memory_pool(pool);
    let builder =
        SessionStateBuilder::new_with_default_features().with_runtime_env(env.build_arc().unwrap());
    let options = AdapterOptions::throughput_cpu();
    let ctx = SessionContext::new_with_state(register(builder, options).build());
    let query = ProfiledQuery::plan(&ctx, "SELECT 1 + x FROM (VALUES (1), (2)) t(x)");
    let analysis = query.await.unwrap().analyze().await.unwrap();
    let json = analysis.profile.json();
    assert_eq!(json["output_rows"], 2);
    assert_ne!(json["nodes"][0]["name"], "AdmissionExec");
    assert_eq!(json["nodes"][0]["reason"], "planning_only");
}
