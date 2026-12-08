//! Real query-local host timelines. Separate-process On/Off runs use one binary.
#[path = "support/sql_acceptance.rs"]
#[allow(dead_code)]
mod support;
#[cfg(any(feature = "cpu", feature = "metal"))]
use cuberel::{AggregateReadbackMode, InputUploadMode, InputValidityMode};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, CubeAggregateExec, SharedLimits, SharedResources, register},
    trace::QueryTrace,
};
use datafusion::{
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use serde_json::json;
use std::{fs::OpenOptions, io::Write, path::PathBuf, sync::Arc, time::Instant};
use support::{Case, Fixture, Workload, compare};

fn has_aggregate(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<CubeAggregateExec>() || plan.children().into_iter().any(has_aggregate)
}
macro_rules! span {
    ($context:expr, $name:expr) => {
        $context
            .as_ref()
            .map(|c| c.span_with_source($name, cuberel::trace_source!()))
    };
}
#[cfg(any(feature = "cpu", feature = "metal"))]
fn executor(backend: &str) -> support::Result<Executor> {
    let device = match backend {
        #[cfg(feature = "cpu")]
        "cpu" => cubecl::Device::cpu()?,
        #[cfg(feature = "metal")]
        "metal" => cubecl::Device::metal(Default::default())?,
        _ => return Err("requested runtime not enabled; no substitution".into()),
    };
    Ok(
        Executor::with_cube_size(device.client(), if backend == "cpu" { 8 } else { 64 })?
            .with_aggregate_readback_mode(AggregateReadbackMode::Batched)
            .with_input_upload_mode(InputUploadMode::Batched)
            .with_input_validity_mode(InputValidityMode::Compact),
    )
}
#[cfg(not(any(feature = "cpu", feature = "metal")))]
fn executor(_backend: &str) -> support::Result<Executor> {
    Err("Enable cpu or metal; no runtime substitution".into())
}

#[tokio::main]
async fn main() -> support::Result<()> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    // `--preset throughput` uses `AdapterOptions::throughput_with_resources` with the
    // F7 caps (256 MiB host / 64 MiB device) instead of the default modes and limits.
    let preset = match args.iter().position(|a| a == "--preset") {
        Some(i) if args.get(i + 1).map(String::as_str) == Some("throughput") => {
            args.drain(i..i + 2);
            true
        }
        Some(_) => return Err("--preset must be throughput".into()),
        None => false,
    };
    if args.len() < 3 || args.len() > 7 {
        return Err(
            "usage: query_timeline cpu|metal on|off OUTPUT.json [ROWS WARM PARTITIONS BATCH_ROWS] [--preset throughput]"
                .into(),
        );
    }
    let backend = &args[0];
    let enabled = match args[1].as_str() {
        "on" => true,
        "off" => false,
        _ => return Err("mode must be on|off".into()),
    };
    let output = PathBuf::from(&args[2]);
    let thread_cpu = std::env::var_os("CUBEREL_TRACE_THREAD_CPU").is_some_and(|v| v == "1");
    if output.exists() {
        return Err("output exists; refusing to overwrite".into());
    }
    let parse = |index: usize, default: usize| -> support::Result<usize> {
        Ok(args
            .get(index)
            .map(|s| s.parse())
            .transpose()?
            .unwrap_or(default))
    };
    let rows = parse(3, 1_048_576)?;
    let warm = parse(4, 10)?;
    let partitions = parse(5, 1)?;
    let batch = parse(6, 262_144)?;
    if warm == 0 || warm > 100 || batch == 0 || partitions != 1 {
        return Err(
            "warm must be 1..100, batch positive; this aggregate fixture requires one partition"
                .into(),
        );
    }
    let executor = executor(backend)?;
    let fixture = Fixture::new(Case {
        rows,
        pass: 50,
        nulls: 20,
        batches: 1,
        partitions,
    })?;
    let expected = fixture.expected(Workload::Aggregate)?;
    let sql = Workload::Aggregate.sql(50);
    let mut samples = vec![];
    let mut work_reference = None;
    for sample in 0..=warm {
        // CUBEREL_TRACE_THREAD_CPU=1 adds per-span thread CPU time (opt-in: extra clock reads).
        let trace = enabled.then(|| {
            if thread_cpu {
                QueryTrace::with_thread_cpu_time(20_000)
            } else {
                QueryTrace::new(20_000)
            }
        });
        let resources = if preset {
            SharedResources::new(SharedLimits {
                max_host_bytes: 256 * 1024 * 1024,
                max_device_bytes: 64 * 1024 * 1024,
                ..SharedLimits::default()
            })
        } else {
            SharedResources::default()
        };
        let before = executor.stats();
        let uploads_before = executor.upload_buffers();
        let reads_before = executor.readback_buffers();
        // Fixture/oracle/runtime initialization and trace allocation are excluded.
        let start = Instant::now();
        let root = trace.as_ref().map(|t| {
            t.context()
                .span_with_source("完整查询：准备＋执行", cuberel::trace_source!())
        });
        let root_context = root.as_ref().map(|s| s.context());
        let prepare = span!(&root_context, "准备");
        let prepare_context = prepare.as_ref().map(|s| s.context());
        let session = span!(&prepare_context, "Session 与数据源注册");
        let config = SessionConfig::new()
            .with_target_partitions(partitions)
            .with_batch_size(batch);
        let ctx = SessionContext::new_with_config(config.clone());
        fixture.register(&ctx)?;
        drop(session);
        let sql_span = span!(&prepare_context, "SQL 与逻辑计划");
        let dataframe = ctx.sql(&sql).await?;
        drop(sql_span);
        let physical = span!(&prepare_context, "物理计划与优化");
        let mut plan = dataframe.create_physical_plan().await?;
        drop(physical);
        drop(prepare);
        let execute = span!(&root_context, "执行");
        let execute_context = execute.as_ref().map(|s| s.context());
        // Placement is deliberately inside execution setup because the execution
        // parent starts after CPU planning; this interval is measured, not shifted.
        let placement = span!(&execute_context, "设备计划放置与 lowering");
        let mut options = if preset {
            AdapterOptions::throughput_with_resources(executor.clone(), resources.clone())
        } else {
            AdapterOptions::with_resources(executor.clone(), resources.clone())
        };
        if let Some(context) = &execute_context {
            options = options.with_trace_context(context.clone());
        }
        let state = register(
            SessionStateBuilder::new_with_default_features().with_config(config),
            options,
        )
        .build();
        for rule in state
            .physical_optimizers()
            .iter()
            .filter(|r| r.name() == "cuberel" || r.name() == "sanity_check")
        {
            plan = rule.optimize(plan, state.config_options())?;
        }
        drop(placement);
        let out = collect(plan.clone(), ctx.task_ctx()).await?;
        drop(execute);
        drop(root);
        let wall_ns = u64::try_from(start.elapsed().as_nanos())?;
        if let Some(t) = &trace {
            t.seal();
        }
        // Verification, statistics and JSON conversion are outside query timers.
        if sample == 0 {
            eprintln!("{}", displayable(plan.as_ref()).indent(true));
        }
        assert!(has_aggregate(&plan), "device aggregate placement required");
        compare(&plan.schema(), &out, &expected, false)?;
        let now = executor.stats();
        let work = json!({"upload_calls":now.upload_calls-before.upload_calls,"upload_bytes":now.upload_bytes-before.upload_bytes,
            "upload_buffers":executor.upload_buffers()-uploads_before,"readback_calls":now.readback_calls-before.readback_calls,
            "readback_bytes":now.readback_bytes-before.readback_bytes,"readback_buffers":executor.readback_buffers()-reads_before,
            "launches":now.kernel_launches-before.kernel_launches,"count_reads":now.count_readbacks-before.count_readbacks,
            "allocation_calls":now.allocation_calls-before.allocation_calls,"allocation_bytes":now.allocation_bytes-before.allocation_bytes});
        if let Some(reference) = &work_reference {
            assert_eq!(&work, reference, "query work changed");
        } else {
            work_reference = Some(work.clone());
        }
        drop(out);
        let used = resources.snapshot();
        assert_eq!(used.active_requests, 0);
        assert_eq!(used.host_bytes, 0);
        assert_eq!(used.device_bytes, 0);
        let data = trace.as_ref().map(QueryTrace::snapshot);
        if let Some(t) = &data {
            assert_eq!(t["dropped"], 0);
            assert_eq!(t["open_spans"], 0);
            assert_eq!(t["containment_violations"], 0);
        }
        samples.push(json!({"id":format!("{}-{}-{sample}",backend,args[1]),"phase":if sample==0 {"first"} else {"warm"},"mode":args[1],"wall_ns":wall_ns,"trace":data,"work":work,"result":"typed host oracle matched; resources drained"}));
    }
    let data = json!({"format":"cuberel-timeline-v1","metadata":{"backend":backend,"sql":sql,"rows":rows,"source_batch_rows":batch,"partitions":partitions,"null_percent":20,"pass_percent":50,"profiling":"Off (timeline independently enabled)","preset":if preset {"throughput"} else {"none"},"input_validity":"Compact","upload":"Batched","readback":"Batched","clock":"one process-local Instant, nanoseconds since query capture creation","gpu_kernel_timing":"unavailable","thread_cpu_time":if thread_cpu {"per thread-bound span (CLOCK_THREAD_CPUTIME_ID)"} else {"not captured"},"first_semantics":"first query in fresh process; driver/disk caches not cleared","timed_boundary":"session/SQL/CPU plan preparation + device placement/lowering + completed collect/merge/Arrow output; excludes runtime/fixture/oracle construction, checks and serialization"},"samples":samples});
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    serde_json::to_writer_pretty(&mut file, &data)?;
    file.write_all(b"\n")?;
    Ok(())
}
