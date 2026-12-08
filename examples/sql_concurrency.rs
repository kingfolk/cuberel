//! Concurrent identical global-aggregate queries in one fresh process (H3).
//!
//! Every sample spawns `streams` tasks at once. Each builds its own session,
//! plans and collects the query, as a server handling simultaneous requests.
//! On a device backend all streams share one throughput-preset adapter (one
//! executor and one `SharedResources`). stdout=CSV; stderr=one plan.
#[allow(dead_code)]
#[path = "support/sql_acceptance_limits.rs"]
mod limits;
#[allow(dead_code)]
#[path = "support/sql_acceptance.rs"]
mod support;
use cuberel::{
    ExecutionStats, Executor,
    datafusion::{
        AdapterOptions, CubeAggregateExec, CubeExec, InputCache, SharedResources, register,
    },
};
use datafusion::{
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::{sync::Arc, time::Instant};
use support::{Case, Fixture, Result, Workload, compare};

const USAGE: &str = "usage: sql_concurrency datafusion|metal rows pass_percent null_percent batches partitions warm_samples session_batch_size streams [--shared-host-bytes N] [--shared-device-bytes N] [--shared-requests N] [--input-cache-bytes N]";

#[cfg(all(feature = "metal", target_vendor = "apple"))]
fn executor(backend: &str) -> Result<Option<Executor>> {
    match backend {
        "datafusion" => Ok(None),
        "metal" => Ok(Some(Executor::with_cube_size(
            cubecl::Device::metal(Default::default())?.client(),
            64,
        )?)),
        _ => {
            Err(format!("backend {backend} unavailable; no backend substitution is allowed").into())
        }
    }
}
#[cfg(not(all(feature = "metal", target_vendor = "apple")))]
fn executor(backend: &str) -> Result<Option<Executor>> {
    if backend == "datafusion" {
        Ok(None)
    } else {
        Err(format!("backend {backend} unavailable; no backend substitution is allowed").into())
    }
}
fn count<T: ExecutionPlan + 'static>(p: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(p.is::<T>()) + p.children().into_iter().map(count::<T>).sum::<usize>()
}
fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}
fn delta(before: ExecutionStats, after: ExecutionStats) -> ExecutionStats {
    ExecutionStats {
        upload_calls: after.upload_calls - before.upload_calls,
        upload_bytes: after.upload_bytes - before.upload_bytes,
        readback_calls: after.readback_calls - before.readback_calls,
        readback_bytes: after.readback_bytes - before.readback_bytes,
        kernel_launches: after.kernel_launches - before.kernel_launches,
        count_readbacks: after.count_readbacks - before.count_readbacks,
        allocation_calls: after.allocation_calls - before.allocation_calls,
        allocation_bytes: after.allocation_bytes - before.allocation_bytes,
    }
}

struct Query {
    latency_ms: f64,
    cube_aggregates: usize,
    cube_fragments: usize,
}

async fn query(
    fixture: Arc<Fixture>,
    options: AdapterOptions,
    sql: String,
    partitions: usize,
    batch_size: usize,
    expected: Arc<arrow_array::RecordBatch>,
    show_plan: bool,
) -> Result<Query> {
    let start = Instant::now();
    let builder = SessionStateBuilder::new_with_default_features().with_config(
        SessionConfig::new()
            .with_target_partitions(partitions)
            .with_batch_size(batch_size),
    );
    let ctx = SessionContext::new_with_state(register(builder, options).build());
    fixture.register(&ctx)?;
    let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
    let out = collect(plan.clone(), ctx.task_ctx()).await?;
    let latency_ms = ms(start);
    // Outside the measured interval: an exact result check per stream.
    compare(&plan.schema(), &out, &expected, false)?;
    if show_plan {
        eprintln!("{}", displayable(plan.as_ref()).indent(true));
    }
    Ok(Query {
        latency_ms,
        cube_aggregates: count::<CubeAggregateExec>(&plan),
        cube_fragments: count::<CubeExec>(&plan),
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    let all_args = std::env::args().skip(1).collect::<Vec<_>>();
    let flag_start = all_args
        .iter()
        .position(|arg| arg.starts_with("--"))
        .unwrap_or(all_args.len());
    let (args, flags) = all_args.split_at(flag_start);
    if args.len() != 9 {
        return Err(USAGE.into());
    }
    if flags.chunks(2).any(|f| {
        !matches!(
            f[0].as_str(),
            "--shared-host-bytes"
                | "--shared-device-bytes"
                | "--shared-requests"
                | "--input-cache-bytes"
        )
    }) {
        return Err(format!("only shared caps and the input cache are accepted; {USAGE}").into());
    }
    let limits = limits::shared_limits(flags)?;
    let input_cache_bytes = limits::input_cache_bytes(flags)?;
    let backend = args[0].as_str();
    let case = Case {
        rows: args[1].parse()?,
        pass: args[2].parse()?,
        nulls: args[3].parse()?,
        batches: args[4].parse()?,
        partitions: args[5].parse()?,
    };
    let warm = args[6].parse::<usize>()?;
    let batch_size = args[7].parse::<usize>()?;
    let streams = args[8].parse::<usize>()?;
    if warm == 0 || batch_size == 0 || streams == 0 {
        return Err("warm_samples, session_batch_size and streams must be positive".into());
    }
    let workload = Workload::Aggregate;
    let fixture = Arc::new(Fixture::new(case)?);
    let expected = Arc::new(fixture.expected(workload)?);
    let start = Instant::now();
    let e = executor(backend)?;
    let init_ms = ms(start);
    if input_cache_bytes.is_some() && e.is_none() {
        return Err("input-cache-bytes requires a device backend".into());
    }
    // One cache for the whole process, shared by every stream and sample.
    let input_cache = input_cache_bytes.map(InputCache::new);
    let sql = workload.sql(case.pass);
    eprintln!("sql={sql}\ncase={case:?}\nbackend={backend} streams={streams} init_ms={init_ms:.6}");
    println!(
        "backend,workload,rows,pass_percent,null_percent,batches,partitions,session_batch_size,streams,phase,sample,init_ms,makespan_ms,query_p50_ms,query_max_ms,upload_calls,readback_calls,launches,peak_requests,peak_host_bytes,peak_device_bytes,completed_requests,rejected_reservations,failed_streams"
    );
    for sample in 0..=warm {
        let resources = SharedResources::new(limits);
        let options = e
            .as_ref()
            .map(|e| {
                let options =
                    AdapterOptions::throughput_with_resources(e.clone(), resources.clone());
                match &input_cache {
                    Some(cache) => options.with_input_cache(cache.clone()),
                    None => options,
                }
            })
            .unwrap_or_default();
        let before = e.as_ref().map(Executor::stats).unwrap_or_default();
        let start = Instant::now();
        let tasks = (0..streams)
            .map(|stream| {
                tokio::spawn({
                    let q = query(
                        fixture.clone(),
                        options.clone(),
                        sql.clone(),
                        case.partitions,
                        batch_size,
                        expected.clone(),
                        sample == 0 && stream == 0,
                    );
                    async move { q.await.map_err(|e| e.to_string()) }
                })
            })
            .collect::<Vec<_>>();
        let mut queries = Vec::with_capacity(streams);
        for task in tasks {
            queries.push(
                task.await
                    .map_err(|e| format!("stream task failed: {e}"))??,
            );
        }
        let makespan_ms = ms(start);
        let stats = delta(before, e.as_ref().map(Executor::stats).unwrap_or_default());
        // A device stream that fell back to CPU would not measure the device.
        for q in &queries {
            let expected_cube = usize::from(e.is_some());
            if q.cube_aggregates != expected_cube || q.cube_fragments != 0 {
                return Err(format!(
                    "unexpected placement: {} CubeAggregateExec, {} CubeExec",
                    q.cube_aggregates, q.cube_fragments
                )
                .into());
            }
        }
        let snapshot = resources.snapshot();
        if snapshot.active_streams != 0 || snapshot.active_requests != 0 || snapshot.poisoned {
            return Err(format!("resources not released: {snapshot:?}").into());
        }
        let mut latencies = queries.iter().map(|q| q.latency_ms).collect::<Vec<_>>();
        latencies.sort_by(f64::total_cmp);
        println!(
            "{backend},aggregate,{},{},{},{},{},{batch_size},{streams},{},{sample},{init_ms:.6},{makespan_ms:.6},{:.6},{:.6},{},{},{},{},{},{},{},{},{}",
            case.rows,
            case.pass,
            case.nulls,
            case.batches,
            case.partitions,
            if sample == 0 { "first" } else { "warm" },
            (latencies[(latencies.len() - 1) / 2] + latencies[latencies.len() / 2]) / 2.,
            latencies[latencies.len() - 1],
            stats.upload_calls,
            stats.readback_calls,
            stats.kernel_launches,
            snapshot.peak_requests,
            snapshot.peak_host_bytes,
            snapshot.peak_device_bytes,
            snapshot.completed_requests,
            snapshot.rejected_reservations,
            snapshot.failed_streams,
        );
    }
    if let Some(cache) = &input_cache {
        eprintln!("input_cache={:?}", cache.stats());
    }
    Ok(())
}
