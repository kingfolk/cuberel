//! One fresh-process F8 case. stdout=CSV; stderr=plans/placement/metrics.
#[path = "support/sql_acceptance_limits.rs"]
mod limits;
#[path = "support/sql_acceptance.rs"]
mod support;
use cuberel::{
    AggregateReadbackMode, AggregateReductionMode, ExecutionStats, Executor, InputUploadMode,
    InputValidityMode,
    datafusion::{
        AdapterOptions, AggregateCompletionMode, CubeAggregateExec, CubeExec, InputCache,
        Placement, ProfilingMode, SharedResources, register,
    },
};
use datafusion::{
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, display::DisplayableExecutionPlan, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::{sync::Arc, time::Instant};
use support::{Case, Fixture, Result, Workload, compare};

#[cfg(any(feature = "cpu", feature = "metal"))]
fn executor(backend: &str) -> Result<Option<Executor>> {
    let device = match backend {
        "datafusion" => return Ok(None),
        #[cfg(feature = "cpu")]
        "cpu" => cubecl::Device::cpu()?,
        #[cfg(feature = "metal")]
        "metal" => cubecl::Device::metal(Default::default())?,
        _ => {
            return Err(format!(
                "backend {backend} unavailable; no backend substitution is allowed"
            )
            .into());
        }
    };
    Ok(Some(Executor::with_cube_size(
        device.client(),
        if backend == "cpu" { 8 } else { 64 },
    )?))
}
#[cfg(not(any(feature = "cpu", feature = "metal")))]
fn executor(backend: &str) -> Result<Option<Executor>> {
    if backend == "datafusion" {
        Ok(None)
    } else {
        Err(format!("backend {backend} unavailable; no backend substitution is allowed").into())
    }
}
fn cube_nodes(p: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(p.is::<CubeExec>() || p.is::<CubeAggregateExec>())
        + p.children().iter().map(|c| cube_nodes(c)).sum::<usize>()
}
fn has_global(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<CubeAggregateExec>() || plan.children().into_iter().any(has_global)
}
fn metric(p: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
    let local = if p.is::<CubeExec>() || p.is::<CubeAggregateExec>() {
        p.metrics()
            .map(|m| {
                m.iter()
                    .filter(|m| m.value().name() == name)
                    .map(|m| m.value().as_usize())
                    .sum()
            })
            .unwrap_or(0)
    } else {
        0
    };
    local + p.children().iter().map(|c| metric(c, name)).sum::<usize>()
}
fn optional_metric(p: &Arc<dyn ExecutionPlan>, name: &str) -> Option<usize> {
    let local = if p.is::<CubeExec>() || p.is::<CubeAggregateExec>() {
        p.metrics().and_then(|m| {
            let values = m
                .iter()
                .filter(|m| m.value().name() == name)
                .map(|m| m.value().as_usize())
                .collect::<Vec<_>>();
            (!values.is_empty()).then(|| values.into_iter().sum())
        })
    } else {
        None
    };
    let mut total = local.unwrap_or(0);
    let mut found = local.is_some();
    for child in p.children() {
        if let Some(value) = optional_metric(child, name) {
            total += value;
            found = true;
        }
    }
    found.then_some(total)
}
fn max_metric(p: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
    let local = if p.is::<CubeExec>() || p.is::<CubeAggregateExec>() {
        p.metrics()
            .map(|m| {
                m.iter()
                    .filter(|m| m.value().name() == name)
                    .map(|m| m.value().as_usize())
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0)
    } else {
        0
    };
    p.children()
        .into_iter()
        .map(|c| max_metric(c, name))
        .fold(local, usize::max)
}
fn delta(a: ExecutionStats, b: ExecutionStats) -> ExecutionStats {
    ExecutionStats {
        upload_calls: b.upload_calls - a.upload_calls,
        upload_bytes: b.upload_bytes - a.upload_bytes,
        readback_calls: b.readback_calls - a.readback_calls,
        readback_bytes: b.readback_bytes - a.readback_bytes,
        kernel_launches: b.kernel_launches - a.kernel_launches,
        count_readbacks: b.count_readbacks - a.count_readbacks,
        allocation_calls: b.allocation_calls - a.allocation_calls,
        allocation_bytes: b.allocation_bytes - a.allocation_bytes,
    }
}
fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

// The direct DSL uses host input every query, exports Arrow and merges batch scalars.
// It has no DataFusion scheduling or SharedResources controller; peaks remain unavailable.
fn dsl(
    f: &Fixture,
    w: Workload,
    e: &Executor,
) -> Result<(Vec<arrow_array::RecordBatch>, f64, f64, u64)> {
    use arrow_array::{Int32Array, Int64Array, RecordBatch};
    use cuberel::{
        Aggregate, AggregateValue, DataType, Field, Parameters, Pipeline, Schema,
        arrow::ArrowBatch, col, param, prepare,
    };
    let start = Instant::now();
    let schema = Schema::from_fields(
        &[
            Field::new("id", DataType::I32),
            Field::new("x", DataType::I32).with_nullable(true),
            Field::new("y", DataType::I32).with_nullable(true),
        ],
        &[Field::new("limit", DataType::I32)],
    )?;
    let pred = prepare(&col("x").lt(param("limit")), &schema)?;
    let y = prepare(&col("y"), &schema)?;
    // Binding-only union of referenced columns for Arrow adaptation; never executed.
    let binding = prepare(
        &if w == Workload::Aggregate {
            col("x") + col("y")
        } else {
            col("id") + col("x") + col("y")
        },
        &schema,
    )?;
    let mut query = Pipeline::new().filter(pred);
    if w == Workload::Aggregate {
        query = query
            .aggregate("total", Aggregate::Sum(y.clone()))
            .aggregate("n", Aggregate::CountStar)
            .aggregate("valid", Aggregate::Count(y.clone()))
            .aggregate("lo", Aggregate::Min(y.clone()))
            .aggregate("hi", Aggregate::Max(y));
    } else {
        query = query
            .project("id", prepare(&col("id"), &schema)?)
            .project("value", prepare(&col("x"), &schema)?)
            .project("payload", y)
            .project("missing", prepare(&col("y").is_null(), &schema)?);
    }
    let params = Parameters::new().with("limit", f.case.pass as i32)?;
    let prepare_ms = ms(start);
    let start = Instant::now();
    let mut output = vec![];
    let (mut total, mut n, mut valid, mut lo, mut hi) =
        (None::<i64>, 0_i64, 0_i64, None::<i32>, None::<i32>);
    let mut peak = 0;
    for b in f.parts.iter().flatten() {
        let adapted = ArrowBatch::try_new(&binding, b)?;
        let pending = e.execute_pipeline_host(&query, &adapted.as_batch()?, &params)?;
        peak = peak.max(pending.estimate().device_bytes);
        if w == Workload::Aggregate {
            let r = pending.materialize()?;
            match (
                &r.aggregates[0].value,
                &r.aggregates[1].value,
                &r.aggregates[2].value,
                &r.aggregates[3].value,
                &r.aggregates[4].value,
            ) {
                (
                    AggregateValue::I64(sum),
                    AggregateValue::Count(rows),
                    AggregateValue::Count(count),
                    AggregateValue::I32(min),
                    AggregateValue::I32(max),
                ) => {
                    if let Some(s) = sum {
                        total = Some(
                            total
                                .unwrap_or(0)
                                .checked_add(*s)
                                .ok_or("DSL sum overflow")?,
                        );
                    }
                    n = n
                        .checked_add(i64::try_from(*rows)?)
                        .ok_or("DSL count overflow")?;
                    valid = valid
                        .checked_add(i64::try_from(*count)?)
                        .ok_or("DSL count overflow")?;
                    if let Some(v) = min {
                        lo = Some(lo.map_or(*v, |old| old.min(*v)));
                    }
                    if let Some(v) = max {
                        hi = Some(hi.map_or(*v, |old| old.max(*v)));
                    }
                }
                _ => return Err("unexpected DSL aggregate shape".into()),
            }
        } else if let Some(b) = pending.materialize_arrow()?.projections {
            output.push(b);
        }
    }
    if w == Workload::Aggregate {
        // Explicit SQL shape conversion: DSL COUNT is UInt64; SQL COUNT is Int64.
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("total", arrow_schema::DataType::Int64, true),
            arrow_schema::Field::new("n", arrow_schema::DataType::Int64, false),
            arrow_schema::Field::new("valid", arrow_schema::DataType::Int64, false),
            arrow_schema::Field::new("lo", arrow_schema::DataType::Int32, true),
            arrow_schema::Field::new("hi", arrow_schema::DataType::Int32, true),
        ]));
        output.push(RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![total])),
                Arc::new(Int64Array::from(vec![n])),
                Arc::new(Int64Array::from(vec![valid])),
                Arc::new(Int32Array::from(vec![lo])),
                Arc::new(Int32Array::from(vec![hi])),
            ],
        )?);
    }
    let output = output
        .into_iter()
        .map(|b| {
            let schema = Arc::new(
                b.schema()
                    .as_ref()
                    .clone()
                    .with_metadata(f.input.schema().metadata().clone()),
            );
            arrow_array::RecordBatch::try_new(schema, b.columns().to_vec())
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((output, prepare_ms, ms(start), peak))
}
#[tokio::main]
async fn main() -> Result<()> {
    let all_args = std::env::args().skip(1).collect::<Vec<_>>();
    let flag_start = all_args
        .iter()
        .position(|arg| arg.starts_with("--"))
        .unwrap_or(all_args.len());
    let (args, flags) = all_args.split_at(flag_start);
    if !(9..=11).contains(&args.len()) {
        return Err("usage: sql_acceptance datafusion|cpu|metal sql|dsl project|aggregate|mixed rows pass_percent null_percent batches partitions warm_samples [session_batch_size [aggregate_readback_mode]] [--shared-host-bytes N] [--shared-device-bytes N] [--shared-requests N] [--profiling off|host|device] [--input-upload separate|batched] [--input-validity dense|compact] [--aggregate-reduction pairwise|multirow] [--aggregate-completion per-batch|windowed] [--aggregate-window-requests N] [--row-fragments device|cpu] [--min-device-rows N] [--preset throughput]".into());
    }
    let limits = limits::shared_limits(flags)?;
    let profiling_mode = limits::profiling_mode(flags)?;
    let input_upload_mode = limits::input_upload_mode(flags)?;
    let input_upload_requested = flags.iter().any(|flag| flag == "--input-upload");
    let input_validity_mode = limits::input_validity_mode(flags)?;
    let input_validity_requested = flags.iter().any(|flag| flag == "--input-validity");
    let aggregate_reduction_mode = limits::aggregate_reduction_mode(flags)?;
    let aggregate_reduction_requested = flags.iter().any(|flag| flag == "--aggregate-reduction");
    let aggregate_completion_mode = limits::aggregate_completion_mode(flags)?;
    let aggregate_completion_requested = flags.iter().any(|flag| flag == "--aggregate-completion");
    let aggregate_window_requests = limits::aggregate_window_requests(flags)?;
    let row_fragments = limits::row_fragment_placement(flags)?;
    let preset = limits::throughput_preset(flags)?;
    let min_device_rows = limits::min_device_rows(flags)?;
    let input_cache_bytes = limits::input_cache_bytes(flags)?;
    if preset
        && (min_device_rows.is_some()
            || input_upload_requested
            || input_validity_requested
            || aggregate_reduction_requested
            || aggregate_completion_requested
            || aggregate_window_requests.is_some()
            || row_fragments.is_some())
    {
        return Err("--preset throughput sets every mode; omit the individual mode flags".into());
    }
    let backend = &args[0];
    let path = &args[1];
    let workload = Workload::parse(&args[2])?;
    if path != "sql" && path != "dsl" {
        return Err("path must be sql or dsl".into());
    }
    if path == "dsl" && !flags.is_empty() {
        return Err("measurement flags apply only to SQL; DSL has no shared controller".into());
    }
    if input_upload_requested && (path != "sql" || backend == "datafusion") {
        return Err("input-upload requires a SQL device backend".into());
    }
    if input_validity_requested && (path != "sql" || backend == "datafusion") {
        return Err("input-validity requires a SQL device backend".into());
    }
    if aggregate_reduction_requested && (path != "sql" || backend == "datafusion") {
        return Err("aggregate-reduction requires a SQL device backend".into());
    }
    if aggregate_completion_requested && (path != "sql" || backend == "datafusion") {
        return Err("aggregate-completion requires a SQL device backend".into());
    }
    if aggregate_window_requests.is_some()
        && aggregate_completion_mode != AggregateCompletionMode::Windowed
    {
        return Err("aggregate-window-requests requires --aggregate-completion windowed".into());
    }
    if preset && (path != "sql" || backend == "datafusion") {
        return Err("preset requires a SQL device backend".into());
    }
    if input_cache_bytes.is_some() && (path != "sql" || backend == "datafusion") {
        return Err("input-cache-bytes requires a SQL device backend".into());
    }
    // The preset's settings, applied through AdapterOptions::throughput below
    // and mirrored here for the executor and the reported CSV fields.
    let (
        input_upload_mode,
        input_validity_mode,
        aggregate_reduction_mode,
        aggregate_completion_mode,
        aggregate_window_requests,
        row_fragments,
        min_device_rows,
    ) = if preset {
        (
            InputUploadMode::Batched,
            InputValidityMode::Compact,
            AggregateReductionMode::MultiRow,
            AggregateCompletionMode::Windowed,
            Some(cuberel::datafusion::MAX_WINDOW_REQUESTS),
            Some(Placement::Cpu),
            Some(if backend == "metal" {
                cuberel::datafusion::THROUGHPUT_MIN_DEVICE_ROWS
            } else {
                0
            }),
        )
    } else {
        (
            input_upload_mode,
            input_validity_mode,
            aggregate_reduction_mode,
            aggregate_completion_mode,
            aggregate_window_requests,
            row_fragments,
            min_device_rows,
        )
    };
    if min_device_rows.is_some() && (path != "sql" || backend == "datafusion") {
        return Err("min-device-rows requires a SQL device backend".into());
    }
    if row_fragments.is_some() && (path != "sql" || backend == "datafusion") {
        return Err("row-fragments requires a SQL device backend".into());
    }
    if profiling_mode != ProfilingMode::Off && (path != "sql" || backend == "datafusion") {
        return Err("profiling requires a SQL device backend".into());
    }
    if path == "dsl" && (backend == "datafusion" || workload == Workload::Mixed) {
        return Err("DSL requires a device and project/aggregate workload".into());
    }
    let requested_batch_size = args
        .get(9)
        .map(|value| value.parse::<usize>())
        .transpose()?;
    let requested_readback_mode = args
        .get(10)
        .map(|mode| match mode.as_str() {
            "scalar" => Ok(AggregateReadbackMode::Scalar),
            "batched" => Ok(AggregateReadbackMode::Batched),
            _ => Err(format!(
                "aggregate_readback_mode must be scalar or batched, got {mode}"
            )),
        })
        .transpose()?;
    if requested_batch_size == Some(0) {
        return Err("session_batch_size must be positive".into());
    }
    if preset && requested_readback_mode.is_some() {
        return Err(
            "--preset throughput sets batched readback; omit aggregate_readback_mode".into(),
        );
    }
    let requested_readback_mode = if preset {
        Some(AggregateReadbackMode::Batched)
    } else {
        requested_readback_mode
    };
    if requested_readback_mode.is_some() && backend == "datafusion" {
        return Err("aggregate_readback_mode requires a device backend".into());
    }
    if path == "dsl" && requested_batch_size.is_some() {
        return Err("session_batch_size applies only to SQL; omit it for DSL".into());
    }
    let session_batch_size = requested_batch_size.unwrap_or(8192);
    let case = Case {
        rows: args[3].parse()?,
        pass: args[4].parse()?,
        nulls: args[5].parse()?,
        batches: args[6].parse()?,
        partitions: args[7].parse()?,
    };
    let samples = args[8].parse::<usize>()?;
    if samples == 0 {
        return Err("at least one warm sample required".into());
    }
    let f = Fixture::new(case)?;
    let expected = f.expected(workload)?;
    let start = Instant::now();
    let e = executor(backend)?.map(|executor| {
        let executor = executor
            .with_input_upload_mode(input_upload_mode)
            .with_input_validity_mode(input_validity_mode)
            .with_aggregate_reduction_mode(aggregate_reduction_mode);
        match requested_readback_mode {
            Some(mode) => executor.with_aggregate_readback_mode(mode),
            None => executor,
        }
    });
    let init_ms = ms(start);
    // One cache for the whole process, so later samples reuse earlier uploads.
    let input_cache = input_cache_bytes.map(InputCache::new);
    let sql = workload.sql(case.pass);
    eprintln!("sql={sql}\ncase={case:?}\nbackend={backend} path={path} init_ms={init_ms:.6}");
    println!(
        "backend,path,workload,rows,pass_percent,null_percent,batches,partitions,session_batch_size,phase,sample,init_ms,prepare_ms,execute_ms,total_ms,output_rows,upload_calls,upload_bytes,readback_calls,readback_bytes,launches,count_reads,allocation_calls,allocation_bytes,define_calls,queue_wait_ns,adapter_prepare_ns,execute_export_ns,worker_ns,peak_device_bytes,peak_host_bytes,max_request_device_bytes,input_batches,completed_requests,actual_fused_requests,actual_unfused_requests,arrow_adapt_ns,resource_preflight_ns,upload_submit_ns,complete_export_ns,aggregate_readback_mode,readback_buffers,shared_host_limit_bytes,shared_device_limit_bytes,peak_requests,profiling_mode,profile_validity_expand_ns,profile_validity_expand_bytes,profile_value_encode_ns,profile_value_encode_bytes,profile_validity_encode_ns,profile_validity_encode_bytes,profile_runtime_upload_ns,profile_runtime_allocate_ns,profile_pipeline_prepare_ns,profile_pipeline_submit_ns,profile_completion_sync_ns,profile_readback_api_ns,profile_scalar_decode_ns,profile_arrow_export_ns,profile_device_window_ns,profile_device_windows,profile_device_unavailable,profile_device_failed,profile_device_boundary_ns,profile_graph_aggregate_partial,profile_graph_aggregate_merge,profile_graph_other_kernels,profile_global_merge_ns,profile_global_output_ns,input_upload_mode,upload_buffers,input_validity_mode,aggregate_reduction_mode,aggregate_completion_mode"
    );
    for sample in 0..=samples {
        let before = e.as_ref().map(Executor::stats).unwrap_or_default();
        let upload_buffers_before = e.as_ref().map(Executor::upload_buffers).unwrap_or_default();
        let readback_buffers_before = e
            .as_ref()
            .map(Executor::readback_buffers)
            .unwrap_or_default();
        let defs = e.as_ref().map(Executor::define_count).unwrap_or(0);
        let (out, schema, prepare_ms, execute_ms, resources, plan, max_request) = if path == "dsl" {
            let (out, p, x, peak) = dsl(&f, workload, e.as_ref().unwrap())?;
            let schema = out
                .first()
                .map(|b| b.schema())
                .unwrap_or_else(|| expected.schema());
            (out, schema, p, x, None, None, peak)
        } else {
            let resources = SharedResources::new(limits);
            let options = e
                .as_ref()
                .map(|e| {
                    let options = if preset {
                        AdapterOptions::throughput_with_resources(e.clone(), resources.clone())
                            .with_profiling_mode(profiling_mode)
                    } else {
                        AdapterOptions::with_resources(e.clone(), resources.clone())
                            .with_profiling_mode(profiling_mode)
                            .with_aggregate_completion_mode(aggregate_completion_mode)
                            .with_aggregate_window_requests(aggregate_window_requests.unwrap_or(2))
                            .with_row_fragment_placement(row_fragments.unwrap_or(Placement::Device))
                            .with_min_device_rows(min_device_rows.unwrap_or(0))
                    };
                    match &input_cache {
                        Some(cache) => options.with_input_cache(cache.clone()),
                        None => options,
                    }
                })
                .unwrap_or_default();
            let start = Instant::now();
            let builder = SessionStateBuilder::new_with_default_features().with_config(
                SessionConfig::new()
                    .with_target_partitions(case.partitions)
                    .with_batch_size(session_batch_size),
            );
            let ctx = SessionContext::new_with_state(register(builder, options.clone()).build());
            f.register(&ctx)?;
            let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
            let p = ms(start);
            // Row fragments kept on CPU by policy leave a project workload with
            // no device node, and an input below the minimum device rows keeps
            // every fragment on CPU; that is the configured placement, not a
            // fallback.
            let cpu_by_policy = (row_fragments == Some(Placement::Cpu)
                && workload == Workload::Project)
                || (case.rows as u64) < min_device_rows.unwrap_or(0);
            if (e.is_some() && !cpu_by_policy && cube_nodes(&plan) == 0)
                || ((e.is_none() || cpu_by_policy) && cube_nodes(&plan) != 0)
            {
                return Err(
                    "unexpected placement; refusing to label CPU fallback as device execution"
                        .into(),
                );
            }
            if e.is_some()
                && !cpu_by_policy
                && workload == Workload::Aggregate
                && !has_global(&plan)
            {
                return Err("aggregate workload did not select CubeAggregateExec".into());
            }
            if sample == 0 {
                if preset {
                    // The preset, not the mirrored locals, configured the plan.
                    let report = cuberel::datafusion::placement_report(plan.clone(), &options)?;
                    if report.input_upload_mode != Some(input_upload_mode)
                        || report.input_validity_mode != Some(input_validity_mode)
                        || report.aggregate_reduction_mode != Some(aggregate_reduction_mode)
                        || report.aggregate_readback_mode != requested_readback_mode
                        || report.row_fragment_placement != row_fragments
                        || report.min_device_rows != min_device_rows
                    {
                        return Err(format!("preset modes differ from the report: {report}").into());
                    }
                }
                eprintln!("{}", displayable(plan.as_ref()).indent(true));
            }
            let start = Instant::now();
            let out = collect(plan.clone(), ctx.task_ctx()).await?;
            let x = ms(start);
            let peak = max_metric(&plan, "max_estimated_device_bytes") as u64;
            (out, plan.schema(), p, x, Some(resources), Some(plan), peak)
        };
        let stats = delta(before, e.as_ref().map(Executor::stats).unwrap_or_default());
        let upload_buffers = e
            .as_ref()
            .map(|executor| executor.upload_buffers() - upload_buffers_before);
        let readback_buffers = e
            .as_ref()
            .map(|executor| executor.readback_buffers() - readback_buffers_before);
        let definitions = e.as_ref().map(Executor::define_count).unwrap_or(0) - defs;
        // The snapshot is per sample; output is still owned here and charged.
        let snapshot = resources.as_ref().map(SharedResources::snapshot);
        if let Some(plan) = &plan {
            for (name, value) in [
                ("observed_upload_calls", stats.upload_calls),
                ("observed_upload_bytes", stats.upload_bytes),
                (
                    "observed_upload_buffers",
                    upload_buffers.unwrap_or_default(),
                ),
                ("observed_readback_calls", stats.readback_calls),
                ("observed_count_reads", stats.count_readbacks),
                ("observed_alloc_calls", stats.allocation_calls),
                ("observed_alloc_bytes", stats.allocation_bytes),
                ("observed_readback_bytes", stats.readback_bytes),
                ("observed_launches", stats.kernel_launches),
            ] {
                if metric(plan, name) as u64 != value {
                    return Err(format!("metric mismatch: {name}").into());
                }
            }
            if cube_nodes(plan) > 0 {
                let observed = optional_metric(plan, "observed_upload_buffers")
                    .ok_or("missing metric: observed_upload_buffers")?;
                if observed as u64 != upload_buffers.unwrap_or_default() {
                    return Err("metric mismatch: observed_upload_buffers".into());
                }
                let observed = optional_metric(plan, "observed_readback_buffers")
                    .ok_or("missing metric: observed_readback_buffers")?;
                if observed as u64 != readback_buffers.unwrap_or_default() {
                    return Err("metric mismatch: observed_readback_buffers".into());
                }
            }
            if sample == samples {
                eprintln!(
                    "{}",
                    DisplayableExecutionPlan::with_metrics(plan.as_ref()).indent(true)
                );
            }
        }
        compare(&schema, &out, &expected, workload == Workload::Project)?;
        let output_rows = out.iter().map(|b| b.num_rows()).sum::<usize>();
        drop(out);
        if let Some(resources) = &resources {
            let s = resources.snapshot();
            if s.active_requests != 0
                || s.active_streams != 0
                || s.device_bytes != 0
                || s.host_bytes != 0
                || s.poisoned
                || s.rejected_reservations != 0
            {
                return Err(format!("resources did not drain: {s:?}").into());
            }
        }
        let times = ["queue_wait", "prepare", "execute_export", "worker"]
            .map(|n| plan.as_ref().map(|p| metric(p, n)).unwrap_or(0));
        let peak_device = snapshot
            .map(|s| s.peak_device_bytes.to_string())
            .unwrap_or_default();
        if let Some(s) = snapshot
            && (s.peak_host_bytes > limits.max_host_bytes
                || s.peak_device_bytes > limits.max_device_bytes)
        {
            return Err(format!("shared peak exceeded measurement limits: {s:?}").into());
        }
        let budget_fields = resources
            .as_ref()
            .map(|_| {
                [
                    limits.max_host_bytes.to_string(),
                    limits.max_device_bytes.to_string(),
                    snapshot.unwrap().peak_requests.to_string(),
                ]
            })
            .unwrap_or_default();
        let peak_host = snapshot
            .map(|s| s.peak_host_bytes.to_string())
            .unwrap_or_default();
        let runtime_metrics = plan.as_ref().map(|plan| {
            [
                "input_batches",
                "requests_completed",
                "fused_requests",
                "unfused_requests",
            ]
            .map(|name| {
                optional_metric(plan, name)
                    .map(|value| value.to_string())
                    .unwrap_or_default()
            })
        });
        let runtime_metrics = runtime_metrics.unwrap_or_default();
        // These phase timers are DataFusion Cube metrics. Leave them blank for
        // CPU-baseline and DSL cases, where no Cube plan node reports them.
        let phase_metrics = plan
            .as_ref()
            .filter(|plan| cube_nodes(plan) > 0)
            .map(|plan| {
                [
                    "arrow_adapt",
                    "resource_preflight",
                    "upload_submit",
                    "complete_export",
                ]
                .map(|name| {
                    optional_metric(plan, name)
                        .map(|value| value.to_string())
                        .unwrap_or_default()
                })
            })
            .unwrap_or_default();
        let aggregate_readback_mode = if backend == "datafusion" {
            String::new()
        } else {
            e.as_ref()
                .map(|executor| match executor.aggregate_readback_mode() {
                    AggregateReadbackMode::Scalar => "scalar",
                    AggregateReadbackMode::Batched => "batched",
                })
                .unwrap_or_default()
                .to_string()
        };
        let readback_buffers = readback_buffers
            .map(|value| value.to_string())
            .unwrap_or_default();
        let mut csv_row = format!(
            "{backend},{path},{},{},{},{},{},{},{},{},{sample},{:.6},{prepare_ms:.6},{execute_ms:.6},{:.6},{output_rows},{},{},{},{},{},{},{},{},{definitions},{},{},{},{},{peak_device},{peak_host},{max_request},{},{},{},{},{},{},{},{},{aggregate_readback_mode},{readback_buffers},{},{},{}",
            args[2],
            case.rows,
            case.pass,
            case.nulls,
            case.batches,
            case.partitions,
            if path == "sql" {
                session_batch_size.to_string()
            } else {
                String::new()
            },
            if sample == 0 { "first" } else { "warm" },
            if sample == 0 { init_ms } else { 0. },
            prepare_ms + execute_ms,
            stats.upload_calls,
            stats.upload_bytes,
            stats.readback_calls,
            stats.readback_bytes,
            stats.kernel_launches,
            stats.count_readbacks,
            stats.allocation_calls,
            stats.allocation_bytes,
            times[0],
            times[1],
            times[2],
            times[3],
            runtime_metrics[0],
            runtime_metrics[1],
            runtime_metrics[2],
            runtime_metrics[3],
            phase_metrics[0],
            phase_metrics[1],
            phase_metrics[2],
            phase_metrics[3],
            budget_fields[0],
            budget_fields[1],
            budget_fields[2]
        );
        let profiling_label = match (path.as_str(), backend.as_str(), profiling_mode) {
            ("sql", "datafusion", _) | ("dsl", _, _) => "",
            (_, _, ProfilingMode::Off) => "off",
            (_, _, ProfilingMode::Host) => "host",
            (_, _, ProfilingMode::Device) => "device",
        };
        csv_row.push_str(&format!(",{profiling_label}"));
        let profile_names = [
            "profile_validity_expand_ns",
            "profile_validity_expand_bytes",
            "profile_value_encode_ns",
            "profile_value_encode_bytes",
            "profile_validity_encode_ns",
            "profile_validity_encode_bytes",
            "profile_runtime_upload_ns",
            "profile_runtime_allocate_ns",
            "profile_pipeline_prepare_ns",
            "profile_pipeline_submit_ns",
            "profile_completion_sync_ns",
            "profile_readback_api_ns",
            "profile_scalar_decode_ns",
            "profile_arrow_export_ns",
            "profile_device_window_ns",
            "profile_device_windows",
            "profile_device_unavailable",
            "profile_device_failed",
            "profile_device_boundary_ns",
            "profile_graph_aggregate_partial",
            "profile_graph_aggregate_merge",
            "profile_graph_other_kernels",
            "profile_global_merge_ns",
            "profile_global_output_ns",
        ];
        let mut profile_values = profile_names.map(|name| {
            plan.as_ref()
                .and_then(|plan| optional_metric(plan, name))
                .map(|value| value.to_string())
        });
        // GPU event totals exist only for successful, nonempty device windows.
        let windows = profile_values[15]
            .as_deref()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let unavailable = profile_values[16]
            .as_deref()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let failed = profile_values[17]
            .as_deref()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        if windows == 0 || unavailable != 0 || failed != 0 {
            profile_values[14] = None;
        }
        for value in profile_values {
            csv_row.push(',');
            if let Some(value) = value {
                csv_row.push_str(&value);
            }
        }
        csv_row.push(',');
        if let Some(executor) = &e {
            csv_row.push_str(match executor.input_upload_mode() {
                InputUploadMode::Separate => "separate",
                InputUploadMode::Batched => "batched",
            });
        }
        csv_row.push(',');
        if let Some(value) = upload_buffers {
            csv_row.push_str(&value.to_string());
        }
        csv_row.push(',');
        if let Some(executor) = &e {
            csv_row.push_str(match executor.input_validity_mode() {
                InputValidityMode::Dense => "dense",
                InputValidityMode::Compact => "compact",
            });
        }
        csv_row.push(',');
        if backend != "datafusion" {
            csv_row.push_str(match e.as_ref().map(Executor::aggregate_reduction_mode) {
                Some(AggregateReductionMode::Pairwise) => "pairwise",
                Some(AggregateReductionMode::MultiRow) => "multirow",
                None => "",
            });
        }
        csv_row.push(',');
        if path == "sql" && backend != "datafusion" {
            csv_row.push_str(match aggregate_completion_mode {
                AggregateCompletionMode::PerBatch => "per-batch",
                AggregateCompletionMode::Windowed => "windowed",
            });
        }
        println!("{csv_row}");
    }
    if let Some(cache) = &input_cache {
        eprintln!("input_cache={:?}", cache.stats());
    }
    Ok(())
}
