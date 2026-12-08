//! CLI-only logical adapter budget configuration.
use super::support::Result;
use cuberel::{
    AggregateReductionMode, InputUploadMode, InputValidityMode,
    datafusion::{AggregateCompletionMode, Placement, ProfilingMode},
};

/// Explicit logical adapter caps for a measurement; upstream/driver memory is excluded.
pub fn shared_limits(args: &[String]) -> Result<cuberel::datafusion::SharedLimits> {
    Ok(parse_measurement_flags(args)?.0)
}

/// Parse the optional profiling mode from the same measurement flag list.
pub fn profiling_mode(args: &[String]) -> Result<ProfilingMode> {
    Ok(parse_measurement_flags(args)?.1)
}

/// Parse the optional SQL input transport mode, defaulting to separate planes.
pub fn input_upload_mode(args: &[String]) -> Result<InputUploadMode> {
    Ok(parse_measurement_flags(args)?.2)
}

/// Parse the optional SQL input validity representation, defaulting to dense.
pub fn input_validity_mode(args: &[String]) -> Result<InputValidityMode> {
    Ok(parse_measurement_flags(args)?.3)
}

/// Parse the optional aggregate reduction mode, defaulting to pairwise.
pub fn aggregate_reduction_mode(args: &[String]) -> Result<AggregateReductionMode> {
    Ok(parse_measurement_flags(args)?.4)
}

/// Parse the optional aggregate completion mode, defaulting to per-batch.
pub fn aggregate_completion_mode(args: &[String]) -> Result<AggregateCompletionMode> {
    Ok(parse_measurement_flags(args)?.5)
}

/// Parse where row-output fragments run (`--row-fragments device|cpu`).
pub fn row_fragment_placement(args: &[String]) -> Result<Option<Placement>> {
    Ok(parse_measurement_flags(args)?.7)
}

/// Parse `--preset throughput` (`AdapterOptions::throughput_with_resources`).
pub fn throughput_preset(args: &[String]) -> Result<bool> {
    Ok(parse_measurement_flags(args)?.8)
}

/// Parse `--min-device-rows N` (`AdapterOptions::with_min_device_rows`).
pub fn min_device_rows(args: &[String]) -> Result<Option<u64>> {
    Ok(parse_measurement_flags(args)?.9)
}

/// Parse the optional Windowed request bound (`--aggregate-window-requests`).
pub fn aggregate_window_requests(args: &[String]) -> Result<Option<usize>> {
    Ok(parse_measurement_flags(args)?.6)
}

/// Parse the optional cross-query input cache capacity (`--input-cache-bytes`).
#[allow(dead_code)]
pub fn input_cache_bytes(args: &[String]) -> Result<Option<u64>> {
    Ok(parse_measurement_flags(args)?.10)
}

#[allow(clippy::type_complexity)]
fn parse_measurement_flags(
    args: &[String],
) -> Result<(
    cuberel::datafusion::SharedLimits,
    ProfilingMode,
    InputUploadMode,
    InputValidityMode,
    AggregateReductionMode,
    AggregateCompletionMode,
    Option<usize>,
    Option<Placement>,
    bool,
    Option<u64>,
    Option<u64>,
)> {
    let mut limits = cuberel::datafusion::SharedLimits::default();
    let mut host = false;
    let mut device = false;
    let mut requests = false;
    let mut profiling = None;
    let mut input_upload = None;
    let mut input_validity = None;
    let mut aggregate_reduction = None;
    let mut aggregate_completion = None;
    let mut window_requests = None;
    let mut row_fragments = None;
    let mut preset = None;
    let mut min_rows = None;
    let mut cache_bytes = None;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("measurement flag {flag} requires a value"))?;
        match flag {
            "--shared-requests" => {
                if requests {
                    return Err(format!("duplicate measurement flag: {flag}").into());
                }
                let parsed = value.parse::<u64>()?;
                if parsed == 0 {
                    return Err("shared request slots must be positive".into());
                }
                requests = true;
                limits.max_requests = parsed;
            }
            "--shared-host-bytes" | "--shared-device-bytes" => {
                let (seen, target) = if flag == "--shared-host-bytes" {
                    (&mut host, &mut limits.max_host_bytes)
                } else {
                    (&mut device, &mut limits.max_device_bytes)
                };
                if *seen {
                    return Err(format!("duplicate measurement flag: {flag}").into());
                }
                let parsed = value.parse::<u64>()?;
                if parsed == 0 {
                    return Err("shared measurement budgets must be positive".into());
                }
                *seen = true;
                *target = parsed;
            }
            "--input-upload" => {
                if input_upload.is_some() {
                    return Err("duplicate measurement flag: --input-upload".into());
                }
                input_upload = Some(match value.as_str() {
                    "separate" => InputUploadMode::Separate,
                    "batched" => InputUploadMode::Batched,
                    _ => {
                        return Err(format!(
                            "input-upload must be separate or batched, got {value}"
                        )
                        .into());
                    }
                });
            }
            "--input-validity" => {
                if input_validity.is_some() {
                    return Err("duplicate measurement flag: --input-validity".into());
                }
                input_validity = Some(match value.as_str() {
                    "dense" => InputValidityMode::Dense,
                    "compact" => InputValidityMode::Compact,
                    _ => {
                        return Err(format!(
                            "input-validity must be dense or compact, got {value}"
                        )
                        .into());
                    }
                });
            }
            "--aggregate-reduction" => {
                if aggregate_reduction.is_some() {
                    return Err("duplicate measurement flag: --aggregate-reduction".into());
                }
                aggregate_reduction = Some(match value.as_str() {
                    "pairwise" => AggregateReductionMode::Pairwise,
                    "multirow" => AggregateReductionMode::MultiRow,
                    _ => {
                        return Err(format!(
                            "aggregate-reduction must be pairwise or multirow, got {value}"
                        )
                        .into());
                    }
                });
            }
            "--aggregate-completion" => {
                if aggregate_completion.is_some() {
                    return Err("duplicate measurement flag: --aggregate-completion".into());
                }
                aggregate_completion = Some(match value.as_str() {
                    "per-batch" => AggregateCompletionMode::PerBatch,
                    "windowed" => AggregateCompletionMode::Windowed,
                    _ => {
                        return Err(format!(
                            "aggregate-completion must be per-batch or windowed, got {value}"
                        )
                        .into());
                    }
                });
            }
            "--aggregate-window-requests" => {
                if window_requests.is_some() {
                    return Err("duplicate measurement flag: --aggregate-window-requests".into());
                }
                let requests: usize = value.parse().map_err(|_| {
                    format!("aggregate-window-requests must be an integer, got {value}")
                })?;
                if !(2..=cuberel::datafusion::MAX_WINDOW_REQUESTS).contains(&requests) {
                    return Err(format!(
                        "aggregate-window-requests must be in 2..={}, got {requests}",
                        cuberel::datafusion::MAX_WINDOW_REQUESTS
                    )
                    .into());
                }
                window_requests = Some(requests);
            }
            "--preset" => {
                if preset.is_some() {
                    return Err("duplicate measurement flag: --preset".into());
                }
                if value != "throughput" {
                    return Err(format!("preset must be throughput, got {value}").into());
                }
                preset = Some(());
            }
            "--min-device-rows" => {
                if min_rows.is_some() {
                    return Err("duplicate measurement flag: --min-device-rows".into());
                }
                min_rows = Some(value.parse::<u64>().map_err(|_| {
                    format!("min-device-rows must be a non-negative integer, got {value}")
                })?);
            }
            "--input-cache-bytes" => {
                if cache_bytes.is_some() {
                    return Err("duplicate measurement flag: --input-cache-bytes".into());
                }
                let parsed = value.parse::<u64>().map_err(|_| {
                    format!("input-cache-bytes must be a positive integer, got {value}")
                })?;
                if parsed == 0 {
                    return Err("input-cache-bytes must be positive".into());
                }
                cache_bytes = Some(parsed);
            }
            "--row-fragments" => {
                if row_fragments.is_some() {
                    return Err("duplicate measurement flag: --row-fragments".into());
                }
                row_fragments = Some(match value.as_str() {
                    "device" => Placement::Device,
                    "cpu" => Placement::Cpu,
                    _ => {
                        return Err(
                            format!("row-fragments must be device or cpu, got {value}").into()
                        );
                    }
                });
            }
            "--profiling" => {
                if profiling.is_some() {
                    return Err("duplicate measurement flag: --profiling".into());
                }
                profiling = Some(match value.as_str() {
                    "off" => ProfilingMode::Off,
                    "host" => ProfilingMode::Host,
                    "device" => ProfilingMode::Device,
                    _ => {
                        return Err(
                            format!("profiling must be off, host, or device, got {value}").into(),
                        );
                    }
                });
            }
            _ => return Err(format!("unknown measurement flag: {flag}").into()),
        }
        index += 2;
    }
    Ok((
        limits,
        profiling.unwrap_or(ProfilingMode::Off),
        input_upload.unwrap_or(InputUploadMode::Separate),
        input_validity.unwrap_or(InputValidityMode::Dense),
        aggregate_reduction.unwrap_or(AggregateReductionMode::Pairwise),
        aggregate_completion.unwrap_or(AggregateCompletionMode::PerBatch),
        window_requests,
        row_fragments,
        preset.is_some(),
        min_rows,
        cache_bytes,
    ))
}
