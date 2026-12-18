//! Read-only, runtime-independent SQL snapshot export for the offline viewer.
use super::{CapturedPartition, CubeAggregateExec, CubeExec};
use ::datafusion::{
    common::{DataFusionError, Result},
    physical_plan::{ExecutionPlan, displayable, metrics::MetricValue},
};
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path, sync::Arc, time::Duration};

const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;
const MAX_NODES: usize = 2000;
const MAX_DEPTH: usize = 128;
const MAX_METRICS: usize = 20000;
const MAX_STAGES: usize = 262144;
const MAX_TEXT: usize = 2 * 1024 * 1024;
const MAX_FILE_BYTES: usize = 12 * 1024 * 1024;

/// Caller-supplied context. No query execution or timing occurs during export.
/// Use a fresh physical plan for one execution; plan metrics/captures otherwise
/// accumulate. `result` should state success, failure or not executed explicitly.
#[derive(Clone, Debug)]
pub struct SnapshotMetadata<'a> {
    pub backend: &'a str,
    pub sql: &'a str,
    pub logical_plan: &'a str,
    pub original_plan: &'a str,
    pub result: &'a str,
    /// Observed collect wall time, not a sum of phases or a GPU duration.
    /// ZERO means not collected; the viewer displays "Not timed".
    pub query_wall: Duration,
}

/// A bounded, versioned document accepted by `scripts/execution_viewer.py`.
/// Owns only serialized diagnostics, with no plan or device-buffer references.
#[derive(Clone, Debug)]
pub struct ExecutionSnapshot {
    document: String,
}
impl ExecutionSnapshot {
    pub fn json(&self) -> &str {
        &self.document
    }
    /// Refuses an existing output path. Serialize/validate before creating files.
    pub fn write_new(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
        file.write_all(self.document.as_bytes())
    }
}
fn invalid(message: impl Into<String>) -> DataFusionError {
    DataFusionError::Execution(format!("Cuberel execution snapshot: {}", message.into()))
}
fn text(value: &str) -> Result<&str> {
    if value.len() > MAX_TEXT {
        return Err(invalid("text field exceeds 2 MiB"));
    }
    Ok(value)
}
fn integer(value: u64) -> Result<u64> {
    if value > MAX_SAFE_INTEGER {
        return Err(invalid(
            "integer exceeds the viewer's exact JavaScript range",
        ));
    }
    Ok(value)
}
fn captures(
    partitions: Vec<CapturedPartition>,
    stage_count: &mut usize,
    capture_count: &mut usize,
) -> Result<Value> {
    *capture_count += partitions.len();
    if *capture_count > 10000 {
        return Err(invalid("partition capture limit exceeded"));
    }
    let mut result = Vec::new();
    for partition in partitions {
        let mut requests = Vec::new();
        for request in partition.requests {
            *stage_count += request.graph.stages().len();
            if *stage_count > MAX_STAGES {
                return Err(invalid("total stage limit exceeded"));
            }
            let stages: Vec<_> = request.graph.stages().iter().enumerate().map(|(id, s)| {
                json!({"id":id,"kind":format!("{:?}",s.kind),"dependencies":s.dependencies})
            }).collect();
            requests.push(json!({
                "input_rows":integer(request.input_rows as u64)?,
                "fused":request.graph.is_fused(),"fusion_reason":request.graph.fusion_reason(),
                "kernel_launches":request.graph.kernel_launches(),"stages":stages
            }));
        }
        result.push(json!({"partition":integer(partition.partition as u64)?,
            "dropped":integer(partition.omitted_requests)?,"requests":requests}));
    }
    Ok(json!(result))
}
pub(super) fn metric_unit(value: &MetricValue) -> Option<&'static str> {
    Some(match value {
        MetricValue::StartTimestamp(_)
        | MetricValue::EndTimestamp(_)
        | MetricValue::Ratio { .. }
        | MetricValue::PruningMetrics { .. }
        | MetricValue::Custom { .. } => return None,
        MetricValue::ElapsedCompute(_) | MetricValue::Time { .. } => "ns",
        MetricValue::SpilledBytes(_)
        | MetricValue::OutputBytes(_)
        | MetricValue::CurrentMemoryUsage(_)
        | MetricValue::PeakMemoryUsage { .. } => "bytes",
        _ if value.name().ends_with("_ns") => "ns",
        _ if value.name().ends_with("_bytes") => "bytes",
        _ => "count",
    })
}

/// Copy the actual physical tree, node metrics and captured submission graphs.
/// This does not poll a stream, compile a kernel, read a device or synchronize it.
/// CPU-only/unexecuted/failed plans are supported; no success is inferred from a
/// retained graph. Source linkage is per fragment, not per kernel/expression.
///
/// Rejects excessive tree depth/size, text/metric/stage counts and inexact JSON
/// integers rather than exporting a truncated or misleading document.
pub fn execution_snapshot(
    plan: &Arc<dyn ExecutionPlan>,
    metadata: SnapshotMetadata<'_>,
) -> Result<ExecutionSnapshot> {
    if metadata.backend.trim().is_empty() {
        return Err(invalid("backend must not be empty"));
    }
    for value in [
        metadata.backend,
        metadata.sql,
        metadata.logical_plan,
        metadata.original_plan,
        metadata.result,
    ] {
        text(value)?;
    }
    let wall = u64::try_from(metadata.query_wall.as_nanos())
        .map_err(|_| invalid("query wall duration overflow"))?;
    integer(wall)?;
    let mut pending = vec![(plan.clone(), String::from("root"), 0)];
    let mut ordered = Vec::new();
    // Check depth before calling recursive DataFusion display implementations.
    while let Some((node, id, depth)) = pending.pop() {
        if depth > MAX_DEPTH || ordered.len() >= MAX_NODES {
            return Err(invalid("physical tree depth/node limit exceeded"));
        }
        for (i, child) in node.children().into_iter().enumerate().rev() {
            pending.push((child.clone(), format!("{id}.{i}"), depth + 1));
        }
        ordered.push((node, id));
    }
    let mut nodes = Vec::new();
    let mut fragments = Vec::new();
    let mut stage_count = 0;
    let mut metric_count = 0;
    let mut capture_count = 0;
    for (node, id) in ordered {
        let mut metrics = Vec::new();
        if let Some(set) = node.metrics() {
            for metric in set.iter() {
                let value = metric.value();
                if let Some(unit) = metric_unit(value) {
                    metric_count += 1;
                    if metric_count > MAX_METRICS {
                        return Err(invalid("metric limit exceeded"));
                    }
                    let name = format!(
                        "{} [partition={:?}, labels={:?}]",
                        value.name(),
                        metric.partition(),
                        metric.labels()
                    );
                    metrics.push(json!({"name":text(&name)?,
                        "value":integer(value.as_usize() as u64)?,"unit":unit}));
                }
            }
        }
        let fragment = if let Some(c) = node.downcast_ref::<CubeExec>() {
            Some((c.source_plan(), c.captured_stage_graphs()))
        } else {
            node.downcast_ref::<CubeAggregateExec>()
                .map(|c| (c.source_plan(), c.captured_stage_graphs()))
        };
        if let Some((source, partitions)) = fragment {
            let source_text = displayable(source.as_ref()).indent(true).to_string();
            fragments.push(json!({"node_id":id,"source_plan":text(&source_text)?,
                "captures":captures(partitions,&mut stage_count,&mut capture_count)?}));
        }
        let description = displayable(node.as_ref()).one_line().to_string();
        let children: Vec<_> = node
            .children()
            .iter()
            .enumerate()
            .map(|(i, _)| format!("{id}.{i}"))
            .collect();
        nodes.push(json!({"id":id,"name":text(node.name())?,
            "description":text(&description)?,"children":children,"metrics":metrics}));
    }
    let executed = displayable(plan.as_ref()).indent(true).to_string();
    let document = serde_json::to_string_pretty(&json!({
        "format":"cuberel-execution-v1","backend":metadata.backend,"sql":metadata.sql,
        "logical_plan":metadata.logical_plan,"original_plan":metadata.original_plan,
        "executed_plan":text(&executed)?,"result":metadata.result,
        "query_wall_ns":wall,"nodes":nodes,"fragments":fragments
    }))
    .map_err(|e| invalid(e.to_string()))?;
    if document.len() > MAX_FILE_BYTES {
        return Err(invalid("document exceeds 12 MiB"));
    }
    Ok(ExecutionSnapshot { document })
}

#[cfg(test)]
mod tests {
    use super::{captures, metric_unit};
    use crate::datafusion::CapturedPartition;
    use ::datafusion::physical_plan::metrics::{Count, Gauge, MetricValue, Time, Timestamp};
    #[test]
    fn standard_memory_metrics_keep_byte_units_without_name_suffixes() {
        let metric = MetricValue::PeakMemoryUsage {
            name: "peak_memory".into(),
            gauge: Gauge::new(),
        };
        assert_eq!(metric_unit(&metric), Some("bytes"));
        assert_eq!(
            metric_unit(&MetricValue::CurrentMemoryUsage(Gauge::new())),
            Some("bytes")
        );
        assert_eq!(
            metric_unit(&MetricValue::ElapsedCompute(Time::new())),
            Some("ns")
        );
        assert_eq!(
            metric_unit(&MetricValue::OutputRows(Count::new())),
            Some("count")
        );
        assert_eq!(
            metric_unit(&MetricValue::StartTimestamp(Timestamp::new())),
            None
        );
    }
    #[test]
    fn omitted_counters_must_remain_exact_in_the_viewer() {
        let captured = vec![CapturedPartition {
            partition: 0,
            omitted_requests: 1u64 << 53,
            requests: Vec::new(),
        }];
        assert!(
            captures(captured, &mut 0, &mut 0)
                .unwrap_err()
                .to_string()
                .contains("exact JavaScript")
        );
    }
}
