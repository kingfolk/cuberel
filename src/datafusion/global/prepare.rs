//! Host filtering of an aggregate's input partitions, in parallel.
//!
//! An aggregate region absorbs the filters below it, so the device evaluates
//! them, but the host still narrowed and uploaded every source row, on one
//! thread behind the [`CoalescePartitionsExec`] that merges the partitions.
//! TPC-H Q6 and Q15 keep 2-4% of lineitem. Here each partition encodes its
//! batches and applies the absorbed filters with DataFusion's own predicates
//! on its own task, while they keep few rows: it samples the first
//! [`SAMPLE_ROWS`] rows and stops once more than one in [`KEEP_RATIO`] passed
//! (Q1's filter keeps 98%). The aggregate consumes the batches in arrival
//! order, as it did the merge's; every device aggregate (COUNT, SUM, MIN, MAX,
//! and the grouped table) is order-independent.
//!
//! The device still applies every filter, so a filtered batch reaches the
//! same aggregates; it only carries fewer rows. Predicates run in plan order,
//! each on the rows the ones before it kept, as their `FilterExec`s did.
use super::GlobalPlan;
use crate::datafusion::{exec::execution, observation::Observation};
use ::datafusion::{
    arrow::compute::{filter, filter_record_batch, take_record_batch},
    common::Result,
    execution::TaskContext,
    physical_plan::{
        ExecutionPlanProperties, SendableRecordBatchStream,
        coalesce_partitions::CoalescePartitionsExec, stream::RecordBatchReceiverStreamBuilder,
    },
};
use arrow_array::{Array, BooleanArray, RecordBatch, UInt32Array};
use futures::StreamExt;
use std::sync::Arc;
use tokio::sync::mpsc::Sender;

/// Source rows a partition filters on the host before it decides whether to
/// keep doing so.
const SAMPLE_ROWS: usize = 1 << 16;
/// Host filtering stays on while at most one in `KEEP_RATIO` sampled rows
/// passed.
const KEEP_RATIO: usize = 4;

/// The plan's input with each partition encoded ([`GlobalPlan::input_batch`])
/// and host-filtered on its own task, merged in arrival order; `None` when
/// the region absorbed no filter or its input is not a merge of several
/// partitions.
pub(crate) fn filter_partitions(
    plan: &Arc<GlobalPlan>,
    context: Arc<TaskContext>,
    observation: Arc<Observation>,
) -> Result<Option<SendableRecordBatchStream>> {
    if plan.host_filters.is_empty() {
        return Ok(None);
    }
    let Some(merge) = plan.input.downcast_ref::<CoalescePartitionsExec>() else {
        return Ok(None);
    };
    let child = merge.input().clone();
    let partitions = child.output_partitioning().partition_count();
    if partitions < 2 {
        return Ok(None);
    }
    let mut builder = RecordBatchReceiverStreamBuilder::new(plan.input_schema.clone(), partitions);
    for partition in 0..partitions {
        let input = child.execute(partition, context.clone())?;
        let tx = builder.tx();
        let plan = plan.clone();
        let observation = observation.clone();
        builder.spawn(async move {
            prepare(input, plan, observation, tx).await;
            Ok(())
        });
    }
    Ok(Some(builder.build()))
}

/// One partition's encoded batches, filtered while the filters keep few rows.
async fn prepare(
    mut input: SendableRecordBatchStream,
    plan: Arc<GlobalPlan>,
    observation: Arc<Observation>,
    tx: Sender<Result<RecordBatch>>,
) {
    let mut host_filter = true;
    let (mut sampled, mut kept) = (0, 0);
    while let Some(next) = input.next().await {
        let batch = match next {
            Ok(batch) if batch.num_rows() == 0 => continue,
            Ok(batch) => batch,
            Err(e) => {
                let _ = tx.send(Err(e)).await;
                return;
            }
        };
        let rows = batch.num_rows();
        let prepared = (|| {
            // Encode the snapshot arrays before any filter copies them: the
            // dictionaries recognize those arrays.
            let encoded = plan.input_batch(&batch)?;
            if !host_filter {
                return Ok(encoded);
            }
            let selected = select(&plan, &batch)?;
            sampled += rows;
            kept += selected.rows;
            if sampled >= SAMPLE_ROWS && kept * KEEP_RATIO > sampled {
                host_filter = false;
            }
            observation.add("host_filtered_rows", (rows - selected.rows) as u64);
            selected.apply(&encoded)
        })();
        let failed = prepared.is_err();
        if matches!(&prepared, Ok(b) if b.num_rows() == 0) {
            continue;
        }
        if tx.send(prepared).await.is_err() || failed {
            return;
        }
    }
}

/// The rows of one source batch that pass every absorbed filter.
struct Selection {
    rows: usize,
    /// One filter's mask over the batch, or the kept row indices after
    /// several.
    keep: Keep,
}
enum Keep {
    All,
    Mask(BooleanArray),
    Rows(UInt32Array),
}
impl Selection {
    fn apply(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        match &self.keep {
            Keep::All => Ok(batch.clone()),
            Keep::Mask(mask) => filter_record_batch(batch, mask).map_err(execution),
            Keep::Rows(rows) => take_record_batch(batch, rows).map_err(execution),
        }
    }
}

/// A NULL predicate result drops the row, as in `FilterExec`.
fn select(plan: &GlobalPlan, batch: &RecordBatch) -> Result<Selection> {
    let mut current = batch.clone();
    let mut rows: Option<UInt32Array> = None;
    let mut first: Option<BooleanArray> = None;
    for (i, predicate) in plan.host_filters.iter().enumerate() {
        let mask = predicate
            .evaluate(&current)?
            .into_array(current.num_rows())?;
        let mask = mask
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or_else(|| execution("filter predicate is not boolean"))?
            .clone();
        let last = i + 1 == plan.host_filters.len();
        if i == 0 && last {
            first = Some(mask);
            break;
        }
        let indices = rows.unwrap_or_else(|| (0..batch.num_rows() as u32).collect());
        let kept = filter(&indices, &mask).map_err(execution)?;
        rows = Some(
            kept.as_any()
                .downcast_ref::<UInt32Array>()
                .expect("u32 indices")
                .clone(),
        );
        if !last {
            current = filter_record_batch(&current, &mask).map_err(execution)?;
        }
    }
    Ok(match (first, rows) {
        (Some(mask), _) => {
            let count = mask.true_count();
            if count == batch.num_rows() {
                Selection {
                    rows: count,
                    keep: Keep::All,
                }
            } else {
                Selection {
                    rows: count,
                    keep: Keep::Mask(mask),
                }
            }
        }
        (None, Some(rows)) => Selection {
            rows: rows.len(),
            keep: Keep::Rows(rows),
        },
        (None, None) => Selection {
            rows: batch.num_rows(),
            keep: Keep::All,
        },
    })
}
