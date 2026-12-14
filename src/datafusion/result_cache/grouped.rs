//! G32: retain the group operator's input, before any filters, aggregate
//! expressions or device work. A group has one reader of the entire join,
//! so one decision and one writer cover all its source partitions.
use super::{Builder, CachedJoinResultExec, JoinResultCache, Key, Part, batch_buffers, detached};
use crate::datafusion::global::GlobalPlan;
use ::datafusion::{
    common::Result,
    execution::TaskContext,
    physical_plan::{
        ChildrenPropertiesMode, ReplaceChildrenOptions, SendableRecordBatchStream,
        coalesce_partitions::CoalescePartitionsExec, metrics::MetricBuilder,
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::RecordBatch;
use arrow_schema::DataType;
use std::sync::Arc;

pub(crate) struct Input {
    pub stream: SendableRecordBatchStream,
    pub replay: bool,
    pub writer: Option<Writer>,
}

fn layout(plan: &GlobalPlan, rows: usize) -> Option<(&CachedJoinResultExec, Key)> {
    if plan.snapshot.is_some()
        || plan.input.fetch().is_some()
        || !plan
            .input_schema
            .fields()
            .iter()
            .any(|f| matches!(f.data_type(), DataType::Decimal128(1..=18, _)))
    {
        return None;
    }
    let root = plan
        .input
        .downcast_ref::<CoalescePartitionsExec>()
        .map_or(&plan.input, |c| c.input());
    let join = root.downcast_ref::<CachedJoinResultExec>()?;
    if !join.cache.compact {
        return None;
    }
    // A private key cannot collide with raw join output. Device fields alone
    // omit storage offsets and dictionary code assignments. Weak identities
    // invalidate the entry when a dictionary is rebuilt or evicted.
    let mut b = Builder {
        prepared: false,
        parts: join.key.parts.clone(),
    };
    b.push(Part::Tag("group_requests_v1"))?;
    b.push(Part::Num(rows as u64))?;
    b.push(Part::Schema(plan.input_schema.clone()))?;
    b.push(Part::Schema(plan.device_schema.clone()))?;
    for (&i, field) in plan.columns.iter().zip(plan.device_schema.fields()) {
        b.push(Part::Num(i as u64))?;
        let base = plan
            .stored
            .get(field.name())
            .map_or(0, |s| s.storage.base());
        b.push(Part::Num(base as u64))?;
        if let Some(d) = plan.dictionaries.get(&i) {
            b.push(Part::Dictionary(Arc::downgrade(d)))?;
        }
    }
    Some((
        join,
        Key {
            parts: b.parts,
            partitions: 1,
        },
    ))
}

pub(crate) fn open(plan: &GlobalPlan, rows: usize, task: Arc<TaskContext>) -> Result<Input> {
    let Some((join, key)) = layout(plan, rows) else {
        return Ok(Input {
            stream: plan.input.execute(0, task)?,
            replay: false,
            writer: None,
        });
    };
    if let Some(entry) = join.cache.get(&key) {
        let batches = entry.partitions[0].clone();
        MetricBuilder::new(&join.metrics)
            .counter("result_cache_group_requests", 0)
            .add(batches.len());
        MetricBuilder::new(&join.metrics)
            .counter("result_cache_rows", 0)
            .add(batches.iter().map(RecordBatch::num_rows).sum());
        let stream = RecordBatchStreamAdapter::new(
            plan.device_schema.clone(),
            futures::stream::iter(batches.into_iter().map(Ok)),
        );
        return Ok(Input {
            stream: Box::pin(stream),
            replay: true,
            writer: None,
        });
    }
    // Keep the original coalescing semantics on a miss. Only the group's
    // private copy is collected, never both it and the wide join result.
    let input = if plan.input.is::<CoalescePartitionsExec>() {
        plan.input.clone().replace_children(
            vec![join.input().clone()],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?
    } else {
        join.input().clone()
    };
    let limit = join.cache.max_bytes().saturating_sub(key.bytes());
    let writer = if limit == 0 {
        join.cache.refuse();
        None
    } else {
        Some(Writer {
            cache: join.cache.clone(),
            key: Arc::new(key),
            limit,
            bytes: 0,
            batches: vec![],
        })
    };
    Ok(Input {
        stream: input.execute(0, task)?,
        replay: false,
        writer,
    })
}

/// Dropping an incomplete or failed execution publishes nothing.
pub(crate) struct Writer {
    cache: JoinResultCache,
    key: Arc<Key>,
    limit: u64,
    bytes: u64,
    batches: Vec<RecordBatch>,
}
impl Writer {
    pub fn append(mut self, request: &RecordBatch) -> Option<Self> {
        let copy = detached(request)?;
        let bytes = batch_buffers(&copy)
            .values()
            .copied()
            .fold(256u64, u64::saturating_add);
        if bytes > self.limit - self.bytes {
            self.cache.refuse();
            return None;
        }
        self.bytes += bytes;
        self.batches.push(copy);
        Some(self)
    }
    pub fn commit(self) {
        self.cache.insert(self.key, vec![self.batches], self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::{JoinResultCache, Key, Part, Writer};
    use arrow_array::{ArrayRef, Int64Array, RecordBatch};
    use std::sync::Arc;

    #[test]
    fn canceled_or_over_budget_writer_never_publishes_a_prefix() {
        let cache = JoinResultCache::new_compact(64 << 10, 1);
        let key = Arc::new(Key {
            parts: vec![Part::Tag("test")],
            partitions: 1,
        });
        let batch = RecordBatch::try_from_iter([(
            "v",
            Arc::new(Int64Array::from(vec![1; 256])) as ArrayRef,
        )])
        .unwrap();
        let new = || Writer {
            cache: cache.clone(),
            key: key.clone(),
            limit: 3000,
            bytes: 0,
            batches: vec![],
        };
        drop(new().append(&batch).unwrap());
        assert_eq!(cache.stats().entries, 0);
        assert!(new().append(&batch).unwrap().append(&batch).is_none());
        assert_eq!((cache.stats().entries, cache.stats().refused), (0, 1));
        new().append(&batch).unwrap().commit();
        assert_eq!(cache.stats().entries, 1);
        let hit = cache.get(&key).unwrap();
        cache.clear();
        assert_eq!(hit.partitions[0], [batch]);
        assert_eq!(cache.stats().host_bytes, 0);
    }
}
