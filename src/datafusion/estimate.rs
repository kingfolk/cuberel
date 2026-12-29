//! Plan-time row estimates for the placement cost model
//! (`docs/experiments/roadmap-2026-12.md`, 阶段 3). Unlike [`super::global::row_bound`],
//! an estimate may be too low or too high: it only weighs placement, never
//! sizes a buffer or proves a contract.
//!
//! Filters over an immutable memory snapshot are estimated by evaluating them
//! on a sample of the snapshot; other filters keep DataFusion's default
//! selectivity. A hash join whose one side has unique keys is
//! estimated as the other side's rows times the fraction of the unique side's
//! source rows its own filters keep.
use super::{CubeExec, dictionary, global::row_bound, lineage, magic_set};
use ::datafusion::{
    arrow::compute::{cast, filter_record_batch, max, min},
    common::JoinType,
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ExecutionPlan,
        aggregates::AggregateExec,
        displayable,
        filter::FilterExec,
        joins::HashJoinExec,
        projection::ProjectionExec,
        sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
    },
};
use arrow_array::{
    Array, BooleanArray, RecordBatch, RecordBatchOptions, cast::AsArray, types::Int64Type,
};
use arrow_schema::DataType;
use cubecl::benchmark::Instant;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, Weak},
};

/// Snapshot batches a sample reads, spread evenly over the snapshot.
const SAMPLE_BATCHES: usize = 16;
/// Leading rows of each sampled batch. Small snapshots are read in full
/// within the same row budget, including a time dimension in a single batch.
const SAMPLE_ROWS: usize = 1024;
const MAX_DEPTH: usize = 64;

/// Estimated output rows of `plan` (all partitions), or `None` when neither
/// an estimate nor a bound is known.
pub(crate) fn rows(plan: &Arc<dyn ExecutionPlan>) -> Option<f64> {
    rows_at(plan, 0)
}

fn rows_at(plan: &Arc<dyn ExecutionPlan>, depth: usize) -> Option<f64> {
    if depth > MAX_DEPTH {
        return None;
    }
    if let Some(scan) = plan.downcast_ref::<DataSourceExec>() {
        let bound = row_bound(plan, depth).ok().map(|b| b as f64);
        // Files have no bound that holds, but know their rows.
        return bound.or_else(|| {
            let statistics = scan.data_source().partition_statistics(None).ok()?;
            statistics.num_rows.get_value().map(|&rows| rows as f64)
        });
    }
    if plan.is::<ProjectionExec>() || lineage::passthrough(plan) {
        return rows_at(plan.children()[0], depth + 1);
    }
    if let Some(rows) = Passing::remembered(plan) {
        return Some(rows);
    }
    if let Some((batches, scale)) = sample(plan, depth) {
        let kept: usize = batches.iter().map(RecordBatch::num_rows).sum();
        // No sampled row passing says only "fewer than one in the sample".
        let kept = if kept == 0 { 0.5 } else { kept as f64 };
        Passing::remember(plan, kept * scale);
        return Some(kept * scale);
    }
    if let Some(fragment) = plan.downcast_ref::<CubeExec>() {
        return rows_at(&fragment.source_plan(), depth + 1);
    }
    if let Some(aggregate) = plan.downcast_ref::<super::radix::RadixAggregateExec>() {
        return rows_at(&aggregate.source_plan(), depth + 1);
    }
    let radix = plan.is::<super::sort::RadixSortExec>();
    if radix || plan.is::<SortExec>() || plan.is::<SortPreservingMergeExec>() {
        let limit = plan.fetch().map_or(f64::INFINITY, |n| n as f64);
        return rows_at(plan.children()[0], depth + 1).map(|rows| rows.min(limit));
    }
    if let Some(join) = lineage::hash_join(plan) {
        let join: &HashJoinExec = join.downcast_ref().expect("hash join");
        if let Some(rows) = join_rows(join, depth) {
            return Some(rows);
        }
    }
    if let Some(agg) = plan.downcast_ref::<AggregateExec>()
        && !agg.group_expr().is_true_no_grouping()
    {
        // At most one group per input row; the bound may be tighter.
        let input = rows_at(agg.input(), depth + 1);
        let bound = row_bound(plan, depth).ok().map(|b| b as f64);
        return match (input, bound) {
            (Some(i), Some(b)) => Some(i.min(b)),
            (i, b) => i.or(b),
        };
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        // A filter over something the sample cannot reach (a HAVING over an
        // aggregate, say): DataFusion's own default selectivity.
        let kept = f64::from(filter.default_selectivity()) / 100.0;
        return rows_at(filter.input(), depth + 1).map(|r| r * kept);
    }
    row_bound(plan, depth).ok().map(|b| b as f64)
}

/// The fraction of `plan`'s source rows that reach its output: its estimate
/// over its bound, where the bound ignores filters.
fn kept(plan: &Arc<dyn ExecutionPlan>, depth: usize) -> Option<f64> {
    let bound = row_bound(plan, depth).ok()? as f64;
    let rows = rows_at(plan, depth)?;
    Some(if bound > 0.0 {
        (rows / bound).min(1.0)
    } else {
        0.0
    })
}

/// The estimated fraction of `plan`'s source rows that reach its output.
pub(super) fn kept_fraction(plan: &Arc<dyn ExecutionPlan>) -> Option<f64> {
    kept(plan, 0)
}

/// The estimated fraction of `join`'s probe rows whose key its build has: the
/// rows its build's filters keep, as if every source row had its own key.
pub(super) fn matched(join: &HashJoinExec) -> Option<f64> {
    kept_of_other(join, true, 0)
}

/// The fraction of the probe-side rows that find their row of the unique
/// side (the left one when `left`). A key set that already filtered the other
/// input ([`super::key_filter`]) drops none of its rows again.
fn kept_of_other(join: &HashJoinExec, left: bool, depth: usize) -> Option<f64> {
    let (mut side, other) = if left {
        (join.left(), join.right())
    } else {
        (join.right(), join.left())
    };
    while lineage::passthrough(side) {
        side = side.children()[0];
    }
    if let Some(filtered) = lineage::hash_join(side)
        && let semi = filtered
            .downcast_ref::<HashJoinExec>()
            .expect("a hash join")
        && *semi.join_type() == JoinType::RightSemi
        && semi.projection.is_none()
        && let [(set_key, filtered_key)] = semi.on()
        && let keys = lineage::key_columns(join, left)?
        && let Some(at) = keys.iter().position(|&k| {
            filtered_key
                .downcast_ref::<Column>()
                .is_some_and(|c| c.index() == k)
        })
        && let Some((source, _)) =
            magic_set::key_source(other, lineage::key_columns(join, !left)?[at], 0)
        && let Some(set_key) = set_key.downcast_ref::<Column>()
        && let Some((set, _)) = magic_set::key_source(semi.left(), set_key.index(), 0)
        && same_source(&source, &set)
    {
        return kept(semi.right(), depth + 1);
    }
    kept(side, depth + 1)
}

/// Whether two filtered tables are the same, by their display without the
/// columns kept: enough for an estimate.
fn same_source(a: &Arc<dyn ExecutionPlan>, b: &Arc<dyn ExecutionPlan>) -> bool {
    let shown = |plan: &Arc<dyn ExecutionPlan>| match plan.downcast_ref::<FilterExec>() {
        Some(f) => format!(
            "{}\n{}",
            f.predicate(),
            displayable(f.input().as_ref()).indent(true)
        ),
        None => displayable(plan.as_ref()).indent(true).to_string(),
    };
    shown(a) == shown(b)
}

/// The estimated range of the integer column `column` of `plan`: from the
/// smallest to the largest value of the snapshot column it comes from, among
/// the first and last rows of a sample of its batches.
pub(super) fn key_range(plan: &Arc<dyn ExecutionPlan>, column: usize) -> Option<f64> {
    let arrays = dictionary::snapshot_arrays(plan, column)?;
    let step = arrays.len().div_ceil(SAMPLE_BATCHES).max(1);
    let mut range: Option<(i64, i64)> = None;
    // The last batch too: keys often ascend.
    for keys in arrays.iter().step_by(step).chain(arrays.last()) {
        let rows = keys.len().min(SAMPLE_ROWS);
        for start in [0, keys.len() - rows] {
            let keys = cast(&keys.slice(start, rows), &DataType::Int64).ok()?;
            let keys = keys.as_primitive::<Int64Type>();
            if let (Some(low), Some(high)) = (min(keys), max(keys)) {
                let (l, h) = range.unwrap_or((low, high));
                range = Some((l.min(low), h.max(high)));
            }
        }
    }
    range.map(|(low, high)| high as f64 - low as f64 + 1.0)
}

fn join_rows(join: &HashJoinExec, depth: usize) -> Option<f64> {
    let (left, right) = (join.left(), join.right());
    let unique = |side: &Arc<dyn ExecutionPlan>, is_left: bool| {
        lineage::key_columns(join, is_left).is_some_and(|k| lineage::unique(side, &k, depth + 1))
    };
    let l = || rows_at(left, depth + 1);
    let r = || rows_at(right, depth + 1);
    let matches = || {
        Some(if unique(left, true) {
            r()? * kept_of_other(join, true, depth)?
        } else if unique(right, false) {
            l()? * kept_of_other(join, false, depth)?
        } else {
            l()?.max(r()?)
        })
    };
    Some(match join.join_type() {
        JoinType::Inner => matches()?,
        JoinType::LeftSemi => l()? * kept(right, depth + 1)?,
        JoinType::RightSemi => r()? * kept(left, depth + 1)?,
        JoinType::LeftAnti => l()? * (1.0 - kept(right, depth + 1)?),
        JoinType::RightAnti => r()? * (1.0 - kept(left, depth + 1)?),
        JoinType::Left => matches()?.max(l()?),
        JoinType::Right => matches()?.max(r()?),
        JoinType::LeftMark => l()?,
        JoinType::RightMark => r()?,
        JoinType::Full => l()?.max(r()?),
    })
}

/// The estimated rows of a filter, or a chain of them, over a snapshot. Each
/// of a dozen rewrites and placement decisions asks for the same few filters
/// again.
struct Passing {
    /// Each filter's predicate and projection, the topmost first.
    filters: Vec<(Arc<dyn PhysicalExpr>, Option<Vec<usize>>)>,
    /// The columns they read, in the snapshot's first and last batch.
    arrays: Vec<Weak<dyn Array>>,
    batches: usize,
    source_rows: usize,
    rows: f64,
}

static PASSING: Mutex<VecDeque<Passing>> = Mutex::new(VecDeque::new());
const PASSING_ENTRIES: usize = 64;

impl Passing {
    /// Of a chain of filters over a memory snapshot; its estimate is unset.
    fn new(plan: &Arc<dyn ExecutionPlan>) -> Option<Self> {
        let mut filters = vec![];
        let mut input = plan;
        while let Some(filter) = input.downcast_ref::<FilterExec>() {
            let projection = filter.projection().as_ref().map(|p| p.to_vec());
            filters.push((filter.predicate().clone(), projection));
            input = filter.input();
        }
        while lineage::passthrough(input) {
            input = input.children()[0];
        }
        let memory = (input.downcast_ref::<DataSourceExec>()?)
            .data_source()
            .downcast_ref::<MemorySourceConfig>()?;
        let all = || memory.partitions().iter().flatten();
        let (first, last) = (all().next()?, all().next_back()?);
        // The columns a filter above another reads are not the snapshot's.
        let columns = match &filters[..] {
            [] => return None,
            [(predicate, _)] => dictionary::columns(predicate),
            _ => (0..input.schema().fields().len()).collect(),
        };
        let mut arrays = vec![];
        for batch in [first, last] {
            for &c in &columns {
                let c = memory.projection().as_ref().map_or(c, |p| p[c]);
                arrays.push(Arc::downgrade(batch.columns().get(c)?));
            }
        }
        (!arrays.is_empty()).then(|| Self {
            filters,
            arrays,
            batches: all().count(),
            source_rows: all().map(RecordBatch::num_rows).sum(),
            rows: 0.0,
        })
    }

    fn same(&self, other: &Self) -> bool {
        self.batches == other.batches
            && self.source_rows == other.source_rows
            && self.arrays.len() == other.arrays.len()
            // `other` is of a live plan, and a weak handle keeps an address
            // from being used again.
            && (self.arrays.iter().zip(&other.arrays)).all(|(a, b)| a.ptr_eq(b))
            && self.filters.len() == other.filters.len()
            && (self.filters.iter().zip(&other.filters))
                .all(|((p, a), (q, b))| p.as_ref() == q.as_ref() && a == b)
    }

    fn remembered(plan: &Arc<dyn ExecutionPlan>) -> Option<f64> {
        let new = Self::new(plan)?;
        let known = PASSING.lock().unwrap();
        known.iter().find(|p| p.same(&new)).map(|p| p.rows)
    }

    fn remember(plan: &Arc<dyn ExecutionPlan>, rows: f64) {
        let Some(new) = Self::new(plan) else { return };
        let mut known = PASSING.lock().unwrap();
        known.truncate(PASSING_ENTRIES - 1);
        known.push_front(Self { rows, ..new });
    }
}

/// Milliseconds one thread takes for all rows of the filters that `plan`
/// starts with, timed on a [`sample`]; 0 for those over anything else.
pub(super) fn filters_ms(plan: &Arc<dyn ExecutionPlan>) -> f64 {
    let (mut at, mut ms) = (plan, 0.0);
    loop {
        if let Some(filter) = at.downcast_ref::<FilterExec>() {
            if let Some((batches, scale)) = sample(filter.input(), 0) {
                let mut times = Vec::with_capacity(batches.len());
                for batch in &batches {
                    let start = Instant::now();
                    if filter.predicate().evaluate(batch).is_err() {
                        return ms;
                    }
                    times.push(start.elapsed().as_secs_f64() * 1e3);
                }
                // The median: one may have been interrupted.
                times.sort_by(f64::total_cmp);
                let median = times.get(times.len() / 2).copied().unwrap_or(0.0);
                ms += median * times.len() as f64 * scale;
            }
        } else if !(at.is::<ProjectionExec>() || lineage::passthrough(at)) {
            return ms;
        }
        at = at.children()[0];
    }
}

/// Sampled output batches of `plan` and the source rows each sampled row
/// stands for, when `plan` is a chain of filters and projections over an
/// immutable memory snapshot.
pub(super) fn sample(
    plan: &Arc<dyn ExecutionPlan>,
    depth: usize,
) -> Option<(Vec<RecordBatch>, f64)> {
    if depth > MAX_DEPTH {
        return None;
    }
    if let Some(source) = plan.downcast_ref::<DataSourceExec>() {
        let all = super::narrow::Batches::of(source)?;
        let total = super::narrow::snapshot_rows(source)?;
        let complete = total <= SAMPLE_BATCHES * SAMPLE_ROWS;
        let step = if complete {
            1
        } else {
            all.len().div_ceil(SAMPLE_BATCHES).max(1)
        };
        let rows = if complete { usize::MAX } else { SAMPLE_ROWS };
        let batches = (0..all.len())
            .step_by(step)
            .map(|i| all.head(i, rows))
            .collect::<Option<Vec<_>>>()?;
        let taken: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let scale = if taken == 0 {
            0.0
        } else {
            total as f64 / taken as f64
        };
        return Some((batches, scale));
    }
    if lineage::passthrough(plan) {
        return sample(plan.children()[0], depth + 1);
    }
    if let Some(fragment) = plan.downcast_ref::<CubeExec>() {
        return sample(&fragment.source_plan(), depth + 1);
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let (input, scale) = sample(filter.input(), depth + 1)?;
        let batches = input
            .iter()
            .map(|b| {
                let mask = filter
                    .predicate()
                    .evaluate(b)
                    .ok()?
                    .into_array(b.num_rows())
                    .ok()?;
                let mask = mask.as_any().downcast_ref::<BooleanArray>()?;
                let kept = filter_record_batch(b, mask).ok()?;
                match filter.projection() {
                    Some(cols) => kept.project(cols.as_ref()).ok(),
                    None => Some(kept),
                }
            })
            .collect::<Option<Vec<_>>>()?;
        return Some((batches, scale));
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let (input, scale) = sample(projection.input(), depth + 1)?;
        let batches = input
            .iter()
            .map(|b| {
                let columns = projection
                    .expr()
                    .iter()
                    .map(|e| e.expr.evaluate(b).ok()?.into_array(b.num_rows()).ok())
                    .collect::<Option<Vec<_>>>()?;
                RecordBatch::try_new_with_options(
                    plan.schema(),
                    columns,
                    &RecordBatchOptions::new().with_row_count(Some(b.num_rows())),
                )
                .ok()
            })
            .collect::<Option<Vec<_>>>()?;
        return Some((batches, scale));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::prelude::SessionContext;
    use arrow_array::{ArrayRef, Int32Array};

    #[tokio::test]
    async fn small_ordered_dimension_estimate_reads_its_tail() {
        let ctx = SessionContext::new();
        let batch = RecordBatch::try_from_iter([(
            "date_key",
            Arc::new(Int32Array::from_iter_values(0..3000)) as ArrayRef,
        )])
        .unwrap();
        ctx.register_batch("dates", batch).unwrap();
        let plan = ctx
            .sql("SELECT date_key FROM dates WHERE date_key >= 2000")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        assert_eq!(rows(&plan), Some(1000.0));
    }

    /// In a browser, a `YieldExec` is above each scan. The same rows are
    /// expected, and a filter seen without it is not evaluated again.
    #[tokio::test]
    async fn estimates_read_through_yields() {
        use super::super::yields::OneThreadRule;
        use ::datafusion::{
            common::config::ConfigOptions, physical_optimizer::PhysicalOptimizerRule,
        };
        let ctx = SessionContext::new();
        let ids = Arc::new(Int32Array::from_iter_values(0..300)) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", ids)]).unwrap();
        ctx.register_batch("t", batch).unwrap();
        for (sql, expected) in [
            ("SELECT id FROM t WHERE id < 7", 7.0),
            ("SELECT id FROM t WHERE id < 9 ORDER BY id", 9.0),
            (
                "SELECT a.id FROM t a JOIN (SELECT DISTINCT id FROM t WHERE id < 11) b \
                 ON a.id = b.id",
                11.0,
            ),
        ] {
            let plan = ctx.sql(sql).await.unwrap();
            let plan = plan.create_physical_plan().await.unwrap();
            let yielding = OneThreadRule.optimize(plan.clone(), &ConfigOptions::new());
            let yielding = yielding.unwrap();
            let shown = displayable(yielding.as_ref()).indent(true).to_string();
            assert!(shown.contains("YieldExec"), "{shown}");
            assert_eq!(rows(&plan), Some(expected), "{shown}");
            if plan.is::<FilterExec>() {
                assert_eq!(Passing::remembered(&yielding), Some(expected), "{shown}");
            }
            assert_eq!(rows(&yielding), Some(expected), "{shown}");
        }
    }
}
