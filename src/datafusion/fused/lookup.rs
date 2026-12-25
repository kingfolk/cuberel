//! The joins of a fused aggregate: small tables with one row per key, looked
//! up by the key's value.
use super::{
    groups::{Groups, Part, Rows, bits_for},
    kernel::{BLOCK, Stored, Values, each},
    worker::values,
};
use crate::{
    datafusion::{SharedViewsExec, estimate, global::row_bound, lineage},
    group::Numbers,
};
use ::datafusion::{
    common::{JoinType, NullEquality, Result, exec_datafusion_err, runtime::SpawnedTask},
    execution::{TaskContext, memory_pool::MemoryConsumer, memory_pool::MemoryReservation},
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, Partitioning,
        ReplaceChildrenOptions,
        aggregates::AggregateExec,
        coalesce_partitions::CoalescePartitionsExec,
        common::collect,
        filter::FilterExec,
        joins::{HashJoinExec, PartitionMode},
        projection::ProjectionExec,
        repartition::RepartitionExec,
    },
};
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_buffer::NullBuffer;
use arrow_schema::DataType;
use futures::{FutureExt, future::try_join_all};
use std::sync::Arc;

/// Most values between the smallest and the largest key: a table has a place
/// for each.
pub(crate) const MAX_RANGE: i128 = 16 << 20;

/// A join of the rows with at most one row each of another plan.
#[derive(Clone, Debug)]
pub(crate) struct Lookup {
    /// The key among the input's columns.
    pub(crate) key: usize,
    /// The other plan, in one partition, and its key.
    pub(crate) build: Arc<dyn ExecutionPlan>,
    pub(crate) build_key: usize,
    /// The columns of `build` that are grouped by.
    pub(crate) columns: Vec<usize>,
}

/// The left input of `join`, without what only prepares it for a hash table.
pub(super) fn build(join: &HashJoinExec) -> &Arc<dyn ExecutionPlan> {
    match join.left().downcast_ref::<SharedViewsExec>() {
        Some(shared) => shared.children()[0],
        None => join.left(),
    }
}

/// The build's key column when `join` only keeps or drops each row of its
/// right input, and gives it the columns of one row of the left.
pub(super) fn supported(join: &HashJoinExec) -> Option<usize> {
    let [(left, _)] = join.on() else {
        return None;
    };
    let key = left.downcast_ref::<Column>()?.index();
    let build = build(join);
    let integer = matches!(
        build.schema().field(key).data_type(),
        DataType::Int32 | DataType::Int64 | DataType::Date32
    );
    let semi = *join.join_type() == JoinType::RightSemi;
    (integer
        && (semi || *join.join_type() == JoinType::Inner)
        && *join.partition_mode() == PartitionMode::CollectLeft
        && build.output_partitioning().partition_count() == 1
        && join.filter().is_none()
        && join.fetch().is_none()
        && join.null_equality() == NullEquality::NullEqualsNothing
        && lineage::column_range(build, key, 0).is_some_and(|r| r.hi - r.lo < MAX_RANGE)
        && (semi || lineage::unique(build, &[key], 0)))
    .then_some(key)
}

/// `plan` with the largest of the tables that its joins read on their right,
/// from where the rows of the left are looked up. `None` when it is there.
///
/// A join collects the input that is expected to have fewer rows, and with
/// selective filters that is what is left of the largest table.
pub(super) fn largest_right(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
    let over = |children| {
        let options = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
        plan.clone().replace_children(children, options).ok()
    };
    if plan.is::<AggregateExec>() || plan.is::<FilterExec>() || plan.is::<ProjectionExec>() {
        return over(vec![largest_right(plan.children()[0])?]);
    }
    let join = plan.downcast_ref::<HashJoinExec>()?;
    let rows = |plan| row_bound(plan, 0).ok();
    let turn = *join.join_type() == JoinType::Inner
        && *join.partition_mode() == PartitionMode::CollectLeft
        && join.filter().is_none()
        && join.fetch().is_none()
        && rows(join.left())? > rows(join.right())?;
    if !turn {
        return over(vec![join.left().clone(), largest_right(join.right())?]);
    }
    let mut largest = join.left();
    while largest.is::<SharedViewsExec>() || largest.is::<CoalescePartitionsExec>() {
        largest = largest.children()[0];
    }
    let largest = largest_right(largest).unwrap_or_else(|| largest.clone());
    let mut build = join.right().clone();
    // Its rows were spread over the partitions of the join only.
    while let Some(spread) = build.downcast_ref::<RepartitionExec>()
        && matches!(spread.partitioning(), Partitioning::RoundRobinBatch(_))
    {
        build = spread.input().clone();
    }
    if build.output_partitioning().partition_count() > 1 {
        build = Arc::new(CoalescePartitionsExec::new(build));
    }
    // A new one: DataFusion does not swap the inputs of a join once it made a
    // filter for its right input from the keys of the left.
    let [left, right] = [join.left(), join.right()].map(|side| side.schema().fields().len());
    let columns = match &join.projection {
        Some(columns) => columns.to_vec(),
        None => (0..left + right).collect(),
    };
    let swapped = |c: usize| if c < left { c + right } else { c - left };
    let join = HashJoinExec::try_new(
        build,
        largest,
        (join.on().iter().map(|(l, r)| (r.clone(), l.clone()))).collect(),
        None,
        &JoinType::Inner,
        Some(columns.into_iter().map(swapped).collect()),
        PartitionMode::CollectLeft,
        join.null_equality(),
        false,
    );
    Some(Arc::new(join.ok()?))
}

impl Lookup {
    /// About how many keys the build would have without filters, and so what
    /// part of all rows finds one.
    pub(crate) fn passing(&self) -> Option<(f64, f64)> {
        let range = lineage::column_range(&self.build, self.build_key, 0)?;
        let rows = row_bound(&self.build, 0).ok()? as f64;
        let keys = rows.min((range.hi - range.lo + 1) as f64).max(1.0);
        let found = estimate::rows(&self.build)?;
        Some((keys, (found / keys).min(1.0)))
    }
}

/// The rows of a build, by their key.
pub(crate) struct Table {
    /// The smallest key.
    pub(crate) low: i64,
    /// For every key from `low`, the number of its row's group; 0 where there
    /// is no row. The last one is for all other values.
    pub(crate) numbers: Numbers,
    /// The distinct values of the columns grouped by, numbered from 1.
    groups: Groups,
    /// The largest number.
    pub(crate) last: usize,
    /// How many keys have a row.
    pub(crate) rows: usize,
    _memory: MemoryReservation,
}

/// Fewest rows of a build that a task numbers.
const NUMBERED_ROWS: usize = 32 << 10;

/// The groups of some of a build's rows.
struct Numbered {
    groups: Groups,
    /// The number of each row's group.
    numbers: Vec<u16>,
}

impl Numbered {
    /// Number the values that the rows of `batches` have in `columns`, in up to
    /// `tasks` tasks. `None` when they are more than [`Groups`] holds.
    async fn collect(
        batches: &[RecordBatch],
        columns: &[usize],
        tasks: usize,
    ) -> Result<Option<Self>> {
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let tasks = (rows / NUMBERED_ROWS).clamp(1, tasks.max(1));
        if tasks == 1 {
            return Self::new(batches, columns);
        }
        let parts = batches.chunks(batches.len().div_ceil(tasks)).map(|part| {
            let (part, columns) = (part.to_vec(), columns.to_vec());
            SpawnedTask::spawn(async move { Self::new(&part, &columns) })
                .join()
                .map(|part| part.map_err(|e| exec_datafusion_err!("numbering a build: {e}"))?)
        });
        let parts = try_join_all(parts).await?;
        let types: Vec<_> = (columns.iter())
            .map(|&c| batches[0].column(c).data_type().clone())
            .collect();
        let mut all: Option<Self> = None;
        for part in parts {
            let Some(part) = part else { return Ok(None) };
            match &mut all {
                None => all = Some(part),
                Some(all) => {
                    if !all.append(&part, &types)? {
                        return Ok(None);
                    }
                }
            }
        }
        Ok(all)
    }

    fn new(batches: &[RecordBatch], columns: &[usize]) -> Result<Option<Self>> {
        let mut groups = Groups::new(columns.len());
        let mut numbers = Vec::with_capacity(batches.iter().map(RecordBatch::num_rows).sum());
        let mut block = [0; BLOCK];
        for batch in batches {
            for start in (0..batch.num_rows()).step_by(BLOCK) {
                let n = BLOCK.min(batch.num_rows() - start);
                let values: Vec<Part> = (columns.iter())
                    .map(|&c| Part::Values(batch.column(c).slice(start, n)))
                    .collect();
                if !groups.assign(&values, Rows::All(n), &mut block)? {
                    return Ok(None);
                }
                numbers.extend_from_slice(&block[..n]);
            }
        }
        Ok(Some(Self { groups, numbers }))
    }

    /// Add the rows of `other`, whose columns have these `types`; false when
    /// there are too many groups.
    fn append(&mut self, other: &Self, types: &[DataType]) -> Result<bool> {
        let of_other: Vec<usize> = (1..=other.groups.len()).collect();
        let mut here = vec![0; 1];
        let mut block = [0; BLOCK];
        for some in of_other.chunks(BLOCK) {
            let values: Vec<Part> = (types.iter().enumerate())
                .map(|(c, data_type)| Ok(Part::Values(other.groups.array(c, data_type, some)?)))
                .collect::<Result<_>>()?;
            if !self
                .groups
                .assign(&values, Rows::All(some.len()), &mut block)?
            {
                return Ok(false);
            }
            here.extend_from_slice(&block[..some.len()]);
        }
        let numbers = other.numbers.iter().map(|&n| here[usize::from(n)]);
        self.numbers.extend(numbers);
        Ok(true)
    }
}

/// Runs `$body` with `$codes` as the slice of a table's numbers.
macro_rules! numbers {
    ($table:expr, $codes:ident => $body:expr) => {
        match &$table.numbers {
            Numbers::Bytes($codes) => $body,
            Numbers::Words($codes) => $body,
        }
    };
}

/// The number of `key` among `numbers`.
#[inline(always)]
fn number<N: Copy + Into<u16>, T: Stored>(numbers: &[N], low: i64, key: T) -> u16 {
    let last = numbers.len() - 1;
    let at = (key.word().wrapping_sub(low) as u64).min(last as u64) as usize;
    numbers[at].into()
}

impl Table {
    /// Run the build of `lookup`. `None` when its columns have more distinct
    /// values than [`Groups`] holds.
    pub(crate) async fn collect(lookup: &Lookup, task: &Arc<TaskContext>) -> Result<Option<Self>> {
        let batches = collect(lookup.build.execute(0, task.clone())?).await?;
        let memory = MemoryConsumer::new("FusedAggregateExec").register(task.memory_pool());
        let numbered = match &lookup.columns[..] {
            [] => None,
            columns => {
                let tasks = task.session_config().target_partitions();
                match Numbered::collect(&batches, columns, tasks).await? {
                    Some(numbered) => Some(numbered),
                    None => return Ok(None),
                }
            }
        };
        Self::new(&batches, lookup.build_key, numbered, memory)
    }

    /// `numbered` are the rows' groups, when columns are grouped by.
    fn new(
        batches: &[RecordBatch],
        key: usize,
        numbered: Option<Numbered>,
        memory: MemoryReservation,
    ) -> Result<Option<Self>> {
        let mut range: Option<(i64, i64)> = None;
        for batch in batches {
            let (keys, nulls) = keys(batch.column(key))?;
            each!(keys, keys => for (i, key) in keys.iter().enumerate() {
                if nulls.is_none_or(|nulls| nulls.is_valid(i)) {
                    let key = key.word();
                    range = Some(range.map_or((key, key), |(l, h)| (l.min(key), h.max(key))));
                }
            });
        }
        let places = match range {
            None => 0,
            Some((low, high)) => i128::from(high) - i128::from(low) + 1,
        };
        if places > MAX_RANGE {
            return Ok(None);
        }
        let (low, places) = (range.map_or(0, |(low, _)| low), places as usize + 1);
        memory.try_grow(places * size_of::<u16>())?;
        let mut numbers = vec![0_u16; places];
        let mut start = 0;
        for batch in batches {
            let (keys, nulls) = self::keys(batch.column(key))?;
            let end = start + batch.num_rows();
            let of = numbered.as_ref().map(|n| &n.numbers[start..end]);
            each!(keys, keys => for (i, key) in keys.iter().enumerate() {
                if nulls.is_none_or(|nulls| nulls.is_valid(i)) {
                    numbers[key.word().wrapping_sub(low) as usize] = of.map_or(1, |of| of[i]);
                }
            });
            start = end;
        }
        let (groups, last) = match numbered {
            Some(Numbered { groups, .. }) => {
                let last = groups.len();
                (groups, last)
            }
            None => (Groups::new(0), 1),
        };
        let rows = numbers.iter().filter(|&&n| n != 0).count();
        let numbers = if last <= u8::MAX.into() {
            memory.shrink(places);
            Numbers::Bytes(numbers.into_iter().map(|n| n as u8).collect())
        } else {
            Numbers::Words(numbers)
        };
        Ok(Some(Self {
            low,
            numbers,
            groups,
            last,
            rows,
            _memory: memory,
        }))
    }

    pub(crate) fn bytes(&self) -> usize {
        match &self.numbers {
            Numbers::Bytes(numbers) => numbers.len(),
            Numbers::Words(numbers) => numbers.len() * 2,
        }
    }

    /// Clears `keep` where a key of the block has no row.
    pub(super) fn mark(&self, keys: Values, nulls: Option<&NullBuffer>, keep: &mut [u8]) {
        each!(keys, keys => numbers!(self, numbers => {
            for (keep, &key) in keep.iter_mut().zip(keys) {
                *keep &= u8::from(number(numbers, self.low, key) != 0);
            }
        }));
        if let Some(nulls) = nulls {
            for (keep, valid) in keep.iter_mut().zip(nulls.iter()) {
                *keep &= u8::from(valid);
            }
        }
    }

    /// Lists the rows of a block whose keys have a row; returns how many.
    pub(super) fn positions(&self, keys: Values, rows: &mut [u32; BLOCK]) -> usize {
        let mut kept = 0;
        each!(keys, keys => numbers!(self, numbers => {
            for (i, &key) in keys.iter().enumerate().take(BLOCK) {
                rows[kept % BLOCK] = i as u32;
                kept += usize::from(number(numbers, self.low, key) != 0);
            }
        }));
        kept
    }

    /// Keeps those of `rows[..k]` whose keys have a row; returns how many.
    pub(super) fn retain(&self, keys: Values, rows: &mut [u32; BLOCK], k: usize) -> usize {
        each!(keys, keys => numbers!(self, numbers => {
            super::kernel::retain(rows, k, |r| number(numbers, self.low, keys[r]) != 0)
        }))
    }

    /// The numbers of `rows` of a block's keys.
    pub(super) fn find(
        &self,
        keys: Values,
        nulls: Option<&NullBuffer>,
        rows: Rows,
        out: &mut [u16; BLOCK],
    ) {
        each!(keys, keys => numbers!(self, numbers => match rows {
            Rows::All(n) => {
                for (out, &key) in out.iter_mut().zip(&keys[..n]) {
                    *out = number(numbers, self.low, key);
                }
            }
            Rows::Some(rows) => {
                for (out, &row) in out.iter_mut().zip(rows) {
                    *out = number(numbers, self.low, keys[row as usize]);
                }
            }
        }));
        if let Some(nulls) = nulls {
            for (j, out) in out.iter_mut().enumerate().take(rows.len()) {
                let row = match rows {
                    Rows::All(_) => j,
                    Rows::Some(rows) => rows[j] as usize,
                };
                *out *= u16::from(nulls.is_valid(row));
            }
        }
    }

    /// The `column`th of the columns grouped by, for these numbers.
    pub(crate) fn array(
        &self,
        column: usize,
        data_type: &DataType,
        numbers: &[usize],
    ) -> Result<ArrayRef> {
        self.groups.array(column, data_type, numbers)
    }

    /// How its numbers take part in finding a row's group.
    pub(super) fn bits(&self) -> u32 {
        bits_for(self.last + 1)
    }
}

/// The integers of a key column.
pub(super) fn keys(array: &dyn Array) -> Result<(Values<'_>, Option<&NullBuffer>)> {
    let values =
        values(array).ok_or_else(|| exec_datafusion_err!("a key of type {}", array.data_type()))?;
    Ok((values, array.nulls().filter(|n| n.null_count() > 0)))
}

/// The key of a join's row in the other input.
pub(super) fn probe_key(join: &HashJoinExec) -> Arc<dyn PhysicalExpr> {
    join.on()[0].1.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int32Array, StringViewArray};

    fn batches(values: i32) -> Vec<RecordBatch> {
        let batch = |b: i32| {
            // Every batch starts with other values than the one before.
            let value = |i: i32| (i + b * 7) % values;
            let names: StringViewArray = (0..20_000)
                .map(|i| (value(i) != 3).then(|| format!("a rather long name {}", value(i))))
                .collect();
            let numbers: Int32Array = (0..20_000).map(|i| Some(value(i) / 2)).collect();
            let columns: [(&str, ArrayRef); 2] =
                [("name", Arc::new(names)), ("number", Arc::new(numbers))];
            RecordBatch::try_from_iter_with_nullable(columns.map(|(n, c)| (n, c, true))).unwrap()
        };
        (0..9).map(batch).collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tasks_number_the_same_groups() {
        let batches = batches(50);
        for tasks in [1, 4] {
            let numbered = Numbered::collect(&batches, &[1, 0], tasks).await.unwrap();
            let Numbered { groups, numbers } = numbered.unwrap();
            assert_eq!(groups.len(), 50);
            let mut start = 0;
            for batch in &batches {
                let end = start + batch.num_rows();
                let of: Vec<usize> = numbers[start..end].iter().map(|&n| n.into()).collect();
                for (c, column) in [(0, 1), (1, 0)] {
                    let expected = batch.column(column);
                    let array = groups.array(c, expected.data_type(), &of).unwrap();
                    assert_eq!(&array, expected, "{tasks} tasks");
                }
                start = end;
            }
            assert_eq!(start, numbers.len());
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tasks_find_too_many_groups() {
        // Too many for one task, and only for all of them together.
        for values in [19_000, 5_000] {
            let batches = batches(values);
            for tasks in [1, 9] {
                let numbered = Numbered::collect(&batches, &[1], tasks).await.unwrap();
                assert_eq!(numbered.is_none(), values / 2 > 4096, "{values} {tasks}");
            }
        }
        // Each of the two halves has few enough.
        let half = |from: i32| {
            let numbers = Int32Array::from_iter_values((0..40_000).map(|i| from + i % 3_000));
            let numbers: ArrayRef = Arc::new(numbers);
            RecordBatch::try_from_iter([("number", numbers)]).unwrap()
        };
        let halves = [half(0), half(3_000)];
        for tasks in [1, 2] {
            let numbered = Numbered::collect(&halves, &[0], tasks).await.unwrap();
            assert!(numbered.is_none());
        }
    }
}
