//! Evaluate the conjuncts of a CPU filter over a memory snapshot in stages:
//! cheap conjuncts that drop most rows first, each stage on the rows the
//! ones before kept, with only the columns still needed.
//!
//! DataFusion evaluates `a AND b` on every row unless at most a fifth of the
//! rows pass `a`. Then it copies those rows into a new batch, evaluates `b`
//! on it and spreads the result back over the whole batch, which on TPC-H
//! lineitem costs about 1.6 ns a row for each such `AND`, more than six date
//! comparisons. Q12 names `l_shipmode IN ('MAIL', 'SHIP')` first: two string
//! comparisons on all 60 million rows (8 ns a row), where its `l_receiptdate`
//! range keeps 1 row of 7 for 0.5 ns. A chain of filters instead copies the
//! kept rows once per stage, and later stages never spread back. Copying is
//! not free either: each stage writes the strings it keeps into batches of
//! its own, over 10 ns for a kept ClickBench `URL`, ten times a date
//! (`docs/experiments/roadmap-2026-12.md`, Q12). Where only some rows are
//! kept, their strings are also far apart in memory, which a sample that fits
//! the caches does not show: [`FETCH`] is added for them.
//!
//! So every conjunct is timed on a sample of the snapshot, the one the row
//! estimates read, as is copying every input column. The rows every prefix
//! keeps are counted on the same sample rather than multiplied from
//! independent guesses. Every order is tried, and for each the stages are
//! chosen by dynamic programming. A filter is rewritten only when the
//! estimate falls to [`GAIN`] of its own or below, and only when every
//! conjunct is of a kind that cannot fail: rows its written order kept from
//! one conjunct could otherwise make another fail. The timings and the
//! choice are remembered by filter and snapshot, so a query planned again
//! gets the same plan, for about 10 microseconds rather than a millisecond.
use super::{SharedSubplanExec, estimate, global::row_bound};
use ::datafusion::arrow::compute::{BatchCoalescer, concat_batches, filter_record_batch};
use ::datafusion::{
    common::{
        Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::source::DataSourceExec,
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{
            BinaryExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, LikeExpr, Literal,
            NotExpr,
        },
        utils::{collect_columns, conjunction, split_conjunction},
    },
    physical_plan::{
        ExecutionPlan,
        coalesce_partitions::CoalescePartitionsExec,
        filter::{FilterExec, FilterExecBuilder},
        repartition::RepartitionExec,
    },
};
use arrow_array::{Array, BooleanArray, RecordBatch, cast::AsArray};
use arrow_schema::{DataType, Schema, SchemaRef};
use cubecl::benchmark::Instant;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, OnceLock, Weak},
};

/// Leading rows of each sampled batch that conjuncts are timed on: 4096 in
/// all, about 50 microseconds for a `LIKE` on a long string.
const SAMPLE_ROWS: usize = 256;
/// Times each conjunct and copy is measured; the fastest counts.
const TIMINGS: usize = 3;
/// Sampled batches, whole, that copies are timed on: 4096 rows, of which
/// one in [`COPY_EVERY`] is kept.
const COPY_BATCHES: usize = 4;
const COPY_EVERY: usize = 8;
/// Conjuncts up to which every order is tried.
const MAX_CONJUNCTS: usize = 7;
/// The share of rows a prefix keeps at most for DataFusion to evaluate the
/// next conjunct on those rows alone (its `PRE_SELECTION_THRESHOLD`).
const PRE_SELECTION: f64 = 0.2;
/// The estimate at or below which, as a fraction of the written filter's,
/// the filter is rewritten.
const GAIN: f64 = 0.8;

// Per-row costs in nanoseconds, measured on one M1 core; the rest is timed.
/// Combining two boolean results.
const COMBINE: f64 = 0.1;
/// Spreading a pre-selected result back over the batch, per batch row.
const SCATTER: f64 = 1.6;
/// Scanning a filter's mask, per input row.
const SCAN: f64 = 0.15;
/// Reading a cache line of strings of the snapshot that is in no cache. In
/// ClickBench Q23, `"Title" LIKE` on the rows of a pre-selection took 75 ns a
/// row more than on the sample, and copying `"Title"` and `"URL"` 160 ns a row
/// more; they have 110 and 86 bytes.
const FETCH: f64 = 90.0;
/// Bytes of a cache line of an M1.
const LINE: f64 = 128.0;
/// Bytes from one string that is read to the next from which the hardware does
/// not read ahead. Those of TPC-H's `l_shipinstruct` are 50 bytes apart when 2
/// rows of 7 are kept, and cost no more than on the sample.
const APART: f64 = 4.0 * LINE;

/// Stage the conjuncts of CPU filters over memory snapshots of `min_rows`
/// rows or more. Shared subplans are left alone: they are shared by the key
/// of their subtree.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(plan
        .transform_down(|plan| {
            if plan.is::<SharedSubplanExec>() {
                return Ok(Transformed::new(plan, false, TreeNodeRecursion::Jump));
            }
            Ok(match staged(&plan, min_rows)? {
                // Its stages are filters too.
                Some(plan) => Transformed::new(plan, true, TreeNodeRecursion::Jump),
                None => Transformed::no(plan),
            })
        })?
        .data)
}

/// A filter's conjuncts, measured on a sample.
struct Conjuncts<'a> {
    exprs: Vec<&'a Arc<dyn PhysicalExpr>>,
    timings: Arc<Timings>,
    /// The input columns each one reads.
    columns: Vec<u64>,
    /// Those of them whose strings it reads to the end. Comparisons mostly tell
    /// by the first bytes, which a view holds.
    strings: Vec<u64>,
    /// The input columns the filter outputs.
    output: u64,
    inputs: usize,
}

/// What the conjuncts of a filter were measured to cost and keep.
struct Timings {
    /// Nanoseconds each conjunct takes a row.
    costs: Vec<f64>,
    /// Nanoseconds selecting a kept row's value of each input column takes,
    /// as DataFusion does before evaluating a conjunct on few rows.
    selects: Vec<f64>,
    /// Nanoseconds a filter takes to output a kept row's value of each input
    /// column: selecting it and copying it into a batch of its own.
    copies: Vec<f64>,
    /// The bytes that a row's value of each input column has outside its view,
    /// and the cache lines.
    far: Vec<(f64, f64)>,
    /// The sampled rows each conjunct keeps, as bits.
    masks: Vec<Vec<u64>>,
    rows: usize,
    /// The order and stage ends chosen, if any: they follow from the rest.
    stages: OnceLock<Option<StagePlan>>,
}

struct StagePlan {
    order: Vec<usize>,
    cuts: Vec<usize>,
    ns_per_row: f64,
    kept_fraction: f64,
}

/// Timings of the filters planned lately, by their predicate, projection,
/// input schema and snapshot: a query planned again reads them rather than
/// timing anything, and gets the same plan.
struct Measured {
    predicate: Arc<dyn PhysicalExpr>,
    projection: Option<Vec<usize>>,
    schema: SchemaRef,
    /// The columns of the snapshot's first and last batch. `same` is asked
    /// about a live plan, and a weak handle keeps an address from being used
    /// again.
    snapshot: Vec<Weak<dyn Array>>,
    timings: Arc<Timings>,
}

static MEASURED: Mutex<VecDeque<Measured>> = Mutex::new(VecDeque::new());
const MEASURED_ENTRIES: usize = 64;

impl Measured {
    fn same(&self, filter: &FilterExec, snapshot: &[Weak<dyn Array>]) -> bool {
        self.snapshot.len() == snapshot.len()
            && (self.snapshot.iter().zip(snapshot)).all(|(a, b)| a.ptr_eq(b))
            && self.predicate.as_ref() == filter.predicate().as_ref()
            && self.projection.as_deref() == filter.projection().as_deref()
            && self.schema == filter.input().schema()
    }
}

/// Weak handles to the columns of the first and last batch of the memory
/// snapshot that is `plan`, maybe repartitioned. Through anything else, a
/// filter or a projection, the same predicate would see other rows.
fn snapshot(plan: &Arc<dyn ExecutionPlan>) -> Option<Vec<Weak<dyn Array>>> {
    let mut plan = plan;
    while plan.is::<RepartitionExec>() || plan.is::<CoalescePartitionsExec>() {
        plan = plan.children()[0];
    }
    let (batches, _) = super::narrow::stored(plan.downcast_ref::<DataSourceExec>()?)?;
    let ends = [batches.first()?, batches.last()?];
    Some(
        (ends.iter())
            .flat_map(|columns| columns.iter().map(Arc::downgrade))
            .collect(),
    )
}

fn staged(plan: &Arc<dyn ExecutionPlan>, min_rows: u64) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(filter) = plan.downcast_ref::<FilterExec>() else {
        return Ok(None);
    };
    let Some(conjuncts) = measure(filter, min_rows) else {
        return Ok(None);
    };
    match conjuncts.timings.stages.get_or_init(|| conjuncts.search()) {
        Some(stages) => build(filter, &conjuncts, &stages.order, &stages.cuts).map(Some),
        None => Ok(None),
    }
}

/// Cost of the same staged CPU filter that `rewrite` would install, in
/// nanoseconds per input row on one core, and its estimated surviving share.
/// Use only a filter directly over a snapshot: other input work is not timed.
pub(super) fn staged_cost(filter: &FilterExec, min_rows: u64) -> Option<(f64, f64)> {
    if min_rows == 0 {
        return None;
    }
    snapshot(filter.input())?;
    let conjuncts = measure(filter, min_rows)?;
    let stages = conjuncts
        .timings
        .stages
        .get_or_init(|| conjuncts.search())
        .as_ref()?;
    Some((stages.ns_per_row, stages.kept_fraction))
}

fn measure(filter: &FilterExec, min_rows: u64) -> Option<Conjuncts<'_>> {
    let exprs = split_conjunction(filter.predicate());
    if !(2..=MAX_CONJUNCTS).contains(&exprs.len()) {
        return None;
    }
    if row_bound(filter.input(), 0).map_or(true, |rows| rows < min_rows) {
        return None;
    }
    let schema = filter.input().schema();
    let inputs = schema.fields().len();
    if inputs > 64 {
        return None;
    }
    if !exprs.iter().all(|c| safe(c, &schema)) {
        return None;
    }
    let bits = |indices: &mut dyn Iterator<Item = usize>| indices.fold(0u64, |b, i| b | 1 << i);
    let columns: Vec<u64> = (exprs.iter())
        .map(|c| bits(&mut collect_columns(c).iter().map(Column::index)))
        .collect();
    let strings = (exprs.iter().zip(&columns))
        .map(|(e, &columns)| if matches(e) { columns } else { 0 })
        .collect();
    let output = match filter.projection() {
        Some(p) => bits(&mut p.iter().copied()),
        None => bits(&mut (0..inputs)),
    };
    let snapshot = snapshot(filter.input());
    let known = snapshot.as_ref().and_then(|snapshot| {
        (MEASURED.lock().unwrap().iter())
            .find(|m| m.same(filter, snapshot))
            .map(|m| Arc::clone(&m.timings))
    });
    let timings = match (known, snapshot) {
        (Some(timings), _) => timings,
        (None, None) => Arc::new(time(filter, &exprs, inputs)?),
        (None, Some(snapshot)) => {
            let timings = Arc::new(time(filter, &exprs, inputs)?);
            let mut measured = MEASURED.lock().unwrap();
            measured.truncate(MEASURED_ENTRIES - 1);
            measured.push_front(Measured {
                predicate: Arc::clone(filter.predicate()),
                projection: filter.projection().as_ref().map(|p| p.to_vec()),
                schema: filter.input().schema(),
                snapshot,
                timings: Arc::clone(&timings),
            });
            timings
        }
    };
    Some(Conjuncts {
        exprs,
        timings,
        columns,
        strings,
        output,
        inputs,
    })
}

/// Whether `expr` has a `LIKE`.
fn matches(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.is::<LikeExpr>() || expr.children().into_iter().any(matches)
}

/// Bytes of a string that its view holds itself.
const INLINE: u32 = 12;

/// The bytes, and the cache lines, that a value of column `c` of `batches` has
/// outside its view.
fn far(batches: &[RecordBatch], c: usize) -> (f64, f64) {
    let (mut bytes, mut lines, mut rows) = (0.0, 0.0, 0);
    for column in batches.iter().map(|b| b.column(c)) {
        let Some(views) = column.as_string_view_opt() else {
            return (0.0, 0.0);
        };
        for length in views.lengths().filter(|&length| length > INLINE) {
            bytes += f64::from(length);
            lines += (f64::from(length) / LINE).min(1.0);
        }
        rows += views.len();
    }
    let rows = rows.max(1) as f64;
    (bytes / rows, lines / rows)
}

/// Time `exprs`, the conjuncts of `filter`, and copying each of its `inputs`
/// columns on a sample of its snapshot.
fn time(filter: &FilterExec, exprs: &[&Arc<dyn PhysicalExpr>], inputs: usize) -> Option<Timings> {
    let (sampled, _) = estimate::sample(filter.input(), 0)?;
    let batches: Vec<RecordBatch> = (sampled.iter())
        .map(|b| b.slice(0, b.num_rows().min(SAMPLE_ROWS)))
        .collect();
    // One batch: a call on a few hundred rows takes longer than its rows.
    let sample = concat_batches(&batches.first()?.schema(), &batches).ok()?;
    let rows = sample.num_rows();
    if rows < 64 {
        return None;
    }
    let mut costs = vec![];
    let mut masks = vec![];
    for conjunct in exprs {
        let (mask, nanos) = timed(|| passing(conjunct, &sample))?;
        costs.push(nanos / rows as f64);
        masks.push(mask);
    }
    let copied = &sampled[..sampled.len().min(COPY_BATCHES)];
    let (selects, copies) = (0..inputs)
        .map(|c| copying(copied, c))
        .collect::<Option<(Vec<_>, Vec<_>)>>()?;
    Some(Timings {
        costs,
        selects,
        copies,
        far: (0..inputs).map(|c| far(copied, c)).collect(),
        masks,
        rows,
        stages: OnceLock::new(),
    })
}

/// What depends only on which conjuncts ran before, not on their order, by
/// that set as bits.
struct Prefixes {
    /// The share of sampled rows they keep.
    share: Vec<f64>,
    /// Selecting a kept row's value of every column a stage starting after
    /// them reads or passes on.
    select: Vec<f64>,
    /// Outputting it, from a stage ending after them.
    copy: Vec<f64>,
    /// The columns that are.
    needed: Vec<u64>,
}

impl Conjuncts<'_> {
    /// The cheapest order and its stage ends, if their estimate falls to
    /// [`GAIN`] of the written filter's or below.
    fn search(&self) -> Option<StagePlan> {
        let n = self.exprs.len();
        let prefixes = self.prefixes();
        let own = self.whole(&prefixes, &(0..n).collect::<Vec<_>>());
        let mut best: Option<(f64, Vec<usize>, Vec<usize>)> = None;
        permutations(n, &mut |order| {
            let (cost, cuts) = self.plan(&prefixes, order);
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, order.to_vec(), cuts));
            }
        });
        let (cost, order, cuts) = best?;
        (cost <= own * GAIN).then_some(StagePlan {
            order,
            cuts,
            ns_per_row: cost,
            kept_fraction: prefixes.share[(1 << n) - 1],
        })
    }

    /// What fetching the strings of `columns` from the snapshot adds for one of
    /// the rows of which `share` are read.
    fn fetch(&self, columns: u64, share: f64) -> f64 {
        let far = |(bytes, _): &(f64, f64)| bytes / share > APART;
        (self.timings.far.iter().enumerate())
            .filter(|(c, column)| columns >> c & 1 == 1 && far(column))
            .map(|(_, (_, lines))| FETCH * lines)
            .sum()
    }

    /// The sum of `per_column` over `columns`.
    fn sum(&self, per_column: &[f64], columns: u64) -> f64 {
        (0..self.inputs)
            .filter(|c| columns >> c & 1 == 1)
            .map(|c| per_column[c])
            .sum()
    }

    fn prefixes(&self) -> Prefixes {
        let n = self.exprs.len();
        let t = &self.timings;
        let all = u64::MAX >> (64 - self.inputs);
        let mut prefixes = Prefixes {
            share: vec![],
            select: vec![],
            copy: vec![],
            needed: vec![],
        };
        for done in 0..1usize << n {
            let mut words = vec![u64::MAX; t.masks[0].len()];
            for mask in (0..n).filter(|i| done >> i & 1 == 1).map(|i| &t.masks[i]) {
                for (word, m) in words.iter_mut().zip(mask) {
                    *word &= m;
                }
            }
            let kept: u32 = words.iter().map(|w| w.count_ones()).sum();
            // None kept says only "fewer than one in the sample".
            let share = match done {
                0 => 1.0,
                _ => f64::from(kept).max(0.5) / t.rows as f64,
            };
            // The first stage gets every input column.
            let needed = match done {
                0 => all,
                _ => (0..n)
                    .filter(|i| done >> i & 1 == 0)
                    .fold(self.output, |b, i| b | self.columns[i]),
            };
            prefixes.share.push(share);
            prefixes.select.push(self.sum(&t.selects, needed));
            prefixes.copy.push(self.sum(&t.copies, needed));
            prefixes.needed.push(needed);
        }
        prefixes
    }

    /// The cost per sampled row of one filter evaluating `order[from..to]`
    /// on the rows the stages before it kept, as DataFusion evaluates a
    /// left-deep conjunction, and of copying the rows it keeps. `done[k]` is
    /// the set of `order[..k]`. Only the first stage finds strings where the
    /// snapshot has them, and those that a conjunct read are near then.
    fn stage(&self, p: &Prefixes, order: &[usize], done: &[usize], from: usize, to: usize) -> f64 {
        let costs = &self.timings.costs;
        let input = p.share[done[from]];
        let mut near = match from {
            0 => self.strings[order[0]],
            _ => u64::MAX,
        };
        let mut cost = costs[order[from]];
        for k in from + 1..to {
            let kept = p.share[done[k]] / input;
            let strings = self.strings[order[k]];
            let fetch = self.fetch(strings & !near, p.share[done[k]]);
            cost += COMBINE
                + if kept <= PRE_SELECTION {
                    let row = costs[order[k]] + p.select[done[from]] + fetch;
                    SCATTER + kept * row
                } else {
                    costs[order[k]]
                };
            near |= strings;
        }
        let share = p.share[done[to]];
        let copy = p.copy[done[to]] + self.fetch(p.needed[done[to]] & !near, share);
        input * (cost + SCAN) + share * copy
    }

    /// The cost of `order` as one filter.
    fn whole(&self, p: &Prefixes, order: &[usize]) -> f64 {
        let done = Self::done(order);
        self.stage(p, order, &done, 0, order.len())
    }

    fn done(order: &[usize]) -> [usize; MAX_CONJUNCTS + 1] {
        let mut done = [0; MAX_CONJUNCTS + 1];
        for (k, &i) in order.iter().enumerate() {
            done[k + 1] = done[k] | 1 << i;
        }
        done
    }

    /// The cheapest stages for `order`: their cost and where each one ends.
    fn plan(&self, p: &Prefixes, order: &[usize]) -> (f64, Vec<usize>) {
        let n = order.len();
        let done = Self::done(order);
        let mut best = [(f64::INFINITY, 0); MAX_CONJUNCTS + 1];
        best[0].0 = 0.0;
        for to in 1..=n {
            for from in 0..to {
                let cost = best[from].0 + self.stage(p, order, &done, from, to);
                if cost < best[to].0 {
                    best[to] = (cost, from);
                }
            }
        }
        let mut cuts = vec![n];
        while let Some(&to) = cuts.last()
            && to > 0
        {
            cuts.push(best[to].1);
        }
        cuts.pop();
        cuts.reverse();
        (best[n].0, cuts)
    }
}

/// A chain of filters, one per stage of `order` ending at each of `cuts`,
/// each keeping the columns the ones after it read.
fn build(
    filter: &FilterExec,
    conjuncts: &Conjuncts,
    order: &[usize],
    cuts: &[usize],
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut plan = Arc::clone(filter.input());
    // The input column each column of `plan` is.
    let mut origin: Vec<usize> = (0..conjuncts.inputs).collect();
    let mut from = 0;
    for &to in cuts {
        let last = to == order.len();
        let schema = plan.schema();
        let at = |i: usize| origin.iter().position(|&o| o == i).expect("kept column");
        let predicate = conjunction(
            order[from..to]
                .iter()
                .map(|&i| {
                    Arc::clone(conjuncts.exprs[i])
                        .transform(|e| {
                            Ok(match e.downcast_ref::<Column>() {
                                Some(c) => Transformed::yes(Arc::new(Column::new(
                                    schema.field(at(c.index())).name(),
                                    at(c.index()),
                                ))
                                    as _),
                                None => Transformed::no(e),
                            })
                        })
                        .map(|t| t.data)
                })
                .collect::<Result<Vec<_>>>()?,
        );
        let kept: Vec<usize> = if last {
            match filter.projection() {
                Some(p) => p.iter().copied().collect(),
                None => (0..conjuncts.inputs).collect(),
            }
        } else {
            let needed =
                (order[to..].iter()).fold(conjuncts.output, |b, &i| b | conjuncts.columns[i]);
            (0..conjuncts.inputs)
                .filter(|i| needed >> i & 1 == 1)
                .collect()
        };
        let projection: Vec<usize> = kept.iter().map(|&i| at(i)).collect();
        let stage = FilterExecBuilder::new(predicate, plan)
            .with_default_selectivity(filter.default_selectivity())
            .with_batch_size(filter.batch_size())
            .apply_projection(Some(projection))?
            .with_fetch(if last { filter.fetch() } else { None })
            .build()?;
        plan = Arc::new(stage);
        origin = kept;
        from = to;
    }
    Ok(plan)
}

/// Call `visit` with every order of `0..n`.
fn permutations(n: usize, visit: &mut impl FnMut(&[usize])) {
    fn go(order: &mut Vec<usize>, k: usize, visit: &mut impl FnMut(&[usize])) {
        if k == order.len() {
            visit(order);
            return;
        }
        for i in k..order.len() {
            order.swap(k, i);
            go(order, k + 1, visit);
            order.swap(k, i);
        }
    }
    go(&mut (0..n).collect(), 0, visit);
}

/// The value of `f` and the nanoseconds its fastest of [`TIMINGS`] calls
/// took.
fn timed<T>(mut f: impl FnMut() -> Option<T>) -> Option<(T, f64)> {
    let mut fastest = f64::INFINITY;
    let mut value = None;
    for _ in 0..TIMINGS {
        let start = Instant::now();
        value = Some(f()?);
        fastest = fastest.min(start.elapsed().as_nanos() as f64);
    }
    Some((value?, fastest))
}

/// Which rows of `batch` pass `conjunct`, as bits; NULL does not pass.
fn passing(conjunct: &Arc<dyn PhysicalExpr>, batch: &RecordBatch) -> Option<Vec<u64>> {
    let value = conjunct.evaluate(batch).ok()?;
    let array = value.into_array(batch.num_rows()).ok()?;
    let mask = array.as_any().downcast_ref::<BooleanArray>()?;
    let mask = match mask.nulls() {
        Some(nulls) => mask.values() & nulls.inner(),
        None => mask.values().clone(),
    };
    let chunks = mask.bit_chunks();
    let mut bits: Vec<u64> = chunks.iter().collect();
    if chunks.remainder_len() > 0 {
        bits.push(chunks.remainder_bits());
    }
    Some(bits)
}

/// The nanoseconds selecting one kept value of column `c` of `batches`
/// takes, and outputting it: selecting it and copying it into a batch of
/// its own, as a filter does. The batches are slices of the snapshot, as the
/// filter sees them: a string view's buffers then hold far more than the
/// slice, so the output copies the strings. The same calls keeping no row
/// are subtracted: on a few thousand rows their overhead would dominate a
/// fixed-width column's.
fn copying(batches: &[RecordBatch], c: usize) -> Option<(f64, f64)> {
    let columns = (batches.iter())
        .map(|b| b.project(&[c]).ok())
        .collect::<Option<Vec<_>>>()?;
    let mask = |rows: usize, every: usize| {
        (0..rows)
            .map(|i| Some(every > 0 && i % every == 0))
            .collect::<BooleanArray>()
    };
    let rows = columns
        .iter()
        .map(RecordBatch::num_rows)
        .sum::<usize>()
        .max(1);
    let mut kept = 0;
    let mut nanos = [[0.0; 2]; 2];
    for (every, nanos) in [COPY_EVERY, 0].into_iter().zip(&mut nanos) {
        let masks: Vec<BooleanArray> = (columns.iter())
            .map(|b| mask(b.num_rows(), every))
            .collect();
        let select = || {
            (columns.iter().zip(&masks))
                .map(|(column, mask)| filter_record_batch(column, mask).ok())
                .collect::<Option<Vec<_>>>()
        };
        let (selected, select_nanos) = timed(select)?;
        let (_, copy_nanos) = timed(|| {
            let mut out = BatchCoalescer::new(columns.first()?.schema(), rows);
            for batch in &selected {
                out.push_batch(batch.clone()).ok()?;
            }
            out.finish_buffered_batch().ok()?;
            Some(out.next_completed_batch())
        })?;
        if every > 0 {
            kept = selected.iter().map(RecordBatch::num_rows).sum();
        }
        *nanos = [select_nanos, copy_nanos];
    }
    let per_row = |i: usize| (nanos[0][i] - nanos[1][i]).max(0.0) / kept.max(1) as f64;
    Some((per_row(0), per_row(0) + per_row(1)))
}

/// Whether `expr` is of a kind that never fails.
pub(super) fn safe(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    if expr.is::<Column>() || expr.is::<Literal>() {
        return true;
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        let (left, right) = (binary.left(), binary.right());
        let own = match binary.op() {
            Operator::And
            | Operator::Or
            | Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq
            | Operator::IsDistinctFrom
            | Operator::IsNotDistinctFrom => true,
            // These wrap on overflow and never fail; the checked ones are
            // functions (`checked.rs`).
            Operator::Plus | Operator::Minus | Operator::Multiply => left
                .data_type(schema)
                .is_ok_and(|t| t.is_integer() || t.is_floating()),
            _ => false,
        };
        return own && safe(left, schema) && safe(right, schema);
    }
    if let Some(list) = expr.downcast_ref::<InListExpr>() {
        return safe(list.expr(), schema) && list.list().iter().all(|v| safe(v, schema));
    }
    if let Some(like) = expr.downcast_ref::<LikeExpr>() {
        return safe(like.expr(), schema) && safe(like.pattern(), schema);
    }
    if let Some(not) = expr.downcast_ref::<NotExpr>() {
        return safe(not.arg(), schema);
    }
    if let Some(is) = expr.downcast_ref::<IsNullExpr>() {
        return safe(is.arg(), schema);
    }
    if let Some(is) = expr.downcast_ref::<IsNotNullExpr>() {
        return safe(is.arg(), schema);
    }
    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        return (cast.expr().data_type(schema)).is_ok_and(|from| widening(&from, cast.cast_type()))
            && safe(cast.expr(), schema);
    }
    false
}

/// Whether every value of `from` casts to `to` without failing (it may round).
fn widening(from: &DataType, to: &DataType) -> bool {
    use DataType::*;
    from == to
        || matches!(
            (from, to),
            (Int8, Int16 | Int32 | Int64 | Float32 | Float64)
                | (Int16, Int32 | Int64 | Float32 | Float64)
                | (Int32, Int64 | Float64)
                // Rounded, never failing.
                | (Int64 | UInt64, Float64)
                | (UInt8, Int16 | Int32 | Int64 | UInt16 | UInt32 | UInt64)
                | (UInt16, Int32 | Int64 | UInt32 | UInt64)
                | (UInt32, Int64 | UInt64)
                | (Float32, Float64)
                | (Date32, Date64)
                | (Utf8, LargeUtf8 | Utf8View)
                | (LargeUtf8, Utf8View)
        )
}

#[cfg(test)]
mod tests {
    use super::{Conjuncts, OnceLock, PhysicalExpr, StagePlan, Timings};
    use ::datafusion::physical_expr::expressions::lit;
    use std::sync::Arc;

    /// TPC-H Q12's filter over (key, ship, commit, receipt, mode), keeping
    /// key and mode, when its strings take `strings` nanoseconds a row.
    fn q12(strings: f64) -> StagePlan {
        const ROWS: u64 = 4096;
        // mode IN (..), commit < receipt, ship < commit, receipt >= .., receipt < ..
        let kept: [&dyn Fn(u64) -> bool; 5] = [
            &|r| r % 7 < 2,
            &|r| r / 7 % 5 < 3,
            &|r| r / 35 % 2 == 0,
            &|r| r / 70 % 20 >= 6,
            &|r| r / 70 % 20 < 9,
        ];
        let masks = (kept.iter())
            .map(|keeps| {
                (0..ROWS / 64)
                    .map(|w| (0..64).fold(0, |m, b| m | u64::from(keeps(w * 64 + b)) << b))
                    .collect()
            })
            .collect();
        let exprs: Vec<Arc<dyn PhysicalExpr>> = (0..5).map(|_| lit(true)).collect();
        let conjuncts = Conjuncts {
            exprs: exprs.iter().collect(),
            timings: Arc::new(Timings {
                costs: vec![strings, 0.4, 0.4, 0.25, 0.25],
                selects: vec![1.0, 0.8, 0.8, 0.8, 2.0],
                copies: vec![2.0, 1.5, 1.5, 1.5, 5.0],
                far: vec![(0.0, 0.0); 5],
                masks,
                rows: ROWS as usize,
                stages: OnceLock::new(),
            }),
            columns: vec![0b10000, 0b01100, 0b00110, 0b01000, 0b01000],
            strings: vec![0; 5],
            output: 0b10001,
            inputs: 5,
        };
        conjuncts.search().expect("stages are cheaper")
    }

    #[test]
    fn slow_conjuncts_come_last() {
        // Alone in the last of two stages.
        let slow = q12(8.0);
        assert_eq!((slow.order[4], slow.cuts), (0, vec![4, 5]));
        // They keep 2 rows of 7, so cheap strings come earlier.
        assert_ne!(q12(0.1).order[4], 0);
    }

    /// ClickBench Q23: `phrase <> '' AND title LIKE .. AND url NOT LIKE ..` over
    /// (title, user, url, phrase), when these have the bytes and lines `far`.
    fn q23(far: [(f64, f64); 4]) -> Option<StagePlan> {
        const ROWS: u64 = 4096;
        let kept: [&dyn Fn(u64) -> bool; 3] = [&|r| r % 12 == 0, &|r| r % 480 == 0, &|r| r > 0];
        let masks = (kept.iter())
            .map(|keeps| {
                (0..ROWS / 64)
                    .map(|w| (0..64).fold(0, |m, b| m | u64::from(keeps(w * 64 + b)) << b))
                    .collect()
            })
            .collect();
        let exprs: Vec<Arc<dyn PhysicalExpr>> = (0..3).map(|_| lit(true)).collect();
        let conjuncts = Conjuncts {
            exprs: exprs.iter().collect(),
            timings: Arc::new(Timings {
                costs: vec![0.3, 13.2, 16.9],
                selects: vec![0.6, 0.7, 0.7, 0.6],
                copies: vec![7.9, 1.1, 10.7, 2.2],
                far: far.to_vec(),
                masks,
                rows: ROWS as usize,
                stages: OnceLock::new(),
            }),
            columns: vec![0b1000, 0b0001, 0b0100],
            strings: vec![0, 0b0001, 0b0100],
            output: 0b1111,
            inputs: 4,
        };
        conjuncts.search()
    }

    #[test]
    fn strings_that_are_dropped_next_are_not_copied() {
        let none = (0.0, 0.0);
        // As the sample has it, copying one row of twelve is cheap, and so it is
        // while the strings of these rows are close to each other.
        assert_eq!(q23([none; 4]).unwrap().cuts[0], 1);
        let short = [(20.0, 0.2), none, (20.0, 0.2), none];
        assert_eq!(q23(short).unwrap().cuts[0], 1);
        // Else the first filter looks at the title too.
        let long = [(110.0, 0.6), none, (86.0, 0.6), (8.0, 0.1)];
        assert!(q23(long).is_none_or(|stages| stages.cuts[0] > 1));
    }
}
