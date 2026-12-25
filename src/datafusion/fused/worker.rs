//! One partition's part of a fused aggregate: blocks in, partial states out.
use super::{
    Chunk,
    groups::{self, Groups, Rows},
    kernel::{self, BLOCK, Lane, Stored, Values, WIDTH, each, lane},
    lookup::{self, Table},
    program::{Key, Node, Part, Program, State, Test, integer},
};
use crate::datafusion::narrow::widen;
use ::datafusion::{
    arrow::compute::{cast, filter_record_batch, prep_null_mask_filter, take},
    common::{Result, exec_err},
    physical_expr::PhysicalExpr,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Decimal128Array, Float64Array, Int64Array, RecordBatch,
    RecordBatchOptions, UInt32Array, UInt64Array,
    cast::AsArray,
    new_null_array,
    types::{Date32Type, Decimal128Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type},
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Schema};
use std::{cmp::Ordering, sync::Arc};

/// The largest sum of magnitudes the words of a group may take.
const HEADROOM: u128 = 1 << 62;
/// Blocks after which every test is measured on a whole block again.
const PROBE: usize = 128;

/// An input column of a batch.
struct View<'a> {
    /// Unless it is only compared by DataFusion, or a key.
    values: Option<Values<'a>>,
    nulls: Option<&'a NullBuffer>,
}

impl<'a> View<'a> {
    fn new(array: &'a dyn Array) -> Self {
        Self {
            values: values(array),
            nulls: array.nulls().filter(|n| n.null_count() > 0),
        }
    }
}

pub(super) fn values(array: &dyn Array) -> Option<Values<'_>> {
    Some(match array.data_type() {
        DataType::Int8 => Values::I8(array.as_primitive::<Int8Type>().values()),
        DataType::Int16 => Values::I16(array.as_primitive::<Int16Type>().values()),
        DataType::Int32 => Values::I32(array.as_primitive::<Int32Type>().values()),
        DataType::Date32 => Values::I32(array.as_primitive::<Date32Type>().values()),
        DataType::Int64 => Values::I64(array.as_primitive::<Int64Type>().values()),
        DataType::Decimal128(..) => Values::I128(array.as_primitive::<Decimal128Type>().values()),
        _ => return None,
    })
}

/// Which rows of a block pass its tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kept {
    All,
    /// Those [`Worker::keep`] marks: computed with the others, which then
    /// belong to no group.
    Marked,
    /// The first this many of [`Worker::rows`].
    Listed(usize),
    /// This many, wherever they are: all that a count needs to know.
    Counted(usize),
}

/// What a test was seen to do on whole blocks.
#[derive(Clone, Copy, Default)]
struct Seen {
    rows: usize,
    passed: usize,
}

/// Which values of a column's codes pass a test.
struct Decided {
    values: ArrayRef,
    pass: [u8; 256],
    null: u8,
}

impl Decided {
    /// Whether the rows from `start` of `codes` pass, by their number.
    fn passes<'a>(&'a self, codes: &'a ArrayRef, start: usize) -> impl Fn(usize) -> u8 + 'a {
        let codes = codes.as_dictionary::<UInt8Type>().keys();
        let nulls = codes.nulls().filter(|n| n.null_count() > 0);
        let codes = &codes.values()[start..];
        move |row| match nulls {
            Some(nulls) if nulls.is_null(start + row) => self.null,
            _ => self.pass[usize::from(codes[row])],
        }
    }
}

/// The states of every group, by its number. Number 0 takes the rows that
/// have none.
struct Totals {
    /// Sums, then the rows.
    width: usize,
    /// Up to [`WIDTH`] sums of each group side by side, then the next ones.
    words: Vec<Vec<i64>>,
    /// What the words held whenever they could have overflowed.
    wide: Vec<i128>,
    /// Bound on the magnitude of any word.
    used: u128,
    /// For every set of columns, the rows where one is NULL.
    nulls: Vec<i64>,
    sets: usize,
    extremes: Vec<i128>,
    /// What each extreme starts from.
    start: Vec<i128>,
}

impl Totals {
    fn new(program: &Program) -> Self {
        let width = program.sums.len() + 1;
        Self {
            width,
            words: vec![vec![]; width.div_ceil(WIDTH)],
            wide: vec![],
            used: 0,
            nulls: vec![],
            sets: program.valid.len(),
            extremes: vec![],
            start: (program.extremes.iter())
                .map(|(_, min)| if *min { i128::MAX } else { i128::MIN })
                .collect(),
        }
    }

    /// Lanes of the `i`th vector of words.
    fn lanes(&self, i: usize) -> usize {
        (self.width - i * WIDTH).min(WIDTH)
    }

    /// Make room for numbers below `numbers`.
    fn grow(&mut self, numbers: usize) {
        if self.wide.len() >= numbers * self.width {
            return;
        }
        for i in 0..self.words.len() {
            let lanes = self.lanes(i);
            self.words[i].resize(numbers * lanes, 0);
        }
        self.wide.resize(numbers * self.width, 0);
        self.nulls.resize(numbers * self.sets, 0);
        while self.extremes.len() < numbers * self.start.len() {
            self.extremes.extend_from_slice(&self.start);
        }
    }

    /// Room for `rows` more rows of magnitudes up to `largest`, which must
    /// fit empty words.
    fn reserve(&mut self, largest: u64, rows: usize) {
        let need = u128::from(largest.max(1)) * rows as u128;
        if self.used + need > HEADROOM {
            self.spill();
        }
        self.used += need;
    }

    fn spill(&mut self) {
        self.used = 0;
        for i in 0..self.words.len() {
            let lanes = self.lanes(i);
            for (group, words) in self.words[i].chunks_exact_mut(lanes).enumerate() {
                for (lane, word) in words.iter_mut().enumerate() {
                    let wide = &mut self.wide[group * self.width + i * WIDTH + lane];
                    *wide = wide.wrapping_add(std::mem::take(word).into());
                }
            }
        }
    }

    fn extreme(&mut self, number: usize, i: usize, value: i128) {
        let at = &mut self.extremes[number * self.start.len() + i];
        *at = if self.start[i] == i128::MAX {
            value.min(*at)
        } else {
            value.max(*at)
        };
    }
}

pub(super) struct Worker {
    program: Arc<Program>,
    /// One per lookup.
    tables: Arc<[Table]>,
    /// The numbers they have for the rows computed, one per part.
    found: Vec<Box<[u16; BLOCK]>>,
    /// One per node.
    lanes: Vec<Lane>,
    /// Bounds on their magnitudes.
    bounds: Vec<u64>,
    /// 1 where a column of the block is NULL; with whether any is.
    column_nulls: Vec<Option<(Lane, bool)>>,
    /// The same for every set of columns.
    set_nulls: Vec<(Lane, bool)>,
    /// Lanes with 0 for NULLs, one per sum.
    cleared: Vec<Lane>,
    ones: Lane,
    keep: Box<[u8; BLOCK]>,
    rows: Box<[u32; BLOCK]>,
    /// Tests, the ones that drop the most rows for their cost first.
    order: Vec<usize>,
    seen: Vec<Seen>,
    /// One per test.
    decided: Vec<Option<Decided>>,
    blocks: usize,
    groups: Groups,
    numbers: Box<[u16; BLOCK]>,
    totals: Totals,
    /// Partial states of groups given up to make room.
    pub(super) ready: Vec<RecordBatch>,
    /// Rows computed in lanes, and those DataFusion computed.
    pub(super) native_rows: usize,
    pub(super) wide_rows: usize,
}

impl Worker {
    /// `tables` are those of the program's lookups. `None` when the groups
    /// cannot be told apart by a word.
    pub(super) fn new(program: Arc<Program>, tables: Arc<[Table]>) -> Option<Self> {
        let mut column_nulls: Vec<_> = (program.input_schema.fields().iter())
            .map(|_| None)
            .collect();
        for &c in program.valid.iter().flatten() {
            column_nulls[c] = Some((lane(0), false));
        }
        let bits: Vec<_> = (program.parts.iter())
            .map(|part| match part {
                Part::Column(_) => None,
                Part::Lookup(l) => Some(tables[*l].bits()),
            })
            .collect();
        Some(Self {
            found: program.parts.iter().map(|_| Box::new([0; BLOCK])).collect(),
            groups: Groups::with_parts(&bits)?,
            tables,
            lanes: (program.nodes.iter())
                .map(|n| match n {
                    Node::Constant(value) => lane(*value),
                    _ => lane(0),
                })
                .collect(),
            bounds: (program.nodes.iter())
                .map(|n| match n {
                    Node::Constant(value) => value.unsigned_abs(),
                    _ => 0,
                })
                .collect(),
            column_nulls,
            set_nulls: program.valid.iter().map(|_| (lane(0), false)).collect(),
            cleared: program.sums.iter().map(|_| lane(0)).collect(),
            ones: lane(1),
            keep: Box::new([1; BLOCK]),
            rows: Box::new([0; BLOCK]),
            order: (0..program.tests.len()).collect(),
            seen: vec![Seen::default(); program.tests.len()],
            decided: program.tests.iter().map(|_| None).collect(),
            blocks: 0,
            numbers: Box::new([1; BLOCK]),
            totals: Totals::new(&program),
            ready: vec![],
            native_rows: 0,
            wide_rows: 0,
            program,
        })
    }

    /// Aggregate the `len` rows of `batch` from `start`.
    pub(super) fn push(&mut self, batch: &Chunk, start: usize, len: usize) -> Result<()> {
        let program = self.program.clone();
        let mut views: Vec<Option<View>> = batch.columns.iter().map(|_| None).collect();
        for &c in &program.columns {
            views[c] = Some(View::new(batch.columns[c].as_ref()));
        }
        self.decide(&program, batch)?;
        let end = start + len;
        for at in (start..end).step_by(BLOCK) {
            self.block(&program, batch, &views, at, BLOCK.min(end - at))?;
        }
        Ok(())
    }

    /// Decide the tests of a column stored as codes for each of its values.
    fn decide(&mut self, program: &Program, batch: &Chunk) -> Result<()> {
        for (test, decided) in program.tests.iter().zip(&mut self.decided) {
            let Test::Other {
                expr,
                columns,
                schema,
            } = test
            else {
                continue;
            };
            let codes = match columns[..] {
                [c] => batch.columns[c].as_dictionary_opt::<UInt8Type>(),
                _ => None,
            };
            let Some(codes) = codes else {
                *decided = None;
                continue;
            };
            let values = codes.values();
            if let Some(decided) = decided
                && Arc::ptr_eq(&decided.values, values)
            {
                continue;
            }
            let field = schema.field(0).clone().with_nullable(true);
            let schema = Arc::new(Schema::new(vec![field]));
            let null = new_null_array(values.data_type(), 1);
            let block = [values.clone(), null].map(|v| {
                let block = RecordBatch::try_new(schema.clone(), vec![v])?;
                passed(expr, &block)
            });
            let [of_values, of_null] = block;
            let mut pass = [0; 256];
            for (pass, passed) in pass.iter_mut().zip(of_values?.values()) {
                *pass = u8::from(passed);
            }
            *decided = Some(Decided {
                values: values.clone(),
                pass,
                null: u8::from(of_null?.value(0)),
            });
        }
        Ok(())
    }

    fn block(
        &mut self,
        program: &Program,
        batch: &Chunk,
        views: &[Option<View>],
        start: usize,
        n: usize,
    ) -> Result<()> {
        self.nulls(views, start, n);
        let Some(kept) = self.filter(program, batch, views, start, n)? else {
            self.native_rows += n;
            return Ok(());
        };
        if let Kept::Counted(k) = kept {
            self.native_rows += n;
            self.totals.grow(2);
            self.totals.reserve(1, k);
            // The only word of number 1.
            self.totals.words[0][1] += k as i64;
            return Ok(());
        }
        let Some(largest) = self.compute(program, views, start, n, kept) else {
            self.wide_rows += n;
            return self.wide(program, &batch.batch(&program.input_schema, start, n)?);
        };
        self.native_rows += n;
        let rows = match kept {
            Kept::Listed(k) => k,
            _ => n,
        };
        if !program.keys.is_empty() {
            let listed;
            let of = match kept {
                Kept::Listed(k) => {
                    listed = self.rows[..k].to_vec();
                    Rows::Some(&listed)
                }
                _ => Rows::All(n),
            };
            self.assign(program, |c| batch.columns[c].slice(start, n), of)?;
        } else {
            self.numbers[..rows].fill(1);
            self.totals.grow(2);
        }
        if kept == Kept::Marked {
            for (number, &keep) in self.numbers.iter_mut().zip(self.keep.iter()).take(n) {
                *number &= u16::from(keep).wrapping_neg();
            }
        }
        self.set_nulls(program, kept);
        self.totals.reserve(largest, rows);
        self.accumulate(program, rows, kept);
        Ok(())
    }

    /// The nullable columns' NULLs of a block.
    fn nulls(&mut self, views: &[Option<View>], start: usize, n: usize) {
        for (view, nulls) in views.iter().zip(&mut self.column_nulls) {
            let (Some(view), Some((lane, any))) = (view, nulls) else {
                continue;
            };
            *any = false;
            if let Some(nulls) = view.nulls {
                let nulls = nulls.slice(start, n);
                *any = nulls.null_count() > 0;
                if *any {
                    for (null, valid) in lane.iter_mut().zip(nulls.iter()) {
                        *null = i64::from(!valid);
                    }
                }
            }
        }
    }

    /// Run the tests on a block; `None`: no row passes.
    fn filter(
        &mut self,
        program: &Program,
        batch: &Chunk,
        views: &[Option<View>],
        start: usize,
        n: usize,
    ) -> Result<Option<Kept>> {
        let tests = &program.tests;
        if tests.is_empty() {
            return Ok(Some(Kept::All));
        }
        let probe = tests.len() > 1 && self.blocks.is_multiple_of(PROBE);
        self.blocks += 1;
        self.keep[..n].fill(1);
        if probe {
            let mut keep = [1; BLOCK];
            for (i, test) in tests.iter().enumerate() {
                keep[..n].fill(1);
                let context = Context {
                    tables: &self.tables,
                    decided: &self.decided[i],
                    batch,
                    views,
                };
                mark(test, context, start, &mut keep[..n])?;
                self.seen[i].rows += n;
                self.seen[i].passed += kernel::count(&keep[..n]);
                for (all, keep) in self.keep.iter_mut().zip(&keep).take(n) {
                    *all &= keep;
                }
            }
            let rank = |i: &usize| {
                let seen = self.seen[*i];
                let dropped = 1.0 - seen.passed as f64 / seen.rows as f64;
                let cost = match self.decided[*i] {
                    Some(_) => 1.0,
                    None => cost(&tests[*i], views, &self.tables),
                };
                cost / dropped.max(1e-6)
            };
            self.order
                .sort_by(|a, b| rank(a).partial_cmp(&rank(b)).unwrap_or(Ordering::Equal));
        } else {
            let mut listed = None;
            for (at, &i) in self.order.iter().enumerate() {
                let test = &tests[i];
                let context = Context {
                    tables: &self.tables,
                    decided: &self.decided[i],
                    batch,
                    views,
                };
                if let Some(k) = &mut listed {
                    *k = list(test, context, start, n, &mut self.rows, *k)?;
                    if *k == 0 {
                        return Ok(None);
                    }
                    continue;
                }
                // Known to leave few rows: it lists them right away.
                let seen = self.seen[i];
                if let Test::Found(l, key) = test
                    && at == 0
                    && tests.len() > 1
                    && seen.passed * 4 <= seen.rows
                    && let (keys, None) = integers(views, *key)?
                {
                    let keys = keys.slice(start, n);
                    listed = Some(self.tables[*l].positions(keys, &mut self.rows));
                    continue;
                }
                mark(test, context, start, &mut self.keep[..n])?;
                // Reading a few rows costs less than testing them all.
                if tests.len() > 1 && kernel::count(&self.keep[..n]) * 4 <= n {
                    listed = Some(kernel::positions(&self.keep[..n], &mut self.rows));
                }
            }
            if let Some(k) = listed {
                return Ok((k > 0).then_some(Kept::Listed(k)));
            }
        }
        let kept = kernel::count(&self.keep[..n]);
        let nulls = |(_, any): &(Lane, bool)| *any;
        let only_rows = program.keys.is_empty()
            && program.sums.is_empty()
            && program.extremes.is_empty()
            && !self.column_nulls.iter().flatten().any(nulls);
        Ok(match kept {
            0 => None,
            kept if only_rows => Some(Kept::Counted(kept)),
            kept if kept == n => Some(Kept::All),
            // Gathering a value costs about as much as computing it for
            // another row.
            kept if kept * 2 > n => Some(Kept::Marked),
            _ => Some(Kept::Listed(kernel::positions(
                &self.keep[..n],
                &mut self.rows,
            ))),
        })
    }

    /// Compute every lane. Returns a bound on the magnitudes to sum, `None`
    /// when some value may not fit.
    fn compute(
        &mut self,
        program: &Program,
        views: &[Option<View>],
        start: usize,
        n: usize,
        kept: Kept,
    ) -> Option<u64> {
        let rows = match kept {
            Kept::Listed(k) => Some(&self.rows[..k]),
            _ => None,
        };
        let len = rows.map_or(n, <[u32]>::len);
        for (i, node) in program.nodes.iter().enumerate() {
            let (before, out) = self.lanes.split_at_mut(i);
            let out = &mut out[0];
            let bounds = &self.bounds;
            let bound = match *node {
                Node::Constant(_) => continue,
                Node::Column(c) => {
                    let view = views[c].as_ref()?;
                    let nulls = self.column_nulls[c].as_ref().filter(|(_, any)| *any);
                    each!(view.values?, v => {
                        let v = &v[start..start + n];
                        match (nulls, rows) {
                            (Some((nulls, _)), _) => kernel::load_valid(v, rows, nulls, out),
                            (None, Some(rows)) => kernel::gather(v, rows, out),
                            (None, None) => kernel::load(v, out),
                        }
                    })?
                }
                Node::Scale { of, factor, limit } => {
                    if bounds[of] > limit {
                        return None;
                    }
                    let bound = bounds[of].checked_mul(factor.unsigned_abs())?;
                    let narrow = bounds[of].max(factor.unsigned_abs()) <= i32::MAX as u64;
                    kernel::scale(&before[of][..len], factor, &mut out[..len], narrow);
                    bound
                }
                Node::Add(a, b) => {
                    kernel::add(&before[a][..len], &before[b][..len], &mut out[..len]);
                    bounds[a].checked_add(bounds[b])?
                }
                Node::Sub(a, b) => {
                    kernel::sub(&before[a][..len], &before[b][..len], &mut out[..len]);
                    bounds[a].checked_add(bounds[b])?
                }
                Node::Mul(a, b) => {
                    let narrow = bounds[a].max(bounds[b]) <= i32::MAX as u64;
                    kernel::mul(
                        &before[a][..len],
                        &before[b][..len],
                        &mut out[..len],
                        narrow,
                    );
                    bounds[a].checked_mul(bounds[b])?
                }
            };
            if bound > i64::MAX as u64 {
                return None;
            }
            self.bounds[i] = bound;
        }
        let largest = program.sums.iter().map(|s| self.bounds[s.node]).max();
        let largest = largest.unwrap_or(0).max(1);
        (u128::from(largest) * len as u128 <= HEADROOM).then_some(largest)
    }

    /// Give each row its group's number, making room when there is none.
    /// `column` is one of the block.
    fn assign(
        &mut self,
        program: &Program,
        column: impl Fn(usize) -> ArrayRef,
        rows: Rows,
    ) -> Result<()> {
        for (part, found) in program.parts.iter().zip(&mut self.found) {
            if let Part::Lookup(l) = *part {
                let keys = column(program.lookups[l].key);
                let (keys, nulls) = lookup::keys(&keys)?;
                self.tables[l].find(keys, nulls, rows, found);
            }
        }
        for again in [false, true] {
            let parts: Vec<_> = (program.parts.iter().zip(&self.found))
                .map(|(part, found)| match part {
                    Part::Column(c) => groups::Part::Values(column(*c)),
                    Part::Lookup(_) => groups::Part::Numbers(found),
                })
                .collect();
            if self.groups.assign(&parts, rows, &mut self.numbers)? {
                break;
            }
            if again {
                return exec_err!("one block has too many groups");
            }
            drop(parts);
            self.flush(program)?;
        }
        self.totals.grow(self.groups.len() + 1);
        Ok(())
    }

    /// The NULLs of every set of columns among the rows computed.
    fn set_nulls(&mut self, program: &Program, kept: Kept) {
        for (set, (lane, any)) in program.valid.iter().zip(&mut self.set_nulls) {
            *any = false;
            for &c in set {
                let (nulls, some) = self.column_nulls[c].as_ref().expect("a nullable column");
                if !some {
                    continue;
                }
                if !std::mem::replace(any, true) {
                    lane.fill(0);
                }
                match kept {
                    Kept::Listed(k) => {
                        for (l, &r) in lane.iter_mut().zip(&self.rows[..k]) {
                            *l |= nulls[r as usize % BLOCK];
                        }
                    }
                    _ => lane.iter_mut().zip(nulls.iter()).for_each(|(l, n)| *l |= n),
                }
            }
        }
    }

    /// Add the first `n` values of the lanes to the groups in `numbers`.
    fn accumulate(&mut self, program: &Program, n: usize, kept: Kept) {
        for (sum, cleared) in program.sums.iter().zip(&mut self.cleared) {
            if let (nulls, true) = &self.set_nulls[sum.valid] {
                kernel::clear(&self.lanes[sum.node][..n], &nulls[..n], &mut cleared[..n]);
            }
        }
        let lanes: Vec<&[i64; BLOCK]> = (program.sums.iter().zip(&self.cleared))
            .map(|(sum, cleared)| match self.set_nulls[sum.valid].1 {
                true => &**cleared,
                false => &*self.lanes[sum.node],
            })
            .chain([&*self.ones])
            .collect();
        let numbers = &self.numbers[..n];
        let grouped = !program.keys.is_empty();
        let keep = (kept == Kept::Marked).then(|| &self.keep[..n]);
        let total = |lane: &[i64; BLOCK]| match keep {
            Some(keep) => kernel::total_kept(&lane[..n], keep),
            None => kernel::total(&lane[..n]),
        };
        for (words, lanes) in self.totals.words.iter_mut().zip(lanes.chunks(WIDTH)) {
            if grouped {
                kernel::add_lanes(words, numbers, lanes);
            } else {
                // Those of number 1.
                for (word, lane) in words[lanes.len()..].iter_mut().zip(lanes) {
                    *word += total(lane);
                }
            }
        }
        let sets = self.totals.sets;
        for (i, (lane, any)) in self.set_nulls.iter().enumerate() {
            if *any && grouped {
                for (&number, null) in numbers.iter().zip(lane.iter()) {
                    self.totals.nulls[usize::from(number) * sets + i] += null;
                }
            } else if *any {
                self.totals.nulls[sets + i] += total(lane);
            }
        }
        for (i, (argument, min)) in program.extremes.iter().enumerate() {
            let values = &self.lanes[argument.node][..n];
            let (nulls, any) = &self.set_nulls[argument.valid];
            let nulls = any.then(|| &nulls[..n]);
            if grouped {
                for (row, (&number, &value)) in numbers.iter().zip(values).enumerate() {
                    if nulls.is_none_or(|nulls| nulls[row] == 0) {
                        self.totals.extreme(number.into(), i, value.into());
                    }
                }
            } else if let Some(value) = kernel::extreme(values, keep, nulls, *min) {
                self.totals.extreme(1, i, value.into());
            }
        }
    }

    /// A block with a value that a lane cannot hold, computed by DataFusion.
    fn wide(&mut self, program: &Program, block: &RecordBatch) -> Result<()> {
        let mut block = block.clone();
        if let Some(predicate) = &program.predicate {
            block = filter_record_batch(&block, &passed(predicate, &block)?)?;
        }
        for (lookup, table) in program.lookups.iter().zip(&*self.tables) {
            let (keys, nulls) = lookup::keys(block.column(lookup.key))?;
            let mut keep = [1; BLOCK];
            table.mark(keys, nulls, &mut keep[..block.num_rows()]);
            let keep = keep.iter().take(block.num_rows()).map(|&k| Some(k != 0));
            block = filter_record_batch(&block, &keep.collect::<BooleanArray>())?;
        }
        let block = &block;
        let n = block.num_rows();
        if n == 0 {
            return Ok(());
        }
        if program.keys.is_empty() {
            self.numbers[..n].fill(1);
            self.totals.grow(2);
        } else {
            self.assign(program, |c| block.column(c).clone(), Rows::All(n))?;
        }
        let evaluate = |expr: &Arc<dyn PhysicalExpr>| -> Result<ArrayRef> {
            let array = expr.evaluate(block)?.into_array(n)?;
            if !integer(array.data_type()) {
                return exec_err!("unexpected fused aggregate input {}", array.data_type());
            }
            Ok(array)
        };
        let numbers = &self.numbers[..n];
        let width = self.totals.width;
        for (i, sum) in program.sums.iter().enumerate() {
            let array = evaluate(&sum.expr)?;
            each!(values(array.as_ref()).expect("an integer"), v => {
                for (row, (&number, &v)) in numbers.iter().zip(v).enumerate() {
                    if array.is_valid(row) {
                        let total = &mut self.totals.wide[usize::from(number) * width + i];
                        *total = total.wrapping_add(v.wide());
                    }
                }
            });
        }
        for (i, (argument, _)) in program.extremes.iter().enumerate() {
            let array = evaluate(&argument.expr)?;
            each!(values(array.as_ref()).expect("an integer"), v => {
                for (row, (&number, &v)) in numbers.iter().zip(v).enumerate() {
                    if array.is_valid(row) {
                        self.totals.extreme(number.into(), i, v.wide());
                    }
                }
            });
        }
        for (i, set) in program.valid.iter().enumerate() {
            let columns: Vec<_> = set.iter().map(|&c| block.column(c)).collect();
            if columns.iter().all(|c| c.null_count() == 0) {
                continue;
            }
            for (row, &number) in numbers.iter().enumerate() {
                let null = columns.iter().any(|c| c.is_null(row));
                self.totals.nulls[usize::from(number) * self.totals.sets + i] += i64::from(null);
            }
        }
        for &number in numbers {
            self.totals.wide[usize::from(number) * width + width - 1] += 1;
        }
        Ok(())
    }

    /// Move the partial states of all groups to [`Self::ready`]. A global
    /// aggregate has one group, which may have no rows.
    pub(super) fn flush(&mut self, program: &Program) -> Result<()> {
        self.totals.grow(2);
        self.totals.spill();
        let totals = &self.totals;
        let rows_of = |g: usize| totals.wide[g * totals.width + totals.width - 1];
        let groups: Vec<usize> = if program.keys.is_empty() {
            vec![1]
        } else {
            // Rows that were filtered out may have been given groups.
            let numbers = 1..self.groups.len() + 1;
            numbers.filter(|&g| rows_of(g) > 0).collect()
        };
        let valid = |set: usize, g: usize| rows_of(g) as i64 - totals.nulls[g * totals.sets + set];
        let fields = program.schema.fields();
        let mut columns = vec![];
        for (k, (key, &part)) in program.keys.iter().zip(&program.part_of).enumerate() {
            let data_type = fields[k].data_type();
            columns.push(match *key {
                Key::Column(_) => self.groups.array(part, data_type, &groups)?,
                Key::Joined(lookup, column) => {
                    let numbers = self.groups.numbers(part, &groups);
                    self.tables[lookup].array(column, data_type, &numbers)?
                }
            });
        }
        for state in &program.states {
            let data_type = fields[columns.len()].data_type();
            let counts = |set: usize| groups.iter().map(move |&g| valid(set, g));
            let integers = |values: &dyn Fn(usize) -> i128, set: usize| -> Result<ArrayRef> {
                let value = |&g: &usize| (valid(set, g) > 0).then(|| values(g));
                let values = groups.iter().map(value);
                Ok(match data_type {
                    DataType::Decimal128(..) => Arc::new(
                        values
                            .collect::<Decimal128Array>()
                            .with_data_type(data_type.clone()),
                    ),
                    DataType::Float64 => Arc::new(
                        values
                            .map(|v| v.map(|v| v as f64))
                            .collect::<Float64Array>(),
                    ),
                    // Wraps like DataFusion's sum: the checked one's partial
                    // sums are decimals.
                    _ => cast(
                        &values.map(|v| v.map(|v| v as i64)).collect::<Int64Array>(),
                        &match data_type {
                            DataType::Date32 => DataType::Int32,
                            other => other.clone(),
                        },
                    )
                    .and_then(|array| cast(&array, data_type))?,
                })
            };
            columns.push(match *state {
                // Of a mean, which has none without a value.
                State::Count(set) if *data_type == DataType::UInt64 => Arc::new(
                    counts(set)
                        .map(|n| (n > 0).then_some(n as u64))
                        .collect::<UInt64Array>(),
                )
                    as ArrayRef,
                State::Count(set) => Arc::new(counts(set).collect::<Int64Array>()),
                State::Sum(i) => {
                    let sum = |g: usize| totals.wide[g * totals.width + i];
                    integers(&sum, program.sums[i].valid)?
                }
                State::Extreme(i) => {
                    let extreme = |g: usize| totals.extremes[g * totals.start.len() + i];
                    integers(&extreme, program.extremes[i].0.valid)?
                }
            });
        }
        if !groups.is_empty() {
            self.ready
                .push(RecordBatch::try_new(program.schema.clone(), columns)?);
        }
        self.groups.reset();
        self.totals = Totals::new(program);
        Ok(())
    }
}

/// About how long a test takes on a row, by its columns' widths.
fn cost(test: &Test, views: &[Option<View>], tables: &[Table]) -> f64 {
    let width = |c: usize| match views[c].as_ref().and_then(|v| v.values) {
        Some(Values::I8(_)) => 1.0,
        Some(Values::I16(_)) => 1.5,
        Some(Values::I32(_)) => 2.0,
        Some(Values::I64(_)) => 4.0,
        Some(Values::I128(_)) | None => 8.0,
    };
    match test {
        Test::Range(c, ..) | Test::Unequal(c, _) => width(*c),
        Test::Compared(a, _, b) => width(*a) + width(*b),
        // One value after the other, from memory that is near for small
        // tables only.
        Test::Found(l, _) => match tables[*l].bytes() {
            0..0x1_0000 => 24.0,
            0x1_0000..0x10_0000 => 32.0,
            _ => 48.0,
        },
        Test::Other { columns, .. } => 40.0 * columns.len() as f64,
    }
}

/// What a test reads: `decided` is its own.
#[derive(Clone, Copy)]
struct Context<'a> {
    tables: &'a [Table],
    decided: &'a Option<Decided>,
    batch: &'a Chunk,
    views: &'a [Option<View<'a>>],
}

/// Which rows of `batch` pass a predicate; NULL does not.
fn passed(predicate: &Arc<dyn PhysicalExpr>, batch: &RecordBatch) -> Result<BooleanArray> {
    let passed = predicate.evaluate(batch)?.into_array(batch.num_rows())?;
    let Some(passed) = passed.as_boolean_opt() else {
        return exec_err!("a predicate of type {}", passed.data_type());
    };
    Ok(match passed.null_count() {
        0 => passed.clone(),
        _ => prep_null_mask_filter(passed),
    })
}

fn integers<'a>(
    views: &[Option<View<'a>>],
    c: usize,
) -> Result<(Values<'a>, Option<&'a NullBuffer>)> {
    match &views[c] {
        Some(View {
            values: Some(values),
            nulls,
        }) => Ok((*values, *nulls)),
        _ => exec_err!("column {c} of a fused aggregate has no integers"),
    }
}

/// Clears `keep` where a row of the block from `start` fails `test`.
fn mark(test: &Test, context: Context, start: usize, keep: &mut [u8]) -> Result<()> {
    let Context {
        tables,
        decided,
        batch,
        views,
    } = context;
    let n = keep.len();
    let clear = |nulls: Option<&NullBuffer>, keep: &mut [u8]| {
        if let Some(nulls) = nulls {
            for (k, valid) in keep.iter_mut().zip(nulls.slice(start, n).iter()) {
                *k &= u8::from(valid);
            }
        }
    };
    match test {
        Test::Range(c, lo, hi) => {
            let (values, nulls) = integers(views, *c)?;
            each!(values, v => kernel::keep_range(&v[start..start + n], *lo, *hi, keep));
            clear(nulls, keep);
        }
        Test::Found(l, key) => {
            let (keys, nulls) = integers(views, *key)?;
            tables[*l].mark(keys.slice(start, n), None, keep);
            clear(nulls, keep);
        }
        Test::Unequal(c, value) => {
            let (values, nulls) = integers(views, *c)?;
            each!(values, v => kernel::keep_unequal(&v[start..start + n], *value, keep));
            clear(nulls, keep);
        }
        Test::Compared(a, op, b) => {
            let ((x, nulls), (y, others)) = (integers(views, *a)?, integers(views, *b)?);
            let rows = start..start + n;
            match (x, y) {
                (Values::I8(x), Values::I8(y)) => {
                    kernel::keep_compared(&x[rows.clone()], *op, &y[rows], keep);
                }
                (Values::I16(x), Values::I16(y)) => {
                    kernel::keep_compared(&x[rows.clone()], *op, &y[rows], keep);
                }
                (Values::I32(x), Values::I32(y)) => {
                    kernel::keep_compared(&x[rows.clone()], *op, &y[rows], keep);
                }
                (Values::I64(x), Values::I64(y)) => {
                    kernel::keep_compared(&x[rows.clone()], *op, &y[rows], keep);
                }
                (Values::I128(x), Values::I128(y)) => {
                    kernel::keep_compared(&x[rows.clone()], *op, &y[rows], keep);
                }
                (x, y) => {
                    for (i, k) in keep.iter_mut().enumerate() {
                        *k &= u8::from(op.of(x.at(start + i), y.at(start + i)));
                    }
                }
            }
            clear(nulls, keep);
            clear(others, keep);
        }
        Test::Other {
            expr,
            columns,
            schema,
        } => {
            if let Some(decided) = decided {
                let pass = decided.passes(&batch.columns[columns[0]], start);
                for (row, k) in keep.iter_mut().enumerate() {
                    *k &= pass(row);
                }
                return Ok(());
            }
            let columns = (columns.iter().zip(schema.fields()))
                .map(|(&c, f)| widen(&batch.columns[c].slice(start, n), f.data_type()))
                .collect::<Result<_>>()?;
            let options = RecordBatchOptions::new().with_row_count(Some(n));
            let block = RecordBatch::try_new_with_options(schema.clone(), columns, &options)?;
            let passed = passed(expr, &block)?;
            for (k, passed) in keep.iter_mut().zip(passed.values().iter()) {
                *k &= u8::from(passed);
            }
        }
    }
    Ok(())
}

/// Keeps those of `rows[..k]`, of the block from `start`, that pass `test`;
/// returns how many.
fn list(
    test: &Test,
    context: Context,
    start: usize,
    n: usize,
    rows: &mut [u32; BLOCK],
    k: usize,
) -> Result<usize> {
    let Context {
        tables,
        decided,
        batch,
        views,
    } = context;
    let valid = |nulls: Option<&NullBuffer>, rows: &mut [u32; BLOCK], k: usize| match nulls {
        Some(nulls) => kernel::retain(rows, k, |r| nulls.is_valid(start + r)),
        None => k,
    };
    Ok(match test {
        Test::Range(c, lo, hi) => {
            let (values, nulls) = integers(views, *c)?;
            let k = each!(values, v => {
                kernel::rows_range(&v[start..start + n], *lo, *hi, rows, k)
            });
            valid(nulls, rows, k)
        }
        Test::Found(l, key) => {
            let (keys, nulls) = integers(views, *key)?;
            let k = valid(nulls, rows, k);
            tables[*l].retain(keys.slice(start, n), rows, k)
        }
        Test::Unequal(c, value) => {
            let (values, nulls) = integers(views, *c)?;
            let k = each!(values, v => {
                kernel::rows_unequal(&v[start..start + n], *value, rows, k)
            });
            valid(nulls, rows, k)
        }
        Test::Compared(a, op, b) => {
            let ((x, nulls), (y, others)) = (integers(views, *a)?, integers(views, *b)?);
            let (from, to) = (start, start + n);
            let k = match (x, y) {
                (Values::I8(x), Values::I8(y)) => {
                    kernel::rows_compared(&x[from..to], *op, &y[from..to], rows, k)
                }
                (Values::I16(x), Values::I16(y)) => {
                    kernel::rows_compared(&x[from..to], *op, &y[from..to], rows, k)
                }
                (Values::I32(x), Values::I32(y)) => {
                    kernel::rows_compared(&x[from..to], *op, &y[from..to], rows, k)
                }
                (Values::I64(x), Values::I64(y)) => {
                    kernel::rows_compared(&x[from..to], *op, &y[from..to], rows, k)
                }
                (Values::I128(x), Values::I128(y)) => {
                    kernel::rows_compared(&x[from..to], *op, &y[from..to], rows, k)
                }
                (x, y) => kernel::retain(rows, k, |r| op.of(x.at(start + r), y.at(start + r))),
            };
            let k = valid(nulls, rows, k);
            valid(others, rows, k)
        }
        Test::Other {
            expr,
            columns,
            schema,
        } => {
            if let Some(decided) = decided {
                let pass = decided.passes(&batch.columns[columns[0]], start);
                return Ok(kernel::retain(rows, k, |r| pass(r) != 0));
            }
            let taken = UInt32Array::from(rows[..k].to_vec());
            let columns = (columns.iter().zip(schema.fields()))
                .map(|(&c, f)| {
                    let kept = take(&batch.columns[c].slice(start, n), &taken, None)?;
                    widen(&kept, f.data_type())
                })
                .collect::<Result<_>>()?;
            let options = RecordBatchOptions::new().with_row_count(Some(k));
            let block = RecordBatch::try_new_with_options(schema.clone(), columns, &options)?;
            let passed = passed(expr, &block)?;
            let mut keep = [0; BLOCK];
            for (k, passed) in keep.iter_mut().zip(passed.values().iter()) {
                *k = u8::from(passed);
            }
            kernel::rows_kept(&keep, rows, k)
        }
    })
}
