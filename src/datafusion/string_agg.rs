//! `string_agg` with GROUP BY.
//!
//! DataFusion keeps a string for every group and appends to it. With many
//! groups that is an allocation for each, and with few of them the strings
//! grow to megabytes: on macOS, moving those took up to a second now and then,
//! for a query of 20 ms.
//!
//! [`Concat`] keeps the arrays it reads, with the group of each value. When the
//! results are wanted, it knows how long the string of each group becomes, and
//! one pass over the values copies each to its place.
//!
//! Some arrays are not kept, and their values are copied into a [`Chunk`]
//! instead: those that would hold far more memory than their values need, and
//! the short strings that another phase of the aggregate hands over. There are
//! many small arrays of these, whose memory is soon used again.
use ::datafusion::{
    arrow::{
        array::{
            BooleanArray, ByteView, GenericStringArray, LargeStringArray, OffsetSizeTrait,
            StringViewArray,
        },
        buffer::{Buffer, NullBuffer, OffsetBuffer},
        compute::{cast, nullif},
    },
    common::{Result, exec_err},
    execution::SessionStateBuilder,
    functions_aggregate::string_agg::StringAgg,
    logical_expr::{
        Accumulator, AggregateUDF, AggregateUDFImpl, Documentation, EmitTo, GroupsAccumulator,
        ReversedUDAF, Signature,
        function::{AccumulatorArgs, StateFieldsArgs},
    },
    physical_expr::expressions::Literal,
};
use arrow_array::{Array, ArrayRef, cast::AsArray};
use arrow_schema::{DataType, FieldRef};
use std::{collections::HashSet, fmt, sync::Arc};

/// Bytes that the kept arrays may hold beyond twice the text that was read.
const SLACK: usize = 1 << 20;
/// Groups up to which the lengths of their strings are added up while the values
/// are read. Those of more groups would take the place of the groups' keys in
/// the cache.
const FEW: usize = 1 << 12;
/// Bytes from which the strings of another phase are long, on average.
const LONG: usize = 256;
/// Bytes of a [`Chunk`], unless a value is longer.
const CHUNK: usize = 1 << 20;
/// Bytes that are copied at once, where there are as many, for a value that has
/// no more: far faster than as many as the value has.
const WIDE: usize = 32;
/// The same for shorter ones. With many groups each string is somewhere else,
/// and more bytes would more often be in two cache lines.
const NARROW: usize = 16;
/// Values up to this length are part of their view.
const INLINE: usize = 12;
/// The group of a value that does not count.
const NONE: u32 = u32::MAX;

/// DataFusion's `string_agg` but for [`Concat`].
#[derive(Debug, PartialEq, Eq, Hash)]
struct GroupedStringAgg {
    inner: Arc<AggregateUDF>,
}

impl AggregateUDFImpl for GroupedStringAgg {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn signature(&self) -> &Signature {
        self.inner.signature()
    }
    fn return_type(&self, types: &[DataType]) -> Result<DataType> {
        self.inner.return_type(types)
    }
    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        self.inner.state_fields(args)
    }
    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        self.inner.accumulator(args)
    }
    fn reverse_expr(&self) -> ReversedUDAF {
        self.inner.reverse_udf()
    }
    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        self.inner.groups_accumulator_supported(args)
    }
    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let literal = args.exprs[1].downcast_ref::<Literal>();
        match literal.map(|literal| (literal.value().is_null(), literal.value().try_as_str())) {
            Some((true, _)) => Ok(Box::new(Concat::new(""))),
            Some((_, Some(Some(delimiter)))) => Ok(Box::new(Concat::new(delimiter))),
            // Fails, and says why.
            _ => self.inner.create_groups_accumulator(args),
        }
    }
    fn documentation(&self) -> Option<&Documentation> {
        self.inner.documentation()
    }
}

/// Copy the first `length` bytes of `from` to the start of `to`, and maybe more
/// that lie behind them.
#[inline]
fn copy(from: &[u8], length: usize, to: &mut [u8]) {
    if length <= NARROW
        && let (Some(from), Some(to)) = (from.first_chunk(), to.first_chunk_mut::<NARROW>())
    {
        *to = *from;
    } else if length <= WIDE
        && let (Some(from), Some(to)) = (from.first_chunk(), to.first_chunk_mut::<WIDE>())
    {
        *to = *from;
    } else {
        to[..length].copy_from_slice(&from[..length]);
    }
}

/// Where the strings of the first groups go.
struct Target<'a> {
    offsets: &'a [i64],
    /// Where the next value of each group goes.
    places: Vec<usize>,
    bytes: Vec<u8>,
}

/// An array of strings. Methods with a body are here to be compiled for each
/// type.
trait Strings: fmt::Debug + Send + Sync {
    fn length(&self, row: usize) -> usize;
    /// Copy a value to the start of `to`, and maybe more that lies behind it.
    fn copy_to(&self, row: usize, to: &mut [u8]);
    /// What holds the text.
    fn buffers(&self) -> &[Buffer];

    /// The bytes of the values that have a group.
    fn text(&self, groups: &[u32]) -> usize {
        let lengths = groups.iter().enumerate().map(|(row, &group)| match group {
            NONE => 0,
            _ => self.length(row),
        });
        lengths.sum()
    }

    /// Add the values to the lengths of their groups, with a delimiter after
    /// each, and note which groups have any.
    fn measure(&self, groups: &[u32], delimiter: usize, lengths: &mut [usize], seen: &mut [bool]) {
        for (row, &group) in groups.iter().enumerate() {
            if let Some(of_group) = lengths.get_mut(group as usize) {
                *of_group += self.length(row) + delimiter;
                seen[group as usize] = true;
            }
        }
    }

    /// Copy the values that have a group to the end of `log`. Returns the bytes
    /// of new chunks.
    fn append(&self, groups: &[u32], log: &mut Vec<Rows>) -> usize {
        let mut new = 0;
        for (row, &group) in groups.iter().enumerate() {
            if group == NONE {
                continue;
            }
            let length = self.length(row);
            let (chunk, groups) = room(log, length, &mut new);
            let used = chunk.text.len();
            chunk.text.resize(used + length, 0);
            self.copy_to(row, &mut chunk.text[used..]);
            chunk.offsets.push(used + length);
            groups.push(group);
        }
        new
    }

    /// Copy the values of the groups that `target` has.
    fn write(&self, groups: &[u32], delimiter: &[u8], target: &mut Target) {
        for (row, &group) in groups.iter().enumerate() {
            let string = group as usize;
            let Some(place) = target.places.get_mut(string) else {
                continue;
            };
            // What is copied too much comes before the end of the same string,
            // and its other values are written over it.
            let rest = &mut target.bytes[*place..target.offsets[string + 1] as usize];
            let length = self.length(row);
            self.copy_to(row, rest);
            *place += length;
            // Before the end of the string, another value follows.
            if let Some(rest) = rest.get_mut(length..).filter(|rest| !rest.is_empty()) {
                match delimiter {
                    [one] => rest[0] = *one,
                    _ => rest[..delimiter.len()].copy_from_slice(delimiter),
                }
                *place += delimiter.len();
            }
        }
    }
}

impl<O: OffsetSizeTrait> Strings for GenericStringArray<O> {
    #[inline]
    fn length(&self, row: usize) -> usize {
        self.value_length(row).as_usize()
    }
    #[inline]
    fn copy_to(&self, row: usize, to: &mut [u8]) {
        let start = self.value_offsets()[row].as_usize();
        copy(&self.values()[start..], self.length(row), to);
    }
    fn buffers(&self) -> &[Buffer] {
        std::slice::from_ref(self.values())
    }
    fn append(&self, groups: &[u32], log: &mut Vec<Rows>) -> usize {
        let mut new = 0;
        // All of the text at once, where nothing is left out.
        for (from, rows) in runs(groups) {
            let offsets = &self.value_offsets()[from..=from + rows.len()];
            let (start, end) = (offsets[0].as_usize(), offsets[rows.len()].as_usize());
            let (chunk, groups) = room(log, end - start, &mut new);
            let used = chunk.text.len();
            chunk.text.extend_from_slice(&self.values()[start..end]);
            let ends = offsets[1..].iter().map(|end| used + end.as_usize() - start);
            chunk.offsets.extend(ends);
            groups.extend_from_slice(rows);
        }
        new
    }
}

impl Strings for StringViewArray {
    #[inline]
    fn length(&self, row: usize) -> usize {
        self.views()[row] as u32 as usize
    }
    #[inline]
    fn copy_to(&self, row: usize, to: &mut [u8]) {
        let view = self.views()[row];
        let length = view as u32 as usize;
        if length <= INLINE {
            // The text follows the length.
            let mut text = [0; WIDE];
            text[..INLINE].copy_from_slice(&view.to_le_bytes()[4..]);
            return copy(&text, length, to);
        }
        let view = ByteView::from(view);
        let text = &self.data_buffers()[view.buffer_index as usize];
        copy(&text[view.offset as usize..], length, to);
    }
    fn buffers(&self) -> &[Buffer] {
        self.data_buffers()
    }
}

/// Values one after the other, copied from arrays that are not kept.
#[derive(Debug)]
struct Chunk {
    text: Vec<u8>,
    /// Where each value begins, and where the next will.
    offsets: Vec<usize>,
}

/// A chunk at the end of `log` with room for `least` bytes, and the groups of its
/// values. Adds the bytes of a new one to `new`.
#[inline]
fn room<'a>(
    log: &'a mut Vec<Rows>,
    least: usize,
    new: &mut usize,
) -> (&'a mut Chunk, &'a mut Vec<u32>) {
    let last = match log.last().map(|rows| &rows.values) {
        Some(Values::Copied(Chunk { text, .. })) => {
            Some((text.capacity(), text.capacity() - text.len()))
        }
        _ => None,
    };
    if last.is_none_or(|(_, room)| room < least) {
        // Little for the first: most logs of many queries stay small.
        let bytes = last.map_or(0, |(bytes, _)| 2 * bytes);
        let text = Vec::with_capacity(bytes.clamp(1 << 10, CHUNK).max(least));
        *new += text.capacity();
        let offsets = vec![0];
        log.push(Rows {
            values: Values::Copied(Chunk { text, offsets }),
            groups: vec![],
        });
    }
    match log.last_mut() {
        Some(Rows {
            values: Values::Copied(chunk),
            groups,
        }) => (chunk, groups),
        _ => unreachable!("one was added"),
    }
}

/// The rows between those without a group, and where they begin.
fn runs(groups: &[u32]) -> impl Iterator<Item = (usize, &[u32])> {
    let mut next = 0;
    let runs = groups.split(|&group| group == NONE).map(move |run| {
        let from = next;
        next += run.len() + 1;
        (from, run)
    });
    runs.filter(|(_, run)| !run.is_empty())
}

impl Strings for Chunk {
    #[inline]
    fn length(&self, row: usize) -> usize {
        self.offsets[row + 1] - self.offsets[row]
    }
    #[inline]
    fn copy_to(&self, row: usize, to: &mut [u8]) {
        copy(&self.text[self.offsets[row]..], self.length(row), to);
    }
    fn buffers(&self) -> &[Buffer] {
        &[]
    }
}

#[derive(Debug)]
enum Values {
    Kept(Box<dyn Strings>),
    Copied(Chunk),
}

/// Values that were read, and the group of each or [`NONE`].
#[derive(Debug)]
struct Rows {
    values: Values,
    groups: Vec<u32>,
}

impl Rows {
    fn strings(&self) -> &dyn Strings {
        match &self.values {
            Values::Kept(values) => values.as_ref(),
            Values::Copied(values) => values,
        }
    }
}

fn strings(values: &ArrayRef) -> Result<Box<dyn Strings>> {
    Ok(match values.data_type() {
        DataType::Utf8 => Box::new(values.as_string::<i32>().clone()),
        DataType::LargeUtf8 => Box::new(values.as_string::<i64>().clone()),
        DataType::Utf8View => Box::new(values.as_string_view().clone()),
        other => return exec_err!("string_agg of {other}"),
    })
}

/// The `string_agg` of every group.
#[derive(Debug)]
struct Concat {
    delimiter: Vec<u8>,
    groups: usize,
    /// Whether `lengths` and `seen` are those of `log`. See [`FEW`].
    measured: bool,
    /// How long the string of each group is, with a delimiter after every value.
    lengths: Vec<usize>,
    /// Which groups have values. These can be empty.
    seen: Vec<bool>,
    /// The values that were read, in their order.
    log: Vec<Rows>,
    /// Bytes of the groups in `log`, and of the views or offsets of the values.
    rows: usize,
    /// Bytes of the chunks in `log`.
    copied: usize,
    /// Bytes of the values in `log`.
    used: usize,
    /// Bytes of the buffers of the kept ones, and where these are.
    held: usize,
    buffers: HashSet<usize>,
    /// See [`SLACK`].
    slack: usize,
}

impl Concat {
    fn new(delimiter: &str) -> Self {
        Self {
            delimiter: delimiter.as_bytes().to_vec(),
            groups: 0,
            measured: true,
            lengths: vec![],
            seen: vec![],
            log: vec![],
            rows: 0,
            copied: 0,
            used: 0,
            held: 0,
            buffers: HashSet::new(),
            slack: SLACK,
        }
    }

    /// Copy `values`, or keep them if their buffers hold not too much else.
    fn add(&mut self, values: Box<dyn Strings>, groups: Vec<u32>, merged: bool) {
        let text = values.text(&groups);
        self.used += text;
        if merged && text < LONG * groups.len() {
            return self.copy(values.as_ref(), &groups);
        }
        let place = |buffer: &Buffer| buffer.data_ptr().addr().get();
        let new = (values.buffers().iter()).filter(|b| !self.buffers.contains(&place(b)));
        let new: usize = new.map(Buffer::capacity).sum();
        if self.held + new > 2 * self.used + self.slack {
            return self.copy(values.as_ref(), &groups);
        }
        for buffer in values.buffers() {
            if self.buffers.insert(place(buffer)) {
                self.held += buffer.capacity();
            }
        }
        self.rows += groups.len() * (size_of::<u32>() + size_of::<u128>());
        let values = Values::Kept(values);
        self.log.push(Rows { values, groups });
    }

    fn copy(&mut self, values: &dyn Strings, groups: &[u32]) {
        self.rows += groups.len() * (size_of::<u32>() + size_of::<usize>());
        self.copied += values.append(groups, &mut self.log);
    }

    /// Read `values`, which are results of another phase if `merged`.
    fn read(
        &mut self,
        values: &ArrayRef,
        groups: &[usize],
        filter: Option<&BooleanArray>,
        total: usize,
        merged: bool,
    ) -> Result<()> {
        self.groups = total;
        self.measured &= total <= FEW;
        let mut groups: Vec<_> = groups.iter().map(|&group| group as u32).collect();
        let mut leave_out = |counts: &NullBuffer| {
            if counts.null_count() > 0 {
                let rows = groups.iter_mut().zip(counts);
                rows.for_each(|(group, counts)| *group = if counts { *group } else { NONE });
            }
        };
        if let Some(nulls) = values.nulls() {
            leave_out(nulls);
        }
        if let Some(filter) = filter {
            leave_out(&NullBuffer::new(filter.values().clone()));
            if let Some(nulls) = filter.nulls() {
                leave_out(nulls);
            }
        }
        let values = strings(values)?;
        if self.measured {
            self.measure(values.as_ref(), &groups);
        }
        self.add(values, groups, merged);
        Ok(())
    }

    fn measure(&mut self, values: &dyn Strings, groups: &[u32]) {
        self.lengths.resize(self.groups, 0);
        self.seen.resize(self.groups, false);
        let (delimiter, lengths) = (self.delimiter.len(), &mut self.lengths);
        values.measure(groups, delimiter, lengths, &mut self.seen);
    }

    /// The strings of the first `groups` groups.
    fn results(&mut self, groups: usize) -> LargeStringArray {
        let log = std::mem::take(&mut self.log);
        if !self.measured {
            self.lengths.clear();
            self.seen.clear();
            for rows in &log {
                self.measure(rows.strings(), &rows.groups);
            }
            self.measured = true;
        }
        self.lengths.resize(self.groups, 0);
        self.seen.resize(self.groups, false);
        let rest = (self.lengths.split_off(groups), self.seen.split_off(groups));
        let lengths = std::mem::replace(&mut self.lengths, rest.0);
        let seen = std::mem::replace(&mut self.seen, rest.1);
        let last = seen
            .iter()
            .map(|&seen| usize::from(seen) * self.delimiter.len());
        let lengths = lengths.iter().zip(last).map(|(all, last)| all - last);
        let offsets = OffsetBuffer::<i64>::from_lengths(lengths);
        let mut target = Target {
            offsets: &offsets,
            places: offsets[..groups].iter().map(|&o| o as usize).collect(),
            bytes: vec![0; offsets[groups] as usize],
        };
        for rows in &log {
            let values = rows.strings();
            values.write(&rows.groups, &self.delimiter, &mut target);
        }
        let bytes = target.bytes;
        self.groups -= groups;
        self.forget(log, groups as u32);
        let nulls = NullBuffer::from(seen);
        let nulls = (nulls.null_count() > 0).then_some(nulls);
        // SAFETY: `offsets` go up from zero to the length of `bytes`. Between
        // two of them there are whole strings, one after the other.
        unsafe { LargeStringArray::new_unchecked(offsets, Buffer::from_vec(bytes), nulls) }
    }

    /// Read `log` again without its first `gone` groups.
    fn forget(&mut self, log: Vec<Rows>, gone: u32) {
        (self.rows, self.copied, self.used, self.held) = (0, 0, 0, 0);
        self.buffers.clear();
        if self.groups == 0 {
            return;
        }
        for Rows { values, mut groups } in log {
            let mut some = false;
            for group in groups.iter_mut().filter(|group| **group != NONE) {
                *group = group.checked_sub(gone).unwrap_or(NONE);
                some |= *group != NONE;
            }
            match values {
                _ if !some => {}
                Values::Kept(values) => self.add(values, groups, false),
                Values::Copied(values) => {
                    self.used += values.text(&groups);
                    self.copy(&values, &groups);
                }
            }
        }
    }
}

impl GroupsAccumulator for Concat {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        groups: &[usize],
        filter: Option<&BooleanArray>,
        total: usize,
    ) -> Result<()> {
        self.read(&values[0], groups, filter, total, false)
    }

    fn merge_batch(&mut self, values: &[ArrayRef], groups: &[usize], total: usize) -> Result<()> {
        self.read(&values[0], groups, None, total, true)
    }

    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        let groups = match emit {
            EmitTo::All => self.groups,
            EmitTo::First(groups) => groups,
        };
        Ok(Arc::new(self.results(groups)))
    }

    fn state(&mut self, emit: EmitTo) -> Result<Vec<ArrayRef>> {
        Ok(vec![self.evaluate(emit)?])
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let values = cast(&values[0], &DataType::LargeUtf8)?;
        let Some(filter) = filter else {
            return Ok(vec![values]);
        };
        let left_out = |counts: Option<bool>| Some(counts != Some(true));
        let left_out: BooleanArray = filter.iter().map(left_out).collect();
        Ok(vec![nullif(&values, &left_out)?])
    }

    fn size(&self) -> usize {
        size_of_val(self)
            + self.delimiter.capacity()
            + self.lengths.capacity() * size_of::<usize>()
            + self.seen.capacity()
            + self.log.capacity() * size_of::<Rows>()
            + self.rows
            + self.buffers.capacity() * size_of::<usize>()
            + self.held
            + self.copied
    }
}

/// Take the place of DataFusion's function where the session has it.
pub(super) fn install(mut builder: SessionStateBuilder) -> SessionStateBuilder {
    for function in builder.aggregate_functions().iter_mut().flatten() {
        if function.inner().is::<StringAgg>() {
            let inner = function.clone();
            *function = Arc::new(AggregateUDF::new_from_impl(GroupedStringAgg { inner }));
        }
    }
    builder
}

#[cfg(test)]
mod tests {
    use super::{Concat, FEW, Values, WIDE};
    use ::datafusion::{
        arrow::{
            array::{Array, ArrayRef, AsArray, BooleanArray, StringArray},
            compute::cast,
            datatypes::DataType,
        },
        logical_expr::{EmitTo, GroupsAccumulator},
    };
    use std::{collections::HashMap, sync::Arc};

    fn random(state: &mut u64, below: usize) -> usize {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 20) as usize % below
    }

    /// What is kept has not much more memory than its values need, all of it is
    /// known, and there is nothing left of groups that were handed on.
    fn check(concat: &Concat) {
        let mut buffers = HashMap::new();
        let (mut used, mut copied) = (0, 0);
        for rows in &concat.log {
            let values = rows.strings();
            used += values.text(&rows.groups);
            if let Values::Copied(chunk) = &rows.values {
                copied += chunk.text.capacity();
            }
            buffers.extend(values.buffers().iter().map(|b| (b.as_ptr(), b.capacity())));
        }
        let held = buffers.values().sum::<usize>();
        assert_eq!((concat.used, concat.held), (used, held));
        assert_eq!(concat.copied, copied);
        assert!(concat.size() >= held + copied);
        assert!(held <= 2 * used + concat.slack);
        assert!(concat.groups > 0 || concat.log.is_empty());
    }

    /// Values with lengths around [`WIDE`], and few that are far longer, are read as columns of every type, slices of others, from rows and
    /// from states, and handed on for some groups or for all.
    #[test]
    fn values_keep_their_order_and_their_groups() {
        let mut state = 88_172_645_463_325_252;
        let (mut kept, mut copied, mut late) = (0, 0, 0);
        let delimiters = [0, 1, 2, WIDE - 1, WIDE, WIDE + 1, 50];
        for round in 0..140 {
            let delimiter = "\u{e9}, ".repeat(20);
            let mut delimiter: String = delimiter.chars().take(delimiters[round % 7]).collect();
            if round % 2 == 0 {
                delimiter = delimiter.replace('\u{e9}', ";");
            }
            let mut concat = Concat::new(&delimiter);
            concat.slack = [0, 1 << 10, 1 << 20][round % 3];
            let mut expected: Vec<Option<String>> = vec![];
            for _ in 0..12 {
                let most = 1 + random(&mut state, [40, 40, 40, 2 * FEW][round % 4]);
                let total = expected.len().max(most);
                expected.resize(total, None);
                let long = random(&mut state, 3) == 0;
                let value = |state: &mut u64| {
                    let length = match random(state, 8) {
                        0 => return None,
                        1 => 0,
                        2 => WIDE - 1 + random(state, 3),
                        3 if long && random(state, 9) == 0 => random(state, 300_000),
                        _ => random(state, 12),
                    };
                    let first = random(state, 26) as u8;
                    let letters =
                        (0..length).map(|at| (b'a' + (first + (at % 26) as u8) % 26) as char);
                    Some(letters.collect::<String>())
                };
                let rows = random(&mut state, 200);
                let start = random(&mut state, 5);
                let values: Vec<_> = (0..rows + start).map(|_| value(&mut state)).collect();
                let array: ArrayRef = Arc::new(StringArray::from_iter(values.clone()));
                let types = [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View];
                let array = cast(&array, &types[random(&mut state, 3)]).unwrap();
                let array = array.slice(start, rows);
                let groups: Vec<_> = (0..rows).map(|_| random(&mut state, total)).collect();
                let counts: Vec<_> = (0..rows)
                    .map(|_| [Some(true), Some(false), None, Some(true)][random(&mut state, 4)])
                    .collect();
                let way = random(&mut state, 3);
                let filter = BooleanArray::from(counts.clone());
                match way {
                    0 => concat.update_batch(&[array], &groups, None, total),
                    1 => concat.update_batch(&[array], &groups, Some(&filter), total),
                    _ => concat.merge_batch(&[array], &groups, total),
                }
                .unwrap();
                for row in 0..rows {
                    let Some(value) = &values[start + row] else {
                        continue;
                    };
                    if way == 1 && counts[row] != Some(true) {
                        continue;
                    }
                    match &mut expected[groups[row]] {
                        Some(string) => *string = format!("{string}{delimiter}{value}"),
                        none => *none = Some(value.clone()),
                    }
                }
                match concat.log.last().map(|rows| &rows.values) {
                    Some(Values::Kept(_)) => kept += 1,
                    Some(Values::Copied(_)) => copied += 1,
                    None => {}
                }
                late += usize::from(!concat.measured);
                check(&concat);
                let (emit, handed_on) = match random(&mut state, 4) {
                    0 => (EmitTo::All, total),
                    1 => {
                        let some = random(&mut state, total + 1);
                        (EmitTo::First(some), some)
                    }
                    _ => continue,
                };
                let found = concat.evaluate(emit).unwrap();
                check(&concat);
                found.to_data().validate_full().unwrap();
                let strings: Vec<_> = expected.drain(..handed_on).collect();
                let found = found.as_string::<i64>().iter();
                assert!(found.eq(strings.iter().map(Option::as_deref)), "{round}");
            }
        }
        assert!(kept.min(copied).min(late) > 100, "{kept} {copied} {late}");
    }
}
