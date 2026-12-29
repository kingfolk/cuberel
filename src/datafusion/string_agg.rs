//! `string_agg` with GROUP BY.
//!
//! DataFusion keeps a string for every group and appends to it. With many
//! groups that is an allocation for each, and with few of them the strings
//! grow to megabytes: on macOS, moving those took up to a second now and then,
//! for a query of 20 ms.
//!
//! [`Concat`] writes all values one after the other into [`Log`], with the
//! group of each. When the results are wanted, their lengths are known, and
//! one pass over the values copies each to its place. Values that lie one after
//! the other already are copied together. What the first phase of an aggregate
//! made, a few long strings, is not copied into the log but kept there.
use ::datafusion::{
    arrow::{
        array::{BooleanArray, GenericStringArray, LargeStringArray, OffsetSizeTrait},
        buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer},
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
use std::sync::Arc;

/// Bytes of one piece of a [`Log`], unless a value is longer. Pieces never
/// move.
const PIECE: usize = 1 << 18;
/// Bytes from which text is kept where it is instead of copied.
const LONG: usize = 1 << 16;
/// Bytes that are copied at once, where there are as many, for a value that has
/// no more: far faster than as many as the value has.
const WIDE: usize = 32;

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

/// The text of consecutive values, none of them cut.
#[derive(Debug)]
enum Piece {
    /// Of a fixed capacity.
    Written(Vec<u8>),
    /// What another operator made.
    Kept(Buffer),
}

impl Piece {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Written(bytes) => bytes,
            Self::Kept(bytes) => bytes,
        }
    }
}

/// The values that were read, in their order.
#[derive(Debug, Default)]
struct Log {
    pieces: Vec<Piece>,
    /// The bytes of `pieces`, used or not.
    held: usize,
    groups: Vec<u32>,
    lengths: Vec<usize>,
}

impl Log {
    /// The last piece, and how much fits: `least` or more.
    #[inline]
    fn room(&mut self, least: usize) -> (&mut Vec<u8>, usize) {
        let room = |piece: &Vec<u8>| piece.capacity() - piece.len();
        let last = match self.pieces.last() {
            Some(Piece::Written(last)) if room(last) >= least => None,
            Some(Piece::Written(last)) => Some(last.capacity()),
            // Little for the first: most logs of many queries stay small.
            _ => Some(0),
        };
        if let Some(last) = last {
            let piece = Vec::with_capacity((last * 2).clamp(1 << 10, PIECE).max(least));
            self.held += piece.capacity();
            self.pieces.push(Piece::Written(piece));
        }
        match self.pieces.last_mut() {
            Some(Piece::Written(last)) => {
                let room = room(last);
                (last, room)
            }
            _ => unreachable!("written to above"),
        }
    }

    #[inline]
    fn push(&mut self, group: u32, value: &[u8]) {
        self.room(value.len()).0.extend_from_slice(value);
        self.groups.push(group);
        self.lengths.push(value.len());
    }

    /// Values whose text lies one after the other in `text`, from each of the
    /// `offsets` to the next. With `keep`, long `text` itself becomes a piece.
    fn push_all<O: OffsetSizeTrait>(
        &mut self,
        groups: &[usize],
        text: &Buffer,
        offsets: &[O],
        keep: bool,
    ) {
        self.groups.extend(groups.iter().map(|&group| group as u32));
        let lengths = offsets.windows(2).map(|o| (o[1] - o[0]).as_usize());
        self.lengths.extend(lengths);
        let mut start = offsets[0].as_usize();
        let end = offsets[groups.len()].as_usize();
        if keep && end - start >= LONG {
            self.held += end - start;
            let text = text.slice_with_length(start, end - start);
            self.pieces.push(Piece::Kept(text));
            return;
        }
        let mut offsets = &offsets[1..];
        while start < end {
            let next = offsets[0].as_usize() - start;
            let (piece, room) = self.room(next);
            let fit = offsets.partition_point(|o| o.as_usize() - start <= room);
            let until = offsets[fit - 1].as_usize();
            piece.extend_from_slice(&text[start..until]);
            (start, offsets) = (until, &offsets[fit..]);
        }
    }

    /// The group and the length of each value, and the text from it on.
    fn iter(&self) -> impl Iterator<Item = (u32, usize, &[u8])> {
        let mut pieces = self.pieces.iter();
        let mut piece: &[u8] = &[];
        let rows = self.groups.iter().zip(&self.lengths);
        rows.map(move |(&group, &length)| {
            // A value is never cut, so one piece ends before the next begins.
            while piece.len() < length {
                piece = pieces.next().expect("as many bytes as lengths").bytes();
            }
            let text = piece;
            piece = &piece[length..];
            (group, length, text)
        })
    }
}

/// Copy the first `length` bytes of `from` to the start of `to`, and maybe more
/// that lie behind them.
#[inline]
fn copy(from: &[u8], length: usize, to: &mut [u8]) {
    if length <= WIDE
        && let (Some(from), Some(to)) = (from.first_chunk::<WIDE>(), to.first_chunk_mut::<WIDE>())
    {
        *to = *from;
        return;
    }
    to[..length].copy_from_slice(&from[..length]);
}

/// The `string_agg` of every group.
#[derive(Debug)]
struct Concat {
    delimiter: String,
    log: Log,
    groups: usize,
}

impl Concat {
    fn new(delimiter: &str) -> Self {
        Self {
            delimiter: delimiter.to_owned(),
            log: Log::default(),
            groups: 0,
        }
    }

    fn append<O: OffsetSizeTrait>(
        &mut self,
        values: &GenericStringArray<O>,
        groups: &[usize],
        counts: Option<BooleanBuffer>,
        keep: bool,
    ) {
        let mut push = |from: usize, to: usize| {
            let (text, offsets) = (values.values(), &values.offsets()[from..=to]);
            self.log.push_all(&groups[from..to], text, offsets, keep);
        };
        match counts {
            None => push(0, groups.len()),
            Some(counts) => counts.set_slices().for_each(|(from, to)| push(from, to)),
        }
    }

    fn read(
        &mut self,
        values: &ArrayRef,
        groups: &[usize],
        filter: Option<&BooleanArray>,
        keep: bool,
    ) -> Result<()> {
        let filter = filter.map(|filter| match filter.nulls() {
            Some(nulls) => filter.values() & nulls.inner(),
            None => filter.values().clone(),
        });
        let nulls = values.nulls().filter(|nulls| nulls.null_count() > 0);
        let counts = match (nulls, filter) {
            (None, None) => None,
            (Some(nulls), None) => Some(nulls.inner().clone()),
            (None, Some(filter)) => Some(filter),
            (Some(nulls), Some(filter)) => Some(nulls.inner() & &filter),
        };
        match values.data_type() {
            DataType::Utf8 => self.append(values.as_string::<i32>(), groups, counts, keep),
            DataType::LargeUtf8 => self.append(values.as_string::<i64>(), groups, counts, keep),
            DataType::Utf8View => {
                let values = values.as_string_view();
                let push = |row: usize| {
                    let value = values.value(row).as_bytes();
                    self.log.push(groups[row] as u32, value);
                };
                match counts {
                    None => (0..groups.len()).for_each(push),
                    Some(counts) => counts.set_indices().for_each(push),
                }
            }
            other => return exec_err!("string_agg of {other}"),
        }
        Ok(())
    }

    /// The strings of the first `groups` groups, and the values of others.
    fn results(&mut self, groups: usize) -> Result<LargeStringArray> {
        let log = std::mem::take(&mut self.log);
        let delimiter = self.delimiter.as_bytes();
        let mut seen = vec![false; groups];
        // How long each string is, with a delimiter after every value.
        let mut lengths = vec![0; groups];
        for (&group, length) in log.groups.iter().zip(&log.lengths) {
            if let Some(string) = lengths.get_mut(group as usize) {
                *string += length + delimiter.len();
                seen[group as usize] = true;
            }
        }
        let last = seen.iter().map(|&seen| usize::from(seen) * delimiter.len());
        let lengths = lengths.iter().zip(last).map(|(all, last)| all - last);
        let offsets = OffsetBuffer::<i64>::from_lengths(lengths);
        let mut bytes = vec![0; offsets[groups] as usize];
        let mut places: Vec<usize> = offsets.iter().map(|&offset| offset as usize).collect();
        for (group, length, text) in log.iter() {
            let string = group as usize;
            if string >= groups {
                self.log.push(group - groups as u32, &text[..length]);
                continue;
            }
            // What is copied too much comes before the end of the same string,
            // and its other values are written over it.
            let last = offsets[string + 1] as usize;
            let rest = &mut bytes[places[string]..last];
            copy(text, length, rest);
            places[string] += length;
            // Before the end of the string, another value follows.
            if let Some(rest) = rest.get_mut(length..).filter(|rest| !rest.is_empty()) {
                copy(delimiter, delimiter.len(), rest);
                places[string] += delimiter.len();
            }
        }
        let nulls = NullBuffer::from(seen);
        let nulls = (nulls.null_count() > 0).then_some(nulls);
        // SAFETY: `offsets` go up from zero to the length of `bytes`. Between
        // two of them there are whole strings, one after the other.
        Ok(unsafe { LargeStringArray::new_unchecked(offsets, Buffer::from_vec(bytes), nulls) })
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
        self.groups = total;
        self.read(&values[0], groups, filter, false)
    }

    fn merge_batch(&mut self, values: &[ArrayRef], groups: &[usize], total: usize) -> Result<()> {
        self.groups = total;
        self.read(&values[0], groups, None, true)
    }

    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        let groups = match emit {
            EmitTo::All => self.groups,
            EmitTo::First(groups) => groups,
        };
        self.groups -= groups;
        Ok(Arc::new(self.results(groups)?))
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
            + self.log.held
            + self.log.pieces.capacity() * size_of::<Piece>()
            + self.log.groups.capacity() * size_of::<u32>()
            + self.log.lengths.capacity() * size_of::<usize>()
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
    use super::{Concat, LONG, Piece, WIDE};
    use ::datafusion::{
        arrow::{
            array::{Array, ArrayRef, AsArray, BooleanArray, StringArray},
            compute::cast,
            datatypes::DataType,
        },
        logical_expr::{EmitTo, GroupsAccumulator},
    };
    use std::sync::Arc;

    fn random(state: &mut u64, below: usize) -> usize {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 20) as usize % below
    }

    /// Values with lengths around [`WIDE`], and few that are longer than a
    /// piece, are read as columns of every type, slices of others, from rows and
    /// from states, and handed on for some groups or for all.
    #[test]
    fn values_keep_their_order_and_their_groups() {
        let mut state = 88_172_645_463_325_252;
        let mut kept = 0;
        let delimiters = [0, 1, 2, WIDE - 1, WIDE, WIDE + 1, 50];
        for round in 0..140 {
            let delimiter = "\u{e9}, ".repeat(20);
            let mut delimiter: String = delimiter.chars().take(delimiters[round % 7]).collect();
            if round % 2 == 0 {
                delimiter = delimiter.replace('\u{e9}', ";");
            }
            let mut concat = Concat::new(&delimiter);
            let mut expected: Vec<Option<String>> = vec![];
            for _ in 0..12 {
                let most = 1 + random(&mut state, 40);
                let total = expected.len().max(most);
                expected.resize(total, None);
                let long = random(&mut state, 3) == 0;
                let value = |state: &mut u64| {
                    let length = match random(state, 8) {
                        0 => return None,
                        1 => 0,
                        2 => WIDE - 1 + random(state, 3),
                        3 if long && random(state, 9) == 0 => LONG + random(state, 5 * LONG),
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
                let pieces = concat.log.pieces.iter();
                kept += pieces.filter(|p| matches!(p, Piece::Kept(_))).count();
                let held: usize = concat.log.pieces.iter().map(|p| p.bytes().len()).sum();
                assert!(concat.size() >= held);
                let (emit, handed_on) = match random(&mut state, 4) {
                    0 => (EmitTo::All, total),
                    1 => {
                        let some = random(&mut state, total + 1);
                        (EmitTo::First(some), some)
                    }
                    _ => continue,
                };
                let found = concat.evaluate(emit).unwrap();
                found.to_data().validate_full().unwrap();
                let strings: Vec<_> = expected.drain(..handed_on).collect();
                let found = found.as_string::<i64>().iter();
                assert!(found.eq(strings.iter().map(Option::as_deref)), "{round}");
            }
        }
        assert!(kept > 50, "{kept}");
    }
}
