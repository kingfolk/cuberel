//! `string_agg` with GROUP BY.
//!
//! DataFusion keeps a string for every group and appends to it. With many
//! groups that is an allocation for each, and with few of them the strings
//! grow to megabytes: on macOS, moving those took up to a second now and then,
//! for a query of 20 ms.
//!
//! [`Concat`] writes all values one after the other into [`Log`], with the
//! group of each. When the results are wanted, their lengths are known, and
//! one pass over the values copies each to its place.
use ::datafusion::{
    arrow::{
        array::{BooleanArray, LargeStringArray, StringArrayType},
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
use std::sync::Arc;

/// Bytes of one piece of a [`Log`], unless a value is longer. Pieces never
/// move.
const PIECE: usize = 1 << 18;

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

/// The values that were read, in their order.
#[derive(Debug, Default)]
struct Log {
    pieces: Vec<String>,
    /// The bytes of `pieces`, used or not.
    held: usize,
    groups: Vec<u32>,
    lengths: Vec<usize>,
}

impl Log {
    #[inline]
    fn push(&mut self, group: u32, value: &str) {
        let room = |piece: &String| piece.capacity() - piece.len() >= value.len();
        if !self.pieces.last().is_some_and(room) {
            // Little for the first: most logs of many queries stay small.
            let last = self.pieces.last().map_or(0, String::capacity);
            let piece = String::with_capacity((last * 2).clamp(1 << 10, PIECE).max(value.len()));
            self.held += piece.capacity();
            self.pieces.push(piece);
        }
        self.pieces.last_mut().expect("one").push_str(value);
        self.groups.push(group);
        self.lengths.push(value.len());
    }

    fn iter(&self) -> impl Iterator<Item = (u32, &str)> {
        let mut pieces = self.pieces.iter();
        let mut piece = "";
        let rows = self.groups.iter().zip(&self.lengths);
        rows.map(move |(&group, &length)| {
            // A value is never cut, so one piece ends before the next begins.
            while piece.len() < length {
                piece = pieces.next().expect("as many bytes as lengths");
            }
            let (value, rest) = piece.split_at(length);
            piece = rest;
            (group, value)
        })
    }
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

    fn append<'a>(
        &mut self,
        values: impl StringArrayType<'a>,
        groups: &[usize],
        filter: Option<&BooleanArray>,
    ) {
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
        let mut push = |row: usize| self.log.push(groups[row] as u32, values.value(row));
        match counts {
            None => (0..groups.len()).for_each(push),
            Some(counts) => counts.set_indices().for_each(&mut push),
        }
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
        for (group, value) in log.iter() {
            let string = group as usize;
            if string >= groups {
                self.log.push(group - groups as u32, value);
                continue;
            }
            let place = places[string];
            let end = place + value.len();
            bytes[place..end].copy_from_slice(value.as_bytes());
            places[string] = end;
            // Before the end of the string, another value follows.
            if end < offsets[string + 1] as usize {
                places[string] = end + delimiter.len();
                bytes[end..places[string]].copy_from_slice(delimiter);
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
        let values = &values[0];
        match values.data_type() {
            DataType::Utf8 => self.append(values.as_string::<i32>(), groups, filter),
            DataType::LargeUtf8 => self.append(values.as_string::<i64>(), groups, filter),
            DataType::Utf8View => self.append(values.as_string_view(), groups, filter),
            other => return exec_err!("string_agg of {other}"),
        }
        Ok(())
    }

    fn merge_batch(&mut self, values: &[ArrayRef], groups: &[usize], total: usize) -> Result<()> {
        self.update_batch(values, groups, None, total)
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
