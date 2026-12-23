//! `sum` of 64-bit integers: exact, and an error if the total does not fit.
use super::{overflow, sum_udaf};
use ::datafusion::{
    arrow::{
        array::PrimitiveArray,
        datatypes::{ArrowPrimitiveType, Decimal128Type, Int64Type, UInt64Type},
    },
    common::{HashMap, Result, ScalarValue, internal_err},
    logical_expr::{
        Accumulator, AggregateUDF, AggregateUDFImpl, Documentation, EmitTo, GroupsAccumulator,
        ReversedUDAF, SetMonotonicity, Signature,
        function::{AccumulatorArgs, StateFieldsArgs},
        utils::{AggregateOrderSensitivity, format_state_name},
    },
    physical_expr::NullState,
};
use arrow_array::{Array, ArrayRef, BooleanArray, Decimal128Array, cast::AsArray};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, FieldRef};
use std::{
    fmt::Debug,
    hash::Hash,
    sync::{Arc, LazyLock},
};

/// Partial sums: up to 2^64 rows of 64 bits fit 128, though not always 38
/// digits, which nothing checks.
const STATE: DataType = DataType::Decimal128(38, 0);
/// Rows whose halves are added up in 64 bits before they go to the total.
const CHUNK: usize = 1 << 16;

/// The error for a sum that `data_type` cannot hold.
pub(in crate::datafusion) fn out_of_range(
    sum: i128,
    data_type: &DataType,
) -> ::datafusion::error::DataFusionError {
    overflow(format_args!(
        "the sum {sum} is out of range for {data_type}; cast the argument to DECIMAL(38, 0)"
    ))
}

pub(super) fn udaf() -> Arc<AggregateUDF> {
    static ONE: LazyLock<Arc<AggregateUDF>> = LazyLock::new(|| {
        Arc::new(AggregateUDF::new_from_impl(CheckedSum {
            inner: sum_udaf(),
        }))
    });
    ONE.clone()
}

/// DataFusion's `sum`, but exact. Only planned for 64-bit integers.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(in crate::datafusion) struct CheckedSum {
    inner: Arc<AggregateUDF>,
}

/// A 64-bit integer type. Half a sum is that of the upper or lower 32 bits.
trait Word: ArrowPrimitiveType<Native: Eq + Hash + Into<i128> + TryFrom<i128>> + Send + Sync {
    fn halves(v: Self::Native) -> (i64, u64);
    /// `v + w` modulo 2^64, and how often that wrapped around upwards.
    fn add(v: Self::Native, w: Self::Native) -> (Self::Native, i64);
    /// `sum` as `low + high * 2^64`.
    fn split(sum: i128) -> (Self::Native, i64);
}
impl Word for Int64Type {
    #[inline(always)]
    fn halves(v: i64) -> (i64, u64) {
        (v >> 32, v as u64 & 0xffff_ffff)
    }
    #[inline(always)]
    fn add(v: i64, w: i64) -> (i64, i64) {
        let (sum, over) = v.overflowing_add(w);
        (sum, if over { w.signum() } else { 0 })
    }
    fn split(sum: i128) -> (i64, i64) {
        let low = sum as i64;
        (low, ((sum - i128::from(low)) >> 64) as i64)
    }
}
impl Word for UInt64Type {
    #[inline(always)]
    fn halves(v: u64) -> (i64, u64) {
        ((v >> 32) as i64, v & 0xffff_ffff)
    }
    #[inline(always)]
    fn add(v: u64, w: u64) -> (u64, i64) {
        let (sum, over) = v.overflowing_add(w);
        (sum, i64::from(over))
    }
    fn split(sum: i128) -> (u64, i64) {
        (sum as u64, (sum >> 64) as i64)
    }
}

fn join<T: Word>(low: T::Native, high: i64) -> i128 {
    let low: i128 = low.into();
    low + (i128::from(high) << 64)
}

/// The exact sum of `values`' valid rows and their number.
fn total<T: Word>(values: &PrimitiveArray<T>) -> (i128, u64) {
    #[inline(always)]
    fn add<T: Word>(values: impl Iterator<Item = T::Native>) -> i128 {
        let (mut high, mut low) = (0i64, 0u64);
        for v in values {
            let (h, l) = T::halves(v);
            high += h;
            low += l;
        }
        (i128::from(high) << 32) + i128::from(low)
    }
    let all = values.values();
    let sum = match values.nulls().filter(|n| n.null_count() > 0) {
        None => all.chunks(CHUNK).map(|c| add::<T>(c.iter().copied())).sum(),
        Some(nulls) => all
            .chunks(CHUNK)
            .enumerate()
            .map(|(i, chunk)| {
                let valid = nulls.inner().slice(i * CHUNK, chunk.len());
                let zero = T::Native::default();
                let rows = chunk.iter().zip(valid.iter());
                add::<T>(rows.map(|(&v, valid)| if valid { v } else { zero }))
            })
            .sum(),
    };
    (sum, (values.len() - values.null_count()) as u64)
}

fn value<T: Word>(sum: i128) -> Result<T::Native> {
    T::Native::try_from(sum).map_err(|_| out_of_range(sum, &T::DATA_TYPE))
}

fn result<T: Word>(sum: Option<i128>) -> Result<ScalarValue> {
    ScalarValue::new_primitive::<T>(sum.map(value::<T>).transpose()?, &T::DATA_TYPE)
}

/// Also over a sliding window.
#[derive(Debug)]
struct Total<T: Word> {
    sum: i128,
    count: u64,
    _type: std::marker::PhantomData<fn() -> T>,
}

impl<T: Word + Debug> Accumulator for Total<T> {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let (sum, count) = total(values[0].as_primitive::<T>());
        self.sum += sum;
        self.count += count;
        Ok(())
    }
    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let (sum, count) = total(values[0].as_primitive::<T>());
        self.sum -= sum;
        self.count -= count;
        Ok(())
    }
    fn supports_retract_batch(&self) -> bool {
        true
    }
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let sum = (self.count > 0).then_some(self.sum);
        Ok(vec![ScalarValue::Decimal128(sum, 38, 0)])
    }
    // Only whether any row was counted matters for a merged state.
    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        for sum in states[0].as_primitive::<Decimal128Type>().iter().flatten() {
            self.sum += sum;
            self.count += 1;
        }
        Ok(())
    }
    fn evaluate(&mut self) -> Result<ScalarValue> {
        result::<T>((self.count > 0).then_some(self.sum))
    }
    fn size(&self) -> usize {
        size_of_val(self)
    }
}

/// `sum(DISTINCT x)`, also over a sliding window.
#[derive(Debug)]
struct Distinct<T: Word> {
    /// How many rows of the window have each value.
    counts: HashMap<T::Native, u64>,
    sum: i128,
}

impl<T: Word> Distinct<T> {
    fn add(&mut self, values: &PrimitiveArray<T>) {
        for v in values.iter().flatten() {
            let count = self.counts.entry(v).or_insert(0);
            if *count == 0 {
                self.sum += v.into();
            }
            *count += 1;
        }
    }
}

impl<T: Word + Debug> Accumulator for Distinct<T> {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.add(values[0].as_primitive::<T>());
        Ok(())
    }
    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        for v in values[0].as_primitive::<T>().iter().flatten() {
            if let Some(count) = self.counts.get_mut(&v) {
                *count -= 1;
                if *count == 0 {
                    self.counts.remove(&v);
                    self.sum -= v.into();
                }
            }
        }
        Ok(())
    }
    fn supports_retract_batch(&self) -> bool {
        true
    }
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let values = PrimitiveArray::<T>::from_iter_values(self.counts.keys().copied());
        let list = ::datafusion::common::utils::SingleRowListArrayBuilder::new(Arc::new(values));
        Ok(vec![list.build_list_scalar()])
    }
    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        for values in states[0].as_list::<i32>().iter().flatten() {
            self.add(values.as_primitive::<T>());
        }
        Ok(())
    }
    fn evaluate(&mut self) -> Result<ScalarValue> {
        result::<T>((!self.counts.is_empty()).then_some(self.sum))
    }
    fn size(&self) -> usize {
        size_of_val(self) + self.counts.capacity() * (size_of::<(T::Native, u64)>() + 1)
    }
}

/// A sum per group: its low word, and what those wrapped around, if any did.
#[derive(Debug)]
struct Groups<T: Word> {
    low: Vec<T::Native>,
    high: Option<Vec<i64>>,
    nulls: NullState,
}

impl<T: Word> Groups<T> {
    fn take(&mut self, emit: EmitTo) -> (Vec<T::Native>, Option<Vec<i64>>, Option<NullBuffer>) {
        let low = emit.take_needed(&mut self.low);
        let high = self.high.as_mut().map(|high| emit.take_needed(high));
        if self.low.is_empty() {
            self.high = None;
        }
        (low, high, self.nulls.build(emit))
    }
}

impl<T: Word + Debug> GroupsAccumulator for Groups<T> {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        groups: &[usize],
        filter: Option<&BooleanArray>,
        total: usize,
    ) -> Result<()> {
        self.low.resize(total, T::Native::default());
        if let Some(high) = &mut self.high {
            high.resize(total, 0);
        }
        let (low, high) = (&mut self.low, &mut self.high);
        let values = values[0].as_primitive::<T>();
        self.nulls
            .accumulate(groups, values, filter, total, |group, v| {
                let (sum, carry) = T::add(low[group], v);
                low[group] = sum;
                if carry != 0 {
                    high.get_or_insert_with(|| vec![0; total])[group] += carry;
                }
            });
        Ok(())
    }
    fn merge_batch(&mut self, states: &[ArrayRef], groups: &[usize], total: usize) -> Result<()> {
        self.low.resize(total, T::Native::default());
        if let Some(high) = &mut self.high {
            high.resize(total, 0);
        }
        let (low, high) = (&mut self.low, &mut self.high);
        let states = states[0].as_primitive::<Decimal128Type>();
        self.nulls
            .accumulate(groups, states, None, total, |group, v| {
                let (v, upper) = T::split(v);
                let (sum, carry) = T::add(low[group], v);
                low[group] = sum;
                if upper + carry != 0 {
                    high.get_or_insert_with(|| vec![0; total])[group] += upper + carry;
                }
            });
        Ok(())
    }
    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        let (low, high, nulls) = self.take(emit);
        if let Some(high) = high
            && let Some(group) = high.iter().position(|&h| h != 0)
        {
            return Err(out_of_range(
                join::<T>(low[group], high[group]),
                &T::DATA_TYPE,
            ));
        }
        Ok(Arc::new(PrimitiveArray::<T>::new(low.into(), nulls)))
    }
    fn state(&mut self, emit: EmitTo) -> Result<Vec<ArrayRef>> {
        let (low, high, nulls) = self.take(emit);
        let sums: Vec<i128> = match high {
            None => low.into_iter().map(Into::into).collect(),
            Some(high) => (low.into_iter().zip(high))
                .map(|(low, high)| join::<T>(low, high))
                .collect(),
        };
        let sums = Decimal128Array::new(sums.into(), nulls).with_data_type(STATE);
        Ok(vec![Arc::new(sums)])
    }
    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let values = values[0].as_primitive::<T>();
        let sums: Vec<i128> = values.values().iter().map(|&v| v.into()).collect();
        let kept = filter.map(|filter| match filter.nulls() {
            Some(nulls) => NullBuffer::new(filter.values() & nulls.inner()),
            None => NullBuffer::new(filter.values().clone()),
        });
        let nulls = NullBuffer::union(kept.as_ref(), values.nulls());
        let sums = Decimal128Array::new(sums.into(), nulls).with_data_type(STATE);
        Ok(vec![Arc::new(sums)])
    }
    fn size(&self) -> usize {
        self.low.capacity() * size_of::<T::Native>()
            + self.high.as_ref().map_or(0, |high| high.capacity() * 8)
            + self.nulls.size()
    }
}

/// `$make::<T>()` for the integer type of `$args`' result.
macro_rules! typed {
    ($args:expr, $make:ident) => {
        match $args.return_field.data_type() {
            DataType::Int64 => Ok($make::<Int64Type>()),
            DataType::UInt64 => Ok($make::<UInt64Type>()),
            other => internal_err!("checked sum of {other}"),
        }
    };
}

impl AggregateUDFImpl for CheckedSum {
    fn name(&self) -> &str {
        "sum"
    }
    fn signature(&self) -> &Signature {
        self.inner.signature()
    }
    fn return_type(&self, args: &[DataType]) -> Result<DataType> {
        self.inner.return_type(args)
    }
    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        if args.is_distinct {
            return self.inner.state_fields(args);
        }
        let name = format_state_name(args.name, "sum");
        Ok(vec![Arc::new(Field::new(name, STATE, true))])
    }
    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        fn plain<T: Word + Debug>() -> Box<dyn Accumulator> {
            Box::new(Total::<T> {
                sum: 0,
                count: 0,
                _type: std::marker::PhantomData,
            })
        }
        fn distinct<T: Word + Debug>() -> Box<dyn Accumulator> {
            Box::new(Distinct::<T> {
                counts: HashMap::default(),
                sum: 0,
            })
        }
        if args.is_distinct {
            typed!(args, distinct)
        } else {
            typed!(args, plain)
        }
    }
    fn create_sliding_accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        self.accumulator(args)
    }
    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct
    }
    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        fn groups<T: Word + Debug>() -> Box<dyn GroupsAccumulator> {
            Box::new(Groups::<T> {
                low: vec![],
                high: None,
                nulls: NullState::new(),
            })
        }
        typed!(args, groups)
    }
    fn reverse_expr(&self) -> ReversedUDAF {
        ReversedUDAF::Identical
    }
    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        AggregateOrderSensitivity::Insensitive
    }
    fn documentation(&self) -> Option<&Documentation> {
        self.inner.documentation()
    }
    fn set_monotonicity(&self, data_type: &DataType) -> SetMonotonicity {
        self.inner.inner().set_monotonicity(data_type)
    }
}
