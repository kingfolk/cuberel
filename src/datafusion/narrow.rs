//! Columns held in fewer bytes than their SQL types take.
//!
//! A `DECIMAL(15, 2)` takes 16 bytes a value in Arrow, and so does a string,
//! whatever they hold: TPC-H Q1 reads 100 bytes of each row for 14 bytes of
//! data. On SF10 these are 6 GB, more than the column cache may keep, and
//! reading them takes longer than computing the query.
//!
//! [`narrow`] stores the integers of an array in the smallest integer type
//! that holds them all, and strings with few distinct values as one-byte
//! codes. The type is chosen for each array by what is in it, so nothing is
//! ever lost, and [`widen`] gives the original values back.
//!
//! [`NarrowSource`] is a scan of such arrays. Its schema has the SQL types,
//! and any operator can read it: the rows are widened a batch at a time.
//! [`super::fused`] reads the arrays as they are stored, and so do an
//! aggregate on the device, which uploads them in a storage of its own
//! ([`super::global::Snapshot`]), and [`super::KeyFilterExec`], which widens
//! only the rows that pass. The adapter's other operators and some of its
//! proofs look at the arrays of a `MemorySourceConfig`, so only two kinds of
//! scans are read this way ([`super::parquet`]): those below an aggregate that
//! is likely to be fused, and for the decimals that a query takes along, those
//! of joins that drop rows.
use ::datafusion::{
    common::{ColumnStatistics, Result, Statistics, exec_err, stats::Precision},
    datasource::{
        memory::MemorySourceConfig,
        source::{DataSource, DataSourceExec},
    },
    execution::TaskContext,
    physical_expr::{EquivalenceProperties, projection::ProjectionExprs},
    physical_plan::{
        DisplayFormatType, ExecutionPlan, Partitioning, PhysicalExpr, SendableRecordBatchStream,
        coop::cooperative,
        execution_plan::SchedulingType,
        projection::{all_alias_free_columns, new_projections_for_columns},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, DictionaryArray, PrimitiveArray, RecordBatch,
    RecordBatchOptions, StringViewArray, UInt8Array,
    cast::AsArray,
    types::{Date32Type, Decimal128Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type},
};
use arrow_buffer::ScalarBuffer;
use arrow_schema::{DataType, SchemaRef};
use std::{collections::HashMap, fmt, sync::Arc};

/// Most distinct strings of an array held as codes.
const CODES: usize = 256;
/// Most distinct views of them: a string may be at several places.
const VIEWS: usize = 1024;
/// Rows a scan widens at a time.
const WIDENED_ROWS: usize = 8192;

/// Whether [`narrow`] may shrink arrays of this type.
pub(crate) fn supported(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Decimal128(..)
            | DataType::Int64
            | DataType::Int32
            | DataType::Date32
            | DataType::Utf8View
    )
}

/// Whether `array` holds a column of `data_type` in a narrower type.
pub(crate) fn is_narrow(array: &dyn Array, data_type: &DataType) -> bool {
    array.data_type() != data_type
}

/// `array` in the fewest bytes a value that hold all of them; itself when
/// that is what it takes already.
pub(crate) fn narrow(array: &ArrayRef) -> ArrayRef {
    let smaller = match array.data_type() {
        DataType::Decimal128(..) => shrink::<Decimal128Type>(array),
        DataType::Int64 => shrink::<Int64Type>(array),
        DataType::Int32 => shrink::<Int32Type>(array),
        DataType::Date32 => shrink::<Date32Type>(array),
        DataType::Utf8View => encode(array.as_string_view()),
        _ => None,
    };
    smaller.unwrap_or_else(|| array.clone())
}

/// Bytes of the smallest integer that holds `lo..=hi`.
pub(crate) fn width(lo: i128, hi: i128) -> usize {
    let within = |min: i128, max: i128| lo >= min && hi <= max;
    if within(i8::MIN.into(), i8::MAX.into()) {
        1
    } else if within(i16::MIN.into(), i16::MAX.into()) {
        2
    } else if within(i32::MIN.into(), i32::MAX.into()) {
        4
    } else if within(i64::MIN.into(), i64::MAX.into()) {
        8
    } else {
        16
    }
}

fn shrink<T: ArrowPrimitiveType>(array: &ArrayRef) -> Option<ArrayRef>
where
    T::Native: Into<i128> + Ord,
{
    let array = array.as_primitive::<T>();
    let values = array.values();
    // What a NULL has in its place counts as well: it is copied too.
    let first = *values.first()?;
    let (lo, hi) = (values.iter()).fold((first, first), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let width = width(lo.into(), hi.into());
    if width >= size_of::<T::Native>() {
        return None;
    }
    macro_rules! copy {
        ($t:ty, $native:ty) => {{
            let copied = values.iter().map(|&v| Into::<i128>::into(v) as $native);
            Arc::new(PrimitiveArray::<$t>::new(
                copied.collect::<Vec<_>>().into(),
                array.nulls().cloned(),
            ))
        }};
    }
    Some(match width {
        1 => copy!(Int8Type, i8),
        2 => copy!(Int16Type, i16),
        4 => copy!(Int32Type, i32),
        _ => copy!(Int64Type, i64),
    })
}

/// Strings of at most [`CODES`] distinct values as a dictionary array.
fn encode(array: &StringViewArray) -> Option<ArrayRef> {
    const SLOTS: usize = 4 * VIEWS;
    const NONE: u16 = u16::MAX;
    let mut slots = vec![(0_u128, NONE); SLOTS];
    let mut views = 0;
    let mut distinct: Vec<&str> = vec![];
    let mut codes: HashMap<&str, u8> = HashMap::new();
    let nulls = array.nulls().filter(|n| n.null_count() > 0);
    let mut keys = Vec::with_capacity(array.len());
    for (i, &view) in array.views().iter().enumerate() {
        if nulls.is_some_and(|n| n.is_null(i)) {
            keys.push(0);
            continue;
        }
        let folded = view as u64 ^ ((view >> 64) as u64).rotate_left(29);
        let mut at = (folded.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % SLOTS;
        let code = loop {
            let (key, code) = slots[at];
            if code == NONE {
                views += 1;
                let text = array.value(i);
                let code = match codes.get(text) {
                    Some(&code) => code,
                    None if distinct.len() == CODES => return None,
                    None => {
                        let code = distinct.len() as u8;
                        distinct.push(text);
                        codes.insert(text, code);
                        code
                    }
                };
                if views > VIEWS {
                    return None;
                }
                slots[at] = (view, code.into());
                break code;
            }
            if key == view {
                break code as u8;
            }
            at = (at + 1) % SLOTS;
        };
        keys.push(code);
    }
    let keys = UInt8Array::new(keys.into(), array.nulls().cloned());
    let values = Arc::new(StringViewArray::from_iter_values(distinct));
    Some(Arc::new(DictionaryArray::new(keys, values)))
}

/// The values of a column of `data_type` that [`narrow`] stored as `array`.
pub(crate) fn widen(array: &ArrayRef, data_type: &DataType) -> Result<ArrayRef> {
    if !is_narrow(array.as_ref(), data_type) {
        return Ok(array.clone());
    }
    match data_type {
        DataType::Decimal128(..) => grow::<Decimal128Type>(array, data_type),
        DataType::Int64 => grow::<Int64Type>(array, data_type),
        DataType::Int32 => grow::<Int32Type>(array, data_type),
        DataType::Date32 => grow::<Date32Type>(array, data_type),
        DataType::Utf8View => decode(array),
        other => exec_err!("no column of type {other} is stored narrow"),
    }
}

fn grow<T: ArrowPrimitiveType>(array: &ArrayRef, data_type: &DataType) -> Result<ArrayRef>
where
    T::Native: TryFrom<i64>,
{
    // The smallest type that holds them is no larger than theirs.
    let native = |v: i64| T::Native::try_from(v).unwrap_or_default();
    macro_rules! copy {
        ($t:ty) => {{
            let array = array.as_primitive::<$t>();
            let copied = array.values().iter().map(|&v| native(v.into()));
            let copied: ScalarBuffer<T::Native> = copied.collect::<Vec<_>>().into();
            let copy = PrimitiveArray::<T>::new(copied, array.nulls().cloned());
            Arc::new(copy.with_data_type(data_type.clone()))
        }};
    }
    Ok(match array.data_type() {
        DataType::Int8 => copy!(Int8Type),
        DataType::Int16 => copy!(Int16Type),
        DataType::Int32 => copy!(Int32Type),
        DataType::Int64 => copy!(Int64Type),
        other => return exec_err!("a column of type {data_type} stored as {other}"),
    })
}

fn decode(array: &ArrayRef) -> Result<ArrayRef> {
    let Some(array) = array.as_dictionary_opt::<UInt8Type>() else {
        return exec_err!("strings stored as {}", array.data_type());
    };
    let values = array.values().as_string_view();
    let mut views = [0; CODES];
    views[..values.len()].copy_from_slice(values.views());
    let codes = array.keys();
    let views: Vec<u128> = codes.values().iter().map(|&c| views[c as usize]).collect();
    // SAFETY: every view is one of `values`, whose buffers these are, or
    // the empty string.
    Ok(Arc::new(unsafe {
        StringViewArray::new_unchecked(
            views.into(),
            values.data_buffers().clone(),
            codes.nulls().cloned(),
        )
    }))
}

/// Consecutive rows of a snapshot, every column as it is stored.
#[derive(Clone, Debug)]
pub(crate) struct Chunk {
    pub(crate) rows: usize,
    pub(crate) columns: Vec<ArrayRef>,
}

impl From<&RecordBatch> for Chunk {
    fn from(batch: &RecordBatch) -> Self {
        Self {
            rows: batch.num_rows(),
            columns: batch.columns().to_vec(),
        }
    }
}

impl Chunk {
    /// Its columns `columns`.
    pub(crate) fn projected(&self, columns: &[usize]) -> Self {
        Self {
            rows: self.rows,
            columns: columns.iter().map(|&c| self.columns[c].clone()).collect(),
        }
    }

    /// The `rows` rows from `start`, as they are stored.
    pub(crate) fn slice(&self, start: usize, rows: usize) -> Self {
        let columns = self.columns.iter().map(|c| c.slice(start, rows));
        Self {
            rows,
            columns: columns.collect(),
        }
    }

    /// The `rows` rows from `start`, whose columns are `schema`.
    pub(crate) fn batch(
        &self,
        schema: &SchemaRef,
        start: usize,
        rows: usize,
    ) -> Result<RecordBatch> {
        let columns = (self.columns.iter().zip(schema.fields()))
            .map(|(c, field)| widen(&c.slice(start, rows), field.data_type()))
            .collect::<Result<_>>()?;
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        Ok(RecordBatch::try_new_with_options(
            schema.clone(),
            columns,
            &options,
        )?)
    }
}

/// A scan of rows in memory some of whose columns are stored narrow.
#[derive(Clone)]
pub(crate) struct NarrowSource {
    partitions: Arc<Vec<Vec<Chunk>>>,
    /// Of the columns of every chunk.
    stored: SchemaRef,
    /// The ones to output.
    projection: Vec<usize>,
    schema: SchemaRef,
    fetch: Option<usize>,
}

impl NarrowSource {
    pub(crate) fn new(partitions: Vec<Vec<Chunk>>, schema: SchemaRef) -> Self {
        Self {
            partitions: Arc::new(partitions),
            stored: schema.clone(),
            projection: (0..schema.fields().len()).collect(),
            schema,
            fetch: None,
        }
    }

    pub(crate) fn of(plan: &Arc<dyn ExecutionPlan>) -> Option<&Self> {
        plan.downcast_ref::<DataSourceExec>()?
            .data_source()
            .downcast_ref()
    }

    /// Every partition's chunks, with the columns to output.
    pub(crate) fn partitions(&self) -> impl Iterator<Item = impl Iterator<Item = Chunk>> {
        (self.partitions.iter()).map(|p| p.iter().map(|chunk| self.projected(chunk)))
    }

    /// Where this scan has every column of `other`, with the same rows.
    pub(crate) fn columns_of(&self, other: &Self) -> Option<Vec<usize>> {
        let same = |x: &Chunk, y: &Chunk| {
            x.rows == y.rows
                && x.columns.len() == y.columns.len()
                && (x.columns.iter().zip(&y.columns)).all(|(x, y)| Arc::ptr_eq(x, y))
        };
        let rows = |x: &Vec<Chunk>, y: &Vec<Chunk>| {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y))
        };
        let same = self.stored == other.stored
            && self.partitions.len() == other.partitions.len()
            && (self.partitions.iter().zip(&*other.partitions)).all(|(x, y)| rows(x, y));
        let column = |c: &usize| self.projection.iter().position(|p| p == c);
        same.then(|| other.projection.iter().map(column).collect())?
    }

    fn projected(&self, chunk: &Chunk) -> Chunk {
        chunk.projected(&self.projection)
    }

    fn statistics(&self, partitions: &[Vec<Chunk>]) -> Statistics {
        let chunks = || partitions.iter().flatten();
        let rows = chunks().map(|c| c.rows).sum::<usize>();
        let nulls = |&c: &usize| chunks().map(|chunk| chunk.columns[c].null_count()).sum();
        // What plans over the columns in their own types see: the choice of
        // plans must not depend on how they are stored.
        let bytes = |t: &DataType| rows * t.primitive_width().unwrap_or(16);
        Statistics {
            num_rows: Precision::Exact(rows),
            total_byte_size: Precision::Inexact(
                self.schema
                    .fields()
                    .iter()
                    .map(|f| bytes(f.data_type()))
                    .sum(),
            ),
            column_statistics: (self.projection.iter())
                .map(|c| {
                    ColumnStatistics::new_unknown().with_null_count(Precision::Exact(nulls(c)))
                })
                .collect(),
        }
    }
}

impl fmt::Debug for NarrowSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NarrowSource")
            .field("schema", &self.schema)
            .field("fetch", &self.fetch)
            .finish_non_exhaustive()
    }
}

impl DataSource for NarrowSource {
    fn open(&self, partition: usize, _: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        let source = self.clone();
        let mut left = self.fetch.unwrap_or(usize::MAX);
        let count = self.partitions[partition].len();
        let (mut chunk, mut start) = (0, 0);
        let batches = std::iter::from_fn(move || {
            while chunk < count && left > 0 {
                let stored = &source.partitions[partition][chunk];
                let rows = WIDENED_ROWS.min(stored.rows - start).min(left);
                if rows == 0 {
                    (chunk, start) = (chunk + 1, 0);
                    continue;
                }
                let batch = source.projected(stored).batch(&source.schema, start, rows);
                start += rows;
                left -= rows;
                return Some(batch);
            }
            None
        });
        Ok(Box::pin(cooperative(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            futures::stream::iter(batches),
        ))))
    }

    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "partitions={}, narrow", self.partitions.len())?;
        match self.fetch {
            Some(fetch) => write!(f, ", fetch={fetch}"),
            None => Ok(()),
        }
    }

    fn output_partitioning(&self) -> Partitioning {
        Partitioning::UnknownPartitioning(self.partitions.len())
    }

    fn eq_properties(&self) -> EquivalenceProperties {
        EquivalenceProperties::new(self.schema.clone())
    }

    fn scheduling_type(&self) -> SchedulingType {
        SchedulingType::Cooperative
    }

    fn partition_statistics(&self, partition: Option<usize>) -> Result<Arc<Statistics>> {
        Ok(Arc::new(self.statistics(match partition {
            Some(p) => &self.partitions[p..=p],
            None => &self.partitions,
        })))
    }

    fn with_fetch(&self, fetch: Option<usize>) -> Option<Arc<dyn DataSource>> {
        Some(Arc::new(Self {
            fetch,
            ..self.clone()
        }))
    }

    fn fetch(&self) -> Option<usize> {
        self.fetch
    }

    fn try_swapping_with_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> Result<Option<Arc<dyn DataSource>>> {
        let exprs: Vec<_> = projection.iter().cloned().collect();
        if !all_alias_free_columns(&exprs) {
            return Ok(None);
        }
        let projection = new_projections_for_columns(&exprs, &self.projection);
        Ok(Some(Arc::new(Self {
            schema: Arc::new(self.stored.project(&projection)?),
            projection,
            ..self.clone()
        })))
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(
            &Arc<dyn PhysicalExpr>,
        ) -> Result<::datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> Result<::datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(::datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }
}

/// Rows of the snapshot in memory that `scan` reads; `None`: it reads
/// something else.
pub(crate) fn snapshot_rows(scan: &DataSourceExec) -> Option<usize> {
    let source = scan.data_source();
    if let Some(memory) = source.downcast_ref::<MemorySourceConfig>() {
        let batches = memory.partitions().iter().flatten();
        return Some(batches.map(RecordBatch::num_rows).sum());
    }
    let narrow = source.downcast_ref::<NarrowSource>()?;
    Some(narrow.partitions.iter().flatten().map(|c| c.rows).sum())
}

/// The snapshot in memory that `scan` reads, as it is stored: the columns of
/// each batch, and which of them the scan outputs. A column may be stored
/// narrower than its type in the scan's schema ([`widen`]).
pub(crate) fn stored(scan: &DataSourceExec) -> Option<(Vec<&[ArrayRef]>, Vec<usize>)> {
    let source = scan.data_source();
    if let Some(memory) = source.downcast_ref::<MemorySourceConfig>() {
        let width = memory.original_schema().fields().len();
        let columns = match memory.projection() {
            Some(columns) => columns.clone(),
            None => (0..width).collect(),
        };
        let batches = memory.partitions().iter().flatten();
        return Some((batches.map(RecordBatch::columns).collect(), columns));
    }
    let narrow = source.downcast_ref::<NarrowSource>()?;
    let chunks = narrow.partitions.iter().flatten();
    let columns = chunks.map(|chunk| &chunk.columns[..]).collect();
    Some((columns, narrow.projection.clone()))
}

/// The batch `at` of the partition `part` of the snapshot in memory that
/// `scan` reads, as it is stored, with the columns the scan outputs.
pub(crate) fn chunk(scan: &Arc<dyn ExecutionPlan>, part: usize, at: usize) -> Option<Chunk> {
    let source = scan.downcast_ref::<DataSourceExec>()?.data_source();
    if let Some(memory) = source.downcast_ref::<MemorySourceConfig>() {
        let batch = memory.partitions().get(part)?.get(at)?;
        let columns = match memory.projection() {
            Some(columns) => columns.iter().map(|&c| batch.column(c).clone()).collect(),
            None => batch.columns().to_vec(),
        };
        let rows = batch.num_rows();
        return Some(Chunk { rows, columns });
    }
    let narrow = source.downcast_ref::<NarrowSource>()?;
    Some(narrow.projected(narrow.partitions.get(part)?.get(at)?))
}

/// The rows of every batch of every partition of the snapshot in memory that
/// `scan` reads.
pub(crate) fn batch_rows(scan: &Arc<dyn ExecutionPlan>) -> Option<Vec<Vec<usize>>> {
    let source = scan.downcast_ref::<DataSourceExec>()?.data_source();
    if let Some(memory) = source.downcast_ref::<MemorySourceConfig>() {
        let rows = |p: &Vec<RecordBatch>| p.iter().map(RecordBatch::num_rows).collect();
        return Some(memory.partitions().iter().map(rows).collect());
    }
    let narrow = source.downcast_ref::<NarrowSource>()?;
    let rows = |p: &Vec<Chunk>| p.iter().map(|c| c.rows).collect();
    Some(narrow.partitions.iter().map(rows).collect())
}

/// [`stored`], with the rows of each batch, to keep.
pub(crate) fn chunks(scan: &DataSourceExec) -> Option<(Vec<Chunk>, Vec<usize>)> {
    let source = scan.data_source();
    let (_, columns) = stored(scan)?;
    let chunks = match source.downcast_ref::<MemorySourceConfig>() {
        Some(memory) => {
            let batches = memory.partitions().iter().flatten();
            batches.map(Chunk::from).collect()
        }
        None => {
            let narrow = source.downcast_ref::<NarrowSource>()?;
            narrow.partitions.iter().flatten().cloned().collect()
        }
    };
    Some((chunks, columns))
}

/// The batches of the snapshot in memory that a scan reads.
pub(crate) enum Batches<'a> {
    Memory(&'a MemorySourceConfig, Vec<&'a RecordBatch>),
    Narrow(&'a NarrowSource, Vec<&'a Chunk>),
}

impl<'a> Batches<'a> {
    pub(crate) fn of(scan: &'a DataSourceExec) -> Option<Self> {
        let source = scan.data_source();
        if let Some(memory) = source.downcast_ref::<MemorySourceConfig>() {
            let batches = memory.partitions().iter().flatten();
            return Some(Self::Memory(memory, batches.collect()));
        }
        let narrow = source.downcast_ref::<NarrowSource>()?;
        let chunks = narrow.partitions.iter().flatten();
        Some(Self::Narrow(narrow, chunks.collect()))
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Memory(_, batches) => batches.len(),
            Self::Narrow(_, chunks) => chunks.len(),
        }
    }

    /// The first rows of batch `i`, at most `rows`, with the columns the scan
    /// outputs.
    pub(crate) fn head(&self, i: usize, rows: usize) -> Option<RecordBatch> {
        match self {
            Self::Memory(memory, batches) => {
                let batch = match memory.projection() {
                    Some(columns) => batches[i].project(columns).ok()?,
                    None => batches[i].clone(),
                };
                Some(batch.slice(0, rows.min(batch.num_rows())))
            }
            Self::Narrow(narrow, chunks) => {
                let rows = rows.min(chunks[i].rows);
                let chunk = narrow.projected(chunks[i]);
                chunk.batch(&narrow.schema, 0, rows).ok()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{
        Date32Array, Decimal128Array, Int32Array, Int64Array, builder::StringViewBuilder,
    };

    fn decimals(values: Vec<Option<i128>>) -> ArrayRef {
        let array = Decimal128Array::from(values);
        Arc::new(array.with_precision_and_scale(38, 2).unwrap())
    }

    fn same(array: ArrayRef, stored: DataType) {
        let smaller = narrow(&array);
        assert_eq!(smaller.data_type(), &stored);
        assert_eq!(&widen(&smaller, array.data_type()).unwrap(), &array);
        let (from, rows) = (array.len() / 2, array.len().div_ceil(2));
        let sliced = widen(&smaller.slice(from, rows), array.data_type()).unwrap();
        assert_eq!(&sliced, &array.slice(from, rows));
    }

    #[test]
    fn integers_take_the_smallest_type() {
        for (value, stored) in [
            (127, DataType::Int8),
            (128, DataType::Int16),
            (-32_769, DataType::Int32),
            (1 << 31, DataType::Int64),
            (-(1 << 63), DataType::Int64),
            (1 << 63, DataType::Decimal128(38, 2)),
        ] {
            same(decimals(vec![Some(0), None, Some(value)]), stored);
        }
        let longs = Int64Array::from(vec![Some(-128), None, Some(5)]);
        same(Arc::new(longs), DataType::Int8);
        same(Arc::new(Int64Array::from(vec![1 << 40])), DataType::Int64);
        same(Arc::new(Int32Array::from(vec![70_000, 1])), DataType::Int32);
        same(
            Arc::new(Date32Array::from(vec![8035, 10561])),
            DataType::Int16,
        );
        same(decimals(vec![]), DataType::Decimal128(38, 2));
    }

    #[test]
    fn few_strings_take_codes() {
        let codes = DataType::Dictionary(DataType::UInt8.into(), DataType::Utf8View.into());
        // As a Parquet file's dictionary gives them: each once.
        let few = |n: usize| {
            let mut texts = StringViewBuilder::new().with_deduplicate_strings();
            for i in 0..5000 {
                let text = (i % 13 != 0).then(|| format!("a value of some length {}", i % n));
                texts.append_option(text);
            }
            texts.finish()
        };
        same(Arc::new(few(CODES)), codes.clone());
        same(Arc::new(few(CODES + 1)), DataType::Utf8View);
        let short = StringViewArray::from(vec![Some("A"), Some(""), None, Some("N"), Some("A")]);
        same(Arc::new(short), codes.clone());
        same(
            Arc::new(StringViewArray::from(vec![None::<&str>; 3])),
            codes,
        );
    }
}
