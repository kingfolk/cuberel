//! Window functions over sorted rows, computed on whole columns.
//!
//! For every row, DataFusion looks for the frame, cuts the rows that enter it
//! out of the column, hands them to an accumulator and keeps its result as a
//! `ScalarValue`. [`DirectWindowExec`] replaces these operators where it knows
//! every function of theirs:
//!
//! 1. The rows come sorted by the PARTITION BY and then by the ORDER BY
//!    expressions. For each batch, [`Starts`] has the rows where a partition
//!    starts, and those where rows start that are equal by the ORDER BY, which
//!    are peers.
//! 2. Each [`Function`] reads the column of its argument in one loop, and has
//!    the result of a row as soon as it knows the end of its frame.
//! 3. A batch is handed on once every function has the results of its rows.
//!
//! So only the rows whose frame may go on are held, which are those of one
//! partition at most. DataFusion does not reserve memory for them either.
//!
//! A partition here is one of PARTITION BY, and not one of the plan.
use super::checked::{CheckedSum, out_of_range};
use ::datafusion::{
    arrow::{
        array::{ArrayData, NullBufferBuilder, make_array},
        compute::{concat, interleave, partition, sum},
        datatypes::ArrowNativeTypeOp,
    },
    common::{
        Result, ScalarValue, Statistics, exec_datafusion_err,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    execution::{SendableRecordBatchStream, TaskContext},
    functions_aggregate::{
        average::Avg,
        count::Count,
        min_max::{Max, Min},
        sum::Sum,
    },
    functions_window::{lead_lag::WindowShift, rank::Rank, row_number::RowNumber},
    logical_expr::{WindowFrame, WindowFrameBound, WindowFrameUnits},
    physical_expr::{
        PhysicalExpr,
        expressions::Literal,
        window::{
            PlainAggregateWindowExpr, SlidingAggregateWindowExpr, StandardWindowExpr, WindowExpr,
        },
    },
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, InputOrderMode,
        PlanProperties, ReplaceChildrenOptions,
        execution_plan::CardinalityEffect,
        metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet},
        statistics::{ChildStats, StatisticsArgs},
        stream::RecordBatchStreamAdapter,
        windows::{BoundedWindowAggExec, WindowAggExec, WindowUDFExpr},
    },
};
use arrow_array::{Array, ArrayRef, Float64Array, RecordBatch, new_null_array};
use arrow_buffer::{ArrowNativeType, Buffer, NullBuffer};
use arrow_schema::{DataType, Schema, SchemaRef};
use futures::StreamExt;
use std::{borrow::Cow, collections::VecDeque, fmt, ops::Range, sync::Arc};

/// A [`WindowAggExec`] or [`BoundedWindowAggExec`] whose functions are all
/// known.
#[derive(Debug)]
pub(crate) struct DirectWindowExec {
    /// What this replaces.
    source: Arc<dyn ExecutionPlan>,
    input: Arc<dyn ExecutionPlan>,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    order_by: Vec<Arc<dyn PhysicalExpr>>,
    functions: Arc<[Call]>,
    metrics: ExecutionPlanMetricsSet,
}

/// A window function in a query.
#[derive(Clone, Debug)]
struct Call {
    name: String,
    kind: Kind,
    frame: Frame,
    /// `None` if it does not matter, as for `count(*)`.
    argument: Option<Arc<dyn PhysicalExpr>>,
    /// Of the argument, or of the result if there is none.
    reads: DataType,
    returns: DataType,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Sum {
        checked: bool,
    },
    Avg,
    Count,
    Min,
    Max,
    RowNumber,
    Rank,
    DenseRank,
    /// The value so many rows after this one, or before it if negative.
    Shift(isize),
}

/// The rows of a partition that a result is about. The row itself always is
/// among them.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Frame {
    /// Those up to the row.
    Rows,
    /// Those up to its last peer.
    Peers,
    All,
    /// So many before the row, and so many after it.
    Near {
        before: usize,
        after: usize,
    },
}

impl Frame {
    fn new(frame: &WindowFrame, ordered: bool) -> Option<Self> {
        let rows = |bound: &WindowFrameBound| match bound {
            WindowFrameBound::Preceding(ScalarValue::UInt64(rows))
            | WindowFrameBound::Following(ScalarValue::UInt64(rows)) => {
                Some(rows.map_or(usize::MAX, |rows| {
                    usize::try_from(rows).unwrap_or(usize::MAX)
                }))
            }
            WindowFrameBound::CurrentRow => Some(0),
            _ => None,
        };
        let (start, end) = (&frame.start_bound, &frame.end_bound);
        let from_first = matches!(start, WindowFrameBound::Preceding(_)) && start.is_unbounded();
        let to_last = matches!(end, WindowFrameBound::Following(_)) && end.is_unbounded();
        if from_first && to_last {
            return Some(Self::All);
        }
        if frame.units != WindowFrameUnits::Rows {
            // Without an ORDER BY, all rows are peers.
            let first = from_first || !ordered && *start == WindowFrameBound::CurrentRow;
            let last = to_last || !ordered && *end == WindowFrameBound::CurrentRow;
            return match (first, last) {
                (true, true) => Some(Self::All),
                (true, false) if *end == WindowFrameBound::CurrentRow => Some(Self::Peers),
                _ => None,
            };
        }
        if from_first && *end == WindowFrameBound::CurrentRow {
            return Some(Self::Rows);
        }
        // Others can be without the row, or empty.
        if matches!(start, WindowFrameBound::Following(_))
            || matches!(end, WindowFrameBound::Preceding(_))
        {
            return None;
        }
        Some(Self::Near {
            before: rows(start)?,
            after: rows(end)?,
        })
    }
}

/// `DataType`s by the integers or floats that Arrow stores.
macro_rules! with_native {
    ($data_type:expr, $native:ident => $do:expr) => {{
        macro_rules! with {
            ($type:ty) => {{
                type $native = $type;
                $do
            }};
        }
        match $data_type {
            DataType::Int8 => with!(i8),
            DataType::Int16 => with!(i16),
            DataType::Int32 | DataType::Date32 | DataType::Time32(_) => with!(i32),
            DataType::Int64
            | DataType::Date64
            | DataType::Time64(_)
            | DataType::Timestamp(..)
            | DataType::Duration(_) => with!(i64),
            DataType::UInt8 => with!(u8),
            DataType::UInt16 => with!(u16),
            DataType::UInt32 => with!(u32),
            DataType::UInt64 => with!(u64),
            DataType::Float32 => with!(f32),
            DataType::Float64 => with!(f64),
            DataType::Decimal128(..) => with!(i128),
            _ => return None,
        }
    }};
}

impl Call {
    /// `None` for a function that this cannot compute.
    fn new(expr: &Arc<dyn WindowExpr>, input: &Schema) -> Option<Self> {
        let returns = expr.field().ok()?.data_type().clone();
        let mut frame = Frame::new(expr.get_window_frame(), !expr.order_by().is_empty());
        let mut arguments = expr.expressions();
        let any = expr.as_any();
        let kind = if let Some(standard) = any.downcast_ref::<StandardWindowExpr>() {
            let function = standard.get_standard_func_expr();
            // Their results do not depend on the frame.
            frame = Some(Frame::All);
            numbering(function.as_any().downcast_ref()?)?
        } else {
            let aggregate = match any.downcast_ref::<PlainAggregateWindowExpr>() {
                Some(plain) => plain.get_aggregate_expr(),
                None => {
                    let sliding = any.downcast_ref::<SlidingAggregateWindowExpr>()?;
                    sliding.get_aggregate_expr()
                }
            };
            if aggregate.is_distinct() || arguments.len() != 1 || filtered(expr) {
                return None;
            }
            let function = aggregate.fun().inner();
            if function.is::<CheckedSum>() {
                Kind::Sum { checked: true }
            } else if function.is::<Sum>() {
                Kind::Sum { checked: false }
            } else if function.is::<Avg>() {
                Kind::Avg
            } else if function.is::<Count>() {
                Kind::Count
            } else if function.is::<Min>() {
                Kind::Min
            } else if function.is::<Max>() {
                Kind::Max
            } else {
                return None;
            }
        };
        if arguments.len() > 1 {
            return None;
        }
        let mut argument = arguments.pop();
        if kind == Kind::Count
            && let Some(literal) = argument.as_ref()?.downcast_ref::<Literal>()
            && !literal.value().is_null()
        {
            argument = None;
        }
        let reads = match &argument {
            Some(argument) => argument.data_type(input).ok()?,
            None => returns.clone(),
        };
        let call = Self {
            name: expr.name().to_owned(),
            kind,
            frame: frame?,
            argument,
            reads,
            returns,
        };
        call.start().is_some().then_some(call)
    }

    /// `None` if the types or the frame are not supported.
    fn start(&self) -> Option<Box<dyn Function>> {
        /// For the frames that rows never leave.
        fn growing<A: Aggregate>(frame: Frame, aggregate: A) -> Box<dyn Function> {
            match frame {
                Frame::Rows => Box::new(Running { aggregate }),
                _ => Box::new(Grouped {
                    aggregate,
                    peers: frame == Frame::Peers,
                    waiting: 0,
                }),
            }
        }
        fn framed<A: Removes>(frame: Frame, aggregate: A) -> Box<dyn Function> {
            match frame {
                Frame::Near { before, after } => Box::new(Near::new(aggregate, before, after)),
                _ => growing(frame, aggregate),
            }
        }
        fn extreme<N: Native, const MAX: bool>(frame: Frame) -> Box<dyn Function> {
            match frame {
                Frame::Near { .. } => framed(frame, Moving::<N, MAX>::default()),
                _ => growing(frame, Extreme::<N, MAX>::default()),
            }
        }
        let (frame, reads, returns) = (self.frame, &self.reads, &self.returns);
        Some(match self.kind {
            Kind::Sum { checked } => match (reads, returns) {
                (DataType::Int64, DataType::Int64) if checked => {
                    framed(frame, Exact::<i64>::default())
                }
                (DataType::UInt64, DataType::UInt64) if checked => {
                    framed(frame, Exact::<u64>::default())
                }
                (DataType::Int64, DataType::Int64) => framed(frame, Total::<i64>::default()),
                (DataType::UInt64, DataType::UInt64) => framed(frame, Total::<u64>::default()),
                (DataType::Float64, DataType::Float64) => framed(frame, Total::<f64>::default()),
                (DataType::Decimal128(_, from), DataType::Decimal128(_, to)) if from == to => {
                    framed(frame, Total::<i128>::default())
                }
                _ => return None,
            },
            Kind::Avg => match (reads, returns) {
                (DataType::Float64, DataType::Float64) => framed(frame, Mean::default()),
                // Sums of more digits may not fit 128 bits.
                (&DataType::Decimal128(digits @ ..=25, from), &DataType::Decimal128(most, to))
                    if (0..=to).contains(&from) && digits <= most =>
                {
                    framed(
                        frame,
                        DecimalMean {
                            total: Total::default(),
                            times: 10_i128.checked_pow((to - from) as u32)?,
                            end: 10_i128.checked_pow(most.into())?,
                        },
                    )
                }
                _ => return None,
            },
            Kind::Count if *returns == DataType::Int64 => framed(frame, Counted::default()),
            Kind::Min if reads == returns => {
                with_native!(reads, N => extreme::<N, false>(frame))
            }
            Kind::Max if reads == returns => {
                with_native!(reads, N => extreme::<N, true>(frame))
            }
            Kind::RowNumber | Kind::Rank | Kind::DenseRank if *returns == DataType::UInt64 => {
                Box::new(Numbers {
                    kind: self.kind,
                    row: 0,
                    result: 0,
                })
            }
            Kind::Shift(by) if reads == returns => Box::new(Shift::new(by, reads)),
            _ => return None,
        })
    }
}

/// Whether an aggregate has a FILTER, or may have one. DataFusion shows that
/// nowhere else.
fn filtered(expr: &Arc<dyn WindowExpr>) -> bool {
    let shown = format!("{expr:?}");
    let last = shown
        .rsplit(", ")
        .find(|field| !field.starts_with("is_constant_in_partition"));
    last.is_none_or(|field| field.trim_end_matches(" }") != "filter: None")
}

/// Which function that is no aggregate this is.
fn numbering(function: &WindowUDFExpr) -> Option<Kind> {
    let inner = function.fun().inner();
    if inner.is::<RowNumber>() {
        return Some(Kind::RowNumber);
    }
    if inner.is::<Rank>() {
        return match function.fun().name() {
            "rank" => Some(Kind::Rank),
            "dense_rank" => Some(Kind::DenseRank),
            _ => None,
        };
    }
    if !inner.is::<WindowShift>() {
        return None;
    }
    let literal = |at: usize| match function.args().get(at) {
        Some(argument) => argument.downcast_ref::<Literal>().map(Literal::value),
        None => Some(&ScalarValue::Null),
    };
    if !literal(2)?.is_null() {
        return None;
    }
    let by = match literal(1)? {
        ScalarValue::Null => 1,
        ScalarValue::Int64(Some(by)) => usize::try_from(by.unsigned_abs()).ok()?,
        _ => return None,
    };
    // Whether it runs backwards, or leaves out NULL, only its evaluator tells:
    // by the rows that it needs for one far from both ends. With an offset of
    // zero they are the same.
    use ::datafusion::physical_expr::window::StandardWindowFunctionExpr;
    const ROW: usize = 1 << 30;
    let evaluator = function.create_evaluator().ok()?;
    let needs = evaluator.get_range(ROW, 2 * ROW).ok()?;
    if !(1..ROW).contains(&by) {
        return None;
    }
    if evaluator.is_causal() {
        (needs == (ROW - by..ROW + 1)).then_some(Kind::Shift(-(by as isize)))
    } else {
        (needs == (ROW..ROW + by)).then_some(Kind::Shift(by as isize))
    }
}

impl DirectWindowExec {
    /// `None` for another plan, and for one with a function that this cannot
    /// compute.
    fn try_new(plan: &Arc<dyn ExecutionPlan>) -> Option<Self> {
        let (exprs, input) = if let Some(window) = plan.downcast_ref::<WindowAggExec>() {
            (window.window_expr(), window.input())
        } else {
            let window = plan.downcast_ref::<BoundedWindowAggExec>()?;
            if window.input_order_mode != InputOrderMode::Sorted
                || window.state_observer().is_some()
            {
                return None;
            }
            (window.window_expr(), window.input())
        };
        let first = exprs.first()?;
        let (partition_by, order_by) = (first.partition_by(), first.order_by());
        let same = |expr: &Arc<dyn WindowExpr>| {
            expr.partition_by() == partition_by && expr.order_by() == order_by
        };
        if !exprs.iter().all(same) {
            return None;
        }
        let schema = input.schema();
        let functions = exprs.iter().map(|expr| Call::new(expr, &schema));
        Some(Self {
            source: plan.clone(),
            input: input.clone(),
            partition_by: partition_by.to_vec(),
            order_by: order_by.iter().map(|by| by.expr.clone()).collect(),
            functions: functions.collect::<Option<_>>()?,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

impl DisplayAs for DirectWindowExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<_> = self.functions.iter().map(|call| &call.name[..]).collect();
        write!(f, "DirectWindowExec: wdw=[{}]", names.join(", "))
    }
}

impl ExecutionPlan for DirectWindowExec {
    fn name(&self) -> &'static str {
        "DirectWindowExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.source.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.source.apply_expressions(f)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let options = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
        let source = self.source.clone().replace_children(children, options)?;
        Ok(match Self::try_new(&source) {
            Some(exec) => Arc::new(exec),
            None => source,
        })
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        self.source.child_stats_requests(partition)
    }
    fn statistics_from_inputs(
        &self,
        inputs: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        self.source.statistics_from_inputs(inputs, args)
    }
    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let functions = self.functions.iter().map(|call| Computed {
            call: call.clone(),
            function: call.start().expect("supported when planned"),
            results: VecDeque::new(),
            rows: 0,
        });
        let run = Run {
            input: Some(self.input.execute(partition, context)?),
            starts: Starts {
                partition_by: self.partition_by.clone(),
                order_by: self.order_by.clone(),
                last: None,
            },
            functions: functions.collect(),
            waiting: VecDeque::new(),
            schema: self.schema(),
            metrics: BaselineMetrics::new(&self.metrics, partition),
        };
        let stream = futures::stream::try_unfold(run, async |mut run| {
            Ok(run.next().await?.map(|batch| (batch, run)))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }
}

/// One execution of a [`DirectWindowExec`] for a partition of the plan.
struct Run {
    /// `None` after its end.
    input: Option<SendableRecordBatchStream>,
    starts: Starts,
    functions: Vec<Computed>,
    /// Batches without all of their results.
    waiting: VecDeque<RecordBatch>,
    schema: SchemaRef,
    metrics: BaselineMetrics,
}

impl Run {
    async fn next(&mut self) -> Result<Option<RecordBatch>> {
        loop {
            if let Some(batch) = self.ready()? {
                self.metrics.record_output(batch.num_rows());
                return Ok(Some(batch));
            }
            let Some(input) = &mut self.input else {
                return Ok(None);
            };
            let batch = input.next().await.transpose()?;
            let _timer = self.metrics.elapsed_compute().timer();
            match batch {
                Some(batch) if batch.num_rows() == 0 => {}
                Some(batch) => {
                    let rows = self.starts.of(&batch)?;
                    for function in &mut self.functions {
                        function.read(&batch, &rows)?;
                    }
                    self.waiting.push_back(batch);
                }
                None => {
                    self.input = None;
                    for function in &mut self.functions {
                        function.finish()?;
                    }
                }
            }
        }
    }

    /// The first batch that waits, if it has all of its results.
    fn ready(&mut self) -> Result<Option<RecordBatch>> {
        let Some(batch) = self.waiting.front() else {
            return Ok(None);
        };
        let rows = batch.num_rows();
        if self.functions.iter().any(|function| function.rows < rows) {
            return Ok(None);
        }
        let _timer = self.metrics.elapsed_compute().timer();
        let mut columns = batch.columns().to_vec();
        self.waiting.pop_front();
        for function in &mut self.functions {
            columns.push(function.take(rows)?);
        }
        Ok(Some(RecordBatch::try_new(self.schema.clone(), columns)?))
    }
}

/// A function with its results that were not handed on.
struct Computed {
    call: Call,
    function: Box<dyn Function>,
    results: VecDeque<ArrayRef>,
    /// The rows of `results`.
    rows: usize,
}

impl Computed {
    fn read(&mut self, batch: &RecordBatch, rows: &Rows) -> Result<()> {
        let evaluate = |expr: &Arc<dyn PhysicalExpr>| {
            let value = expr.evaluate(batch)?;
            value.into_array(batch.num_rows())
        };
        let array = self.call.argument.as_ref().map(evaluate).transpose()?;
        let nulls = array.as_ref().and_then(|array| array.logical_nulls());
        let nulls = nulls.filter(|nulls| nulls.null_count() > 0);
        let results = self.function.read(Argument { array, nulls }, rows)?;
        self.keep(results)
    }

    fn finish(&mut self) -> Result<()> {
        let results = self.function.finish()?;
        self.keep(results)
    }

    fn keep(&mut self, results: Results) -> Result<()> {
        let results = match results {
            Results::Array(array) => array,
            Results::Buffer {
                values,
                rows,
                nulls,
            } => {
                let data = ArrayData::builder(self.call.returns.clone());
                let data = data.len(rows).add_buffer(values).nulls(nulls);
                make_array(data.build()?)
            }
        };
        if !results.is_empty() {
            self.rows += results.len();
            self.results.push_back(results);
        }
        Ok(())
    }

    /// The first `rows` results.
    fn take(&mut self, rows: usize) -> Result<ArrayRef> {
        self.rows -= rows;
        let (mut parts, mut missing) = (vec![], rows);
        while missing > 0 {
            let first = self.results.front_mut().expect("as many results");
            let len = missing.min(first.len());
            parts.push(first.slice(0, len));
            if len == first.len() {
                self.results.pop_front();
            } else {
                *first = first.slice(len, first.len() - len);
            }
            missing -= len;
        }
        if parts.len() == 1 {
            return Ok(parts.remove(0));
        }
        let parts: Vec<&dyn Array> = parts.iter().map(|part| part.as_ref()).collect();
        Ok(concat(&parts)?)
    }
}

/// Finds the rows of a batch where partitions and peers start.
struct Starts {
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    order_by: Vec<Arc<dyn PhysicalExpr>>,
    /// Both expressions for the last row before the batch.
    last: Option<Vec<ArrayRef>>,
}

/// What a function has to know about the rows of a batch.
struct Rows {
    count: usize,
    /// The first rows of partitions.
    partitions: Vec<usize>,
    /// The first rows that are not equal to the one before by the PARTITION BY
    /// and ORDER BY. All of `partitions` are among them.
    peers: Vec<usize>,
}

impl Starts {
    fn of(&mut self, batch: &RecordBatch) -> Result<Rows> {
        let count = batch.num_rows();
        let by = self.partition_by.iter().chain(&self.order_by);
        let columns = by.map(|by| by.evaluate(batch)?.into_array(count));
        let columns: Vec<ArrayRef> = columns.collect::<Result<_>>()?;
        let starts = |columns: Range<usize>, of: &[ArrayRef], last: Option<&[ArrayRef]>| {
            let own = &of[columns.clone()];
            let first = match last.map(|last| &last[columns]) {
                None => true,
                Some([]) => false,
                Some(last) => {
                    let pairs = last.iter().zip(own);
                    let pairs = pairs.map(|(last, own)| concat(&[last, &own.slice(0, 1)]));
                    partition(&pairs.collect::<Result<Vec<_>, _>>()?)?.len() > 1
                }
            };
            let mut starts = match own {
                [] => vec![0],
                own => {
                    let ranges = partition(own)?.ranges();
                    ranges.into_iter().map(|range| range.start).collect()
                }
            };
            if !first {
                starts.remove(0);
            }
            Ok::<_, ::datafusion::error::DataFusionError>(starts)
        };
        let (last, split) = (self.last.as_deref(), self.partition_by.len());
        let rows = Rows {
            count,
            partitions: starts(0..split, &columns, last)?,
            peers: starts(0..columns.len(), &columns, last)?,
        };
        // A copy: a slice would hold the columns of the whole batch.
        let row = |column: &ArrayRef| interleave(&[column.as_ref()], &[(0, count - 1)]);
        self.last = Some(columns.iter().map(row).collect::<Result<_, _>>()?);
        Ok(rows)
    }
}

/// The rows between `starts` among `count` rows, and whether they have a start.
fn pieces(starts: &[usize], count: usize) -> impl Iterator<Item = (Range<usize>, bool)> {
    let before = (starts.first() != Some(&0)).then(|| {
        let end = starts.first().copied().unwrap_or(count);
        (0..end, false)
    });
    let ends = starts.iter().skip(1).copied().chain([count]);
    let others = starts.iter().zip(ends);
    before
        .into_iter()
        .chain(others.map(|(&start, end)| (start..end, true)))
}

/// The argument of a function for the rows of a batch.
struct Argument {
    array: Option<ArrayRef>,
    /// The rows that do not count, if there are any.
    nulls: Option<NullBuffer>,
}

/// The results of some rows.
enum Results {
    Array(ArrayRef),
    /// What an array of the type that the function returns is made of.
    Buffer {
        values: Buffer,
        rows: usize,
        nulls: Option<NullBuffer>,
    },
}

/// Results are for one row after the other, and may come later than the row.
trait Function: Send {
    fn read(&mut self, argument: Argument, rows: &Rows) -> Result<Results>;
    /// The results that are missing after the last row.
    fn finish(&mut self) -> Result<Results>;
}

/// Collects [`Results`].
struct Builder<R> {
    values: Vec<R>,
    nulls: NullBufferBuilder,
}

impl<R: ArrowNativeType> Builder<R> {
    fn new(rows: usize) -> Self {
        Self {
            values: Vec::with_capacity(rows),
            nulls: NullBufferBuilder::new(rows),
        }
    }
    #[inline(always)]
    fn push(&mut self, result: Option<R>) {
        self.values.push(result.unwrap_or_default());
        match result {
            Some(_) => self.nulls.append_non_null(),
            None => self.nulls.append_null(),
        }
    }
    fn repeat(&mut self, result: Option<R>, times: usize) {
        let len = self.values.len() + times;
        self.values.resize(len, result.unwrap_or_default());
        match result {
            Some(_) => self.nulls.append_n_non_nulls(times),
            None => self.nulls.append_n_nulls(times),
        }
    }
    fn finish(mut self) -> Results {
        Results::Buffer {
            rows: self.values.len(),
            values: Buffer::from_vec(self.values),
            nulls: self.nulls.finish(),
        }
    }
}

/// What an aggregate reads.
trait Value: Copy + Send + 'static {
    fn all(argument: &ArrayData) -> &[Self];
    /// For an argument that does not matter.
    fn some(rows: usize) -> Vec<Self>;
}

/// `count` only reads which rows have a value.
impl Value for () {
    fn all(_: &ArrayData) -> &[Self] {
        &[]
    }
    fn some(rows: usize) -> Vec<Self> {
        vec![(); rows]
    }
}

trait Native: ArrowNativeTypeOp + ArrowNativeType + Value {}

macro_rules! native {
    ($($type:ty),*) => {$(
        impl Value for $type {
            fn all(argument: &ArrayData) -> &[Self] {
                &argument.buffer::<Self>(0)[..argument.len()]
            }
            fn some(rows: usize) -> Vec<Self> {
                vec![Self::default(); rows]
            }
        }
        impl Native for $type {}
    )*};
}
native!(i8, i16, i32, i64, i128, u8, u16, u32, u64, f32, f64);

/// `argument` as the rows of `$values`, each `None` or with a value.
macro_rules! values {
    ($values:ident: $type:ty = $argument:ident, $rows:expr) => {
        let data = $argument.array.map(|array| array.to_data());
        let all = match data.as_ref().map(|data| <$type>::all(data)) {
            Some(all) if all.len() == $rows => Cow::Borrowed(all),
            _ => Cow::Owned(<$type>::some($rows)),
        };
        let (all, nulls) = (&all[..], $argument.nulls);
        let $values = |row: usize| match &nulls {
            Some(nulls) if nulls.is_null(row) => None,
            _ => Some(all[row]),
        };
    };
}

/// An aggregate of the rows that were added.
trait Aggregate: Send + 'static {
    type Value: Value;
    type Result: ArrowNativeType;
    /// Removes all rows.
    fn clear(&mut self);
    fn add(&mut self, value: Self::Value);
    /// Adds rows that enter the frame together.
    fn add_all(&mut self, values: impl ExactSizeIterator<Item = Option<Self::Value>>) {
        values.flatten().for_each(|value| self.add(value));
    }
    fn result(&self) -> Result<Option<Self::Result>>;
}

/// One that can also remove the row that was added first.
trait Removes: Aggregate {
    fn remove(&mut self, value: Self::Value);
}

/// [`Frame::Rows`].
struct Running<A> {
    aggregate: A,
}

impl<A: Aggregate> Function for Running<A> {
    fn read(&mut self, argument: Argument, rows: &Rows) -> Result<Results> {
        values!(values: A::Value = argument, rows.count);
        let mut results = Builder::new(rows.count);
        for (piece, starts) in pieces(&rows.partitions, rows.count) {
            if starts {
                self.aggregate.clear();
            }
            for row in piece {
                if let Some(value) = values(row) {
                    self.aggregate.add(value);
                }
                results.push(self.aggregate.result()?);
            }
        }
        Ok(results.finish())
    }
    fn finish(&mut self) -> Result<Results> {
        Ok(Builder::<A::Result>::new(0).finish())
    }
}

/// [`Frame::Peers`] and [`Frame::All`], where rows have the same result.
struct Grouped<A> {
    aggregate: A,
    peers: bool,
    /// The last rows, which get the same result.
    waiting: usize,
}

impl<A: Aggregate> Grouped<A> {
    fn give(&mut self, results: &mut Builder<A::Result>) -> Result<()> {
        if self.waiting > 0 {
            results.repeat(self.aggregate.result()?, self.waiting);
            self.waiting = 0;
        }
        Ok(())
    }
}

impl<A: Aggregate> Function for Grouped<A> {
    fn read(&mut self, argument: Argument, rows: &Rows) -> Result<Results> {
        values!(values: A::Value = argument, rows.count);
        let mut results = Builder::new(self.waiting + rows.count);
        let mut partitions = rows.partitions.iter().copied().peekable();
        let starts = if self.peers {
            &rows.peers
        } else {
            &rows.partitions
        };
        for (piece, starts) in pieces(starts, rows.count) {
            if starts {
                self.give(&mut results)?;
                if partitions.next_if_eq(&piece.start).is_some() {
                    self.aggregate.clear();
                }
            }
            self.waiting += piece.len();
            self.aggregate.add_all(piece.map(&values));
        }
        Ok(results.finish())
    }
    fn finish(&mut self) -> Result<Results> {
        let mut results = Builder::new(self.waiting);
        self.give(&mut results)?;
        Ok(results.finish())
    }
}

/// [`Frame::Near`].
struct Near<A: Aggregate> {
    aggregate: A,
    before: usize,
    after: usize,
    /// Rows of the partition that will enter or leave a frame, and maybe some
    /// before them.
    values: Vec<Option<A::Value>>,
    /// The first of `values`. This and the following are rows of the partition.
    base: usize,
    /// The first row that is not in a frame yet.
    enters: usize,
    /// The first row in the frame.
    leaves: usize,
    /// The first row without a result.
    next: usize,
}

impl<A: Removes> Near<A> {
    fn new(aggregate: A, before: usize, after: usize) -> Self {
        Self {
            aggregate,
            before,
            after,
            values: vec![],
            base: 0,
            enters: 0,
            leaves: 0,
            next: 0,
        }
    }

    /// The results of the rows whose frame is known.
    fn give(&mut self, ended: bool, results: &mut Builder<A::Result>) -> Result<()> {
        let (rows, base) = (self.base + self.values.len(), self.base);
        while self.next < rows {
            let end = self.next.saturating_add(self.after).saturating_add(1);
            if end > rows && !ended {
                break;
            }
            let end = end.min(rows);
            if self.enters < end {
                let enter = &self.values[self.enters - base..end - base];
                self.aggregate.add_all(enter.iter().copied());
                self.enters = end;
            }
            let start = self.next.saturating_sub(self.before);
            while self.leaves < start {
                if let Some(value) = self.values[self.leaves - base] {
                    self.aggregate.remove(value);
                }
                self.leaves += 1;
            }
            results.push(self.aggregate.result()?);
            self.next += 1;
        }
        let needed = match self.before {
            usize::MAX => self.enters,
            _ => self.leaves,
        };
        if needed - base > self.values.len() / 2 {
            self.values.drain(..needed - base);
            self.base = needed;
        }
        Ok(())
    }

    fn restart(&mut self) {
        self.aggregate.clear();
        self.values.clear();
        (self.base, self.enters, self.leaves, self.next) = (0, 0, 0, 0);
    }
}

impl<A: Removes> Function for Near<A> {
    fn read(&mut self, argument: Argument, rows: &Rows) -> Result<Results> {
        values!(values: A::Value = argument, rows.count);
        let mut results = Builder::new(rows.count);
        for (piece, starts) in pieces(&rows.partitions, rows.count) {
            if starts {
                self.give(true, &mut results)?;
                self.restart();
            }
            self.values.extend(piece.map(&values));
        }
        self.give(false, &mut results)?;
        Ok(results.finish())
    }
    fn finish(&mut self) -> Result<Results> {
        let mut results = Builder::new(0);
        self.give(true, &mut results)?;
        self.restart();
        Ok(results.finish())
    }
}

/// `row_number`, `rank` and `dense_rank`.
struct Numbers {
    kind: Kind,
    /// Rows of the partition so far.
    row: u64,
    result: u64,
}

impl Function for Numbers {
    fn read(&mut self, _: Argument, rows: &Rows) -> Result<Results> {
        let mut results = Builder::new(rows.count);
        let mut partitions = rows.partitions.iter().copied().peekable();
        let starts = match self.kind {
            Kind::RowNumber => &rows.partitions,
            _ => &rows.peers,
        };
        for (piece, starts) in pieces(starts, rows.count) {
            if starts {
                if partitions.next_if_eq(&piece.start).is_some() {
                    (self.row, self.result) = (0, 0);
                }
                self.result = match self.kind {
                    Kind::Rank => self.row + 1,
                    _ => self.result + 1,
                };
            }
            let before = self.row;
            self.row += piece.len() as u64;
            match self.kind {
                Kind::RowNumber => (before + 1..=self.row).for_each(|row| results.push(Some(row))),
                _ => results.repeat(Some(self.result), piece.len()),
            }
        }
        Ok(results.finish())
    }
    fn finish(&mut self) -> Result<Results> {
        Ok(Builder::<u64>::new(0).finish())
    }
}

/// `lag` and `lead`. All rows of the plan's partition are numbered.
struct Shift {
    by: isize,
    /// A NULL, and then the arrays with rows that are needed.
    arrays: VecDeque<ArrayRef>,
    /// The first row of the arrays.
    base: usize,
    /// The first row of the partition.
    start: usize,
    /// The rows so far.
    rows: usize,
    /// The first row without a result.
    next: usize,
}

impl Shift {
    fn new(by: isize, data_type: &DataType) -> Self {
        Self {
            by,
            arrays: VecDeque::from([new_null_array(data_type, 1)]),
            base: 0,
            start: 0,
            rows: 0,
            next: 0,
        }
    }

    /// Where the results of the rows before `end` are, which is that of the
    /// partition if it `ended`.
    fn give(&mut self, end: usize, ended: bool, places: &mut Vec<(usize, usize)>) {
        let (mut array, mut first) = (1, self.base);
        while self.next < end {
            let from = self.next.checked_add_signed(self.by);
            match from.filter(|from| (self.start..end).contains(from)) {
                Some(from) => {
                    while from - first >= self.arrays[array].len() {
                        first += self.arrays[array].len();
                        array += 1;
                    }
                    places.push((array, from - first));
                }
                None if self.by > 0 && !ended => break,
                None => places.push((0, 0)),
            }
            self.next += 1;
        }
    }

    fn results(&mut self, places: &[(usize, usize)]) -> Result<Results> {
        let arrays: Vec<&dyn Array> = self.arrays.iter().map(|array| array.as_ref()).collect();
        let results = interleave(&arrays, places)?;
        let needed = self.next.saturating_add_signed(self.by);
        while let Some(first) = self.arrays.get(1)
            && self.base + first.len() <= needed
        {
            self.base += first.len();
            self.arrays.remove(1);
        }
        Ok(Results::Array(results))
    }
}

impl Function for Shift {
    fn read(&mut self, argument: Argument, rows: &Rows) -> Result<Results> {
        self.arrays.extend(argument.array);
        let before = self.rows;
        self.rows += rows.count;
        let mut places = Vec::with_capacity(rows.count);
        for &start in &rows.partitions {
            self.give(before + start, true, &mut places);
            self.start = before + start;
        }
        self.give(self.rows, false, &mut places);
        self.results(&places)
    }
    fn finish(&mut self) -> Result<Results> {
        let mut places = vec![];
        self.give(self.rows, true, &mut places);
        self.results(&places)
    }
}

/// A sum that wraps around, as DataFusion's.
#[derive(Default)]
struct Total<N> {
    sum: N,
    count: u64,
}

trait Summed: Native {
    /// The sum of values that enter a frame together, which are not all NULL.
    fn sum(values: impl ExactSizeIterator<Item = Option<Self>>) -> (Self, u64) {
        let values = values.flatten();
        values.fold((Self::default(), 0), |(sum, count), value| {
            (sum.add_wrapping(value), count + 1)
        })
    }
}
impl Summed for i64 {}
impl Summed for u64 {}
impl Summed for i128 {}
impl Summed for f64 {
    /// In the order that DataFusion adds them.
    fn sum(mut values: impl ExactSizeIterator<Item = Option<Self>>) -> (Self, u64) {
        if values.len() == 1 {
            let value = values.next().flatten();
            return (value.unwrap_or_default(), value.is_some().into());
        }
        let values: Float64Array = values.collect();
        let count = values.len() - values.null_count();
        (sum(&values).unwrap_or_default(), count as u64)
    }
}

impl<N: Summed> Aggregate for Total<N> {
    type Value = N;
    type Result = N;
    fn clear(&mut self) {
        (self.sum, self.count) = (N::default(), 0);
    }
    #[inline(always)]
    fn add(&mut self, value: N) {
        self.sum = self.sum.add_wrapping(value);
        self.count += 1;
    }
    fn add_all(&mut self, values: impl ExactSizeIterator<Item = Option<N>>) {
        let (sum, count) = N::sum(values);
        if count > 0 {
            self.sum = self.sum.add_wrapping(sum);
            self.count += count;
        }
    }
    #[inline(always)]
    fn result(&self) -> Result<Option<N>> {
        Ok((self.count > 0).then_some(self.sum))
    }
}

impl<N: Summed> Removes for Total<N> {
    #[inline(always)]
    fn remove(&mut self, value: N) {
        self.sum = self.sum.sub_wrapping(value);
        self.count -= 1;
    }
}

/// A sum of 64-bit integers that fails if it does not fit them.
#[derive(Default)]
struct Exact<N> {
    sum: i128,
    count: u64,
    _type: std::marker::PhantomData<N>,
}

trait Word: Native + Into<i128> + TryFrom<i128> {
    const TYPE: DataType;
}
impl Word for i64 {
    const TYPE: DataType = DataType::Int64;
}
impl Word for u64 {
    const TYPE: DataType = DataType::UInt64;
}

impl<N: Word> Aggregate for Exact<N> {
    type Value = N;
    type Result = N;
    fn clear(&mut self) {
        (self.sum, self.count) = (0, 0);
    }
    #[inline(always)]
    fn add(&mut self, value: N) {
        self.sum += value.into();
        self.count += 1;
    }
    #[inline(always)]
    fn result(&self) -> Result<Option<N>> {
        if self.count == 0 {
            return Ok(None);
        }
        let sum = N::try_from(self.sum).map_err(|_| out_of_range(self.sum, &N::TYPE))?;
        Ok(Some(sum))
    }
}

impl<N: Word> Removes for Exact<N> {
    #[inline(always)]
    fn remove(&mut self, value: N) {
        self.sum -= value.into();
        self.count -= 1;
    }
}

#[derive(Default)]
struct Mean(Total<f64>);

impl Aggregate for Mean {
    type Value = f64;
    type Result = f64;
    fn clear(&mut self) {
        self.0.clear();
    }
    #[inline(always)]
    fn add(&mut self, value: f64) {
        self.0.add(value);
    }
    fn add_all(&mut self, values: impl ExactSizeIterator<Item = Option<f64>>) {
        self.0.add_all(values);
    }
    #[inline(always)]
    fn result(&self) -> Result<Option<f64>> {
        let Total { sum, count } = self.0;
        Ok((count > 0).then(|| sum / count as f64))
    }
}

impl Removes for Mean {
    #[inline(always)]
    fn remove(&mut self, value: f64) {
        self.0.remove(value);
    }
}

struct DecimalMean {
    total: Total<i128>,
    /// What gives a sum the scale of the result.
    times: i128,
    /// The first number with too many digits.
    end: i128,
}

impl Aggregate for DecimalMean {
    type Value = i128;
    type Result = i128;
    fn clear(&mut self) {
        self.total.clear();
    }
    #[inline(always)]
    fn add(&mut self, value: i128) {
        self.total.add(value);
    }
    #[inline(always)]
    fn result(&self) -> Result<Option<i128>> {
        let Total { sum, count } = self.total;
        if count == 0 {
            return Ok(None);
        }
        let mean = sum.checked_mul(self.times).map(|sum| {
            // A division of 128 bits takes many times as long.
            match (i64::try_from(sum), i64::try_from(count)) {
                (Ok(sum), Ok(count)) => i128::from(sum / count),
                _ => sum / i128::from(count),
            }
        });
        let mean = mean.filter(|mean| (1 - self.end..self.end).contains(mean));
        let overflow = || exec_datafusion_err!("Arithmetic Overflow in AvgAccumulator");
        mean.map(Some).ok_or_else(overflow)
    }
}

impl Removes for DecimalMean {
    #[inline(always)]
    fn remove(&mut self, value: i128) {
        self.total.remove(value);
    }
}

#[derive(Default)]
struct Counted(i64);

impl Aggregate for Counted {
    type Value = ();
    type Result = i64;
    fn clear(&mut self) {
        self.0 = 0;
    }
    #[inline(always)]
    fn add(&mut self, (): ()) {
        self.0 += 1;
    }
    #[inline(always)]
    fn result(&self) -> Result<Option<i64>> {
        Ok(Some(self.0))
    }
}

impl Removes for Counted {
    #[inline(always)]
    fn remove(&mut self, (): ()) {
        self.0 -= 1;
    }
}

/// Whether `a` and not `b` is the minimum, or the maximum. NaN is above all
/// other floats.
#[inline(always)]
fn before<N: Native, const MAX: bool>(a: N, b: N) -> bool {
    if MAX { a.is_gt(b) } else { a.is_lt(b) }
}

/// The minimum or maximum of rows that never leave.
#[derive(Default)]
struct Extreme<N, const MAX: bool>(Option<N>);

impl<N: Native, const MAX: bool> Aggregate for Extreme<N, MAX> {
    type Value = N;
    type Result = N;
    fn clear(&mut self) {
        self.0 = None;
    }
    #[inline(always)]
    fn add(&mut self, value: N) {
        if self.0.is_none_or(|best| before::<N, MAX>(value, best)) {
            self.0 = Some(value);
        }
    }
    #[inline(always)]
    fn result(&self) -> Result<Option<N>> {
        Ok(self.0)
    }
}

/// The minimum or maximum of rows that leave: the first of those that are not
/// after a later one. They are in order.
struct Moving<N, const MAX: bool>(VecDeque<N>);

impl<N, const MAX: bool> Default for Moving<N, MAX> {
    fn default() -> Self {
        Self(VecDeque::new())
    }
}

impl<N: Native, const MAX: bool> Aggregate for Moving<N, MAX> {
    type Value = N;
    type Result = N;
    fn clear(&mut self) {
        self.0.clear();
    }
    #[inline(always)]
    fn add(&mut self, value: N) {
        while self
            .0
            .pop_back_if(|last| before::<N, MAX>(value, *last))
            .is_some()
        {}
        self.0.push_back(value);
    }
    #[inline(always)]
    fn result(&self) -> Result<Option<N>> {
        Ok(self.0.front().copied())
    }
}

impl<N: Native, const MAX: bool> Removes for Moving<N, MAX> {
    /// If a later value took the place of this one, all are before it.
    #[inline(always)]
    fn remove(&mut self, value: N) {
        self.0.pop_front_if(|first| first.is_eq(value));
    }
}

/// Replace every window operator whose functions are all known.
pub(super) fn rewrite(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    let replaced = plan.transform_up(|plan| {
        Ok(match DirectWindowExec::try_new(&plan) {
            Some(exec) => Transformed::yes(Arc::new(exec) as Arc<dyn ExecutionPlan>),
            None => Transformed::no(plan),
        })
    })?;
    Ok(replaced.data)
}
