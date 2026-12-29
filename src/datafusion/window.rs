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
use super::{
    checked::{CheckedSum, out_of_range},
    exec::with_children,
};
use ::datafusion::{
    arrow::{
        array::{ArrayData, NullBufferBuilder, make_array},
        compute::{
            concat, interleave,
            kernels::numeric::{add, sub},
            partition, sum,
        },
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
    functions_window::{
        cume_dist::CumeDist, lead_lag::WindowShift, nth_value::NthValue, ntile::Ntile, rank::Rank,
        row_number::RowNumber,
    },
    logical_expr::{WindowFrame, WindowFrameBound, WindowFrameUnits},
    physical_expr::{
        PhysicalExpr, PhysicalSortExpr,
        expressions::Literal,
        window::{
            PlainAggregateWindowExpr, SlidingAggregateWindowExpr, StandardWindowExpr, WindowExpr,
        },
    },
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, InputOrderMode, PlanProperties,
        execution_plan::CardinalityEffect,
        metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet},
        statistics::{ChildStats, StatisticsArgs},
        stream::RecordBatchStreamAdapter,
        windows::{BoundedWindowAggExec, WindowAggExec, WindowUDFExpr},
    },
};
use arrow_array::{Array, ArrayRef, Float64Array, RecordBatch, new_null_array};
use arrow_buffer::{ArrowNativeType, Buffer, NullBuffer};
use arrow_schema::{DataType, Schema, SchemaRef, SortOptions};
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
    PercentRank,
    CumeDist,
    /// The number of one of so many parts of the partition.
    Ntile(u64),
    /// The value so many rows after this one, or before it if negative.
    Shift(isize),
    /// The value of a row of the frame: 1 is its first, and -1 its last.
    Nth(i64),
}

/// The rows of a partition that a result is about.
#[derive(Clone, Debug, PartialEq)]
struct Frame {
    start: Edge,
    end: Edge,
}

/// Where the frame of a row starts or ends.
#[derive(Clone, Debug, PartialEq)]
enum Edge {
    /// With the partition.
    Far,
    /// So many rows after the row, or before it if negative.
    Row(isize),
    /// With the peers of the row.
    Peers,
    /// Where the ORDER BY has a value so far from that of the row.
    Value(Distance),
}

#[derive(Clone, Debug, PartialEq)]
struct Distance {
    by: ScalarValue,
    /// Whether to a later row.
    after: bool,
    order: SortOptions,
}

impl Frame {
    const ALL: Self = Self {
        start: Edge::Far,
        end: Edge::Far,
    };

    fn new(frame: &WindowFrame, order_by: &[PhysicalSortExpr], input: &Schema) -> Option<Self> {
        let edge = |bound: &WindowFrameBound, starts: bool| {
            let (by, after) = match bound {
                WindowFrameBound::CurrentRow => {
                    return Some(match frame.units {
                        WindowFrameUnits::Rows => Edge::Row(0),
                        // All rows are peers.
                        _ if order_by.is_empty() => Edge::Far,
                        _ => Edge::Peers,
                    });
                }
                WindowFrameBound::Preceding(by) => (by, false),
                WindowFrameBound::Following(by) => (by, true),
            };
            if by.is_null() {
                return (after != starts).then_some(Edge::Far);
            }
            match frame.units {
                WindowFrameUnits::Rows => {
                    let &ScalarValue::UInt64(Some(rows)) = by else {
                        return None;
                    };
                    let rows = isize::try_from(rows).unwrap_or(isize::MAX);
                    Some(Edge::Row(if after { rows } else { -rows }))
                }
                WindowFrameUnits::Range => {
                    let [order] = order_by else {
                        return None;
                    };
                    let distance = Distance {
                        by: by.clone(),
                        after,
                        order: order.options,
                    };
                    let known = distance.known(&order.expr.data_type(input).ok()?);
                    known.then_some(Edge::Value(distance))
                }
                WindowFrameUnits::Groups => None,
            }
        };
        Some(Self {
            start: edge(&frame.start_bound, true)?,
            end: edge(&frame.end_bound, false)?,
        })
    }
}

impl Distance {
    /// Whether this can be added to values of the type, and the result is
    /// another one.
    fn known(&self, of: &DataType) -> bool {
        let zero = ScalarValue::new_default(of);
        zero.and_then(|zero| {
            let same = match (zero.add_checked(&self.by)?.data_type(), of) {
                // A sum has a digit more, in front.
                (DataType::Decimal128(_, a), DataType::Decimal128(_, b)) => a == *b,
                (far, of) => far == *of,
            };
            Ok(same && ordinals(&zero.to_array()?, self.order).is_some())
        })
        .unwrap_or(false)
    }

    /// The [`ordinals`] that are so far from those of `keys`.
    fn from(&self, keys: &ArrayRef) -> Result<Vec<i128>> {
        let more = self.after != self.order.descending;
        let ordinals = |values: &ArrayRef| {
            ordinals(values, self.order)
                .ok_or_else(|| exec_datafusion_err!("RANGE of another type"))
        };
        let by = self.by.to_scalar()?;
        if let Ok(far) = if more { add(keys, &by) } else { sub(keys, &by) } {
            return ordinals(&far);
        }
        // Some are outside of the type: a frame goes on up to the end of the
        // partition there, but only down to zero for a type without a sign.
        let far = |row| {
            let value = ScalarValue::try_from_array(keys, row)?;
            let far = if value.is_null() {
                Ok(value)
            } else if more {
                value.add_checked(&self.by)
            } else if value.is_unsigned() && value < self.by {
                value.sub(&value)
            } else {
                value.sub_checked(&self.by)
            };
            Ok(match far {
                Ok(far) => ordinals(&far.to_array()?)?[0],
                Err(_) if self.after => i128::MAX,
                Err(_) => i128::MIN,
            })
        };
        (0..keys.len()).map(far).collect()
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

/// Integers in the order of `values`, NULL among them. None is the least or
/// the greatest there is. `None` for a type without.
fn ordinals(values: &ArrayRef, order: SortOptions) -> Option<Vec<i128>> {
    let data = values.to_data();
    let mut all: Vec<i128> = with_native!(values.data_type(), N => {
        <N as Value>::all(&data).iter().map(|value| value.ordinal()).collect()
    });
    if order.descending {
        all.iter_mut().for_each(|ordinal| *ordinal = !*ordinal);
    }
    if let Some(nulls) = values.nulls().filter(|nulls| nulls.null_count() > 0) {
        let null = if order.nulls_first {
            i128::MIN + 1
        } else {
            i128::MAX - 1
        };
        for (ordinal, valid) in all.iter_mut().zip(nulls) {
            if !valid {
                *ordinal = null;
            }
        }
    }
    Some(all)
}

impl Call {
    /// `None` for a function that this cannot compute.
    fn new(expr: &Arc<dyn WindowExpr>, input: &Schema) -> Option<Self> {
        let returns = expr.field().ok()?.data_type().clone();
        let mut frame = Frame::new(expr.get_window_frame(), expr.order_by(), input);
        let mut arguments = expr.expressions();
        let any = expr.as_any();
        let kind = if let Some(standard) = any.downcast_ref::<StandardWindowExpr>() {
            let function = standard.get_standard_func_expr();
            let kind = numbering(function.as_any().downcast_ref()?)?;
            match kind {
                Kind::Nth(_) => arguments.truncate(1),
                Kind::Ntile(_) => arguments.clear(),
                _ => {}
            }
            // Other results do not depend on the frame.
            if !matches!(kind, Kind::Nth(_)) {
                frame = Some(Frame::ALL);
            }
            kind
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
        fn growing<A: Aggregate>(frame: &Frame, aggregate: A) -> Option<Box<dyn Function>> {
            Some(match (&frame.start, &frame.end) {
                (Edge::Far, Edge::Row(0)) => Box::new(Running { aggregate }),
                (Edge::Far, end @ (Edge::Peers | Edge::Far)) => Box::new(Grouped {
                    aggregate,
                    peers: *end == Edge::Peers,
                    waiting: 0,
                }),
                _ => return None,
            })
        }
        fn framed<A: Removes + Clone>(frame: &Frame, aggregate: A) -> Box<dyn Function> {
            let growing = growing(frame, aggregate.clone());
            growing.unwrap_or_else(|| Box::new(Framed::new(aggregate, frame)))
        }
        fn extreme<N: Native, const MAX: bool>(frame: &Frame) -> Box<dyn Function> {
            growing(frame, Extreme::<N, MAX>::default())
                .unwrap_or_else(|| Box::new(Framed::new(Moving::<N, MAX>::default(), frame)))
        }
        let (frame, reads, returns) = (&self.frame, &self.reads, &self.returns);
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
            Kind::PercentRank if *returns == DataType::Float64 => {
                Box::new(Shares::new(PercentRank))
            }
            Kind::CumeDist if *returns == DataType::Float64 => Box::new(Shares::new(Cumulative)),
            Kind::Ntile(parts) if *returns == DataType::UInt64 => {
                Box::new(Shares::new(Parts(parts)))
            }
            Kind::Shift(by) if reads == returns => Box::new(Shift::new(by, reads)),
            Kind::Nth(at) if reads == returns => Box::new(Nth {
                at,
                frames: Frames::new(frame),
                values: Taken::new(reads),
            }),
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
            "percent_rank" => Some(Kind::PercentRank),
            _ => None,
        };
    }
    if inner.is::<CumeDist>() {
        return Some(Kind::CumeDist);
    }
    let literal = |at: usize| match function.args().get(at) {
        Some(argument) => argument.downcast_ref::<Literal>().map(Literal::value),
        None => Some(&ScalarValue::Null),
    };
    if inner.is::<Ntile>() {
        // DataFusion says what is wrong with others.
        return match literal(0)?.cast_to(&DataType::UInt64).ok()? {
            ScalarValue::UInt64(Some(parts @ 1..)) => Some(Kind::Ntile(parts)),
            _ => None,
        };
    }
    if inner.is::<NthValue>() {
        if function.ignore_nulls() {
            return None;
        }
        return match function.fun().name() {
            "first_value" => Some(Kind::Nth(1)),
            "last_value" => Some(Kind::Nth(-1)),
            "nth_value" => match literal(1)? {
                &ScalarValue::Int64(Some(at)) if at != 0 && at != i64::MIN => {
                    Some(Kind::Nth(if function.is_reversed() { -at } else { at }))
                }
                _ => None,
            },
            _ => None,
        };
    }
    if !inner.is::<WindowShift>() {
        return None;
    }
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
        let source = with_children(self.source.clone(), children)?;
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
            starts: Starts::new(self.partition_by.clone(), self.order_by.clone()),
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
pub(super) struct Starts {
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
    /// The first expression of the ORDER BY.
    order: Option<ArrayRef>,
}

impl Starts {
    pub(super) fn new(
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        order_by: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Self {
        Self {
            partition_by,
            order_by,
            last: None,
        }
    }

    /// The first rows of partitions in the next batch, which has rows.
    pub(super) fn partitions(&mut self, batch: &RecordBatch) -> Result<Vec<usize>> {
        Ok(self.of(batch)?.partitions)
    }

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
            order: columns.get(split).cloned(),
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

trait Native: ArrowNativeTypeOp + ArrowNativeType + Value {
    /// An integer in the order of the type.
    fn ordinal(self) -> i128;
}

macro_rules! native {
    ($($type:ty: $value:ident => $ordinal:expr),*) => {$(
        impl Value for $type {
            fn all(argument: &ArrayData) -> &[Self] {
                &argument.buffer::<Self>(0)[..argument.len()]
            }
            fn some(rows: usize) -> Vec<Self> {
                vec![Self::default(); rows]
            }
        }
        impl Native for $type {
            #[inline(always)]
            fn ordinal(self) -> i128 {
                let $value = self;
                $ordinal
            }
        }
    )*};
}
native!(
    i8: v => v.into(), i16: v => v.into(), i32: v => v.into(), i64: v => v.into(), i128: v => v,
    u8: v => v.into(), u16: v => v.into(), u32: v => v.into(), u64: v => v.into(),
    // As `total_cmp` orders them.
    f32: v => {
        let bits = v.to_bits() as i32;
        (bits ^ ((bits >> 31) as u32 >> 1) as i32).into()
    },
    f64: v => {
        let bits = v.to_bits() as i64;
        (bits ^ ((bits >> 63) as u64 >> 1) as i64).into()
    }
);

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
    /// Removes rows that leave the frame together.
    fn remove_all(&mut self, values: impl ExactSizeIterator<Item = Option<Self::Value>>) {
        values.flatten().for_each(|value| self.remove(value));
    }
}

/// Frames from the first row of the partition to the row.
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

/// Frames of all rows of the partition, or of those up to the last peer, where
/// rows have the same result.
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

/// Finds the frame of one row after the other. Here all rows of the plan's
/// partition are numbered.
struct Frames {
    frame: Frame,
    /// The first row of the partition.
    first: usize,
    /// The rows so far.
    rows: usize,
    /// The first row without a frame.
    next: usize,
    /// The frame of the row before, or what is known of that of the next.
    start: usize,
    end: usize,
    /// Where peers start: first those of the next row, or some before them.
    /// Only for [`Edge::Peers`].
    peers: VecDeque<usize>,
    /// By the ORDER BY, the rows from `base` on, and where an [`Edge::Value`]
    /// is looked for among them.
    base: usize,
    keys: Vec<i128>,
    starts: Vec<i128>,
    ends: Vec<i128>,
}

impl Frames {
    fn new(frame: &Frame) -> Self {
        Self {
            frame: frame.clone(),
            first: 0,
            rows: 0,
            next: 0,
            start: 0,
            end: 0,
            peers: VecDeque::new(),
            base: 0,
            keys: vec![],
            starts: vec![],
            ends: vec![],
        }
    }

    /// Adds the rows of a batch.
    fn extend(&mut self, rows: &Rows) -> Result<()> {
        let edges = [&self.frame.start, &self.frame.end];
        if edges.contains(&&Edge::Peers) {
            let peers = rows.peers.iter().map(|peers| self.rows + peers);
            self.peers.extend(peers);
        }
        let mut order = None;
        for (edge, places) in edges.into_iter().zip([&mut self.starts, &mut self.ends]) {
            if let Edge::Value(distance) = edge {
                let keys = rows.order.as_ref();
                let keys = keys.ok_or_else(|| exec_datafusion_err!("RANGE without an order"))?;
                places.extend(distance.from(keys)?);
                order = Some((keys, distance.order));
            }
        }
        if let Some((keys, order)) = order {
            self.keys.extend(ordinals(keys, order).unwrap_or_default());
        }
        self.rows += rows.count;
        Ok(())
    }

    /// From how many rows after a row to before how many its frame goes, if
    /// that is all there is to it.
    fn by_rows(&self) -> Option<(isize, isize)> {
        let from = match self.frame.start {
            Edge::Far => isize::MIN,
            Edge::Row(by) => by,
            _ => return None,
        };
        let to = match self.frame.end {
            Edge::Far => isize::MAX,
            Edge::Row(by) => by.saturating_add(1),
            _ => return None,
        };
        Some((from, to))
    }

    /// The next frame, if there is a row before `until`, and its frame is
    /// known from those. They are all of the partition if it `ended`.
    #[inline(always)]
    fn next(&mut self, until: usize, ended: bool) -> Option<Range<usize>> {
        let row = self.next;
        if row >= until {
            return None;
        }
        let near = |by: isize, first| {
            let at = row.saturating_add_signed(by).max(first);
            (at <= until || ended).then_some(at.min(until))
        };
        self.start = match self.frame.start {
            Edge::Far => self.first,
            Edge::Row(by) => near(by, self.first)?,
            Edge::Peers => {
                self.at_peers(row);
                self.peers[0]
            }
            Edge::Value(_) => {
                let place = self.starts[row - self.base];
                while self.start < until && self.keys[self.start - self.base] < place {
                    self.start += 1;
                }
                (self.start < until || ended).then_some(self.start)?
            }
        };
        self.end = match self.frame.end {
            Edge::Far => ended.then_some(until)?,
            Edge::Row(by) => near(by.saturating_add(1), self.first)?,
            Edge::Peers => {
                self.at_peers(row);
                match self.peers.get(1) {
                    Some(&next) => next,
                    None => ended.then_some(until)?,
                }
            }
            Edge::Value(_) => {
                let place = self.ends[row - self.base];
                while self.end < until && self.keys[self.end - self.base] <= place {
                    self.end += 1;
                }
                (self.end < until || ended).then_some(self.end)?
            }
        };
        self.next += 1;
        Some(self.start..self.end.max(self.start))
    }

    fn at_peers(&mut self, row: usize) {
        while self.peers.get(1).is_some_and(|&next| next <= row) {
            self.peers.pop_front();
        }
    }

    /// The partition ended before `row`.
    fn restart(&mut self, row: usize) {
        (self.first, self.start, self.end) = (row, row, row);
    }

    /// Frees rows that no frame needs.
    fn forget(&mut self) {
        let mut needed = self.next.min(self.end);
        if matches!(self.frame.start, Edge::Value(_)) {
            needed = needed.min(self.start);
        }
        let old = needed - self.base;
        if old > self.keys.len() / 2 {
            for rows in [&mut self.keys, &mut self.starts, &mut self.ends] {
                rows.drain(..old.min(rows.len()));
            }
            self.base = needed;
        }
    }
}

/// Frames that rows also leave.
struct Framed<A: Aggregate> {
    aggregate: A,
    frames: Frames,
    /// Of the rows from `base` on.
    values: Vec<Option<A::Value>>,
    base: usize,
    /// The rows that were added and not removed.
    added: Range<usize>,
}

impl<A: Removes> Framed<A> {
    fn new(aggregate: A, frame: &Frame) -> Self {
        Self {
            aggregate,
            frames: Frames::new(frame),
            values: vec![],
            base: 0,
            added: 0..0,
        }
    }

    /// The results of the rows whose frame is known.
    fn give(&mut self, until: usize, ended: bool, results: &mut Builder<A::Result>) -> Result<()> {
        let Some((from, to)) = self.frames.by_rows() else {
            while let Some(frame) = self.frames.next(until, ended) {
                self.step(frame, results)?;
            }
            return Ok(());
        };
        // The same without a look at the frame for each row.
        let first = self.frames.first;
        for row in self.frames.next..until {
            let start = row.saturating_add_signed(from).max(first);
            let end = row.saturating_add_signed(to).max(start);
            if end > until && !ended {
                break;
            }
            self.step(start.min(until)..end.min(until), results)?;
            self.frames.next = row + 1;
        }
        Ok(())
    }

    /// The result for `frame`. As DataFusion, for the same sum of floats: the
    /// rows that enter are added together, and then those that leave removed.
    #[inline(always)]
    fn step(&mut self, frame: Range<usize>, results: &mut Builder<A::Result>) -> Result<()> {
        let (base, all) = (self.base, &self.values);
        let values = |rows: Range<usize>| all[rows.start - base..rows.end - base].iter().copied();
        let added = self.added.clone();
        if frame.is_empty() {
            self.aggregate.remove_all(values(added));
        } else {
            // Mostly, it is one row.
            if frame.end == added.end + 1 {
                if let Some(value) = all[added.end - base] {
                    self.aggregate.add(value);
                }
            } else if frame.end > added.end {
                self.aggregate.add_all(values(added.end..frame.end));
            }
            if frame.start == added.start + 1 {
                if let Some(value) = all[added.start - base] {
                    self.aggregate.remove(value);
                }
            } else if frame.start > added.start {
                self.aggregate.remove_all(values(added.start..frame.start));
            }
        }
        self.added = frame;
        results.push(self.aggregate.result()?);
        Ok(())
    }

    fn restart(&mut self, row: usize) {
        self.frames.restart(row);
        self.aggregate.clear();
        self.added = row..row;
    }
}

impl<A: Removes> Function for Framed<A> {
    fn read(&mut self, argument: Argument, rows: &Rows) -> Result<Results> {
        values!(values: A::Value = argument, rows.count);
        let before = self.frames.rows;
        self.values.extend((0..rows.count).map(values));
        self.frames.extend(rows)?;
        let mut results = Builder::new(rows.count);
        for &start in &rows.partitions {
            self.give(before + start, true, &mut results)?;
            self.restart(before + start);
        }
        self.give(self.frames.rows, false, &mut results)?;
        self.frames.forget();
        let needed = match self.frames.frame.start {
            // They never leave.
            Edge::Far => self.added.end,
            _ => self.added.start,
        };
        if needed - self.base > self.values.len() / 2 {
            self.values.drain(..needed - self.base);
            self.base = needed;
        }
        Ok(results.finish())
    }
    fn finish(&mut self) -> Result<Results> {
        let mut results = Builder::new(0);
        self.give(self.frames.rows, true, &mut results)?;
        Ok(results.finish())
    }
}

/// `first_value`, `last_value` and `nth_value`.
struct Nth {
    at: i64,
    frames: Frames,
    values: Taken,
}

impl Nth {
    fn give(&mut self, until: usize, ended: bool, places: &mut Vec<(usize, usize)>) {
        let mut place = self.values.first();
        let by = usize::try_from(self.at.unsigned_abs()).unwrap_or(usize::MAX);
        while let Some(frame) = self.frames.next(until, ended) {
            let row = if self.at > 0 {
                frame.start.checked_add(by - 1)
            } else {
                frame.end.checked_sub(by)
            };
            let row = row.filter(|row| frame.contains(row));
            places.push(row.map_or(Taken::NULL, |row| self.values.find(&mut place, row)));
        }
    }

    fn results(&mut self, places: &[(usize, usize)]) -> Result<Results> {
        let results = self.values.take(places)?;
        self.frames.forget();
        let frames = &self.frames;
        let by = usize::try_from(self.at.unsigned_abs()).unwrap_or(usize::MAX);
        self.values.forget(if self.at > 0 {
            frames.start
        } else {
            frames.end.saturating_sub(by)
        });
        Ok(Results::Array(results))
    }
}

impl Function for Nth {
    fn read(&mut self, argument: Argument, rows: &Rows) -> Result<Results> {
        let before = self.frames.rows;
        self.values.extend(argument.array);
        self.frames.extend(rows)?;
        let mut places = Vec::with_capacity(rows.count);
        for &start in &rows.partitions {
            self.give(before + start, true, &mut places);
            self.frames.restart(before + start);
        }
        self.give(self.frames.rows, false, &mut places);
        self.results(&places)
    }
    fn finish(&mut self) -> Result<Results> {
        let mut places = vec![];
        self.give(self.frames.rows, true, &mut places);
        self.results(&places)
    }
}

/// The arrays of a column with the rows that are still needed.
struct Taken {
    /// A NULL first.
    arrays: VecDeque<ArrayRef>,
    /// The first row of the others.
    base: usize,
}

impl Taken {
    /// Where a NULL is.
    const NULL: (usize, usize) = (0, 0);

    fn new(data_type: &DataType) -> Self {
        Self {
            arrays: VecDeque::from([new_null_array(data_type, 1)]),
            base: 0,
        }
    }
    fn extend(&mut self, array: Option<ArrayRef>) {
        self.arrays.extend(array);
    }
    /// Where [`Self::find`] starts: an array and its first row.
    fn first(&self) -> (usize, usize) {
        (1, self.base)
    }
    /// The array of `row` and its place in it. `from` moves there.
    #[inline(always)]
    fn find(&self, from: &mut (usize, usize), row: usize) -> (usize, usize) {
        let (array, first) = from;
        while row - *first >= self.arrays[*array].len() {
            *first += self.arrays[*array].len();
            *array += 1;
        }
        (*array, row - *first)
    }
    fn take(&self, places: &[(usize, usize)]) -> Result<ArrayRef> {
        let arrays: Vec<&dyn Array> = self.arrays.iter().map(|array| array.as_ref()).collect();
        Ok(interleave(&arrays, places)?)
    }
    /// Frees arrays with rows before `needed` only.
    fn forget(&mut self, needed: usize) {
        while let Some(first) = self.arrays.get(1)
            && self.base + first.len() <= needed
        {
            self.base += first.len();
            self.arrays.remove(1);
        }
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

/// Functions of the place of a row and the number of rows in its partition.
struct Shares<S> {
    share: S,
    /// The rows of the partition so far.
    rows: usize,
    /// Where peers start in it.
    peers: Vec<usize>,
}

trait Share: Send {
    type Result: ArrowNativeType;
    /// Adds the results of all rows of a partition.
    fn give(&self, rows: usize, peers: &[usize], results: &mut Builder<Self::Result>);
}

impl<S: Share> Shares<S> {
    fn new(share: S) -> Self {
        Self {
            share,
            rows: 0,
            peers: vec![],
        }
    }
    fn give(&mut self, results: &mut Builder<S::Result>) {
        self.share.give(self.rows, &self.peers, results);
        self.rows = 0;
        self.peers.clear();
    }
}

impl<S: Share> Function for Shares<S> {
    fn read(&mut self, _: Argument, rows: &Rows) -> Result<Results> {
        let mut results = Builder::new(self.rows + rows.count);
        let mut partitions = rows.partitions.iter().copied().peekable();
        for (piece, starts) in pieces(&rows.peers, rows.count) {
            if starts {
                if partitions.next_if_eq(&piece.start).is_some() {
                    self.give(&mut results);
                }
                self.peers.push(self.rows);
            }
            self.rows += piece.len();
        }
        Ok(results.finish())
    }
    fn finish(&mut self) -> Result<Results> {
        let mut results = Builder::new(self.rows);
        self.give(&mut results);
        Ok(results.finish())
    }
}

struct PercentRank;
impl Share for PercentRank {
    type Result = f64;
    fn give(&self, rows: usize, peers: &[usize], results: &mut Builder<f64>) {
        let others = (rows as f64 - 1.0).max(1.0);
        for (piece, _) in pieces(peers, rows) {
            results.repeat(Some(piece.start as f64 / others), piece.len());
        }
    }
}

struct Cumulative;
impl Share for Cumulative {
    type Result = f64;
    fn give(&self, rows: usize, peers: &[usize], results: &mut Builder<f64>) {
        for (piece, _) in pieces(peers, rows) {
            results.repeat(Some(piece.end as f64 / rows as f64), piece.len());
        }
    }
}

/// `ntile`: the first parts have one row more if it takes that.
struct Parts(u64);
impl Share for Parts {
    type Result = u64;
    fn give(&self, rows: usize, _: &[usize], results: &mut Builder<u64>) {
        let (each, more) = (rows as u64 / self.0, rows as u64 % self.0);
        for part in 0..self.0.min(rows as u64) {
            let rows = each + u64::from(part < more);
            results.repeat(Some(part + 1), rows as usize);
        }
    }
}

/// `lag` and `lead`. All rows of the plan's partition are numbered.
struct Shift {
    by: isize,
    values: Taken,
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
            values: Taken::new(data_type),
            start: 0,
            rows: 0,
            next: 0,
        }
    }

    /// Where the results of the rows before `end` are, which is that of the
    /// partition if it `ended`.
    fn give(&mut self, end: usize, ended: bool, places: &mut Vec<(usize, usize)>) {
        let mut place = self.values.first();
        while self.next < end {
            let from = self.next.checked_add_signed(self.by);
            match from.filter(|from| (self.start..end).contains(from)) {
                Some(from) => places.push(self.values.find(&mut place, from)),
                None if self.by > 0 && !ended => break,
                None => places.push(Taken::NULL),
            }
            self.next += 1;
        }
    }

    fn results(&mut self, places: &[(usize, usize)]) -> Result<Results> {
        let results = self.values.take(places)?;
        let needed = self.next.saturating_add_signed(self.by);
        self.values.forget(needed);
        Ok(Results::Array(results))
    }
}

impl Function for Shift {
    fn read(&mut self, argument: Argument, rows: &Rows) -> Result<Results> {
        self.values.extend(argument.array);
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
#[derive(Clone, Default)]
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
    fn remove_all(&mut self, values: impl ExactSizeIterator<Item = Option<N>>) {
        let (sum, count) = N::sum(values);
        if count > 0 {
            self.sum = self.sum.sub_wrapping(sum);
            self.count -= count;
        }
    }
}

/// A sum of 64-bit integers that fails if it does not fit them.
#[derive(Clone, Default)]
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

#[derive(Clone, Default)]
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
    fn remove_all(&mut self, values: impl ExactSizeIterator<Item = Option<f64>>) {
        self.0.remove_all(values);
    }
}

#[derive(Clone)]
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

#[derive(Clone, Default)]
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
