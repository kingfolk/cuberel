//! What a fused aggregate computes: a partial aggregate and the filters and
//! projections below it, as expressions over their input's columns.
use super::{groups, kernel::Comparison};
use crate::datafusion::{
    checked::{CheckedSum, arithmetic_of, is_sum},
    filter_order::safe,
};
use ::datafusion::{
    common::{
        ScalarValue,
        tree_node::{Transformed, TransformedResult, TreeNode},
    },
    functions_aggregate::{
        average::Avg,
        count::Count,
        min_max::{Max, Min},
    },
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, CastExpr, Column, Literal},
        utils::{conjunction, split_conjunction},
    },
    physical_plan::{
        ExecutionPlan, InputOrderMode,
        aggregates::{AggregateExec, AggregateMode},
        filter::FilterExec,
        projection::ProjectionExec,
    },
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use std::{collections::HashMap, sync::Arc};

/// Most lanes one block computes: more leave the cache.
const MAX_NODES: usize = 48;
/// Expressions grow where a projection's output is read many times.
const MAX_DEPTH: usize = 32;

/// How one lane of a block is computed. Operands come before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Node {
    /// Of an input column.
    Column(usize),
    Constant(i64),
    /// `factor` times a lane whose magnitudes must stay below `limit`.
    Scale {
        of: usize,
        factor: i64,
        limit: u64,
    },
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
}

/// One conjunct of the filters. A NULL never passes.
#[derive(Clone, Debug)]
pub(super) enum Test {
    /// The values of an integer column from the first to the last given.
    Range(usize, i128, i128),
    Unequal(usize, i128),
    /// Two integer columns of one type.
    Compared(usize, Comparison, usize),
    /// Any other, evaluated by DataFusion over a batch of these columns.
    Other {
        expr: Arc<dyn PhysicalExpr>,
        columns: Vec<usize>,
        schema: SchemaRef,
    },
}

/// A lane to aggregate over the rows whose `valid` columns are not NULL.
#[derive(Clone, Debug)]
pub(super) struct Argument {
    pub(super) node: usize,
    /// Of [`Program::valid`].
    pub(super) valid: usize,
    /// The same over the input's columns, for blocks a lane cannot hold.
    pub(super) expr: Arc<dyn PhysicalExpr>,
}

/// A column of the partial states.
#[derive(Clone, Copy, Debug)]
pub(super) enum State {
    /// The rows [`Program::valid`] counts.
    Count(usize),
    Sum(usize),
    Extreme(usize),
}

#[derive(Debug)]
pub(super) struct Program {
    pub(super) input_schema: SchemaRef,
    pub(super) schema: SchemaRef,
    pub(super) nodes: Vec<Node>,
    pub(super) tests: Vec<Test>,
    /// All tests as DataFusion's own.
    pub(super) predicate: Option<Arc<dyn PhysicalExpr>>,
    /// Input columns.
    pub(super) keys: Vec<usize>,
    pub(super) sums: Vec<Argument>,
    /// With whether it is the smallest rather than the largest.
    pub(super) extremes: Vec<(Argument, bool)>,
    /// Sets of nullable input columns. The first is empty: it is every row.
    pub(super) valid: Vec<Vec<usize>>,
    /// The output columns after the keys.
    pub(super) states: Vec<State>,
    /// The input columns it reads, ascending.
    pub(super) columns: Vec<usize>,
}

/// An integer type whose values a lane may hold.
pub(super) fn integer(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::Date32
            | DataType::Decimal128(..)
    )
}

/// The value of a literal of a type [`integer`] accepts.
fn constant(expr: &Arc<dyn PhysicalExpr>) -> Option<i128> {
    match expr.downcast_ref::<Literal>()?.value() {
        ScalarValue::Int8(v) => v.map(i128::from),
        ScalarValue::Int16(v) => v.map(i128::from),
        ScalarValue::Int32(v) | ScalarValue::Date32(v) => v.map(i128::from),
        ScalarValue::Int64(v) => v.map(i128::from),
        ScalarValue::Decimal128(v, ..) => *v,
        _ => None,
    }
}

fn column(expr: &Arc<dyn PhysicalExpr>) -> Option<usize> {
    expr.downcast_ref::<Column>().map(Column::index)
}

fn pow10(exponent: i32) -> Option<i64> {
    10i64.checked_pow(u32::try_from(exponent).ok()?)
}

/// `expr` with every column replaced; `None` when one has no replacement.
fn substitute(
    expr: &Arc<dyn PhysicalExpr>,
    by: &impl Fn(usize) -> Option<Arc<dyn PhysicalExpr>>,
) -> Option<Arc<dyn PhysicalExpr>> {
    let mut known = true;
    let expr = expr.clone().transform_up(|e| {
        Ok(match column(&e) {
            None => Transformed::no(e),
            Some(c) => match by(c) {
                Some(new) => Transformed::yes(new),
                None => {
                    known = false;
                    Transformed::no(e)
                }
            },
        })
    });
    expr.data().ok().filter(|_| known)
}

/// The rows of a partial aggregate: its expressions over the first plan below
/// it that is neither a filter nor a projection.
struct Region {
    input: Arc<dyn ExecutionPlan>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    args: Vec<Arc<dyn PhysicalExpr>>,
    /// Conjuncts, those of the lowest filter first.
    tests: Vec<Arc<dyn PhysicalExpr>>,
}

impl Region {
    fn new(aggregate: &AggregateExec) -> Option<Self> {
        let mut args = vec![];
        for a in aggregate.aggr_expr() {
            let [arg] = &a.expressions()[..] else {
                return None;
            };
            args.push(arg.clone());
        }
        let keys = aggregate.group_expr().expr();
        let mut region = Self {
            input: aggregate.input().clone(),
            keys: keys.iter().map(|(key, _)| key.clone()).collect(),
            args,
            tests: vec![],
        };
        for _ in 0..MAX_DEPTH {
            let plan = region.input.clone();
            if let Some(filter) = plan.downcast_ref::<FilterExec>() {
                if filter.fetch().is_some() {
                    return None;
                }
                let schema = filter.input().schema();
                region.map(|c| {
                    let c = match filter.projection() {
                        Some(p) => *p.get(c)?,
                        None => c,
                    };
                    Some(Arc::new(Column::new(schema.fields().get(c)?.name(), c)))
                })?;
                let tests = split_conjunction(filter.predicate());
                region.tests.splice(0..0, tests.into_iter().cloned());
                region.input = filter.input().clone();
            } else if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
                let exprs = projection.expr();
                region.map(|c| Some(exprs.get(c)?.expr.clone()))?;
                region.input = projection.input().clone();
            } else {
                return Some(region);
            }
        }
        None
    }

    fn map(&mut self, by: impl Fn(usize) -> Option<Arc<dyn PhysicalExpr>>) -> Option<()> {
        for expr in (self.keys.iter_mut())
            .chain(&mut self.args)
            .chain(&mut self.tests)
        {
            *expr = substitute(expr, &by)?;
        }
        Some(())
    }
}

struct Compiler<'a> {
    schema: &'a Schema,
    nodes: Vec<Node>,
    known: HashMap<Arc<dyn PhysicalExpr>, usize>,
    valid: Vec<Vec<usize>>,
}

impl Compiler<'_> {
    fn push(&mut self, node: Node) -> Option<usize> {
        if let Some(known) = self.nodes.iter().position(|n| *n == node) {
            return Some(known);
        }
        self.nodes.push(node);
        (self.nodes.len() <= MAX_NODES).then(|| self.nodes.len() - 1)
    }

    fn scaled(&mut self, of: usize, digits: i32, limit: Option<u8>) -> Option<usize> {
        let limit = limit.map_or(Some(u64::MAX), |p| 10u64.checked_pow(p.into()));
        // Values of more digits do not fit a word anyway.
        let limit = limit.unwrap_or(u64::MAX);
        let factor = pow10(digits)?;
        if factor == 1 && limit == u64::MAX {
            return Some(of);
        }
        self.push(Node::Scale { of, factor, limit })
    }

    /// The lane of `expr`; `None` when it is not supported.
    fn node(&mut self, expr: &Arc<dyn PhysicalExpr>) -> Option<usize> {
        if let Some(&known) = self.known.get(expr) {
            return Some(known);
        }
        let node = self.compile(expr)?;
        self.known.insert(expr.clone(), node);
        Some(node)
    }

    fn compile(&mut self, expr: &Arc<dyn PhysicalExpr>) -> Option<usize> {
        use DataType::{Decimal128, Int8, Int16, Int32, Int64};
        let data_type = expr.data_type(self.schema).ok()?;
        if !integer(&data_type) {
            return None;
        }
        if let Some(c) = column(expr) {
            return self.push(Node::Column(c));
        }
        if expr.is::<Literal>() {
            return self.push(Node::Constant(constant(expr)?.try_into().ok()?));
        }
        if let Some(cast) = expr.downcast_ref::<CastExpr>() {
            let from = cast.expr().data_type(self.schema).ok()?;
            let digits = match from {
                Int8 => 3,
                Int16 => 5,
                Int32 => 10,
                Int64 => 19,
                _ => 0,
            };
            return match (&from, &data_type) {
                (Int8, Int16 | Int32 | Int64) | (Int16, Int32 | Int64) | (Int32, Int64) => {
                    self.node(cast.expr())
                }
                (Int8 | Int16 | Int32 | Int64, Decimal128(p, s))
                    if *s >= 0 && digits + i32::from(*s) <= i32::from(*p) =>
                {
                    let of = self.node(cast.expr())?;
                    self.scaled(of, i32::from(*s), None)
                }
                (Decimal128(p, s), Decimal128(q, t))
                    if t >= s && i32::from(*q) - i32::from(*t) >= i32::from(*p) - i32::from(*s) =>
                {
                    let of = self.node(cast.expr())?;
                    self.scaled(of, i32::from(*t) - i32::from(*s), Some(*p))
                }
                _ => None,
            };
        }
        let checked = arithmetic_of(expr);
        let binary = checked.as_ref().or_else(|| expr.downcast_ref())?;
        let left = binary.left().data_type(self.schema).ok()?;
        let right = binary.right().data_type(self.schema).ok()?;
        // By how many digits each side is rescaled first.
        let (l, r) = match (&left, &right, &data_type, binary.op()) {
            (Int64, Int64, Int64, _) => (0, 0),
            (Int8, Int8, Int8, _) | (Int16, Int16, Int16, _) | (Int32, Int32, Int32, _) => (0, 0),
            (Decimal128(_, a), Decimal128(_, b), Decimal128(_, c), Operator::Multiply)
                if i32::from(*a) + i32::from(*b) == i32::from(*c) =>
            {
                (0, 0)
            }
            (
                Decimal128(_, a),
                Decimal128(_, b),
                Decimal128(_, c),
                Operator::Plus | Operator::Minus,
            ) if a.max(b) == c => (i32::from(*c) - i32::from(*a), i32::from(*c) - i32::from(*b)),
            _ => return None,
        };
        let (a, b) = (self.node(binary.left())?, self.node(binary.right())?);
        let (a, b) = (self.scaled(a, l, None)?, self.scaled(b, r, None)?);
        let of = match binary.op() {
            Operator::Plus => self.push(Node::Add(a, b)),
            Operator::Minus => self.push(Node::Sub(a, b)),
            Operator::Multiply => self.push(Node::Mul(a, b)),
            _ => None,
        }?;
        // Where the type ends, the expression fails or wraps. Past 64 bits a
        // lane has no value either.
        let limit = match data_type {
            Int8 => i8::MAX as u64,
            Int16 => i16::MAX as u64,
            Int32 => i32::MAX as u64,
            _ => return Some(of),
        };
        self.push(Node::Scale {
            of,
            factor: 1,
            limit,
        })
    }

    /// The set of the nullable ones among `columns`.
    fn valid(&mut self, columns: impl IntoIterator<Item = usize>) -> usize {
        let mut set: Vec<usize> = (columns.into_iter())
            .filter(|&c| self.schema.field(c).is_nullable())
            .collect();
        set.sort_unstable();
        set.dedup();
        match self.valid.iter().position(|v| *v == set) {
            Some(known) => known,
            None => {
                self.valid.push(set);
                self.valid.len() - 1
            }
        }
    }

    fn argument(&mut self, expr: &Arc<dyn PhysicalExpr>) -> Option<Argument> {
        let node = self.node(expr)?;
        Some(Argument {
            node,
            valid: self.valid(super::columns(expr)),
            expr: expr.clone(),
        })
    }
}

/// A conjunct as a test of one or two columns.
fn simple(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> Option<Test> {
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    let (left, right) = (binary.left(), binary.right());
    let data_type = left.data_type(schema).ok()?;
    if !integer(&data_type) || right.data_type(schema).ok()? != data_type {
        return None;
    }
    let (c, op, other) = match (column(left), column(right)) {
        (Some(a), Some(b)) => {
            return Some(match binary.op() {
                Operator::Eq => Test::Compared(a, Comparison::Equal, b),
                Operator::NotEq => Test::Compared(a, Comparison::Unequal, b),
                Operator::Lt => Test::Compared(a, Comparison::Less, b),
                Operator::LtEq => Test::Compared(a, Comparison::LessEqual, b),
                Operator::Gt => Test::Compared(b, Comparison::Less, a),
                Operator::GtEq => Test::Compared(b, Comparison::LessEqual, a),
                _ => return None,
            });
        }
        (Some(c), None) => (c, *binary.op(), right),
        (None, Some(c)) => (c, binary.op().swap()?, left),
        (None, None) => return None,
    };
    let value = constant(other)?;
    let (min, max) = (i128::MIN, i128::MAX);
    Some(match op {
        Operator::Eq => Test::Range(c, value, value),
        Operator::NotEq => Test::Unequal(c, value),
        // An empty range where nothing is less or more.
        Operator::Lt => match value.checked_sub(1) {
            Some(value) => Test::Range(c, min, value),
            None => Test::Range(c, max, min),
        },
        Operator::LtEq => Test::Range(c, min, value),
        Operator::Gt => match value.checked_add(1) {
            Some(value) => Test::Range(c, value, max),
            None => Test::Range(c, max, min),
        },
        Operator::GtEq => Test::Range(c, value, max),
        _ => return None,
    })
}

fn other(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> Option<Test> {
    let columns: Vec<usize> = super::columns(expr).into_iter().collect();
    let fields: Vec<Field> = (columns.iter()).map(|&c| schema.field(c).clone()).collect();
    let expr = substitute(expr, &|c| {
        let at = columns.binary_search(&c).ok()?;
        Some(Arc::new(Column::new(schema.field(c).name(), at)))
    })?;
    Some(Test::Other {
        expr,
        columns,
        schema: Arc::new(Schema::new(fields)),
    })
}

impl Program {
    /// `plan`, a partial aggregate, and what lies below it; `None` when some
    /// part is not supported.
    pub(super) fn compile(plan: &Arc<dyn ExecutionPlan>) -> Option<(Self, Arc<dyn ExecutionPlan>)> {
        let aggregate = plan.downcast_ref::<AggregateExec>()?;
        let group = aggregate.group_expr();
        if *aggregate.mode() != AggregateMode::Partial
            || *aggregate.input_order_mode() != InputOrderMode::Linear
            || !group.null_expr().is_empty()
            || group.groups().len() > 1
            || group.expr().len() > groups::MAX_KEYS
            || aggregate.limit_options().is_some()
            || !aggregate.dynamic_expressions_produced().is_empty()
            || aggregate.filter_expr().iter().any(Option::is_some)
            || aggregate.aggr_expr().is_empty()
        {
            return None;
        }
        let region = Region::new(aggregate)?;
        let input_schema = region.input.schema();
        let schema = plan.schema();
        let mut compiler = Compiler {
            schema: &input_schema,
            nodes: vec![],
            known: HashMap::new(),
            valid: vec![vec![]],
        };
        let mut keys = vec![];
        for (i, key) in region.keys.iter().enumerate() {
            let key = column(key)?;
            let data_type = input_schema.field(key).data_type();
            if !groups::supported(data_type) || schema.field(i).data_type() != data_type {
                return None;
            }
            keys.push(key);
        }
        let (mut sums, mut extremes, mut states) = (vec![], vec![], vec![]);
        for (aggregate, arg) in aggregate.aggr_expr().iter().zip(&region.args) {
            if aggregate.is_distinct()
                || !aggregate.order_bys().is_empty()
                || aggregate.ignore_nulls()
            {
                return None;
            }
            let fields = aggregate.state_fields().ok()?;
            let types: Vec<&DataType> = fields.iter().map(|f| f.data_type()).collect();
            let from = arg.data_type(&input_schema).ok()?;
            let udf = aggregate.fun().inner();
            let mut sum = |argument: Argument| {
                let same = |s: &Argument| (s.node, s.valid) == (argument.node, argument.valid);
                State::Sum(sums.iter().position(same).unwrap_or_else(|| {
                    sums.push(argument);
                    sums.len() - 1
                }))
            };
            if udf.is::<Count>() && types == [&DataType::Int64] {
                let valid = match arg.downcast_ref::<Literal>() {
                    Some(value) if !value.value().is_null() => 0,
                    Some(_) => return None,
                    None => {
                        let c = column(arg)?;
                        let data_type = input_schema.field(c).data_type();
                        // Whose NULLs are all in their validity.
                        if !groups::supported(data_type) && !data_type.is_primitive() {
                            return None;
                        }
                        compiler.valid([c])
                    }
                };
                states.push(State::Count(valid));
            } else if is_sum(udf) && integer(&from) {
                let exact = match (&from, types[..].first()?) {
                    // Whether the total fits is known at the end.
                    (DataType::Int64, DataType::Decimal128(38, 0)) => udf.is::<CheckedSum>(),
                    (DataType::Int64, DataType::Int64) => true,
                    (DataType::Decimal128(_, s), DataType::Decimal128(_, t)) => s == t,
                    _ => false,
                };
                if !exact || types.len() != 1 {
                    return None;
                }
                states.push(sum(compiler.argument(arg)?));
            } else if udf.is::<Avg>() {
                let argument = match (&from, &types[..]) {
                    (
                        DataType::Decimal128(_, s),
                        [DataType::UInt64, DataType::Decimal128(_, t)],
                    ) if s == t => compiler.argument(arg)?,
                    // Sums of integers this short are exact as floats too.
                    (DataType::Float64, [DataType::UInt64, DataType::Float64]) => {
                        let integer = arg.downcast_ref::<CastExpr>()?.expr();
                        match integer.data_type(&input_schema).ok()? {
                            DataType::Int8 | DataType::Int16 | DataType::Int32 => {
                                compiler.argument(integer)?
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                };
                states.push(State::Count(argument.valid));
                states.push(sum(argument));
            } else if (udf.is::<Min>() || udf.is::<Max>()) && integer(&from) && types == [&from] {
                states.push(State::Extreme(extremes.len()));
                extremes.push((compiler.argument(arg)?, udf.is::<Min>()));
            } else {
                return None;
            }
        }
        if schema.fields().len() != keys.len() + states.len() {
            return None;
        }
        let mut tests: Vec<Test> = vec![];
        for expr in &region.tests {
            // Tests run in any order, and on rows another one drops.
            if !safe(expr, &input_schema) {
                return None;
            }
            let test = match simple(expr, &input_schema) {
                Some(test) => test,
                None => other(expr, &input_schema)?,
            };
            if let Test::Range(c, lo, hi) = test
                && let Some(Test::Range(_, low, high)) = tests
                    .iter_mut()
                    .find(|t| matches!(t, Test::Range(d, ..) if *d == c))
            {
                *low = lo.max(*low);
                *high = hi.min(*high);
                continue;
            }
            tests.push(test);
        }
        let (nodes, valid) = (compiler.nodes, compiler.valid);
        let predicate = (!region.tests.is_empty()).then(|| conjunction(region.tests));
        let mut columns = keys.clone();
        columns.extend(nodes.iter().filter_map(|n| match n {
            Node::Column(c) => Some(*c),
            _ => None,
        }));
        columns.extend(valid.iter().flatten());
        columns.extend(predicate.iter().flat_map(super::columns));
        columns.sort_unstable();
        columns.dedup();
        Some((
            Self {
                input_schema,
                schema,
                nodes,
                tests,
                predicate,
                keys,
                sums,
                extremes,
                valid,
                states,
                columns,
            },
            region.input,
        ))
    }
}
