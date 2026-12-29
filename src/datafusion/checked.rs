//! Integer arithmetic that fails instead of wrapping.
//!
//! DataFusion 56.1 wraps `+`, `-`, `*`, unary `-` and `sum` of integers, and
//! has no option for anything else. Two hooks replace them:
//!
//! - [`Planner`] runs before physical planning. It turns integer arithmetic
//!   into [`Arithmetic`] and [`Negation`], and `sum` of 64-bit integers into
//!   [`CheckedSum`]. Everything planned later evaluates these, also an
//!   operator that knows nothing of them.
//! - [`Simplify`] wraps the logical rule that folds constants, which would
//!   otherwise compute `9223372036854775807 + 1` with the wrapping operator.
//!   While the rule runs, arithmetic that could become constant is an
//!   [`Arithmetic`]; folding one that overflows fails, and DataFusion leaves
//!   an expression it cannot fold in the plan. So a branch of a `CASE` that
//!   is never taken does not fail the query.
//!
//! `sum` adds exactly and checks the total at the end, so whether it fails
//! does not depend on the order of the rows or on where the partial sums were
//! made.
use super::fixes::rewrite_rule;
use ::datafusion::{
    arrow::{
        array::PrimitiveArray,
        compute::kernels::numeric::{add, mul, neg, sub},
        datatypes::{
            ArrowPrimitiveType, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
            UInt32Type, UInt64Type,
        },
        error::ArrowError,
    },
    catalog::Session,
    common::{
        DFSchema, DFSchemaRef, Result, ScalarValue, internal_err,
        tree_node::{Transformed, TreeNode},
    },
    execution::{SessionStateBuilder, context::QueryPlanner},
    functions_aggregate::sum::{Sum, sum_udaf},
    logical_expr::{
        AggregateUDFImpl, BinaryExpr, ColumnarValue, Expr, ExprSchemable, LogicalPlan, Operator,
        ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
        expr::{ScalarFunction, WindowFunctionDefinition},
        interval_arithmetic::Interval,
        simplify::{ExprSimplifyResult, SimplifyContext},
        sort_properties::{ExprProperties, SortProperties},
        utils::merge_schema,
    },
    optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule},
    physical_expr::{PhysicalExpr, ScalarFunctionExpr},
    physical_expr_common::datum::apply,
    physical_plan::ExecutionPlan,
    physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner},
};
use arrow_array::{Array, ArrayRef, cast::AsArray};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, FieldRef};
use std::sync::{Arc, LazyLock};

mod sum;
pub(super) use sum::{CheckedSum, out_of_range};

/// Whether `udf` adds up its argument, checked or not.
pub(super) fn is_sum(udf: &Arc<dyn AggregateUDFImpl>) -> bool {
    udf.is::<Sum>() || udf.is::<CheckedSum>()
}

/// Make the session's integer arithmetic checked.
pub(super) fn install(mut builder: SessionStateBuilder) -> SessionStateBuilder {
    let inner = builder.query_planner().take();
    rewrite_rule(builder, "simplify_expressions", |inner| {
        Arc::new(Simplify { inner })
    })
    .with_query_planner(Arc::new(Planner { inner }))
}

/// An integer type's arithmetic, with overflow collected in a word that is
/// tested once per batch: loops without an exit vectorize.
trait Word: Copy {
    const ZERO: Self;
    fn plus(self, other: Self, bad: &mut Self) -> Self;
    fn minus(self, other: Self, bad: &mut Self) -> Self;
    fn times(self, other: Self, bad: &mut Self) -> Self;
    fn overflowed(bad: Self) -> bool;
}

macro_rules! signed {
    ($($t:ty, $times:expr;)*) => {$(
        impl Word for $t {
            const ZERO: Self = 0;
            // The result's sign differs from what both operands imply.
            #[inline(always)]
            fn plus(self, other: Self, bad: &mut Self) -> Self {
                let r = self.wrapping_add(other);
                *bad |= (self ^ r) & (other ^ r);
                r
            }
            #[inline(always)]
            fn minus(self, other: Self, bad: &mut Self) -> Self {
                let r = self.wrapping_sub(other);
                *bad |= (self ^ other) & (self ^ r);
                r
            }
            #[inline(always)]
            fn times(self, other: Self, bad: &mut Self) -> Self {
                let (r, over): (Self, bool) = $times(self, other);
                *bad |= if over { Self::MIN } else { 0 };
                r
            }
            #[inline(always)]
            fn overflowed(bad: Self) -> bool {
                bad < 0
            }
        }
    )*};
}
macro_rules! unsigned {
    ($($t:ty, $times:expr;)*) => {$(
        impl Word for $t {
            const ZERO: Self = 0;
            #[inline(always)]
            fn plus(self, other: Self, bad: &mut Self) -> Self {
                let r = self.wrapping_add(other);
                *bad |= Self::from(r < self);
                r
            }
            #[inline(always)]
            fn minus(self, other: Self, bad: &mut Self) -> Self {
                *bad |= Self::from(self < other);
                self.wrapping_sub(other)
            }
            #[inline(always)]
            fn times(self, other: Self, bad: &mut Self) -> Self {
                let (r, over): (Self, bool) = $times(self, other);
                *bad |= Self::from(over);
                r
            }
            #[inline(always)]
            fn overflowed(bad: Self) -> bool {
                bad != 0
            }
        }
    )*};
}
/// A product through a type twice as wide, which vectorizes.
macro_rules! widened {
    ($t:ty, $wide:ty) => {
        |a: $t, b: $t| {
            let wide = <$wide>::from(a) * <$wide>::from(b);
            (wide as $t, <$wide>::from(wide as $t) != wide)
        }
    };
}
signed! {
    i8, widened!(i8, i16);
    i16, widened!(i16, i32);
    i32, widened!(i32, i64);
    i64, i64::overflowing_mul;
}
unsigned! {
    u8, widened!(u8, u16);
    u16, widened!(u16, u32);
    u32, widened!(u32, u64);
    u64, u64::overflowing_mul;
}

/// One operand over the rows of a batch.
enum Side<'a, T: ArrowPrimitiveType> {
    Rows(&'a PrimitiveArray<T>),
    One(T::Native),
}

fn side<T: ArrowPrimitiveType>(value: &ColumnarValue) -> Result<Option<Side<'_, T>>> {
    Ok(match value {
        ColumnarValue::Array(array) => array.as_primitive_opt::<T>().map(Side::Rows),
        ColumnarValue::Scalar(scalar) => {
            let one = scalar.to_array()?;
            one.as_primitive_opt::<T>()
                .filter(|one| one.is_valid(0))
                .map(|one| Side::One(one.value(0)))
        }
    })
}

/// `f` of every row and whether any overflowed, NULL rows included.
#[inline(always)]
fn each<N: Word>(rows: impl Iterator<Item = (N, N)>, f: impl Fn(N, N, &mut N) -> N) -> (Vec<N>, N) {
    let mut bad = N::ZERO;
    let values = rows.map(|(a, b)| f(a, b, &mut bad)).collect();
    (values, bad)
}

/// The result where no row overflows; `None` leaves it to Arrow.
fn fast<T>(op: Operator, left: &ColumnarValue, right: &ColumnarValue) -> Result<Option<ArrayRef>>
where
    T: ArrowPrimitiveType<Native: Word>,
{
    let (Some(left), Some(right)) = (side::<T>(left)?, side::<T>(right)?) else {
        return Ok(None);
    };
    #[inline(always)]
    fn run<T: ArrowPrimitiveType<Native: Word>>(
        left: &Side<T>,
        right: &Side<T>,
        f: impl Fn(T::Native, T::Native, &mut T::Native) -> T::Native,
    ) -> Option<(Vec<T::Native>, T::Native)> {
        Some(match (left, right) {
            (Side::Rows(a), Side::Rows(b)) => {
                let rows = a.values().iter().copied().zip(b.values().iter().copied());
                each(rows, f)
            }
            (Side::Rows(a), Side::One(b)) => each(a.values().iter().map(|&a| (a, *b)), f),
            (Side::One(a), Side::Rows(b)) => each(b.values().iter().map(|&b| (*a, b)), f),
            (Side::One(_), Side::One(_)) => return None,
        })
    }
    let done = match op {
        Operator::Plus => run(&left, &right, |a, b, bad| a.plus(b, bad)),
        Operator::Minus => run(&left, &right, |a, b, bad| a.minus(b, bad)),
        _ => run(&left, &right, |a, b, bad| a.times(b, bad)),
    };
    let Some((values, bad)) = done else {
        return Ok(None);
    };
    if T::Native::overflowed(bad) {
        // Perhaps only the value below a NULL.
        return Ok(None);
    }
    let nulls = |side: &Side<T>| match side {
        Side::Rows(array) => array.nulls().cloned(),
        Side::One(_) => None,
    };
    let nulls = NullBuffer::union(nulls(&left).as_ref(), nulls(&right).as_ref());
    Ok(Some(Arc::new(PrimitiveArray::<T>::new(
        values.into(),
        nulls,
    ))))
}

/// `left op right`, both of one integer type.
fn arithmetic(op: Operator, left: &ColumnarValue, right: &ColumnarValue) -> Result<ColumnarValue> {
    let done = match left.data_type() {
        DataType::Int8 => fast::<Int8Type>(op, left, right)?,
        DataType::Int16 => fast::<Int16Type>(op, left, right)?,
        DataType::Int32 => fast::<Int32Type>(op, left, right)?,
        DataType::Int64 => fast::<Int64Type>(op, left, right)?,
        DataType::UInt8 => fast::<UInt8Type>(op, left, right)?,
        DataType::UInt16 => fast::<UInt16Type>(op, left, right)?,
        DataType::UInt32 => fast::<UInt32Type>(op, left, right)?,
        DataType::UInt64 => fast::<UInt64Type>(op, left, right)?,
        other => return internal_err!("checked arithmetic on {other}"),
    };
    match done {
        Some(array) => Ok(ColumnarValue::Array(array)),
        // Names the operands of the first overflow.
        None => match op {
            Operator::Plus => apply(left, right, add),
            Operator::Minus => apply(left, right, sub),
            _ => apply(left, right, mul),
        },
    }
}

fn negated<T>(array: &dyn Array) -> Option<ArrayRef>
where
    T: ArrowPrimitiveType<Native: Word>,
{
    let array = array.as_primitive::<T>();
    let rows = array.values().iter().map(|&v| (T::Native::ZERO, v));
    let (values, bad) = each(rows, |zero, v, bad| zero.minus(v, bad));
    (!T::Native::overflowed(bad)).then(|| {
        Arc::new(PrimitiveArray::<T>::new(
            values.into(),
            array.nulls().cloned(),
        )) as _
    })
}

fn checked_operator(op: Operator) -> bool {
    matches!(op, Operator::Plus | Operator::Minus | Operator::Multiply)
}

/// `expr` as DataFusion's checked operator, if it is [`Arithmetic`].
pub(super) fn arithmetic_of(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<::datafusion::physical_expr::expressions::BinaryExpr> {
    let function = expr.downcast_ref::<ScalarFunctionExpr>()?;
    let op = function.fun().inner().downcast_ref::<Arithmetic>()?.op;
    let [left, right] = function.args() else {
        return None;
    };
    Some(
        ::datafusion::physical_expr::expressions::BinaryExpr::new(left.clone(), op, right.clone())
            .with_fail_on_overflow(true),
    )
}

/// `+`, `-` or `*` of two integers of one type.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct Arithmetic {
    op: Operator,
    signature: Signature,
}

impl Arithmetic {
    fn new(op: Operator) -> Self {
        Self {
            op,
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
    fn udf(op: Operator) -> Arc<ScalarUDF> {
        static ALL: LazyLock<[Arc<ScalarUDF>; 3]> = LazyLock::new(|| {
            [Operator::Plus, Operator::Minus, Operator::Multiply]
                .map(|op| Arc::new(ScalarUDF::new_from_impl(Arithmetic::new(op))))
        });
        match op {
            Operator::Plus => ALL[0].clone(),
            Operator::Minus => ALL[1].clone(),
            _ => ALL[2].clone(),
        }
    }
}

fn is_literal(expr: &Expr, value: i128) -> bool {
    let Expr::Literal(literal, _) = expr else {
        return false;
    };
    match literal {
        ScalarValue::Int8(Some(v)) => i128::from(*v) == value,
        ScalarValue::Int16(Some(v)) => i128::from(*v) == value,
        ScalarValue::Int32(Some(v)) => i128::from(*v) == value,
        ScalarValue::Int64(Some(v)) => i128::from(*v) == value,
        ScalarValue::UInt8(Some(v)) => i128::from(*v) == value,
        ScalarValue::UInt16(Some(v)) => i128::from(*v) == value,
        ScalarValue::UInt32(Some(v)) => i128::from(*v) == value,
        ScalarValue::UInt64(Some(v)) => i128::from(*v) == value,
        _ => false,
    }
}

impl ScalarUDFImpl for Arithmetic {
    fn name(&self) -> &str {
        match self.op {
            Operator::Plus => "checked_add",
            Operator::Minus => "checked_sub",
            _ => "checked_mul",
        }
    }
    // As the operator, so that columns keep their names.
    fn schema_name(&self, args: &[Expr]) -> Result<String> {
        let (left, right) = (args[0].schema_name(), args[1].schema_name());
        Ok(format!("{left} {} {right}", self.op))
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, args: &[DataType]) -> Result<DataType> {
        Ok(args[0].clone())
    }
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let nullable = args.arg_fields.iter().any(|f| f.is_nullable());
        let data_type = args.arg_fields[0].data_type().clone();
        Ok(Arc::new(arrow_schema::Field::new(
            self.name(),
            data_type,
            nullable,
        )))
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        arithmetic(self.op, &args.args[0], &args.args[1])
    }
    /// What DataFusion does to the operators, which are hidden from it here.
    fn simplify(&self, mut args: Vec<Expr>, _: &SimplifyContext) -> Result<ExprSimplifyResult> {
        let neutral = if self.op == Operator::Multiply { 1 } else { 0 };
        if is_literal(&args[1], neutral) {
            return Ok(ExprSimplifyResult::Simplified(args.swap_remove(0)));
        }
        if self.op != Operator::Minus && is_literal(&args[0], neutral) {
            return Ok(ExprSimplifyResult::Simplified(args.swap_remove(1)));
        }
        Ok(ExprSimplifyResult::Original(args))
    }
    fn evaluate_bounds(&self, inputs: &[&Interval]) -> Result<Interval> {
        ::datafusion::logical_expr::interval_arithmetic::apply_operator(
            &self.op, inputs[0], inputs[1],
        )
    }
    // Overflow ends the query, so order survives, as in DataFusion's checked
    // operators.
    fn output_ordering(&self, inputs: &[ExprProperties]) -> Result<SortProperties> {
        let (left, right) = (&inputs[0].sort_properties, &inputs[1].sort_properties);
        Ok(match self.op {
            Operator::Plus => left.add(right),
            Operator::Minus => left.sub(right),
            _ if [left, right]
                .iter()
                .all(|s| **s == SortProperties::Singleton) =>
            {
                SortProperties::Singleton
            }
            _ => SortProperties::Unordered,
        })
    }
}

/// Unary `-` of a signed integer.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct Negation {
    signature: Signature,
}

impl Negation {
    fn udf() -> Arc<ScalarUDF> {
        static ONE: LazyLock<Arc<ScalarUDF>> = LazyLock::new(|| {
            Arc::new(ScalarUDF::new_from_impl(Negation {
                signature: Signature::any(1, Volatility::Immutable),
            }))
        });
        ONE.clone()
    }
}

impl ScalarUDFImpl for Negation {
    fn name(&self) -> &str {
        "checked_neg"
    }
    fn schema_name(&self, args: &[Expr]) -> Result<String> {
        Ok(format!("(- {})", args[0].schema_name()))
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, args: &[DataType]) -> Result<DataType> {
        Ok(args[0].clone())
    }
    // DataFusion's keeps the field of its argument.
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(args.arg_fields[0].clone())
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let array = match &args.args[0] {
            ColumnarValue::Array(array) => array,
            ColumnarValue::Scalar(value) => {
                let negated = neg(&value.to_array()?)?;
                return Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                    &negated, 0,
                )?));
            }
        };
        let done = match array.data_type() {
            DataType::Int8 => negated::<Int8Type>(array),
            DataType::Int16 => negated::<Int16Type>(array),
            DataType::Int32 => negated::<Int32Type>(array),
            DataType::Int64 => negated::<Int64Type>(array),
            other => return internal_err!("checked negation of {other}"),
        };
        Ok(ColumnarValue::Array(match done {
            Some(array) => array,
            None => neg(array)?,
        }))
    }
    fn evaluate_bounds(&self, inputs: &[&Interval]) -> Result<Interval> {
        inputs[0].arithmetic_negate()
    }
    fn output_ordering(&self, inputs: &[ExprProperties]) -> Result<SortProperties> {
        Ok(-inputs[0].sort_properties)
    }
}

/// `expr`'s type, if it is an integer. Follows operands itself: asking
/// DataFusion at every level of a long sum would take quadratic time and
/// build the name of every part.
fn integer(mut expr: &Expr, schema: &DFSchema) -> Option<DataType> {
    loop {
        match expr {
            Expr::Alias(alias) => expr = &alias.expr,
            Expr::Negative(arg) => expr = arg,
            Expr::ScalarFunction(f)
                if f.func.inner().is::<Arithmetic>() || f.func.inner().is::<Negation>() =>
            {
                expr = &f.args[0];
            }
            _ => return expr.get_type(schema).ok().filter(DataType::is_integer),
        }
    }
}

/// Whether simplifying can never make `expr` a constant.
fn settled(mut expr: &Expr) -> bool {
    loop {
        match expr {
            Expr::Column(_) | Expr::OuterReferenceColumn(..) => return true,
            Expr::Alias(alias) => expr = &alias.expr,
            Expr::Cast(cast) => expr = &cast.expr,
            Expr::TryCast(cast) => expr = &cast.expr,
            _ => return false,
        }
    }
}

/// Integer arithmetic in `expr` as checked functions; with `folding`, only
/// what may become a constant.
fn check(expr: Expr, schema: &DFSchema, folding: bool) -> Result<Transformed<Expr>> {
    expr.transform_up(|expr| {
        Ok(match expr {
            Expr::BinaryExpr(BinaryExpr { left, op, right })
                if checked_operator(op)
                    && !(folding && (settled(&left) || settled(&right)))
                    && integer(&left, schema)
                        .is_some_and(|t| integer(&right, schema) == Some(t)) =>
            {
                Transformed::yes(Expr::ScalarFunction(ScalarFunction::new_udf(
                    Arithmetic::udf(op),
                    vec![*left, *right],
                )))
            }
            Expr::Negative(arg)
                if !(folding && settled(&arg))
                    && integer(&arg, schema).is_some_and(|t| t.is_signed_integer()) =>
            {
                Transformed::yes(Expr::ScalarFunction(ScalarFunction::new_udf(
                    Negation::udf(),
                    vec![*arg],
                )))
            }
            Expr::AggregateFunction(mut f)
                if !folding && wraps(&f.func, &f.params.args, schema) =>
            {
                f.func = sum::udaf();
                Transformed::yes(Expr::AggregateFunction(f))
            }
            Expr::WindowFunction(mut f) if !folding => {
                let sum = matches!(&f.fun, WindowFunctionDefinition::AggregateUDF(fun)
                    if wraps(fun, &f.params.args, schema));
                if sum {
                    f.fun = WindowFunctionDefinition::AggregateUDF(sum::udaf());
                }
                Transformed::new_transformed(Expr::WindowFunction(f), sum)
            }
            other => Transformed::no(other),
        })
    })
}

/// Whether `expr` has arithmetic that is checked when its plan is made.
#[cfg(feature = "parquet")]
pub(super) fn has_arithmetic(expr: &Expr, schema: &DFSchema) -> Result<bool> {
    Ok(check(expr.clone(), schema, false)?.transformed)
}

/// Whether `func` is DataFusion's `sum` over 64-bit integers.
fn wraps(
    func: &::datafusion::logical_expr::AggregateUDF,
    args: &[Expr],
    schema: &DFSchema,
) -> bool {
    func.inner().is::<Sum>()
        && args
            .first()
            .and_then(|arg| integer(arg, schema))
            .is_some_and(|t| matches!(t, DataType::Int64 | DataType::UInt64))
}

/// Checked functions as operators again. One of constants alone overflowed,
/// or it would have been folded: it stays, to fail if it is evaluated.
fn uncheck(expr: Expr) -> Result<Transformed<Expr>> {
    expr.transform_up(|expr| {
        let Expr::ScalarFunction(ScalarFunction { func, mut args }) = expr else {
            return Ok(Transformed::no(expr));
        };
        let constant = args.iter().all(|arg| matches!(arg, Expr::Literal(..)));
        let op = func.inner().downcast_ref::<Arithmetic>().map(|a| a.op);
        Ok(match op {
            Some(op) if !constant => {
                let right = args.swap_remove(1);
                let left = args.swap_remove(0);
                Transformed::yes(Expr::BinaryExpr(BinaryExpr::new(
                    Box::new(left),
                    op,
                    Box::new(right),
                )))
            }
            None if !constant && func.inner().is::<Negation>() => {
                Transformed::yes(Expr::Negative(Box::new(args.swap_remove(0))))
            }
            _ => Transformed::no(Expr::ScalarFunction(ScalarFunction { func, args })),
        })
    })
}

/// The columns `plan`'s expressions read.
fn input_schema(plan: &LogicalPlan) -> Result<DFSchemaRef> {
    if let LogicalPlan::TableScan(scan) = plan {
        // Filters may read columns the scan does not return.
        return Ok(Arc::new(DFSchema::try_from_qualified_schema(
            scan.table_name.clone(),
            &scan.source.schema(),
        )?));
    }
    let inputs = plan.inputs();
    Ok(match &inputs[..] {
        [] => Arc::new(DFSchema::empty()),
        [input] => input.schema().clone(),
        _ => Arc::new(merge_schema(&inputs)),
    })
}

/// DataFusion's rule, with the arithmetic it may fold checked.
#[derive(Debug)]
struct Simplify {
    inner: Arc<dyn OptimizerRule + Send + Sync>,
}

impl OptimizerRule for Simplify {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn apply_order(&self) -> Option<ApplyOrder> {
        self.inner.apply_order()
    }
    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        // Most nodes have none.
        let mut foldable = false;
        plan.apply_expressions(|expr| {
            foldable |= expr.exists(|expr| {
                Ok(match expr {
                    Expr::BinaryExpr(b) => {
                        checked_operator(b.op) && !settled(&b.left) && !settled(&b.right)
                    }
                    Expr::Negative(arg) => !settled(arg),
                    _ => false,
                })
            })?;
            Ok(::datafusion::common::tree_node::TreeNodeRecursion::Continue)
        })?;
        if !foldable {
            return self.inner.rewrite(plan, config);
        }
        let schema = input_schema(&plan)?;
        let hidden = plan.map_expressions(|expr| check(expr, &schema, true))?;
        self.inner
            .rewrite(hidden.data, config)?
            .map_data(|plan| Ok(plan.map_expressions(uncheck)?.data))
    }
}

/// Plans queries with checked integer arithmetic.
#[derive(Debug)]
struct Planner {
    inner: Option<Arc<dyn QueryPlanner + Send + Sync>>,
}

#[async_trait::async_trait]
impl QueryPlanner for Planner {
    async fn create_physical_plan(
        &self,
        logical: &LogicalPlan,
        session: &dyn Session,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let logical = checked(logical)?;
        match &self.inner {
            Some(planner) => planner.create_physical_plan(&logical, session).await,
            None => {
                DefaultPhysicalPlanner::default()
                    .create_physical_plan(&logical, session)
                    .await
            }
        }
    }
}

/// `plan` with all its integer arithmetic checked.
fn checked(plan: &LogicalPlan) -> Result<LogicalPlan> {
    let plan = plan.clone().transform_up_with_subqueries(|plan| {
        let schema = input_schema(&plan)?;
        // The planner names these columns by how their expressions print,
        // which a function cannot change for an ORDER BY inside of one.
        let named = matches!(plan, LogicalPlan::Window(_) | LogicalPlan::Aggregate(_));
        plan.map_expressions(|expr| {
            let name = named.then(|| expr.schema_name().to_string());
            let checked = check(expr, &schema, false)?;
            Ok(match name {
                Some(name)
                    if checked.transformed
                        && !matches!(checked.data, Expr::GroupingSet(_))
                        && checked.data.schema_name().to_string() != name =>
                {
                    Transformed::yes(checked.data.alias(name))
                }
                _ => checked,
            })
        })
    })?;
    Ok(plan.data)
}

/// The error for a value of `data_type` that does not exist.
pub(super) fn overflow(what: impl std::fmt::Display) -> ::datafusion::error::DataFusionError {
    ArrowError::ArithmeticOverflow(what.to_string()).into()
}
