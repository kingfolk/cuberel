//! The least and greatest value of every few thousand rows of a snapshot.
//!
//! Rows mostly arrive in the order of some time, and other columns follow it.
//! A filter for one day, one site or one user then keeps rows of few parts of
//! the table, and the bounds of a part tell that it has none, without reading
//! it: of 10 million rows of ClickBench, those with `"CounterID" = 62` are in 6
//! of every 100 blocks.
//!
//! A column is read once for its bounds, when a query first filters by it, and
//! only when a sample of its blocks tells that the filter leaves some out. The
//! bounds are kept as long as the column is ([`super::lineage`]).
use super::{lineage, range::Interval};
use ::datafusion::{
    common::ScalarValue,
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, Literal},
        split_conjunction,
    },
    physical_plan::ExecutionPlan,
};
use arrow_schema::DataType;
use std::{ops::Range, sync::Arc};

/// Rows of a batch whose bounds are taken together; its last block has fewer.
pub(crate) const BLOCK: usize = 1 << 14;
/// Blocks that are looked at before all are, in a snapshot of more than twice
/// as many.
const SAMPLED: usize = 32;
/// The share of the blocks that a filter has to leave out.
const WORTH: f64 = 1.0 / 8.0;
/// Values of an `IN` list up to which each is looked for.
const LISTED: usize = 16;

/// What is known of the values of one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    /// Of those that are not NULL; `None`: all are.
    pub(crate) range: Option<Interval>,
    pub(crate) nulls: bool,
}

/// The blocks of a column: every batch's one after the other.
pub(crate) type Blocks = Arc<[Block]>;

/// The bounds of columns of a scan of a snapshot: each with its index and type.
#[derive(Clone, Debug)]
pub(crate) struct Bounds(Vec<(usize, DataType, Blocks)>);

impl Bounds {
    /// Of those of `columns` that have any.
    fn read(scan: &Arc<dyn ExecutionPlan>, columns: &[usize], sampled: bool) -> Self {
        let schema = scan.schema();
        let read = |&c: &usize| {
            let blocks = lineage::blocks(scan, c, sampled.then_some(SAMPLED))?;
            Some((c, schema.field(c).data_type().clone(), blocks))
        };
        Self(columns.iter().filter_map(read).collect())
    }

    /// Which of the blocks `at` may have a row for which `expr` is true;
    /// `None`: all of them.
    pub(crate) fn keep(&self, expr: &Arc<dyn PhysicalExpr>, at: Range<usize>) -> Option<Vec<bool>> {
        if let Some(both) = expr.downcast_ref::<BinaryExpr>() {
            let (left, right) = (both.left(), both.right());
            return match both.op() {
                Operator::And => match (self.keep(left, at.clone()), self.keep(right, at)) {
                    (Some(a), Some(b)) => Some(joined(a, b, |a, b| a && b)),
                    (a, b) => a.or(b),
                },
                Operator::Or => {
                    let a = self.keep(left, at.clone())?;
                    Some(joined(a, self.keep(right, at)?, |a, b| a || b))
                }
                op => self.compared(left, *op, right, at),
            };
        }
        if let Some(literal) = expr.downcast_ref::<Literal>() {
            let never = matches!(literal.value(), ScalarValue::Boolean(Some(false)));
            return never.then(|| vec![false; at.len()]);
        }
        if let Some(null) = expr.downcast_ref::<IsNullExpr>() {
            return self.tested(null.arg(), at, |block| block.nulls);
        }
        if let Some(value) = expr.downcast_ref::<IsNotNullExpr>() {
            return self.tested(value.arg(), at, |block| block.range.is_some());
        }
        let list = expr.downcast_ref::<InListExpr>().filter(|l| !l.negated())?;
        let (_, data_type, _) = self.of(list.expr())?;
        let values = (list.list().iter())
            .map(|value| payload(value.downcast_ref::<Literal>()?.value(), data_type))
            .collect::<Option<Vec<i128>>>()?;
        let (lo, hi) = (*values.iter().min()?, *values.iter().max()?);
        let any = |r: Interval| {
            r.lo <= hi
                && lo <= r.hi
                && (values.len() > LISTED || values.iter().any(|&v| r.lo <= v && v <= r.hi))
        };
        self.tested(list.expr(), at, |block| block.range.is_some_and(any))
    }

    /// The column that `expr` is.
    fn of(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<&(usize, DataType, Blocks)> {
        let index = expr.downcast_ref::<Column>()?.index();
        self.0.iter().find(|(c, ..)| *c == index)
    }

    fn tested(
        &self,
        column: &Arc<dyn PhysicalExpr>,
        at: Range<usize>,
        test: impl Fn(&Block) -> bool,
    ) -> Option<Vec<bool>> {
        let (.., blocks) = self.of(column)?;
        Some(blocks[at].iter().map(test).collect())
    }

    fn compared(
        &self,
        left: &Arc<dyn PhysicalExpr>,
        op: Operator,
        right: &Arc<dyn PhysicalExpr>,
        at: Range<usize>,
    ) -> Option<Vec<bool>> {
        let (column, op, literal) = match right.downcast_ref::<Literal>() {
            Some(literal) => (left, op, literal),
            None => (right, op.swap()?, left.downcast_ref::<Literal>()?),
        };
        let v = payload(literal.value(), &self.of(column)?.1)?;
        let test: fn(Interval, i128) -> bool = match op {
            Operator::Eq => |r, v| r.lo <= v && v <= r.hi,
            Operator::NotEq => |r, v| r.lo != v || r.hi != v,
            Operator::Lt => |r, v| r.lo < v,
            Operator::LtEq => |r, v| r.lo <= v,
            Operator::Gt => |r, v| r.hi > v,
            Operator::GtEq => |r, v| r.hi >= v,
            _ => return None,
        };
        self.tested(column, at, |b| b.range.is_some_and(|r| test(r, v)))
    }
}

fn joined(a: Vec<bool>, b: Vec<bool>, join: fn(bool, bool) -> bool) -> Vec<bool> {
    a.into_iter().zip(b).map(|(a, b)| join(a, b)).collect()
}

/// The integer that a column of `data_type` stores for `value`, a literal of
/// the same type that is not NULL.
fn payload(value: &ScalarValue, data_type: &DataType) -> Option<i128> {
    if value.data_type() != *data_type {
        return None;
    }
    Some(match *value {
        ScalarValue::Int8(v) => v?.into(),
        ScalarValue::Int16(v) => v?.into(),
        ScalarValue::Int32(v) | ScalarValue::Date32(v) => v?.into(),
        ScalarValue::Int64(v)
        | ScalarValue::TimestampSecond(v, _)
        | ScalarValue::TimestampMillisecond(v, _)
        | ScalarValue::TimestampMicrosecond(v, _)
        | ScalarValue::TimestampNanosecond(v, _) => v?.into(),
        ScalarValue::Decimal128(v, ..) => v?,
        _ => return None,
    })
}

/// The columns whose bounds [`Bounds::keep`] looks at for `expr`.
fn columns(expr: &Arc<dyn PhysicalExpr>, found: &mut Vec<usize>) {
    let column = if let Some(both) = expr.downcast_ref::<BinaryExpr>() {
        if matches!(both.op(), Operator::And | Operator::Or) {
            columns(both.left(), found);
            return columns(both.right(), found);
        }
        match both.right().is::<Literal>() {
            true => both.left(),
            false => both.right(),
        }
    } else if let Some(null) = expr.downcast_ref::<IsNullExpr>() {
        null.arg()
    } else if let Some(value) = expr.downcast_ref::<IsNotNullExpr>() {
        value.arg()
    } else if let Some(list) = expr.downcast_ref::<InListExpr>() {
        list.expr()
    } else {
        return;
    };
    if let Some(column) = column.downcast_ref::<Column>()
        && !found.contains(&column.index())
    {
        found.push(column.index());
    }
}

/// Which of the `blocks` blocks of `scan`, a snapshot in memory, may have a
/// row for which all of `filters` are true; `None`: not worth to tell apart.
pub(crate) fn kept(
    scan: &Arc<dyn ExecutionPlan>,
    filters: &[Arc<dyn PhysicalExpr>],
    blocks: usize,
) -> Option<Vec<bool>> {
    let keep = |filter: &Arc<dyn PhysicalExpr>, sampled: bool| {
        let mut found = vec![];
        columns(filter, &mut found);
        if found.is_empty() {
            return None;
        }
        let count = if sampled { SAMPLED } else { blocks };
        let keep = Bounds::read(scan, &found, sampled).keep(filter, 0..count)?;
        let left_out = keep.iter().filter(|&&keep| !keep).count();
        (left_out as f64 > count as f64 * WORTH).then_some(keep)
    };
    let all = filters.iter().flat_map(split_conjunction);
    all.filter_map(|filter| {
        if blocks > 2 * SAMPLED {
            keep(filter, true)?;
        }
        keep(filter, false)
    })
    .reduce(|a, b| joined(a, b, |a, b| a && b))
}

/// The bounds of the column `column` of `scan`, which has `blocks` blocks, if
/// its values differ more between blocks than within one.
pub(crate) fn clustered(
    scan: &Arc<dyn ExecutionPlan>,
    column: usize,
    blocks: usize,
) -> Option<(Bounds, Blocks)> {
    let read = |sampled: bool| {
        let bounds = Bounds::read(scan, &[column], sampled);
        let blocks = bounds.0.first()?.2.clone();
        let ranges = || blocks.iter().filter_map(|b| b.range);
        let all = (ranges().map(|r| r.hi).max()?).checked_sub(ranges().map(|r| r.lo).min()?)?;
        let widths: f64 = ranges().map(|r| r.hi as f64 - r.lo as f64).sum();
        (widths / ranges().count() as f64 <= all as f64 / 2.0).then_some((bounds, blocks))
    };
    if blocks > 2 * SAMPLED {
        read(true)?;
    }
    read(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::{
        datasource::memory::MemorySourceConfig,
        physical_expr::expressions::{binary, col, in_list, is_not_null, is_null, lit},
    };
    use arrow_array::{ArrayRef, Date32Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::Schema;

    /// Of 5 blocks: `a` counts to 200, a block has 40 numbers and `d` one day,
    /// of the last block all are NULL.
    fn scan() -> (Arc<dyn ExecutionPlan>, Arc<Schema>) {
        let batch = |blocks: Range<i64>| {
            let rows = blocks
                .clone()
                .flat_map(|b| (0..BLOCK as i64).map(move |i| (b, i)));
            let a: Int64Array = (rows.clone())
                .map(|(b, i)| (b < 4 && i % 2 == 0).then_some(b * 40 + i % 40))
                .collect();
            let d: Date32Array = rows.clone().map(|(b, _)| Some(b as i32)).collect();
            let s: StringArray = rows.map(|(b, _)| Some(b.to_string())).collect();
            let columns = [
                ("a", Arc::new(a) as ArrayRef, true),
                ("d", Arc::new(d) as ArrayRef, true),
                ("s", Arc::new(s) as ArrayRef, true),
            ];
            RecordBatch::try_from_iter_with_nullable(columns).unwrap()
        };
        let parts = [vec![batch(0..2)], vec![batch(2..3), batch(3..5)]];
        let schema = parts[0][0].schema();
        let scan = MemorySourceConfig::try_new_exec(&parts, schema.clone(), None).unwrap();
        (scan, schema)
    }

    #[test]
    fn blocks_that_may_have_a_row() {
        let (scan, schema) = scan();
        let a = || col("a", &schema).unwrap();
        let d = || col("d", &schema).unwrap();
        let day = |day| lit(ScalarValue::Date32(Some(day)));
        let is = |l: Arc<dyn PhysicalExpr>, op, r| binary(l, op, r, &schema).unwrap();
        let (and, or) = (Operator::And, Operator::Or);
        let some = |expr: Arc<dyn PhysicalExpr>| {
            let keep = kept(&scan, &[expr], 5)?;
            let marks = keep.iter().map(|&k| if k { 'x' } else { '.' });
            Some(marks.collect::<String>())
        };
        let list = |values: Vec<i64>, not: bool| {
            let values = values.into_iter().map(lit).collect();
            in_list(a(), values, &not, &schema).unwrap()
        };
        for (expr, expected) in [
            (is(a(), Operator::Eq, lit(78_i64)), Some(".x...")),
            // Between the values of two blocks.
            (is(a(), Operator::Eq, lit(79_i64)), Some(".....")),
            (is(a(), Operator::Lt, lit(40_i64)), Some("x....")),
            (is(a(), Operator::LtEq, lit(40_i64)), Some("xx...")),
            (is(a(), Operator::Gt, lit(118_i64)), Some("...x.")),
            (is(a(), Operator::GtEq, lit(118_i64)), Some("..xx.")),
            // The other way round.
            (is(lit(118_i64), Operator::LtEq, a()), Some("..xx.")),
            (is(d(), Operator::NotEq, day(3)), Some("xxx.x")),
            (is_null(a()).unwrap(), None),
            (is_not_null(a()).unwrap(), Some("xxxx.")),
            (list(vec![3, 90], false), Some("x.x..")),
            (list((0..50).collect(), false), Some("xx...")),
            // What bounds do not tell.
            (list(vec![3, 90], true), None),
            (is(a(), Operator::IsDistinctFrom, lit(3_i64)), None),
            (is(a(), Operator::Eq, lit(ScalarValue::Int64(None))), None),
            (is(col("s", &schema).unwrap(), Operator::Eq, lit("3")), None),
            (
                is(
                    is(a(), Operator::Plus, lit(1_i64)),
                    Operator::Eq,
                    lit(3_i64),
                ),
                None,
            ),
            (
                is(
                    is(a(), Operator::Eq, lit(3_i64)),
                    or,
                    is(d(), Operator::Eq, day(4)),
                ),
                Some("x...x"),
            ),
            (
                is(is(a(), Operator::Eq, lit(3_i64)), or, is_null(a()).unwrap()),
                None,
            ),
            (
                is(
                    is(a(), Operator::Lt, lit(80_i64)),
                    and,
                    is(d(), Operator::Gt, day(0)),
                ),
                Some(".x..."),
            ),
            (
                is(is_null(a()).unwrap(), and, is(d(), Operator::Gt, day(2))),
                Some("...xx"),
            ),
        ] {
            let text = expr.to_string();
            assert_eq!(some(expr).as_deref(), expected, "{text}");
        }
    }
}
