//! GROUP BY a value that is expensive to compute
//! (`docs/experiments/regex-groups-2026-12-31.md`).
//!
//! A regular expression takes longer than anything else a GROUP BY does with a
//! row, and columns of text have most values many times. So this rule groups by
//! the columns the expression reads first, and computes it once for each of
//! those groups:
//!
//! ```text
//! Final(Projection(f(x), Aggregate(input) GROUP BY x)) GROUP BY f(x)
//! ```
use super::*;
use ::datafusion::physical_expr::ScalarFunctionExpr;

/// Rows per value from which grouping by the values first is tried.
const ROWS_PER_VALUE: f64 = 4.0;
/// Most values to group by to replace matches or take them out once for each.
/// Rows of more values, at random places of memory, take as long to group as
/// the expression takes for them.
const REPLACED_VALUES: f64 = 32768.0;
/// The same for whether there is a match, which is several times as fast.
const MATCHED_VALUES: f64 = 4096.0;

/// `plan`, a GROUP BY of expensive expressions, over the groups of the columns
/// they read.
pub(super) fn rewrite(
    plan: &Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some((last, first)) = two_phases(plan) else {
        return Ok(None);
    };
    let mut input = first.input();
    let mut keys = first.group_expr().input_exprs();
    let schema = input.schema();
    let mut found = vec![];
    for (aggregate, filter) in first.aggr_expr().iter().zip(first.filter_expr()) {
        let Some(early) = early(aggregate, filter.as_ref(), &schema, false) else {
            return Ok(None);
        };
        found.extend(early);
    }
    while let Some(projection) = input.downcast_ref::<ProjectionExec>() {
        let exprs = projection.expr();
        let below = |key: &Arc<dyn PhysicalExpr>| through(key, exprs);
        keys = keys.iter().map(below).collect::<Result<_>>()?;
        let below = |early: &Early| early.over(|e| through(e, exprs).ok());
        let Some(early) = found.iter().map(below).collect::<Option<_>>() else {
            return Ok(None);
        };
        found = early;
        input = projection.input();
    }
    let most = keys.iter().map(worth).fold(0.0, f64::max);
    if most == 0.0 || !keys.iter().all(dictionary::deterministic) {
        return Ok(None);
    }
    let read: BTreeSet<usize> = keys.iter().flat_map(dictionary::columns).collect();
    let read: Vec<usize> = read.into_iter().collect();
    let schema = input.schema();
    if !read.iter().all(|&c| exact(schema.field(c).data_type())) {
        return Ok(None);
    }
    let Some(rows) = estimate::rows(input).filter(|&rows| rows >= min_rows as f64) else {
        return Ok(None);
    };
    // Last, as it reads the tables.
    let columns: Vec<_> = read.iter().map(|&c| column(&schema, c)).collect();
    let most = most.min((rows / ROWS_PER_VALUE).floor());
    if read.is_empty() || up_to(input, &columns, most) != Some(true) {
        return Ok(None);
    }
    let named = (columns.into_iter().zip(&read))
        .map(|(column, &c)| (column, schema.field(c).name().clone()))
        .collect();
    let grouped = grouped(*last.mode(), named, &found, input)?;

    // What the partial phase had: the expressions and the states.
    let (states, have) = (first.schema(), grouped.schema());
    let of_group = places(schema.fields().len(), &read);
    let Some(mut exprs) = (keys.iter())
        .map(|key| remap(key, &of_group, &have))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    if states.fields().len() != keys.len() + found.len() {
        return Ok(None);
    }
    for at in 0..found.len() {
        let from = read.len() + at;
        let to = states.field(keys.len() + at).data_type();
        let Some(expr) = state(column(&have, from), have.field(from).data_type(), to)? else {
            return Ok(None);
        };
        exprs.push(expr);
    }
    let exprs: Vec<_> = (exprs.into_iter().zip(states.fields()))
        .map(|(expr, field)| ProjectionExpr {
            expr,
            alias: field.name().clone(),
        })
        .collect();
    let partial = ProjectionExec::try_new(exprs, grouped)?;
    let new = with_children(plan.clone(), vec![Arc::new(partial)])?;
    Ok((new.schema() == plan.schema()).then_some(new))
}

/// Whether values of this type that a GROUP BY takes as equal are the same to
/// every expression. The two zeros of a float are not: their strings differ.
fn exact(data_type: &DataType) -> bool {
    match data_type {
        DataType::Dictionary(_, values) => exact(values),
        other => !other.is_floating() && !other.is_nested(),
    }
}

/// The most values for which computing `expr` once for each is worth grouping
/// by them: none without a regular expression.
fn worth(expr: &Arc<dyn PhysicalExpr>) -> f64 {
    let own = if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() {
        match function.name() {
            "regexp_like" => MATCHED_VALUES,
            name if name.starts_with("regexp_") => REPLACED_VALUES,
            _ => 0.0,
        }
    } else {
        match expr.downcast_ref::<BinaryExpr>().map(|e| *e.op()) {
            Some(
                Operator::RegexMatch
                | Operator::RegexIMatch
                | Operator::RegexNotMatch
                | Operator::RegexNotIMatch,
            ) => MATCHED_VALUES,
            _ => 0.0,
        }
    };
    (expr.children().into_iter()).map(worth).fold(own, f64::max)
}
