//! Exact semijoin domains from small immutable memory relations.
use super::lineage::{Origin, join_origins};
use ::datafusion::{
    common::{
        JoinType, NullEquality, Result, ScalarValue,
        tree_node::{Transformed, TreeNode},
    },
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, Column, InListExpr, Literal},
    },
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions,
        coalesce_partitions::CoalescePartitionsExec, filter::FilterExec, joins::HashJoinExec,
        projection::ProjectionExec, repartition::RepartitionExec,
    },
};
use arrow_array::{Array, RecordBatch};
use std::sync::Arc;
const MAX_ROWS: usize = 4096;
fn pure(e: &Arc<dyn PhysicalExpr>) -> bool {
    if e.is::<Column>() || e.is::<Literal>() {
        return true;
    }
    e.downcast_ref::<BinaryExpr>().is_some_and(|b| {
        matches!(
            b.op(),
            Operator::Eq
                | Operator::NotEq
                | Operator::Lt
                | Operator::LtEq
                | Operator::Gt
                | Operator::GtEq
                | Operator::And
                | Operator::Or
        ) && pure(b.left())
            && pure(b.right())
    })
}
fn small(p: &Arc<dyn ExecutionPlan>) -> Option<Vec<RecordBatch>> {
    if p.fetch().is_some() {
        return None;
    }
    if let Some(s) = p.downcast_ref::<DataSourceExec>() {
        let m = s.data_source().downcast_ref::<MemorySourceConfig>()?;
        let rows = m
            .partitions()
            .iter()
            .flatten()
            .try_fold(0usize, |s, b| s.checked_add(b.num_rows()))?;
        if rows > MAX_ROWS {
            return None;
        }
        return m
            .partitions()
            .iter()
            .flatten()
            .map(|b| match m.projection() {
                Some(cols) => b.project(cols).ok(),
                None => Some(b.clone()),
            })
            .collect();
    }
    if let Some(f) = p.downcast_ref::<FilterExec>() {
        if !pure(f.predicate()) {
            return None;
        }
        return small(f.input())?
            .into_iter()
            .map(|b| {
                let mask = f
                    .predicate()
                    .evaluate(&b)
                    .ok()?
                    .into_array(b.num_rows())
                    .ok()?;
                let mask = mask.as_any().downcast_ref::<arrow_array::BooleanArray>()?;
                ::datafusion::arrow::compute::filter_record_batch(&b, mask).ok()
            })
            .collect();
    }
    if let Some(p) = p.downcast_ref::<ProjectionExec>() {
        let cols = p
            .expr()
            .iter()
            .map(|e| e.expr.downcast_ref::<Column>().map(Column::index))
            .collect::<Option<Vec<_>>>()?;
        return small(p.input())?
            .iter()
            .map(|b| b.project(&cols).ok())
            .collect();
    }
    if p.is::<CoalescePartitionsExec>() || p.is::<RepartitionExec>() {
        return small(p.children()[0]);
    }
    None
}
fn domain(
    p: &Arc<dyn ExecutionPlan>,
    key: &Arc<dyn PhysicalExpr>,
) -> Option<Vec<Arc<dyn PhysicalExpr>>> {
    let c = key.downcast_ref::<Column>()?.index();
    let batches = small(p)?;
    let mut values = Vec::new();
    for b in batches {
        for i in 0..b.num_rows() {
            let a = b.column(c);
            if a.is_null(i) {
                continue;
            }
            let v = ScalarValue::try_from_array(a, i).ok()?;
            if !matches!(v, ScalarValue::Int32(_) | ScalarValue::Int64(_)) {
                return None;
            }
            if !values.contains(&v) {
                values.push(v);
            }
            if values.len() > 256 {
                return None;
            }
        }
    }
    Some(
        values
            .into_iter()
            .map(|v| Arc::new(Literal::new(v)) as Arc<dyn PhysicalExpr>)
            .collect(),
    )
}
fn push(
    p: Arc<dyn ExecutionPlan>,
    c: usize,
    values: &[Arc<dyn PhysicalExpr>],
    depth: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    if depth > 64 {
        return Ok(p);
    }
    if let Some(j) = p.downcast_ref::<HashJoinExec>() {
        if !safe_join(j) {
            return Ok(p);
        }
        let (side, k) = match join_origins(j)[c] {
            Origin::Left(k) => (0, k),
            Origin::Right(k) => (1, k),
            _ => return Ok(p),
        };
        let mut children: Vec<_> = p.children().into_iter().cloned().collect();
        children[side] = push(children[side].clone(), k, values, depth + 1)?;
        // Equivalent join keys carry the same exact domain to the other side.
        for (l, r) in j.on() {
            let (a, b) = if side == 0 { (l, r) } else { (r, l) };
            if a.downcast_ref::<Column>().is_some_and(|a| a.index() == k)
                && let Some(b) = b.downcast_ref::<Column>()
            {
                children[1 - side] =
                    push(children[1 - side].clone(), b.index(), values, depth + 1)?;
            }
        }
        return p.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        );
    }
    if let Some(proj) = p.downcast_ref::<ProjectionExec>() {
        if !proj.expr().iter().all(|e| e.expr.is::<Column>()) {
            return Ok(p);
        }
        let Some(col) = proj.expr()[c].expr.downcast_ref::<Column>() else {
            return Ok(p);
        };
        let child = push(proj.input().clone(), col.index(), values, depth + 1)?;
        return p.replace_children(
            vec![child],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        );
    }
    if let Some(f) = p.downcast_ref::<FilterExec>()
        && !pure(f.predicate())
    {
        return Ok(p);
    }
    if let Some(r) = p.downcast_ref::<RepartitionExec>()
        && let ::datafusion::physical_plan::Partitioning::Hash(keys, _) = r.partitioning()
        && !keys.iter().all(|e| e.is::<Column>())
    {
        return Ok(p);
    }
    if p.is::<CoalescePartitionsExec>() || p.is::<RepartitionExec>() || p.is::<FilterExec>() {
        let child = push(p.children()[0].clone(), c, values, depth + 1)?;
        return p.replace_children(
            vec![child],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        );
    }
    if !p.is::<DataSourceExec>() || p.fetch().is_some() {
        return Ok(p);
    }
    let expr = Arc::new(InListExpr::try_new(
        Arc::new(Column::new(p.schema().field(c).name(), c)),
        values.to_vec(),
        false,
        &p.schema(),
    )?);
    Ok(Arc::new(FilterExec::try_new(expr, p)?))
}
fn safe_join(j: &HashJoinExec) -> bool {
    *j.join_type() == JoinType::Inner
        && j.null_equality() == NullEquality::NullEqualsNothing
        && j.on()
            .iter()
            .all(|(l, r)| l.is::<Column>() && r.is::<Column>())
        && j.filter().is_none_or(|f| pure(f.expression()))
}

/// Only inner joins can transmit a domain without preserving unmatched rows.
pub(super) fn rewrite(p: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(p.transform_up(|p| {
        let Some(j) = p.downcast_ref::<HashJoinExec>() else {
            return Ok(Transformed::no(p));
        };
        if !safe_join(j) {
            return Ok(Transformed::no(p));
        }
        let mut children = vec![j.left().clone(), j.right().clone()];
        let mut changed = false;
        for (l, r) in j.on() {
            for (a, b, side) in [(j.left(), r, 1usize), (j.right(), l, 0usize)] {
                let source_key = if side == 1 { l } else { r };
                let Some(c) = b.downcast_ref::<Column>() else {
                    continue;
                };
                // A domain crossing another join can eliminate earlier materialization.
                let target = children[side].clone();
                if !contains_join(&target) {
                    continue;
                }
                if let Some(values) = domain(a, source_key) {
                    children[side] = push(target, c.index(), &values, 0)?;
                    changed = true;
                }
            }
        }
        if changed {
            Ok(Transformed::yes(p.replace_children(
                children,
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?))
        } else {
            Ok(Transformed::no(p))
        }
    })?
    .data)
}
fn contains_join(p: &Arc<dyn ExecutionPlan>) -> bool {
    p.is::<HashJoinExec>()
        || ((p.is::<CoalescePartitionsExec>()
            || p.is::<RepartitionExec>()
            || p.is::<ProjectionExec>())
            && contains_join(p.children()[0]))
}
