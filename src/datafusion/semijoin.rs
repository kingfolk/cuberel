//! Exact semijoin domains from small immutable memory relations.
use super::{
    lineage::{Origin, join_origins},
    semi_pushdown::reduces,
};
use ::datafusion::{
    common::{
        JoinType, NullEquality, Result, ScalarValue,
        tree_node::{Transformed, TreeNode},
    },
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, CastExpr, Column, InListExpr, Literal},
        split_conjunction,
    },
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions,
        coalesce_partitions::CoalescePartitionsExec, filter::FilterExec, joins::HashJoinExec,
        projection::ProjectionExec, repartition::RepartitionExec,
    },
};
use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, Schema};
use std::sync::Arc;
const MAX_ROWS: usize = 4096;
pub(super) fn pure(e: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    if e.is::<Column>() || e.is::<Literal>() {
        return true;
    }
    if let Some(c) = e.downcast_ref::<CastExpr>() {
        // DataFusion coerces Int32 columns to Int64 for integer literals.
        return c.cast_type() == &DataType::Int64
            && matches!(c.expr().data_type(schema), Ok(DataType::Int32))
            && pure(c.expr(), schema);
    }
    if let Some(list) = e.downcast_ref::<InListExpr>() {
        return pure(list.expr(), schema) && list.list().iter().all(|v| v.is::<Literal>());
    }
    e.downcast_ref::<BinaryExpr>().is_some_and(|b| {
        // For an integer remainder a positive constant excludes both
        // division by zero and the signed MIN % -1 overflow case.
        if *b.op() == Operator::Modulo {
            return b
                .right()
                .downcast_ref::<Literal>()
                .is_some_and(|l| matches!(l.value(), ScalarValue::Int64(Some(v)) if *v > 0))
                && pure(b.left(), schema);
        }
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
        ) && pure(b.left(), schema)
            && pure(b.right(), schema)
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
        if !pure(f.predicate(), &f.input().schema()) {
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
                let filtered = ::datafusion::arrow::compute::filter_record_batch(&b, mask).ok()?;
                match f.projection() {
                    Some(cols) => filtered.project(cols.as_ref()).ok(),
                    None => Some(filtered),
                }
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
    if depth > 64 || p.fetch().is_some() {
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
    if let Some(f) = p.downcast_ref::<FilterExec>() {
        if !pure(f.predicate(), &f.input().schema()) {
            return Ok(p);
        }
        let input_col = f.projection().as_ref().map_or(c, |cols| cols[c]);
        // Already there: the rewrite may run before and after distribution.
        let domain: Arc<dyn PhysicalExpr> = in_list(f.input(), input_col, values)?;
        if split_conjunction(f.predicate())
            .into_iter()
            .any(|e| e.as_ref() == domain.as_ref())
        {
            return Ok(p);
        }
        let child = push(f.input().clone(), input_col, values, depth + 1)?;
        return p.replace_children(
            vec![child],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        );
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
    Ok(Arc::new(FilterExec::try_new(in_list(&p, c, values)?, p)?))
}
/// `column c of plan IN (values)`.
fn in_list(
    plan: &Arc<dyn ExecutionPlan>,
    c: usize,
    values: &[Arc<dyn PhysicalExpr>],
) -> Result<Arc<dyn PhysicalExpr>> {
    let schema = plan.schema();
    Ok(Arc::new(InListExpr::try_new(
        Arc::new(Column::new(schema.field(c).name(), c)),
        values.to_vec(),
        false,
        &schema,
    )?))
}
pub(super) fn safe_join(j: &HashJoinExec) -> bool {
    j.fetch().is_none()
        && *j.join_type() == JoinType::Inner
        && j.null_equality() == NullEquality::NullEqualsNothing
        && j.on()
            .iter()
            .all(|(l, r)| l.is::<Column>() && r.is::<Column>())
        && j.filter().is_none_or(|f| pure(f.expression(), f.schema()))
}

/// Only inner joins can transmit a domain without preserving unmatched rows.
pub(super) fn rewrite(p: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    // Top down: a domain that filters a dimension narrows the domain that
    // dimension passes on (region, then nation, then supplier).
    Ok(p.transform_down(|p| {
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
                // Every key of an unfiltered dimension filters nothing a
                // foreign key could miss.
                if !reduces(a) {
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

#[cfg(test)]
mod tests {
    use super::{push, safe_join, small};
    use ::datafusion::physical_plan::Partitioning;
    use ::datafusion::{
        common::{JoinType, NullEquality, ScalarValue},
        datasource::{memory::MemorySourceConfig, source::DataSourceExec},
        logical_expr::Operator,
        physical_expr::{
            PhysicalExpr,
            expressions::{BinaryExpr, CastExpr, Column, Literal},
        },
        physical_plan::{
            ExecutionPlan,
            coalesce_partitions::CoalescePartitionsExec,
            filter::FilterExec,
            joins::{HashJoinExec, PartitionMode},
            repartition::RepartitionExec,
        },
    };
    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Schema};
    use std::sync::Arc;

    #[test]
    fn only_proven_safe_integer_remainders_can_move() {
        let cast: Arc<dyn PhysicalExpr> = Arc::new(CastExpr::new(
            Arc::new(Column::new("v", 0)),
            DataType::Int64,
            None,
        ));
        let schema = |ty| Schema::new(vec![arrow_schema::Field::new("v", ty, true)]);
        assert!(!super::pure(&cast, &schema(DataType::Utf8)));
        for divisor in [-1, 0, 50] {
            let rem: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                cast.clone(),
                Operator::Modulo,
                Arc::new(Literal::new(ScalarValue::Int64(Some(divisor)))),
            ));
            assert_eq!(super::pure(&rem, &schema(DataType::Int32)), divisor > 0);
        }
    }

    #[test]
    fn fetch_is_a_pushdown_barrier() {
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int64Array::from(vec![0, 1, 2])) as arrow_array::ArrayRef,
        )])
        .unwrap();
        let source = DataSourceExec::from_data_source(
            MemorySourceConfig::try_new(&[vec![batch.clone()]], batch.schema(), None).unwrap(),
        );
        let source: Arc<dyn ExecutionPlan> = source;
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::GtEq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(0)))),
        ));
        let filter: Arc<dyn ExecutionPlan> = FilterExec::try_new(predicate, source.clone())
            .unwrap()
            .with_fetch(Some(1))
            .unwrap();
        let coalesce: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(source.clone()).with_fetch(Some(1)));
        let values: Vec<Arc<dyn PhysicalExpr>> =
            vec![Arc::new(Literal::new(ScalarValue::Int64(Some(2))))];
        let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("id", 0));
        let join = HashJoinExec::try_new(
            source.clone(),
            source.clone(),
            vec![(key.clone(), key)],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap();
        assert!(safe_join(&join));
        let fetched = join.with_fetch(Some(1)).unwrap();
        assert!(!safe_join(fetched.downcast_ref::<HashJoinExec>().unwrap()));
        for plan in [filter, coalesce, fetched] {
            assert!(small(&plan).is_none());
            let result = push(plan.clone(), 0, &values, 0).unwrap();
            assert!(Arc::ptr_eq(&plan, &result));
        }
        // Repartition itself has no limit and may transmit a domain.
        let repartition: Arc<dyn ExecutionPlan> =
            Arc::new(RepartitionExec::try_new(source, Partitioning::RoundRobinBatch(2)).unwrap());
        assert!(!Arc::ptr_eq(
            &repartition,
            &push(repartition.clone(), 0, &values, 0).unwrap()
        ));
    }
}
