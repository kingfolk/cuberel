//! Preserve native primitive grouped DISTINCT when wide string keys would
//! otherwise be repeated in a separate deduplication aggregate.
use datafusion::{
    arrow::datatypes::DataType,
    common::{Result, tree_node::Transformed},
    execution::session_state::SessionStateBuilder,
    functions_aggregate::count::Count,
    logical_expr::{Expr, ExprSchemable, LogicalPlan},
    optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule},
};
use std::sync::Arc;

#[derive(Debug)]
struct NativeGroupedDistinct {
    original: Arc<dyn OptimizerRule + Send + Sync>,
}

fn unalias(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = &alias.expr;
    }
    expr
}

fn eligible(plan: &LogicalPlan) -> bool {
    let LogicalPlan::Aggregate(a) = plan else {
        return false;
    };
    if a.aggr_expr.len() != 1
        || a.group_expr.is_empty()
        || a.group_expr
            .iter()
            .any(|e| matches!(e, Expr::GroupingSet(_)))
    {
        return false;
    }
    let Expr::AggregateFunction(f) = unalias(&a.aggr_expr[0]) else {
        return false;
    };
    if !f.func.inner().is::<Count>()
        || !f.params.distinct
        || f.params.args.len() != 1
        || f.params.filter.is_some()
        || !f.params.order_by.is_empty()
        || f.params.null_treatment.is_some()
    {
        return false;
    }
    let Ok(ty) = f.params.args[0].get_type(a.input.schema()) else {
        return false;
    };
    matches!(ty, DataType::Int32 | DataType::Int64)
        && a.group_expr.iter().any(|e| {
            e.get_type(a.input.schema()).is_ok_and(|ty| {
                matches!(
                    ty,
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                )
            })
        })
}

impl OptimizerRule for NativeGroupedDistinct {
    fn name(&self) -> &str {
        "cuberel_native_grouped_distinct"
    }
    fn apply_order(&self) -> Option<ApplyOrder> {
        self.original.apply_order()
    }
    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        if eligible(&plan) {
            return Ok(Transformed::no(plan));
        }
        self.original.rewrite(plan, config)
    }
}

pub(super) fn install(mut builder: SessionStateBuilder) -> SessionStateBuilder {
    // Preserve the caller's rule order and every other custom rule. If this
    // built-in rule was intentionally omitted, do not introduce it.
    let optimizer = builder.optimizer().take().unwrap_or_default();
    let rules = optimizer
        .rules
        .into_iter()
        .map(|rule| {
            if rule.name() == "single_distinct_aggregation_to_group_by" {
                Arc::new(NativeGroupedDistinct { original: rule })
                    as Arc<dyn OptimizerRule + Send + Sync>
            } else {
                rule
            }
        })
        .collect();
    builder.with_optimizer_rules(rules)
}
