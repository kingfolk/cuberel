//! Queries DataFusion 56.1 itself answers wrongly, found by the differential
//! tests. Drop each part once the pinned DataFusion has its fix.
//!
//! # Sort keys taken for redundant
//!
//! After `GROUP BY r1.g, r2.m` over a join with a table grouped by `g`,
//! DataFusion believes `r1.g` alone identifies a row, as it did before the
//! join, and drops every sort key after it. [`KeepSortKeys`] only lets it drop
//! repeated ones.
use ::datafusion::{
    common::{Result, tree_node::Transformed},
    execution::SessionStateBuilder,
    logical_expr::LogicalPlan,
    optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule},
};
use std::{collections::HashSet, sync::Arc};

/// `builder` with `wrap` around its optimizer rule named `name`, if it has it.
pub(super) fn rewrite_rule(
    mut builder: SessionStateBuilder,
    name: &str,
    wrap: impl Fn(Arc<dyn OptimizerRule + Send + Sync>) -> Arc<dyn OptimizerRule + Send + Sync>,
) -> SessionStateBuilder {
    let rules = builder
        .optimizer()
        .take()
        .unwrap_or_default()
        .rules
        .into_iter()
        .map(|rule| {
            if rule.name() == name {
                wrap(rule)
            } else {
                rule
            }
        })
        .collect();
    builder.with_optimizer_rules(rules)
}

/// Wrap the session's rules that need it.
pub(super) fn install(builder: SessionStateBuilder) -> SessionStateBuilder {
    rewrite_rule(builder, "eliminate_duplicated_expr", |inner| {
        Arc::new(KeepSortKeys { inner })
    })
}

#[derive(Debug)]
struct KeepSortKeys {
    inner: Arc<dyn OptimizerRule + Send + Sync>,
}

impl OptimizerRule for KeepSortKeys {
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
        let LogicalPlan::Sort(mut sort) = plan else {
            return self.inner.rewrite(plan, config);
        };
        let count = sort.expr.len();
        let mut seen = HashSet::new();
        sort.expr.retain(|key| seen.insert(key.expr.clone()));
        let repeated = sort.expr.len() < count;
        Ok(Transformed::new_transformed(
            LogicalPlan::Sort(sort),
            repeated,
        ))
    }
}
