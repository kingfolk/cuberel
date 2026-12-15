//! Use the vendor scalar-to-join rewrite only for proven single-row producers.
use chrono::{DateTime, Utc};
use datafusion::{
    common::{
        Result,
        alias::AliasGenerator,
        config::ConfigOptions,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    execution::{FunctionRegistry, session_state::SessionStateBuilder},
    functions_aggregate::average::Avg,
    logical_expr::{Expr, LogicalPlan, Volatility},
    optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule},
};
use std::sync::Arc;

#[derive(Debug)]
struct ScalarJoins {
    original: Arc<dyn OptimizerRule + Send + Sync>,
}

// Do not use estimated row counts. A global aggregate produces a single row
// even on an empty source. Automatic rewriting is limited to one built-in
// AVG: broader scalar rewrites regressed Q15 cold planning. No LIMIT,
// grouping sets, or multi-row subqueries.
fn scalar(plan: &LogicalPlan, depth: usize) -> bool {
    if depth >= 128 {
        return false;
    }
    match plan {
        LogicalPlan::Projection(p) => scalar(&p.input, depth + 1),
        LogicalPlan::SubqueryAlias(p) => scalar(&p.input, depth + 1),
        LogicalPlan::Aggregate(a) => {
            if !a.group_expr.is_empty() || a.aggr_expr.len() != 1 {
                return false;
            }
            let mut expr = &a.aggr_expr[0];
            while let Expr::Alias(alias) = expr {
                expr = &alias.expr;
            }
            matches!(expr,Expr::AggregateFunction(f) if f.func.inner().is::<Avg>())
        }
        _ => false,
    }
}

fn immutable_producer(plan: &LogicalPlan) -> bool {
    let mut safe = true;
    let result = plan.apply_with_subqueries(|node| {
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                match e {
                    Expr::ScalarFunction(f) => {
                        safe &= f.func.signature().volatility == Volatility::Immutable
                    }
                    Expr::AggregateFunction(f) => {
                        safe &= f.func.signature().volatility == Volatility::Immutable
                    }
                    Expr::ScalarVariable(..)
                    | Expr::OuterReferenceColumn(..)
                    | Expr::ScalarSubquery(_)
                    | Expr::WindowFunction(_) => safe = false,
                    _ => (),
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        Ok(TreeNodeRecursion::Continue)
    });
    result.is_ok() && safe
}
fn eligible(plan: &LogicalPlan) -> bool {
    if !matches!(plan, LogicalPlan::Filter(_) | LogicalPlan::Projection(_)) {
        return false;
    }
    let mut found = false;
    let mut safe = true;
    for expr in plan.expressions() {
        let _ = expr.apply(|e| {
            if let Expr::ScalarSubquery(s) = e {
                found = true;
                safe &= s.outer_ref_columns.is_empty()
                    && scalar(&s.subquery, 0)
                    && immutable_producer(&s.subquery);
            }
            Ok(TreeNodeRecursion::Continue)
        });
    }
    found && safe
}

struct RelationalConfig<'a> {
    parent: &'a dyn OptimizerConfig,
    options: Arc<ConfigOptions>,
}
impl OptimizerConfig for RelationalConfig<'_> {
    fn query_execution_start_time(&self) -> Option<DateTime<Utc>> {
        self.parent.query_execution_start_time()
    }
    fn alias_generator(&self) -> &Arc<AliasGenerator> {
        self.parent.alias_generator()
    }
    fn options(&self) -> Arc<ConfigOptions> {
        self.options.clone()
    }
    fn function_registry(&self) -> Option<&dyn FunctionRegistry> {
        self.parent.function_registry()
    }
}
impl OptimizerRule for ScalarJoins {
    fn name(&self) -> &str {
        "cuberel_scalar_aggregate_joins"
    }
    fn apply_order(&self) -> Option<ApplyOrder> {
        self.original.apply_order()
    }
    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        if !eligible(&plan) {
            return self.original.rewrite(plan, config);
        }
        let mut options = config.options().as_ref().clone();
        options
            .optimizer
            .enable_physical_uncorrelated_scalar_subquery = false;
        self.original.rewrite(
            plan,
            &RelationalConfig {
                parent: config,
                options: Arc::new(options),
            },
        )
    }
}
pub(super) fn install(mut builder: SessionStateBuilder) -> SessionStateBuilder {
    let optimizer = builder.optimizer().take().unwrap_or_default();
    let rules = optimizer
        .rules
        .into_iter()
        .map(|rule| {
            if rule.name() == "scalar_subquery_to_join" {
                Arc::new(ScalarJoins { original: rule }) as Arc<dyn OptimizerRule + Send + Sync>
            } else {
                rule
            }
        })
        .collect();
    builder.with_optimizer_rules(rules)
}
