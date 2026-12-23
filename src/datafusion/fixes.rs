//! Queries DataFusion 55.2 itself answers wrongly, found by the differential
//! tests. Drop each part once the pinned DataFusion has its fix.
//!
//! # Filters on one of two columns with the same name
//!
//! DataFusion moves a filter below a projection, or below one side of a join,
//! by looking its columns up by name. Where an input has two columns of one
//! name, as any join of `r1.k` and `r2.k` does, it finds the first of them and
//! the filter drops the wrong rows (apache/datafusion#21246 and #25296, fixed
//! in 56). DataFusion itself meets this when it swaps the inputs of a join
//! under a filter or a dynamic filter; this adapter swaps more joins.
//!
//! [`ByName`] wraps both pushdown rules. While one runs, every operator whose
//! output repeats a column name sits under a [`Names`] node, which takes only
//! filters on names that occur once. A filter it turns away stays where it was.
//!
//! # Sort keys taken for redundant
//!
//! After `GROUP BY r1.g, r2.m` over a join with a table grouped by `g`,
//! DataFusion believes `r1.g` alone identifies a row, as it did before the
//! join, and drops every sort key after it (not fixed in 56).
//! [`KeepSortKeys`] only lets it drop repeated ones.
use ::datafusion::{
    common::{
        Result,
        config::ConfigOptions,
        internal_err,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    execution::{SendableRecordBatchStream, SessionStateBuilder, TaskContext},
    logical_expr::LogicalPlan,
    optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule},
    physical_expr::{PhysicalExpr, expressions::Column, utils::collect_columns},
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
        ReplaceChildrenOptions,
        filter_pushdown::{
            ChildFilterDescription, ChildPushdownResult, FilterDescription, FilterPushdownPhase,
            FilterPushdownPropagation,
        },
    },
};
use arrow_schema::Schema;
use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::Arc,
};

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
    let mut builder = rewrite_rule(builder, "eliminate_duplicated_expr", |inner| {
        Arc::new(KeepSortKeys { inner })
    });
    let rules = builder
        .physical_optimizers()
        .take()
        .unwrap_or_default()
        .rules
        .into_iter()
        .map(|rule| -> Arc<dyn PhysicalOptimizerRule + Send + Sync> {
            if rule.name().starts_with("FilterPushdown") {
                Arc::new(ByName { inner: rule })
            } else {
                rule
            }
        })
        .collect();
    builder.with_physical_optimizer_rules(rules)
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

#[derive(Debug)]
struct ByName {
    inner: Arc<dyn PhysicalOptimizerRule + Send + Sync>,
}

impl PhysicalOptimizerRule for ByName {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn schema_check(&self) -> bool {
        self.inner.schema_check()
    }
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let guarded = plan.clone().transform_up(|node| {
            let repeated = repeated(&node.schema());
            Ok(if repeated.is_empty() {
                Transformed::no(node)
            } else {
                Transformed::yes(Arc::new(Names {
                    input: node,
                    repeated: Arc::new(repeated),
                }) as Arc<dyn ExecutionPlan>)
            })
        })?;
        if !guarded.transformed {
            return self.inner.optimize(plan, config);
        }
        let optimized = self.inner.optimize(guarded.data, config)?;
        let bare = optimized.transform_up(|node| {
            Ok(match node.downcast_ref::<Names>() {
                Some(names) => Transformed::yes(names.input.clone()),
                None => Transformed::no(node),
            })
        })?;
        Ok(bare.data)
    }
}

/// The column names `schema` has more than once.
fn repeated(schema: &Schema) -> HashSet<String> {
    let mut counts = HashMap::new();
    for field in schema.fields() {
        *counts.entry(field.name()).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .filter(|(_, n)| *n > 1)
        .map(|(name, _)| name.clone())
        .collect()
}

/// Its input, for filters on columns whose names are not `repeated`. Exists
/// only while the pushdown rule runs.
#[derive(Debug)]
struct Names {
    input: Arc<dyn ExecutionPlan>,
    repeated: Arc<HashSet<String>>,
}

impl DisplayAs for Names {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Names: repeated={:?}", self.repeated)
    }
}

impl ExecutionPlan for Names {
    fn name(&self) -> &'static str {
        "Names"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }
    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        _: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            input: children.remove(0),
            repeated: self.repeated.clone(),
        }))
    }
    fn execute(&self, _: usize, _: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        internal_err!("Names only exists while filters are pushed down")
    }
    fn gather_filters_for_pushdown(
        &self,
        _: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _: &ConfigOptions,
    ) -> Result<FilterDescription> {
        // Parents address this node by name, so only once-occurring names
        // are known to mean the column they meant.
        let schema = self.input.schema();
        let known = |column: &Column| {
            !self.repeated.contains(column.name())
                && schema.index_of(column.name()).ok() == Some(column.index())
        };
        let allowed = parent_filters
            .iter()
            .filter(|filter| collect_columns(filter).iter().all(known))
            .flat_map(collect_columns)
            .map(|column| column.index())
            .collect();
        let child = ChildFilterDescription::from_child_with_allowed_indices(
            &parent_filters,
            allowed,
            &self.input,
        )?;
        Ok(FilterDescription::new().with_child(child))
    }
    fn handle_child_pushdown_result(
        &self,
        _: FilterPushdownPhase,
        result: ChildPushdownResult,
        _: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        Ok(FilterPushdownPropagation::if_all(result))
    }
}
