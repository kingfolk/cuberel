//! G24: opt-in cross-query reuse of immutable join results.
//!
//! A [`CachedJoinResultExec`] wraps the topmost join of a subtree built only
//! from immutable memory snapshots and deterministic operators. The first
//! complete execution copies every output partition into the cache; later
//! executions whose subtree has the same structure, expressions and source
//! arrays replay the copied partitions instead of running the subtree.
mod compact;
pub(super) mod grouped;
use super::{
    CubeExec,
    checked::{CheckedSum, is_sum},
    clustered::ClusteredAggregateExec,
    exec::with_children,
    global::CubeAggregateExec,
    group::CubeGroupAggregateExec,
    join::CubeHashJoinExec,
    join::detached,
    narrow::NarrowSource,
    pool::{Charge, Evict, QueryPool, Rank},
    resources::batch_buffers,
    shared::SharedSubplanExec,
};
use ::datafusion::{
    common::{
        Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::TaskContext,
    functions_aggregate::{
        average::Avg,
        bool_and_or::{BoolAnd, BoolOr},
        count::Count,
        min_max::{Max, Min},
        stddev::{Stddev, StddevPop},
        sum::Sum,
        variance::{VariancePopulation, VarianceSample},
    },
    logical_expr::{JoinType, Volatility},
    physical_expr::{
        PhysicalExpr, ScalarFunctionExpr,
        expressions::{
            BinaryExpr, CaseExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr,
            LikeExpr, Literal, NegativeExpr, NotExpr, TryCastExpr,
        },
    },
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
        PlanProperties, SendableRecordBatchStream,
        aggregates::{AggregateExec, AggregateMode},
        coalesce_partitions::CoalescePartitionsExec,
        filter::FilterExec,
        joins::{HashJoinExec, NestedLoopJoinExec},
        metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet},
        projection::ProjectionExec,
        repartition::RepartitionExec,
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, FieldRef, Schema, SchemaRef};
use futures::StreamExt;
use std::{
    fmt,
    sync::{Arc, Mutex, OnceLock, Weak},
};

/// Bounded cross-query cache of complete join results, shared by clones.
///
/// Only subtrees of immutable memory snapshots under filters, projections,
/// coalesces, hash repartitions, device fragments, hash joins and inner nested
/// loop joins with a structurally scalar non-floating input qualify;
/// fetch/limit, round-robin repartition, volatile or unknown expressions and
/// every other operator are boundaries. A key compares node kinds, schemas,
/// partition counts, every expression and the identity of every source
/// array, held as weak references: an entry whose source array is released
/// (a dropped or replaced table) can no longer match and is removed. Arrow
/// arrays are immutable, so identity implies the same values.
///
/// The byte quota is **additional to SharedResources**, like InputCache:
/// it counts copied result buffers plus metadata. By default hits replay
/// shared buffers. Compact caches expand packed decimals on demand;
/// eviction or clear does not invalidate an
/// active reader. A result is published only after every partition of one
/// execution completed without error; larger results are dropped while
/// copying and counted as refused.
#[derive(Clone)]
pub struct JoinResultCache {
    state: Arc<Mutex<State>>,
    pool: Arc<OnceLock<QueryPool>>,
    compact: bool,
}

impl Evict for Mutex<State> {
    fn evict(&self, bytes: u64) {
        let mut freed = 0;
        while freed < bytes {
            let mut state = self.lock().unwrap();
            if state.entries.is_empty() {
                return;
            }
            let old = state.entries.remove(0);
            state.stats.host_bytes -= old.host;
            state.stats.entries = state.entries.len();
            state.stats.evictions += 1;
            freed += old.host;
            drop(state);
            drop(old);
        }
    }
}

/// Cumulative counters and current occupancy (logical bytes, not RSS).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JoinResultCacheStats {
    pub max_host_bytes: u64,
    pub max_entries: usize,
    pub host_bytes: u64,
    pub entries: usize,
    /// Executions served from the cache.
    pub hits: u64,
    /// Executions that ran their subtree.
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    /// Entries removed because a source array was released.
    pub stale: u64,
    /// Results over the quota.
    pub refused: u64,
}

struct State {
    stats: JoinResultCacheStats,
    /// Least recently used first.
    entries: Vec<Arc<Entry>>,
}

struct Entry {
    key: Arc<Key>,
    partitions: Vec<Vec<RecordBatch>>,
    host: u64,
    _charge: Option<Charge>,
}

#[derive(Clone)]
enum Part {
    Tag(&'static str),
    Num(u64),
    Text(String),
    Schema(SchemaRef),
    Expr(Arc<dyn PhysicalExpr>),
    Dictionary(Weak<super::dictionary::Dictionary>),
    Array(Weak<dyn Array>),
}

impl Part {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Tag(a), Self::Tag(b)) => a == b,
            (Self::Num(a), Self::Num(b)) => a == b,
            (Self::Text(a), Self::Text(b)) => a == b,
            (Self::Schema(a), Self::Schema(b)) => a == b,
            (Self::Expr(a), Self::Expr(b)) => a == b,
            (Self::Dictionary(a), Self::Dictionary(b)) => {
                Weak::ptr_eq(a, b) && a.strong_count() > 0
            }
            (Self::Array(a), Self::Array(b)) => Weak::ptr_eq(a, b) && a.strong_count() > 0,
            _ => false,
        }
    }
    fn alive(&self) -> bool {
        match self {
            Self::Dictionary(a) => a.strong_count() > 0,
            Self::Array(a) => a.strong_count() > 0,
            _ => true,
        }
    }
}

/// The structural fingerprint of one cacheable subtree.
pub(crate) struct Key {
    parts: Vec<Part>,
    partitions: usize,
}

impl Key {
    pub(crate) fn same(&self, other: &Self) -> bool {
        self.partitions == other.partitions
            && self.parts.len() == other.parts.len()
            && self.parts.iter().zip(&other.parts).all(|(a, b)| a.same(b))
    }
    fn alive(&self) -> bool {
        self.parts.iter().all(Part::alive)
    }
    /// Retained key metadata: a weak array handle keeps its small Arc block.
    fn bytes(&self) -> u64 {
        self.parts
            .iter()
            .map(|p| match p {
                Part::Text(t) => 64 + t.len() as u64,
                Part::Schema(s) => 64 + format!("{s:?}").len() as u64,
                Part::Expr(e) => expression_bytes(e),
                _ => 64,
            })
            .fold(4096, u64::saturating_add)
    }
}

// Charge every node and the variable payloads the expression owns.
// IN lists may also hold a lookup copy of their literal values.
fn expression_bytes(expr: &Arc<dyn PhysicalExpr>) -> u64 {
    let extra = if let Some(c) = expr.downcast_ref::<Column>() {
        c.name().len() as u64
    } else if let Some(l) = expr.downcast_ref::<Literal>() {
        (l.value().size() as u64).saturating_mul(2)
    } else {
        0
    };
    expr.children()
        .into_iter()
        .map(expression_bytes)
        .fold(512u64.saturating_add(extra), u64::saturating_add)
}

const MAX_PARTS: usize = 1 << 22;
/// Expressions whose value depends only on their input row.
fn pure(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let known = expr.is::<Column>()
        || expr.is::<Literal>()
        || expr.is::<BinaryExpr>()
        || expr.is::<InListExpr>()
        || expr.is::<CastExpr>()
        || expr.is::<TryCastExpr>()
        || expr.is::<IsNullExpr>()
        || expr.is::<IsNotNullExpr>()
        || expr.is::<NotExpr>()
        || expr.is::<NegativeExpr>()
        || expr.is::<LikeExpr>()
        || expr.is::<CaseExpr>()
        || expr
            .downcast_ref::<ScalarFunctionExpr>()
            .is_some_and(|f| f.fun().signature().volatility == Volatility::Immutable);
    known && expr.children().into_iter().all(pure)
}

/// A structural upper bound, never an estimated row count. Floating scalar
/// states are excluded because parallel reduction can move a comparison
/// threshold between runs. The ordinary key builder validates all expressions
/// and sources after this proof, including the scalar producer's full input.
// None means no scalar proof. Some(false) identifies a floating scalar,
// including one hidden by a decimal cast. Both join inputs are checked.
fn exact_reductions(plan: &Arc<dyn ExecutionPlan>, depth: usize) -> bool {
    if depth >= 128 {
        return false;
    }
    if let Some(g) = plan.downcast_ref::<CubeAggregateExec>() {
        return exact_reductions(&g.source_plan(), depth + 1);
    }
    // A decimal outer AVG can hide a floating SUM under a cast. Inspect
    // partial and grouped producers too, irrespective of partition count.
    if (plan.is::<AggregateExec>()
        || plan.is::<CubeGroupAggregateExec>()
        || plan.is::<ClusteredAggregateExec>())
        && plan
            .schema()
            .fields()
            .iter()
            .any(|f| f.data_type().is_floating())
    {
        return false;
    }
    plan.children()
        .iter()
        .all(|child| exact_reductions(child, depth + 1))
}

fn scalar_input(plan: &Arc<dyn ExecutionPlan>, depth: usize) -> Option<bool> {
    if depth >= 128 || plan.output_partitioning().partition_count() != 1 {
        return None;
    }
    let exact = !plan.schema().fields().iter().any(|f| {
        matches!(
            f.data_type(),
            DataType::Float16 | DataType::Float32 | DataType::Float64
        )
    });
    if let Some(a) = plan.downcast_ref::<AggregateExec>() {
        return (a.group_expr().is_true_no_grouping() && !a.aggr_expr().is_empty())
            .then(|| exact && exact_reductions(plan, depth));
    }
    let input = if let Some(p) = plan.downcast_ref::<ProjectionExec>() {
        Some(p.input().clone())
    } else if let Some(p) = plan.downcast_ref::<CoalescePartitionsExec>() {
        Some(p.input().clone())
    } else {
        plan.downcast_ref::<CubeAggregateExec>()
            .map(|g| g.source_plan())
    }?;
    scalar_input(&input, depth + 1).map(|input_exact| exact && input_exact)
}

fn scalar_join(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.downcast_ref::<NestedLoopJoinExec>().is_some_and(|j| {
        if *j.join_type() != JoinType::Inner {
            return false;
        }
        let left = scalar_input(j.left(), 0);
        let right = scalar_input(j.right(), 0);
        left != Some(false) && right != Some(false) && (left == Some(true) || right == Some(true))
    })
}

/// What the optimizer calls an expression that it computes once, before a
/// number that differs between two copies of a subquery.
const COMMON: &str = "__common_expr_";

fn without_numbers(expr: Arc<dyn PhysicalExpr>) -> Option<Arc<dyn PhysicalExpr>> {
    let renamed = expr.transform(|expr| {
        Ok(match expr.downcast_ref::<Column>() {
            Some(column) if column.name().starts_with(COMMON) => {
                Transformed::yes(Arc::new(Column::new(COMMON, column.index())))
            }
            _ => Transformed::no(expr),
        })
    });
    Some(renamed.ok()?.data)
}

fn schema_without_numbers(schema: SchemaRef) -> SchemaRef {
    let common = |field: &FieldRef| field.name().starts_with(COMMON);
    if !schema.fields().iter().any(common) {
        return schema;
    }
    let fields = schema.fields().iter().map(|field| match common(field) {
        true => Arc::new(field.as_ref().clone().with_name(COMMON)),
        false => field.clone(),
    });
    let fields: Vec<_> = fields.collect();
    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

struct Builder {
    prepared: bool,
    parts: Vec<Part>,
}

impl Builder {
    fn push(&mut self, part: Part) -> Option<()> {
        if self.parts.len() >= MAX_PARTS {
            return None;
        }
        self.parts.push(match part {
            Part::Expr(e) if !pure(&e) => return None,
            Part::Expr(e) => Part::Expr(without_numbers(e)?),
            Part::Schema(schema) => Part::Schema(schema_without_numbers(schema)),
            part => part,
        });
        Some(())
    }
    fn exprs<'a>(
        &mut self,
        exprs: impl IntoIterator<Item = &'a Arc<dyn PhysicalExpr>>,
    ) -> Option<()> {
        let exprs: Vec<_> = exprs.into_iter().collect();
        self.push(Part::Num(exprs.len() as u64))?;
        for e in exprs {
            self.push(Part::Expr(e.clone()))?;
        }
        Some(())
    }
    /// A hash aggregate of allowlisted, order-insensitive functions without
    /// a limit or dynamic filter. Its output order is not deterministic.
    fn aggregate(&mut self, a: &AggregateExec) -> Option<()> {
        if a.limit_options().is_some() || !a.dynamic_expressions_produced().is_empty() {
            return None;
        }
        self.push(Part::Tag("aggregate"))?;
        let group = a.group_expr();
        self.push(Part::Text(format!("{:?}|{:?}", a.mode(), group.groups())))?;
        self.exprs(group.expr().iter().map(|(e, _)| e))?;
        self.exprs(group.null_expr().iter().map(|(e, _)| e))?;
        self.push(Part::Num(a.aggr_expr().len() as u64))?;
        for f in a.aggr_expr() {
            let name = f.fun().name();
            // A session can register a custom aggregate under a built-in
            // name. Its behavior and state are not covered by the key.
            let implementation = f.fun().inner();
            if !(implementation.is::<Count>()
                || is_sum(implementation)
                || implementation.is::<Min>()
                || implementation.is::<Max>()
                || implementation.is::<Avg>()
                || implementation.is::<BoolAnd>()
                || implementation.is::<BoolOr>()
                || implementation.is::<Stddev>()
                || implementation.is::<StddevPop>()
                || implementation.is::<VarianceSample>()
                || implementation.is::<VariancePopulation>())
                || !f.order_bys().is_empty()
            {
                return None;
            }
            self.push(Part::Text(format!(
                "{name}|{}|{}|{}|{:?}",
                implementation.is::<CheckedSum>(),
                f.is_distinct(),
                f.ignore_nulls(),
                f.field()
            )))?;
            let args = f.expressions();
            self.push(Part::Num(args.len() as u64))?;
            self.exprs(&args)?;
        }
        for filter in a.filter_expr() {
            match filter {
                Some(e) => self.exprs([e])?,
                None => self.push(Part::Tag("no_filter"))?,
            }
        }
        Some(())
    }

    fn join(&mut self, j: &HashJoinExec) -> Option<()> {
        self.push(Part::Text(format!(
            "{:?}|{:?}|{:?}|{}|{}|{:?}",
            j.join_type(),
            j.partition_mode(),
            j.null_equality(),
            j.null_aware,
            j.null_aware_value_keys,
            j.projection
        )))?;
        self.push(Part::Num(j.on().len() as u64))?;
        for (l, r) in j.on() {
            self.push(Part::Expr(l.clone()))?;
            self.push(Part::Expr(r.clone()))?;
        }
        match j.filter() {
            Some(f) => {
                self.push(Part::Tag("join_filter"))?;
                self.push(Part::Expr(f.expression().clone()))?;
                self.push(Part::Text(format!("{:?}", f.column_indices())))?;
                self.push(Part::Schema(f.schema().clone()))
            }
            None => self.push(Part::Tag("no_join_filter")),
        }
    }
    /// Returns whether every partition's batch sequence is deterministic.
    /// A row's output partition must never depend on batch timing, so a
    /// round-robin repartition needs a deterministic input sequence.
    #[allow(deprecated)]
    fn walk(&mut self, plan: &Arc<dyn ExecutionPlan>) -> Option<bool> {
        // Wrappers that return their input's result unchanged.
        if self.prepared {
            use datafusion::physical_plan::{
                coalesce_batches::CoalesceBatchesExec,
                sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
            };
            let sort = if let Some(s) = plan.downcast_ref::<SortExec>() {
                Some(s.expr())
            } else if let Some(s) = plan.downcast_ref::<super::sort::RadixSortExec>() {
                Some(s.expr())
            } else {
                plan.downcast_ref::<SortPreservingMergeExec>()
                    .map(|s| s.expr())
            };
            if let Some(sort) = sort {
                self.exprs(sort.iter().map(|e| &e.expr))?;
                return self.walk(plan.children()[0]);
            }
            if plan.is::<CoalesceBatchesExec>()
                || plan
                    .downcast_ref::<RepartitionExec>()
                    .is_some_and(|r| matches!(r.partitioning(), Partitioning::RoundRobinBatch(_)))
            {
                self.walk(plan.children()[0])?;
                return Some(false);
            }
        }
        if let Some(s) = plan.downcast_ref::<SharedSubplanExec>() {
            return self.walk(s.input());
        }
        if plan.is::<super::SharedViewsExec>()
            || plan.is::<super::DirectBuildExec>()
            || plan.is::<super::BalancedScanExec>()
        {
            return self.walk(plan.children()[0]);
        }
        // Runs this join over the same inputs.
        if let Some(j) = plan.downcast_ref::<super::KeyBitmapJoinExec>() {
            return self.walk(&j.source_plan());
        }
        if let Some(c) = plan.downcast_ref::<CachedJoinResultExec>() {
            return self.walk(c.input());
        }
        if plan.fetch().is_some() {
            return None;
        }
        self.push(Part::Schema(plan.schema()))?;
        self.push(Part::Num(
            plan.output_partitioning().partition_count() as u64
        ))?;
        let single_input = plan
            .children()
            .first()
            .is_some_and(|c| c.output_partitioning().partition_count() == 1);
        let ordered = if let Some(j) = plan.downcast_ref::<CubeHashJoinExec>() {
            self.push(Part::Tag("cube_join"))?;
            self.join(j.hash_join())?;
            false
        } else if let Some(j) = plan.downcast_ref::<HashJoinExec>() {
            self.push(Part::Tag("hash_join"))?;
            self.join(j)?;
            false
        } else if let Some(j) = plan.downcast_ref::<NestedLoopJoinExec>() {
            if !scalar_join(plan) {
                return None;
            }
            self.push(Part::Tag("scalar_nested_join"))?;
            self.push(Part::Text(format!(
                "{:?}|{:?}",
                j.join_type(),
                j.projection()
            )))?;
            match j.filter() {
                Some(f) => {
                    self.push(Part::Expr(f.expression().clone()))?;
                    self.push(Part::Text(format!("{:?}", f.column_indices())))?;
                    self.push(Part::Schema(f.schema().clone()))?;
                }
                None => self.push(Part::Tag("no_join_filter"))?,
            }
            false
        } else if let Some(c) = plan.downcast_ref::<CubeExec>() {
            self.push(Part::Tag("cube"))?;
            self.push(Part::Num(c.fragment_filters() as u64))?;
            self.exprs(&c.fragment.roots)?;
            // The fragment replaced a region over this input.
            self.push(Part::Num(1))?;
            return self.walk(&c.input);
        } else if let Some(f) = plan.downcast_ref::<FilterExec>() {
            self.push(Part::Tag("filter"))?;
            self.push(Part::Expr(f.predicate().clone()))?;
            self.push(Part::Text(format!("{:?}", f.projection())))?;
            true
        } else if let Some(p) = plan.downcast_ref::<ProjectionExec>() {
            self.push(Part::Tag("projection"))?;
            self.exprs(p.expr().iter().map(|e| &e.expr))?;
            true
        } else if let Some(a) = plan.downcast_ref::<AggregateExec>() {
            self.aggregate(a)?;
            false
        } else if let Some(g) = plan.downcast_ref::<CubeGroupAggregateExec>() {
            // The device region computes its DataFusion source's result.
            self.push(Part::Tag("cube_group_aggregate"))?;
            self.walk(&g.source_plan())?;
            return Some(false);
        } else if let Some(c) = plan.downcast_ref::<ClusteredAggregateExec>() {
            // Runs this aggregate over the same input.
            self.push(Part::Tag("clustered_aggregate"))?;
            self.walk(&c.source_plan())?;
            return Some(false);
        } else if let Some(r) = plan.downcast_ref::<super::radix::RadixAggregateExec>() {
            self.push(Part::Tag("radix_aggregate"))?;
            self.walk(&r.source_plan())?;
            return Some(false);
        } else if let Some(f) = plan.downcast_ref::<super::first_rows::FirstRowsExec>() {
            self.push(Part::Tag("first_rows"))?;
            self.walk(&f.source_plan())?;
            return Some(false);
        } else if let Some(f) = plan.downcast_ref::<super::fused::FusedAggregateExec>() {
            self.push(Part::Tag("fused_aggregate"))?;
            self.walk(&f.source_plan())?;
            return Some(false);
        } else if let Some(g) = plan.downcast_ref::<CubeAggregateExec>() {
            self.push(Part::Tag("cube_aggregate"))?;
            self.walk(&g.source_plan())?;
            return Some(false);
        } else if plan.is::<CoalescePartitionsExec>() {
            self.push(Part::Tag("coalesce"))?;
            single_input
        } else if let Some(r) = plan.downcast_ref::<RepartitionExec>() {
            self.push(Part::Num(r.preserve_order() as u64))?;
            match r.partitioning() {
                Partitioning::Hash(exprs, n) => {
                    self.push(Part::Tag("hash_repartition"))?;
                    self.push(Part::Num(*n as u64))?;
                    self.exprs(exprs)?;
                }
                Partitioning::RoundRobinBatch(n) => {
                    self.push(Part::Tag("round_robin"))?;
                    self.push(Part::Num(*n as u64))?;
                    let input = r.input();
                    if !(single_input && self.walk(input)?) {
                        return None;
                    }
                    return Some(false);
                }
                _ => return None,
            }
            single_input
        } else {
            let data = plan.downcast_ref::<DataSourceExec>()?;
            if let Some(narrow) = NarrowSource::of(plan) {
                if plan.fetch().is_some() {
                    return None;
                }
                self.push(Part::Tag("narrow"))?;
                for partition in narrow.partitions() {
                    let chunks: Vec<_> = partition.collect();
                    self.push(Part::Num(chunks.len() as u64))?;
                    for chunk in chunks {
                        self.push(Part::Num(chunk.rows as u64))?;
                        self.push(Part::Num(chunk.columns.len() as u64))?;
                        for c in &chunk.columns {
                            self.push(Part::Array(Arc::downgrade(c)))?;
                        }
                    }
                }
                return Some(true);
            }
            let memory = data.data_source().downcast_ref::<MemorySourceConfig>()?;
            self.push(Part::Tag("memory"))?;
            self.push(Part::Text(format!("{:?}", memory.projection())))?;
            self.push(Part::Num(memory.partitions().len() as u64))?;
            for partition in memory.partitions() {
                self.push(Part::Num(partition.len() as u64))?;
                for batch in partition {
                    self.push(Part::Num(batch.num_rows() as u64))?;
                    let columns: Vec<_> = match memory.projection() {
                        Some(p) => p
                            .iter()
                            .map(|&i| batch.columns().get(i))
                            .collect::<Option<_>>()?,
                        None => batch.columns().iter().collect(),
                    };
                    self.push(Part::Num(columns.len() as u64))?;
                    for c in columns {
                        self.push(Part::Array(Arc::downgrade(c)))?;
                    }
                }
            }
            return Some(true);
        };
        let children = plan.children();
        self.push(Part::Num(children.len() as u64))?;
        let mut all = true;
        for child in children {
            all &= self.walk(child)?;
        }
        Some(ordered && all)
    }
}

/// The key of `plan`, if it is a cacheable join subtree.
pub(crate) fn key(plan: &Arc<dyn ExecutionPlan>) -> Option<Key> {
    let mut root = plan;
    while let Some(s) = root.downcast_ref::<SharedSubplanExec>() {
        root = s.input();
    }
    if !(root.is::<HashJoinExec>() || root.is::<CubeHashJoinExec>() || scalar_join(root)) {
        return None;
    }
    subtree_key(plan)
}

/// A completed native scalar join can be replayed before expensive device
/// candidate compilation. This is only a hint: no entry is pinned, no LRU or
/// counters change, and execute still decides once for every partition. If
/// clear/eviction wins the race, the current native subtree runs normally.
pub(super) fn cached_scalar(
    plan: &Arc<dyn ExecutionPlan>,
    cache: &JoinResultCache,
) -> Option<Arc<dyn ExecutionPlan>> {
    if !scalar_join(plan) || cache.stats().entries == 0 {
        return None;
    }
    let key = key(plan)?;
    let present = cache
        .state
        .lock()
        .unwrap()
        .entries
        .iter()
        .any(|entry| entry.key.same(&key));
    present.then(|| {
        Arc::new(CachedJoinResultExec::new(plan.clone(), cache.clone(), key))
            as Arc<dyn ExecutionPlan>
    })
}

// For a wide native GROUP BY over a join, keep the per-partition
// aggregate states instead of expanding and regrouping the join on each
// replay. Final aggregation and any downstream operators always run.
// Restrict this to exact SUMs and direct grouping columns. The normal
// builder still checks expressions, sources, limits and dynamic filters.
fn replay_key(plan: &Arc<dyn ExecutionPlan>, cache: &JoinResultCache) -> Option<Key> {
    if !cache.compact || !plan.is::<AggregateExec>() {
        return key(plan);
    }
    let a = plan.downcast_ref::<AggregateExec>()?;
    let group = a.group_expr();
    if *a.mode() != AggregateMode::Partial
        || !(a.input().is::<HashJoinExec>() || a.input().is::<CubeHashJoinExec>())
        || group.groups().len() != 1
        || !group.null_expr().is_empty()
        || !group.expr().iter().all(|(expr, _)| expr.is::<Column>())
        || a.schema()
            .fields()
            .iter()
            .take(group.expr().len())
            .filter(|f| {
                matches!(
                    f.data_type(),
                    DataType::Utf8View | DataType::Utf8 | DataType::LargeUtf8
                )
            })
            .count()
            < 2
        || a.aggr_expr().is_empty()
        || a.aggr_expr().iter().any(|agg| {
            !agg.fun().inner().is::<Sum>()
                || agg.is_distinct()
                || !matches!(agg.field().data_type(), DataType::Decimal128(..))
        })
        || !exact_reductions(plan, 0)
    {
        return None;
    }
    subtree_key(plan)
}

/// The key of any subtree of supported operators over memory snapshots.
pub(crate) fn subtree_key(plan: &Arc<dyn ExecutionPlan>) -> Option<Key> {
    let mut builder = Builder {
        prepared: false,
        // Those who read the result know its columns by their names.
        parts: vec![Part::Schema(plan.schema())],
    };
    builder.walk(plan)?;
    Some(Key {
        parts: builder.parts,
        partitions: plan.output_partitioning().partition_count(),
    })
}

pub(super) fn reusable(plan: &Arc<dyn ExecutionPlan>) -> bool {
    Builder {
        prepared: true,
        parts: vec![],
    }
    .walk(plan)
    .is_some()
}

/// Wrap the topmost cacheable join of every subtree. A device join's direct
/// join input stays unwrapped, so join chains are evaluated as before.
pub(crate) fn wrap(
    plan: Arc<dyn ExecutionPlan>,
    cache: &JoinResultCache,
) -> Result<Arc<dyn ExecutionPlan>> {
    wrap_at(plan, cache, false)
}

fn wrap_at(
    plan: Arc<dyn ExecutionPlan>,
    cache: &JoinResultCache,
    under_device_join: bool,
) -> Result<Arc<dyn ExecutionPlan>> {
    if plan.is::<CachedJoinResultExec>() {
        return Ok(plan);
    }
    // Shared subplans manage their own lifetime. Keep the wrapper on
    // their actual join child, as for ordinary join replay.
    if !under_device_join
        && !plan.is::<SharedSubplanExec>()
        && cache.enabled()
        && let Some(key) = replay_key(&plan, cache)
    {
        return Ok(Arc::new(CachedJoinResultExec::new(
            plan,
            cache.clone(),
            key,
        )));
    }
    let device_join = plan.is::<CubeHashJoinExec>();
    let originals: Vec<_> = plan.children().into_iter().cloned().collect();
    if originals.is_empty() {
        return Ok(plan);
    }
    let children = originals
        .iter()
        .map(|c| wrap_at(c.clone(), cache, device_join))
        .collect::<Result<Vec<_>>>()?;
    if children
        .iter()
        .zip(&originals)
        .all(|(a, b)| Arc::ptr_eq(a, b))
    {
        return Ok(plan);
    }
    // A device parent re-validates its input; one that cannot read through
    // the wrapper keeps its original, uncached subtree.
    Ok(with_children(plan.clone(), children).unwrap_or(plan))
}

impl JoinResultCache {
    /// Entry count is capped at 1024; zero in either quota disables retention.
    pub fn new(max_host_bytes: u64, max_entries: usize) -> Self {
        Self::create(max_host_bytes, max_entries, false)
    }

    /// Store eligible Decimal128 columns as Decimal64 and byte views as
    /// offset arrays. Replay restores the original types and allocates
    /// expanded values per batch, outside the retained cache byte limit.
    /// An eligible device group directly consuming a join can retain its
    /// encoded input requests instead, including non-decimal inputs.
    /// A native partial aggregate over a hash join with multiple string keys
    /// and exact decimal sums may retain its intermediate states instead.
    /// This private layout cannot serve ordinary SQL readers. Use new() for plain join replay.
    pub fn new_compact(max_host_bytes: u64, max_entries: usize) -> Self {
        Self::create(max_host_bytes, max_entries, true)
    }

    fn create(max_host_bytes: u64, max_entries: usize, compact: bool) -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                stats: JoinResultCacheStats {
                    max_host_bytes,
                    max_entries: max_entries.min(1024),
                    ..Default::default()
                },
                entries: vec![],
            })),
            pool: Arc::default(),
            compact,
        }
    }
    /// Count entries against the limit of `pool`; the first one attached stays.
    pub(crate) fn attach(&self, pool: &QueryPool) {
        if self.pool.set(pool.clone()).is_ok() {
            let cache: Weak<dyn Evict> = Arc::downgrade(&self.state) as _;
            pool.watch(Rank::Join, cache);
        }
    }
    pub fn stats(&self) -> JoinResultCacheStats {
        self.state.lock().unwrap().stats
    }
    /// Remove every idle entry. Active readers keep their own references.
    pub fn clear(&self) {
        let entries = {
            let mut state = self.state.lock().unwrap();
            state.stats.host_bytes = 0;
            state.stats.entries = 0;
            std::mem::take(&mut state.entries)
        };
        drop(entries);
    }
    pub(super) fn enabled(&self) -> bool {
        let s = self.stats();
        s.max_host_bytes != 0 && s.max_entries != 0
    }
    fn max_bytes(&self) -> u64 {
        self.state.lock().unwrap().stats.max_host_bytes
    }
    fn purge(state: &mut State) -> Vec<Arc<Entry>> {
        let mut removed = vec![];
        let mut i = 0;
        while i < state.entries.len() {
            if state.entries[i].key.alive() {
                i += 1;
            } else {
                let e = state.entries.remove(i);
                state.stats.host_bytes -= e.host;
                state.stats.stale += 1;
                removed.push(e);
            }
        }
        state.stats.entries = state.entries.len();
        removed
    }
    fn get(&self, key: &Key) -> Option<Arc<Entry>> {
        let mut state = self.state.lock().unwrap();
        let stale = Self::purge(&mut state);
        let found = state.entries.iter().position(|e| e.key.same(key));
        let result = found.map(|i| {
            let entry = state.entries.remove(i);
            state.entries.push(entry.clone());
            entry
        });
        if result.is_some() {
            state.stats.hits += 1;
        } else {
            state.stats.misses += 1;
        }
        drop(state);
        drop(stale);
        result
    }
    fn refuse(&self) {
        self.state.lock().unwrap().stats.refused += 1;
    }
    fn insert(&self, key: Arc<Key>, partitions: Vec<Vec<RecordBatch>>, payload: u64) {
        let host = payload.saturating_add(key.bytes());
        let mut removed;
        {
            let mut state = self.state.lock().unwrap();
            removed = Self::purge(&mut state);
            if host > state.stats.max_host_bytes || state.stats.max_entries == 0 {
                state.stats.refused += 1;
                return;
            }
            if !key.alive() || state.entries.iter().any(|e| e.key.same(&key)) {
                return;
            }
            while state.stats.host_bytes > state.stats.max_host_bytes - host
                || state.entries.len() >= state.stats.max_entries
            {
                let old = state.entries.remove(0);
                state.stats.host_bytes -= old.host;
                state.stats.evictions += 1;
                removed.push(old);
            }
            let charge = match self.pool.get().map(|pool| pool.cache(host)) {
                None => None,
                Some(Some(charge)) => Some(charge),
                Some(None) => {
                    state.stats.refused += 1;
                    state.stats.entries = state.entries.len();
                    return;
                }
            };
            state.entries.push(Arc::new(Entry {
                key,
                partitions,
                host,
                _charge: charge,
            }));
            state.stats.host_bytes += host;
            state.stats.entries = state.entries.len();
            state.stats.inserts += 1;
        }
        drop(removed);
    }
}

impl fmt::Debug for JoinResultCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("JoinResultCache")
            .field(&self.stats())
            .finish()
    }
}

/// Copies of one execution's partitions until every one completed.
struct Collector {
    storage: Option<SchemaRef>,
    cache: JoinResultCache,
    key: Arc<Key>,
    max_bytes: u64,
    state: Mutex<Collecting>,
}

struct Collecting {
    slots: Vec<Option<Vec<RecordBatch>>>,
    bytes: u64,
    abandoned: bool,
}

impl Collector {
    fn copy_batch(&self, batch: &RecordBatch) -> Option<RecordBatch> {
        let storage = self.storage.as_ref();
        let packed_size = compact::copy_bytes(batch, storage);
        let mut reserved = packed_size.or_else(|| compact::copy_bytes(batch, None))?;
        if !self.reserve(reserved) {
            return None;
        }
        let packed = compact::pack(batch.clone(), storage.filter(|_| packed_size.is_some()));
        // A failed decimal conversion can fall back to the wider original.
        if storage.is_some() && packed_size.is_some() && packed.schema_ref() == batch.schema_ref() {
            let original = compact::copy_bytes(batch, None)?;
            if !self.reserve(original.saturating_sub(reserved)) {
                return None;
            }
            reserved = reserved.max(original);
        }
        let copy = detached(&packed)?;
        let actual = batch_buffers(&copy)
            .values()
            .try_fold(256u64, |n, b| n.checked_add(*b))?;
        if actual < reserved {
            self.state.lock().unwrap().bytes -= reserved - actual;
        } else if actual > reserved && !self.reserve(actual - reserved) {
            return None;
        }
        Some(copy)
    }

    /// Reserve `bytes` of the quota for one copied batch.
    fn reserve(&self, bytes: u64) -> bool {
        let mut s = self.state.lock().unwrap();
        if s.abandoned {
            return false;
        }
        match s.bytes.checked_add(bytes) {
            Some(total) if total <= self.max_bytes => {
                s.bytes = total;
                true
            }
            _ => {
                s.abandoned = true;
                s.slots.iter_mut().for_each(|slot| *slot = None);
                drop(s);
                self.cache.refuse();
                false
            }
        }
    }
    fn abandon(&self) {
        let mut s = self.state.lock().unwrap();
        s.abandoned = true;
        s.slots.iter_mut().for_each(|slot| *slot = None);
    }
    fn finish(&self, partition: usize, batches: Vec<RecordBatch>) {
        let ready = {
            let mut s = self.state.lock().unwrap();
            if s.abandoned || s.slots[partition].is_some() {
                return;
            }
            s.slots[partition] = Some(batches);
            if s.slots.iter().all(Option::is_some) {
                s.abandoned = true;
                let slots = std::mem::take(&mut s.slots);
                Some((slots.into_iter().map(Option::unwrap).collect(), s.bytes))
            } else {
                None
            }
        };
        if let Some((partitions, bytes)) = ready {
            self.cache.insert(self.key.clone(), partitions, bytes);
        }
    }
}

/// Strong while some partition of the execution has not started: a
/// partition can finish and drop its stream before another one starts.
enum Decision {
    Hit(Arc<Entry>),
    Collect(Arc<Collector>),
    Bypass,
    /// Every partition started; streams own the collector.
    Started,
}

enum Run {
    Hit(Arc<Entry>),
    Collect(Arc<Collector>),
    /// Not part of a tracked execution: run without copying.
    Plain,
}

/// One execution: each partition is executed once per task context.
struct Round {
    task: Weak<TaskContext>,
    executed: Vec<bool>,
    decision: Decision,
}

/// Replays a cached join result or its eligible partial aggregate states.
/// On a miss, runs and collects its input.
pub struct CachedJoinResultExec {
    input: Arc<dyn ExecutionPlan>,
    cache: JoinResultCache,
    key: Arc<Key>,
    key_bytes: u64,
    rounds: Mutex<Vec<Round>>,
    metrics: ExecutionPlanMetricsSet,
}

impl fmt::Debug for CachedJoinResultExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CachedJoinResultExec")
            .field("input", &self.input.name())
            .finish()
    }
}

impl CachedJoinResultExec {
    fn new(input: Arc<dyn ExecutionPlan>, cache: JoinResultCache, key: Key) -> Self {
        Self {
            input,
            cache,
            key_bytes: key.bytes(),
            key: Arc::new(key),
            rounds: Mutex::new(vec![]),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }
    /// The same decision for every partition of one execution (task
    /// context), so a replayed partition never meets a live one.
    fn decide(&self, partition: usize, task: &Arc<TaskContext>) -> Run {
        let mut rounds = self.rounds.lock().unwrap();
        // A live round must retain its hit/miss decision until every
        // partition starts, even when many task contexts interleave.
        rounds.retain(|r| r.task.strong_count() > 0 && !matches!(r.decision, Decision::Started));
        if let Some(r) = rounds
            .iter_mut()
            .find(|r| r.task.as_ptr() == Arc::as_ptr(task) && !r.executed[partition])
        {
            r.executed[partition] = true;
            let run = match &r.decision {
                Decision::Hit(e) => Run::Hit(e.clone()),
                Decision::Collect(c) => Run::Collect(c.clone()),
                Decision::Bypass | Decision::Started => Run::Plain,
            };
            if r.executed.iter().all(|&e| e) {
                r.decision = Decision::Started;
            }
            return run;
        }
        // A repeated partition starts a new execution of this task.
        rounds.retain(|r| r.task.as_ptr() != Arc::as_ptr(task));
        let n = self.key.partitions;
        let mut executed = vec![false; n];
        executed[partition] = true;
        let (decision, run) = match self.cache.get(&self.key) {
            Some(entry) if entry.partitions.len() == n => {
                (Decision::Hit(entry.clone()), Run::Hit(entry))
            }
            _ if self.key_bytes >= self.cache.max_bytes() => {
                self.cache.refuse();
                (Decision::Bypass, Run::Plain)
            }
            _ => {
                let storage = if self.cache.compact {
                    compact::schema(&self.schema())
                } else {
                    None
                };
                let metadata = storage.as_ref().map_or(0, |s| 128 + s.fields.size() as u64);
                let c = Arc::new(Collector {
                    storage,
                    cache: self.cache.clone(),
                    key: self.key.clone(),
                    max_bytes: self.cache.max_bytes().saturating_sub(self.key_bytes),
                    state: Mutex::new(Collecting {
                        slots: vec![None; n],
                        bytes: metadata,
                        abandoned: false,
                    }),
                });
                (Decision::Collect(c.clone()), Run::Collect(c))
            }
        };
        let decision = if n == 1 { Decision::Started } else { decision };
        rounds.push(Round {
            task: Arc::downgrade(task),
            executed,
            decision,
        });
        run
    }
}

/// Copies each batch of one live partition; publishes on success only.
struct Tee {
    input: SendableRecordBatchStream,
    collector: Option<Arc<Collector>>,
    partition: usize,
    copies: Vec<RecordBatch>,
}

impl futures::Stream for Tee {
    type Item = Result<RecordBatch>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = &mut *self;
        let item = futures::ready!(this.input.poll_next_unpin(cx));
        match &item {
            Some(Ok(batch)) => {
                if let Some(c) = &this.collector {
                    match c.copy_batch(batch) {
                        Some(copy) => this.copies.push(copy),
                        _ => {
                            c.abandon();
                            this.collector = None;
                            this.copies = vec![];
                        }
                    }
                }
            }
            Some(Err(_)) => {
                if let Some(c) = this.collector.take() {
                    c.abandon();
                }
                this.copies = vec![];
            }
            None => {
                if let Some(c) = this.collector.take() {
                    c.finish(this.partition, std::mem::take(&mut this.copies));
                }
            }
        }
        std::task::Poll::Ready(item)
    }
}

impl DisplayAs for CachedJoinResultExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CachedJoinResultExec")
    }
}

impl ExecutionPlan for CachedJoinResultExec {
    fn name(&self) -> &'static str {
        "CachedJoinResultExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(super::exec::execution(
                "CachedJoinResultExec needs one child",
            ));
        }
        let input = children.remove(0);
        // The key's rules look for the joins under these wrappers.
        let joins = super::direct_join::unwrapped(&input)?;
        Ok(match replay_key(&joins, &self.cache) {
            Some(k) => Arc::new(Self::new(input, self.cache.clone(), k)),
            None => input,
        })
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        let collector = match self.decide(partition, &context) {
            Run::Hit(entry) => {
                let batches = entry.partitions[partition].clone();
                drop(entry);
                MetricBuilder::new(&self.metrics)
                    .counter("result_cache_hit_partitions", partition)
                    .add(1);
                MetricBuilder::new(&self.metrics)
                    .counter("result_cache_rows", partition)
                    .add(batches.iter().map(RecordBatch::num_rows).sum());
                return Ok(Box::pin(RecordBatchStreamAdapter::new(
                    schema.clone(),
                    futures::stream::iter(
                        batches
                            .into_iter()
                            .map(move |b| compact::replay(b, &schema)),
                    ),
                )));
            }
            Run::Collect(c) => Some(c),
            Run::Plain => None,
        };
        let input = self.input.execute(partition, context)?;
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            Tee {
                input,
                collector,
                partition,
                copies: vec![],
            },
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::{
        datasource::MemTable,
        prelude::{SessionConfig, SessionContext},
    };
    use arrow_array::{ArrayRef, Int64Array};

    fn table(values: Vec<i64>) -> RecordBatch {
        RecordBatch::try_from_iter([("k", Arc::new(Int64Array::from(values)) as ArrayRef)]).unwrap()
    }
    async fn plan(a: &RecordBatch, b: &RecordBatch, sql: &str) -> Arc<dyn ExecutionPlan> {
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(2));
        for (name, batch) in [("a", a), ("b", b)] {
            ctx.register_table(
                name,
                Arc::new(MemTable::try_new(batch.schema(), vec![vec![batch.clone()]]).unwrap()),
            )
            .unwrap();
        }
        let plan = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        fn join(p: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
            if p.is::<HashJoinExec>() {
                return Some(p.clone());
            }
            p.children().into_iter().find_map(join)
        }
        join(&plan).unwrap()
    }
    const SQL: &str = "SELECT a.k FROM a JOIN b ON a.k = b.k WHERE a.k > 1";

    #[tokio::test]
    async fn compact_partial_sum_tracks_groups_and_replays_all_partitions() {
        use arrow_array::{Decimal128Array, StringViewArray};
        use datafusion::physical_plan::{collect, displayable};
        let mut config = SessionConfig::new().with_target_partitions(2);
        config
            .options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = false;
        let ctx = SessionContext::new_with_config(config);
        let left = table(vec![1, 2, 2]);
        let right = RecordBatch::try_from_iter([
            (
                "k",
                Arc::new(Int64Array::from(vec![1, 2, 2, 3])) as ArrayRef,
            ),
            (
                "s",
                Arc::new(StringViewArray::from(vec![
                    Some("a"),
                    None,
                    None,
                    Some("unused"),
                ])) as ArrayRef,
            ),
            (
                "t",
                Arc::new(StringViewArray::from(vec![
                    "短",
                    "a long second grouping key",
                    "a long second grouping key",
                    "b",
                ])) as ArrayRef,
            ),
            (
                "x",
                Arc::new(
                    Decimal128Array::from(vec![None, Some(20), Some(30), Some(40)])
                        .with_precision_and_scale(12, 2)
                        .unwrap(),
                ) as ArrayRef,
            ),
        ])
        .unwrap();
        for (name, b) in [("a", left), ("b", right)] {
            ctx.register_table(
                name,
                Arc::new(MemTable::try_new(b.schema(), vec![vec![b.clone()], vec![b]]).unwrap()),
            )
            .unwrap();
        }
        let cache = JoinResultCache::new_compact(1 << 20, 8);
        fn partial(plan: &Arc<dyn ExecutionPlan>) -> bool {
            if let Some(wrapper) = plan.downcast_ref::<CachedJoinResultExec>() {
                return wrapper
                    .input()
                    .downcast_ref::<AggregateExec>()
                    .is_some_and(|a| *a.mode() == AggregateMode::Partial);
            }
            plan.children().into_iter().any(partial)
        }
        for (expr, eligible) in [
            ("sum(x)", true),
            ("sum(x + cast(1 as decimal(12,2)))", true),
            ("sum(x + 1.00)", false),
            ("sum(cast(x as double))", false),
            ("sum(distinct x)", false),
        ] {
            let sql = format!(
                "select s,t,{expr} as amount from a join b on a.k=b.k group by s,t order by s,t"
            );
            let reference = ctx.sql(&sql).await.unwrap().collect().await.unwrap();
            let expected = datafusion::arrow::util::pretty::pretty_format_batches(&reference)
                .unwrap()
                .to_string();
            let hits = cache.stats().hits;
            for _ in 0..2 {
                let plan = ctx
                    .sql(&sql)
                    .await
                    .unwrap()
                    .create_physical_plan()
                    .await
                    .unwrap();
                let plain = wrap(plan.clone(), &JoinResultCache::new(1 << 20, 8)).unwrap();
                assert!(!partial(&plain));
                let adapted = wrap(plan, &cache).unwrap();
                assert_eq!(
                    partial(&adapted),
                    eligible,
                    "{sql}: {}",
                    displayable(adapted.as_ref()).indent(true)
                );
                let rows = collect(adapted, ctx.task_ctx()).await.unwrap();
                assert_eq!(
                    datafusion::arrow::util::pretty::pretty_format_batches(&rows)
                        .unwrap()
                        .to_string(),
                    expected
                );
            }
            if eligible {
                assert_eq!(cache.stats().hits, hits + 1);
            }
        }
        cache.clear();
        assert_eq!(cache.stats().host_bytes, 0);
    }

    #[tokio::test]
    async fn replay_fits_only_with_compaction() {
        use ::datafusion::{physical_plan::collect, prelude::SessionContext};
        use arrow_array::Decimal128Array;
        let ctx = SessionContext::new();
        let keys = table((0..8192).collect());
        let values: ArrayRef = Arc::new(
            Decimal128Array::from_iter((0..8192).map(|i| (i % 7 != 0).then_some(i as i128 - 4096)))
                .with_precision_and_scale(15, 2)
                .unwrap(),
        );
        let a = RecordBatch::try_from_iter([("k", keys.column(0).clone()), ("d", values)]).unwrap();
        let p = plan(&a, &keys, "select a.d from a join b on a.k=b.k").await;
        let quota = 110 * 1024;
        let plain = JoinResultCache::new(quota, 1);
        let compact = JoinResultCache::new_compact(quota, 1);
        let mut results = vec![];
        for cache in [&plain, &compact, &compact] {
            let node = wrap(p.clone(), cache).unwrap();
            let batches = collect(node, ctx.task_ctx()).await.unwrap();
            let mut rows = vec![];
            for batch in batches {
                assert_eq!(batch.schema(), p.schema());
                let array = batch
                    .columns()
                    .iter()
                    .find_map(|a| a.as_any().downcast_ref::<Decimal128Array>())
                    .unwrap();
                rows.extend(array.iter());
            }
            rows.sort_unstable();
            assert_eq!(rows.len(), 8192);
            results.push(rows);
        }
        assert_eq!(results[0], results[1]);
        assert_eq!(results[0], results[2]);
        assert_eq!(plain.stats().refused, 1);
        assert_eq!((compact.stats().inserts, compact.stats().hits), (1, 1));
        assert!(compact.stats().host_bytes <= quota);
    }

    #[tokio::test]
    async fn custom_sum_is_not_a_builtin() {
        use ::datafusion::logical_expr::create_udaf;
        use arrow_schema::DataType;
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
        ctx.register_batch("t", table(vec![1, 2])).unwrap();
        let sql = "select sum(k) from t";
        let builtin = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        assert!(subtree_key(&builtin).is_some());
        ctx.register_udaf(create_udaf(
            "sum",
            vec![DataType::Int64],
            Arc::new(DataType::Int64),
            Volatility::Immutable,
            Arc::new(|_| unreachable!("planning only")),
            Arc::new(vec![DataType::Int64]),
        ));
        let custom = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        assert!(subtree_key(&custom).is_none());
    }

    #[tokio::test]
    async fn keys_track_structure_values_and_release() {
        let a = table(vec![1, 2, 3]);
        let b = table(vec![2, 3, 4]);
        let p = plan(&a, &b, SQL).await;
        let k1 = key(&p).unwrap();
        // Same arrays and plan: same key; another literal or array: different.
        assert!(k1.same(&key(&plan(&a, &b, SQL).await).unwrap()));
        let other = plan(
            &a,
            &b,
            "SELECT a.k FROM a JOIN b ON a.k = b.k WHERE a.k > 2",
        )
        .await;
        assert!(!k1.same(&key(&other).unwrap()));
        let copy = table(vec![1, 2, 3]);
        assert!(!k1.same(&key(&plan(&copy, &b, SQL).await).unwrap()));
        let sliced = a.slice(0, 3);
        assert!(!k1.same(&key(&plan(&sliced, &b, SQL).await).unwrap()));
        // Volatile expressions and limits are boundaries.
        assert!(
            key(&plan(
                &a,
                &b,
                "SELECT a.k FROM a JOIN b ON a.k = b.k WHERE random() < 2"
            )
            .await)
            .is_none()
        );

        let cache = JoinResultCache::new(1 << 20, 4);
        let k1 = Arc::new(k1);
        cache.insert(k1.clone(), vec![vec![table(vec![2])], vec![]], 64);
        assert_eq!(cache.stats().entries, 1);
        assert!(cache.get(&key(&p).unwrap()).is_some());
        // Releasing every owner of a source array makes the entry stale.
        drop((p, other, a));
        let probe = plan(&copy, &b, SQL).await;
        assert!(cache.get(&key(&probe).unwrap()).is_none());
        let s = cache.stats();
        assert_eq!((s.entries, s.stale, s.host_bytes), (0, 1, 0), "{s:?}");
        // A stale key is never inserted.
        cache.insert(k1, vec![vec![], vec![]], 64);
        assert_eq!(cache.stats().entries, 0);
    }

    #[tokio::test]
    async fn quota_and_lru() {
        let b = table(vec![2, 3, 4]);
        let sources: Vec<_> = (0..4).map(|i| table(vec![i, i + 1])).collect();
        let mut keys = vec![];
        for a in &sources {
            keys.push(Arc::new(key(&plan(a, &b, SQL).await).unwrap()));
        }
        let one = keys[0].bytes() + 1000;
        let cache = JoinResultCache::new(one * 2, 8);
        for k in &keys[..3] {
            cache.insert(k.clone(), vec![vec![], vec![]], 1000);
        }
        let s = cache.stats();
        assert_eq!((s.entries, s.evictions), (2, 1), "{s:?}");
        assert!(s.host_bytes <= s.max_host_bytes);
        assert!(cache.get(&keys[0]).is_none());
        assert!(cache.get(&keys[1]).is_some());
        // Over the whole quota: refused, nothing evicted.
        cache.insert(keys[3].clone(), vec![vec![], vec![]], one * 3);
        let s = cache.stats();
        assert_eq!((s.entries, s.refused, s.evictions), (2, 1, 1), "{s:?}");
        cache.clear();
        assert_eq!((cache.stats().entries, cache.stats().host_bytes), (0, 0));
    }
}
