//! Star aggregates on the device: what [`super::fused`] does on the CPU for a
//! table filtered and grouped by the rows of small ones, in the kernel of the
//! device's GROUP BY ([`crate::group_kernel`]).
//!
//! The small tables are read on the host, and each becomes the same map from
//! the values of its key to numbers. A row of the large table is looked up in
//! all of them, one inside the other's branch, and the numbers it finds make up
//! the one word its group is known by.
//!
//! The large table's side is compiled as an aggregate of its own
//! ([`GlobalPlan`]), grouped by the keys of the joins: that proves their ranges
//! and gives a program for each. Which side runs the query is the cost model's
//! choice ([`super::CostModel`]).
use super::{
    Unsupported,
    cost::{CostEstimate, StarWork},
    estimate,
    exec::Engine,
    fragment::reject,
    fused::{self, Star, lookup::Lookup, lookup::Table},
    global::{COST, GlobalPlan, KeyOutput, Prune},
    group::CubeGroupAggregateExec,
    lineage,
};
use crate::{KernelProgram, group::StarMap};
use ::datafusion::{
    common::Result,
    execution::TaskContext,
    physical_expr::expressions::Column,
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, ReplaceChildrenOptions,
        aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy},
        coalesce_partitions::CoalescePartitionsExec,
        execution_plan::reset_plan_states,
        filter::FilterExec,
        repartition::RepartitionExec,
    },
};
use arrow_array::ArrayRef;
use std::{fmt, sync::Arc};

type Placement<T> = std::result::Result<T, Unsupported>;

/// The values of a device word.
const WORDS: i128 = 1 << 32;

/// A two-phase aggregate whose first phase is a star aggregate.
pub(crate) struct Region {
    /// The final aggregate, whose first phase is a [`fused`] one.
    pub(crate) root: Arc<dyn ExecutionPlan>,
    star: Star,
    /// The keys each lookup would have without filters, and the part of all
    /// rows that find one.
    passing: Vec<(f64, f64)>,
}

impl Region {
    /// `root`, whose input may have `min_rows` rows or more, when it is one.
    pub(crate) fn new(root: &Arc<dyn ExecutionPlan>, min_rows: u64) -> Option<Self> {
        let last = root.downcast_ref::<AggregateExec>()?;
        if !matches!(
            last.mode(),
            AggregateMode::Final | AggregateMode::FinalPartitioned
        ) || last.limit_options().is_some()
        {
            return None;
        }
        let mut between = vec![root.clone()];
        let mut plan = last.input().clone();
        while plan.is::<RepartitionExec>() || plan.is::<CoalescePartitionsExec>() {
            if plan.fetch().is_some() {
                return None;
            }
            between.push(plan.clone());
            plan = plan.children()[0].clone();
        }
        let (partial, star) = fused::with_joins(&plan, min_rows)?;
        let options = || ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
        let mut root = partial;
        for node in between.into_iter().rev() {
            root = node.replace_children(vec![root], options()).ok()?;
        }
        let passing = star.lookups.iter().map(Lookup::passing);
        Some(Self {
            root,
            passing: passing.collect::<Option<_>>()?,
            star,
        })
    }

    /// The large table.
    pub(crate) fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.star.input
    }

    /// Its rows that the filters keep.
    fn filtered(&self) -> Result<Arc<dyn ExecutionPlan>> {
        let input = self.star.input.clone();
        Ok(match &self.star.predicate {
            Some(predicate) => Arc::new(FilterExec::try_new(predicate.clone(), input)?),
            None => input,
        })
    }

    /// Its device operator, unless the cost model keeps it on the CPU (the
    /// reason carries the estimate) or the device does not support it.
    pub(crate) fn place(self, engine: &Arc<Engine>) -> Placement<CubeGroupAggregateExec> {
        let model = engine.cost_model.as_ref();
        let model = model.zip(self.work(engine.input_cache.is_some()));
        let input = self.star.input.clone();
        let decide = |cost: Option<CostEstimate>| match cost {
            Some(cost) if !cost.device() => Err(reject(COST, cost.json().to_string())),
            cost => Ok(cost),
        };
        // In the device's favor, before anything is read to compile it.
        decide(model.map(|(model, work)| model.star(&input, &work)))?;
        let mut exec = CubeGroupAggregateExec::try_star(self, engine.clone())?;
        exec.cost = decide(model.map(|(model, work)| {
            let read = exec.plan.workload(engine.input_cache.as_ref());
            let work = StarWork {
                columns: read.columns,
                device_aggregates: read.device_aggregates,
                resident: read.resident,
                ..work
            };
            model.star(&input, &work)
        }))?;
        Ok(exec)
    }

    /// The most that may speak for the device, before anything is read to
    /// find out what does; `None` without an estimate of the rows.
    fn work(&self, cached: bool) -> Option<StarWork> {
        let rows = estimate::rows(&self.star.input)?;
        let filtered = estimate::rows(&self.filtered().ok()?)?;
        let read = super::global::snapshot(&self.star.input);
        let order = order(self.passing.iter().map(|&(_, part)| (part, 0)));
        let (mut kept, mut looked) = (filtered, 0.0);
        for l in order {
            looked += kept;
            kept *= self.passing[l].1;
        }
        let aggregates = self.star.aggregates.len();
        Some(StarWork {
            rows,
            looked,
            kept,
            filtered: self.star.predicate.is_some(),
            columns: self.star.columns,
            sql_aggregates: aggregates,
            device_aggregates: aggregates,
            resident: f64::from(u8::from(cached && read.is_some())),
            narrow: read.is_some_and(|read| read.narrow),
        })
    }
}

/// The lookups by the part of rows that passes each and the bytes of its map,
/// in the order to look them up in: the ones that drop most for their time
/// first.
fn order(lookups: impl Iterator<Item = (f64, usize)>) -> Vec<usize> {
    let rank = |(part, bytes): (f64, usize)| {
        // A map that leaves the caches takes longer.
        let time = 1.0 + bytes as f64 / f64::from(4 << 20);
        time / (1.0 - part).max(1e-6)
    };
    let ranks: Vec<f64> = lookups.map(rank).collect();
    let mut order: Vec<usize> = (0..ranks.len()).collect();
    order.sort_by(|&a, &b| ranks[a].total_cmp(&ranks[b]));
    order
}

/// A join of a star aggregate.
#[derive(Debug)]
struct Join {
    lookup: Lookup,
    /// The device word of a row's key, and the key of word 0.
    key: KernelProgram,
    base: i64,
    /// The least and the greatest key of a row.
    range: (i128, i128),
    /// The keys there would be without filters.
    keys: f64,
}

/// How the device computes a [`Region`], together with the [`GlobalPlan`] of
/// the large table's side.
#[derive(Debug)]
pub(crate) struct StarPlan {
    root: Arc<dyn ExecutionPlan>,
    input: Arc<dyn ExecutionPlan>,
    joins: Vec<Join>,
    /// See [`Star::keys`].
    keys: Vec<(usize, usize)>,
}

/// The tables of one execution.
pub(crate) struct Tables {
    /// By join.
    tables: Vec<Table>,
    order: Vec<usize>,
    /// What each table's digit of a group's word is multiplied by.
    weights: Vec<u32>,
    /// The most groups there can be.
    pub(crate) groups: u64,
}

impl fmt::Debug for Tables {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tables({} groups)", self.groups)
    }
}

impl StarPlan {
    pub(crate) fn new(region: Region, engine: &Engine) -> Placement<(Self, GlobalPlan)> {
        let of = |e: ::datafusion::common::DataFusionError| reject("star", e.to_string());
        let star = &region.star;
        let schema = star.input.schema();
        let keys = star.lookups.iter().enumerate().map(|(i, lookup)| {
            let column = Column::new(schema.field(lookup.key).name(), lookup.key);
            (Arc::new(column) as _, format!("key{i}"))
        });
        let side = AggregateExec::try_new(
            AggregateMode::SinglePartitioned,
            PhysicalGroupBy::new_single(keys.collect()),
            star.aggregates.clone(),
            vec![None; star.aggregates.len()],
            region.filtered().map_err(of)?,
            schema,
        );
        let mut plan = GlobalPlan::compile_for(
            Arc::new(side.map_err(of)?),
            true,
            Some(engine.dictionaries.as_ref()),
            Prune {
                device: Some(&engine.executor),
                ..Prune::default()
            },
        )?;
        let programs = std::mem::take(&mut plan.key_words);
        if programs.len() != star.lookups.len() {
            return Err(reject("range_unproven", "a join key of more than a word"));
        }
        let mut joins = vec![];
        let lookups = star.lookups.iter().zip(&region.passing);
        for ((key, output), (lookup, &(keys, _))) in
            programs.into_iter().zip(&plan.key_outputs).zip(lookups)
        {
            let base = match output {
                KeyOutput::Int32 | KeyOutput::Date32 => 0,
                KeyOutput::Narrow { base, .. } => i64::try_from(*base)
                    .map_err(|_| reject("range_unproven", "a join key's offset"))?,
                KeyOutput::Dictionary(_)
                | KeyOutput::Boolean
                | KeyOutput::Listed { .. }
                | KeyOutput::Wide { .. } => {
                    return Err(reject("unsupported_type", "a join key of this type"));
                }
            };
            let range = match lineage::column_range(&star.input, lookup.key, 0) {
                Some(range) => (range.lo, range.hi),
                None if base == 0 => (i32::MIN.into(), i32::MAX.into()),
                None => return Err(reject("range_unproven", "a join key")),
            };
            joins.push(Join {
                lookup: lookup.clone(),
                key,
                base,
                range,
                keys,
            });
        }
        let aggregates: Vec<_> = (plan.specs.iter())
            .map(|(name, aggregate)| (name.as_str(), aggregate.clone()))
            .collect();
        let programs: Vec<_> = joins.iter().map(|join| join.key.clone()).collect();
        if !crate::group::star_fits(
            &engine.executor,
            &programs,
            &plan.filter_programs,
            &aggregates,
            plan.columns.len(),
        ) {
            return Err(reject("fragment_limit", "more than one kernel holds"));
        }
        // The word its lookups make up is the only key.
        plan.keys.clear();
        plan.packed_keys = None;
        plan.groups_upper_bound = super::global::row_bound(&region.root, 0)?;
        let plan_of = Self {
            root: region.root,
            input: region.star.input,
            joins,
            keys: region.star.keys,
        };
        Ok((plan_of, plan))
    }

    /// The region it computes.
    pub(crate) fn source_plan(&self) -> &Arc<dyn ExecutionPlan> {
        &self.root
    }

    /// The names of the joined columns.
    pub(crate) fn names(&self) -> String {
        let schema = self.input.schema();
        let names = self.joins.iter().map(|join| {
            let build = join.lookup.build.schema();
            let key = schema.field(join.lookup.key).name();
            format!("{key} = {}", build.field(join.lookup.build_key).name())
        });
        names.collect::<Vec<_>>().join(", ")
    }

    /// Whether it has one group, if no row is left either.
    pub(crate) fn global(&self) -> bool {
        self.keys.is_empty()
    }

    /// The small tables, which are inputs next to the large one.
    pub(crate) fn builds(&self) -> impl Iterator<Item = &Arc<dyn ExecutionPlan>> {
        self.joins.iter().map(|join| &join.lookup.build)
    }

    /// The region over other inputs: the large one, whose partitions may be
    /// coalesced, and the small ones.
    pub(crate) fn over(
        &self,
        inputs: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let mut inputs = inputs;
        if let Some(coalesce) = inputs[0].downcast_ref::<CoalescePartitionsExec>()
            && !self.input.is::<CoalescePartitionsExec>()
        {
            inputs[0] = coalesce.input().clone();
        }
        let old: Vec<_> = [&self.input].into_iter().chain(self.builds()).collect();
        fused::replace_inputs(&self.root, &old, &inputs)
    }

    /// The region as the CPU runs it.
    pub(crate) fn fallback(&self) -> Result<Arc<dyn ExecutionPlan>> {
        merged(reset_plan_states(self.root.clone())?)
    }

    /// Read the small tables; `None` when the device cannot look rows up in
    /// them, which their values decide.
    pub(crate) async fn collect(&self, task: &Arc<TaskContext>) -> Result<Option<Tables>> {
        let tables = self.joins.iter().map(|j| Table::collect(&j.lookup, task));
        let tables = futures::future::try_join_all(tables).await?;
        let Some(tables) = tables.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        for (join, table) in self.joins.iter().zip(&tables) {
            // As words, keys this far from the table's look like its own.
            let low = i128::from(table.low);
            let (least, most) = (join.range.0 - low, join.range.1 - low);
            if least + WORDS < table.numbers.len() as i128 || most >= WORDS {
                return Ok(None);
            }
        }
        let mut weights = vec![];
        let mut groups = 1_u64;
        for table in &tables {
            weights.push(groups as u32);
            groups = groups.saturating_mul(table.last.max(1) as u64);
            if groups > i32::MAX as u64 {
                return Ok(None);
            }
        }
        let passing = self.joins.iter().zip(&tables);
        let order = order(passing.map(|(j, t)| (t.rows as f64 / j.keys, t.bytes())));
        Ok(Some(Tables {
            tables,
            order,
            weights,
            groups,
        }))
    }

    /// What the device looks rows up in, in order.
    pub(crate) fn maps(&self, tables: &Tables) -> Vec<StarMap> {
        let map = |&l: &usize| {
            let (join, table) = (&self.joins[l], &tables.tables[l]);
            StarMap {
                key: join.key.clone(),
                numbers: table.numbers.clone(),
                low: table.low.wrapping_sub(join.base) as i32,
                weight: tables.weights[l],
            }
        };
        tables.order.iter().map(map).collect()
    }

    /// The key columns of the groups with these words.
    pub(crate) fn keys(&self, tables: &Tables, words: &[Option<i32>]) -> Result<Vec<ArrayRef>> {
        let mut arrays = vec![];
        for &(l, column) in &self.keys {
            let (lookup, table) = (&self.joins[l].lookup, &tables.tables[l]);
            let digit = |word: &Option<i32>| {
                let word = word.unwrap_or_default() as u32 / tables.weights[l];
                word as usize % table.last.max(1) + 1
            };
            let numbers: Vec<usize> = words.iter().map(digit).collect();
            let schema = lookup.build.schema();
            let data_type = schema.field(lookup.columns[column]).data_type();
            arrays.push(table.array(column, data_type, &numbers)?);
        }
        Ok(arrays)
    }
}

/// `plan` in one partition.
pub(crate) fn merged(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(match plan.output_partitioning().partition_count() {
        1 => plan,
        _ => Arc::new(CoalescePartitionsExec::new(plan)),
    })
}

impl Tables {
    pub(crate) fn bytes(&self) -> u64 {
        self.tables.iter().map(|table| table.bytes() as u64).sum()
    }
}
