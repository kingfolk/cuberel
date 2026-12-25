//! Explicit placement decisions. No device work, stream polling or cost guessing.
use super::{
    AdapterOptions, CubeAggregateExec, CubeExec, CubeGroupAggregateExec, Unsupported,
    fragment::{Region, reject},
    global::{COST, GlobalPlan, row_bound},
};
use ::datafusion::{
    common::{DataFusionError, Result},
    physical_plan::{
        ExecutionPlan, aggregates::AggregateExec, filter::FilterExec, projection::ProjectionExec,
    },
};
use arrow_schema::SchemaRef;
use std::{fmt, sync::Arc};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlacementMode {
    #[default]
    OptIn,
    CpuOnly,
    /// Every filter/project/global-aggregate candidate must be placeable.
    /// Sources, exchanges, sort/limit and other CPU operators are not candidates.
    RequireCandidates,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    Device,
    Cpu,
}
#[derive(Clone, Debug)]
pub struct PlacementDecision {
    pub fragment_id: String,
    pub node: String,
    pub placement: Placement,
    pub reason: Unsupported,
    pub boundary: Option<Unsupported>,
    pub input_schema: SchemaRef,
    pub output_schema: SchemaRef,
    pub input_partitions: usize,
    pub physical_nodes: usize,
    pub filters: usize,
    pub aggregates: usize,
    pub input_rows_upper_bound: Option<u64>,
    pub output_rows_upper_bound: Option<u64>,
    /// No static per-batch size is assumed. Runtime metrics record the estimate.
    pub estimated_device_bytes: Option<u64>,
    pub fusion: String,
}
#[derive(Clone, Debug)]
pub struct PlacementReport {
    pub mode: PlacementMode,
    pub profiling_mode: Option<super::ProfilingMode>,
    pub batch_policy: Option<super::BatchPolicy>,
    pub aggregate_readback_mode: Option<crate::AggregateReadbackMode>,
    pub aggregate_reduction_mode: Option<crate::AggregateReductionMode>,
    pub input_upload_mode: Option<crate::InputUploadMode>,
    pub input_validity_mode: Option<crate::InputValidityMode>,
    pub device: Option<String>,
    pub semantic_profile: &'static str,
    pub per_request_budget: Option<crate::ResourceBudget>,
    pub shared_limits: Option<super::SharedLimits>,
    /// See [`AdapterOptions::with_row_fragment_placement`].
    pub row_fragment_placement: Option<Placement>,
    /// See [`AdapterOptions::with_min_device_rows`].
    pub min_device_rows: Option<u64>,
    /// See [`AdapterOptions::with_max_device_groups`].
    pub max_device_groups: Option<u64>,
    pub decisions: Vec<PlacementDecision>,
}
impl fmt::Display for PlacementReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "placement={:?}, device={:?}, semantic_profile={}, per_request_budget={:?}, shared_limits={:?}, batch_policy={:?}, aggregate_readback={:?}, aggregate_reduction={:?}, input_upload={:?}, input_validity={:?}, profiling={:?}, row_fragments={:?}, min_device_rows={:?}, max_device_groups={:?}",
            self.mode,
            self.device,
            self.semantic_profile,
            self.per_request_budget,
            self.shared_limits,
            self.batch_policy,
            self.aggregate_readback_mode,
            self.aggregate_reduction_mode,
            self.input_upload_mode,
            self.input_validity_mode,
            self.profiling_mode,
            self.row_fragment_placement,
            self.min_device_rows,
            self.max_device_groups
        )?;
        for d in &self.decisions {
            writeln!(
                f,
                "{} {}: {:?} [{}], boundary={:?}, nodes={}, filters={}, aggregates={}, input_partitions={}, input_rows_upper_bound={:?}, output_rows_upper_bound={:?}, per_batch_device_bytes={:?}, fusion={}; input={:?}; output={:?}",
                d.fragment_id,
                d.node,
                d.placement,
                d.reason,
                d.boundary,
                d.physical_nodes,
                d.filters,
                d.aggregates,
                d.input_partitions,
                d.input_rows_upper_bound,
                d.output_rows_upper_bound,
                d.estimated_device_bytes,
                d.fusion,
                d.input_schema,
                d.output_schema
            )?;
        }
        Ok(())
    }
}
pub fn placement_report(
    plan: Arc<dyn ExecutionPlan>,
    options: &AdapterOptions,
) -> Result<PlacementReport> {
    let mut report = PlacementReport {
        mode: options.placement_mode,
        profiling_mode: options.engine.as_ref().map(|e| e.profiling_mode),
        aggregate_readback_mode: options
            .engine
            .as_ref()
            .map(|e| e.executor.aggregate_readback_mode()),
        aggregate_reduction_mode: options
            .engine
            .as_ref()
            .map(|e| e.executor.aggregate_reduction_mode()),
        input_upload_mode: options
            .engine
            .as_ref()
            .map(|e| e.executor.input_upload_mode()),
        input_validity_mode: options
            .engine
            .as_ref()
            .map(|e| e.executor.input_validity_mode()),
        batch_policy: options.enabled.then_some(options.batch_policy).flatten(),
        device: options
            .engine
            .as_ref()
            .map(|e| e.executor.client.name().to_string()),
        semantic_profile: "df55-i32-v1",
        per_request_budget: options.engine.as_ref().map(|e| e.executor.budget()),
        shared_limits: options.engine.as_ref().map(|e| e.resources.limits()),
        row_fragment_placement: options.engine.as_ref().map(|e| e.row_fragments),
        min_device_rows: options.engine.as_ref().map(|e| e.min_device_rows),
        max_device_groups: options.engine.as_ref().map(|e| e.max_device_groups),
        decisions: Vec::new(),
    };
    let measured = options
        .query_cost_model
        .as_ref()
        .and_then(|m| m.execution_choice(&plan))
        .filter(|c| c.placement == Placement::Cpu);
    let effective = measured.map(|_| options.clone().with_placement_mode(PlacementMode::CpuOnly));
    walk(
        plan,
        "root".into(),
        effective.as_ref().unwrap_or(options),
        &mut report,
    )?;
    if let Some(choice) = measured {
        let scope = options
            .query_cost_model
            .as_ref()
            .and_then(|m| m.expected_executions())
            .map(|n| format!(" total over {n} execution(s)"))
            .unwrap_or_default();
        for decision in &mut report.decisions {
            if decision.reason.code == "disabled" {
                decision.reason = reject(
                    POLICY,
                    format!(
                        "measured query costs{scope} cpu={} ns adapter={} ns",
                        choice.cpu_ns, choice.adapter_ns
                    ),
                );
            }
        }
    }
    Ok(report)
}
fn walk(
    plan: Arc<dyn ExecutionPlan>,
    id: String,
    options: &AdapterOptions,
    report: &mut PlacementReport,
) -> Result<()> {
    let selected = options.enabled
        && options.engine.is_some()
        && options.placement_mode != PlacementMode::CpuOnly;
    let disabled = reject(
        "disabled",
        if options.placement_mode == PlacementMode::CpuOnly {
            "CPU-only placement"
        } else {
            "no enabled executor"
        },
    );
    // An inner hash join the cost model keeps on CPU.
    if selected
        && let Some(engine) = options.engine.as_ref()
        && engine.joins == Placement::Device
        && let Some(cost) = engine.cost_model.as_ref().and_then(|m| m.join(&plan))
        && !cost.device()
    {
        use ::datafusion::physical_plan::ExecutionPlanProperties;
        report.decisions.push(PlacementDecision {
            fragment_id: id.clone(),
            node: plan.name().into(),
            placement: Placement::Cpu,
            reason: cost_reason(&cost),
            boundary: None,
            input_schema: plan.children()[1].schema(),
            output_schema: plan.schema(),
            input_partitions: plan.children()[1].output_partitioning().partition_count(),
            physical_nodes: 1,
            filters: 0,
            aggregates: 0,
            input_rows_upper_bound: row_bound(plan.children()[1], 0).ok(),
            output_rows_upper_bound: row_bound(&plan, 0).ok(),
            estimated_device_bytes: None,
            fusion: "CPU".into(),
        });
    }
    // An aggregate and the joins below it, one operator on the CPU too.
    if selected
        && let Some(engine) = options.engine.as_ref()
        && engine.star_rows > 0
        && engine.group_aggregates != Placement::Cpu
        && let Some(region) = super::star::Region::new(&plan, engine.star_rows)
    {
        use ::datafusion::physical_plan::ExecutionPlanProperties;
        let input = region.input().clone();
        if let Err(mut reason) = region.place(engine) {
            if reason.code == COST {
                reason.detail = format!("kept on CPU by the cost model: {}", reason.detail);
            }
            report.decisions.push(PlacementDecision {
                fragment_id: id.clone(),
                node: plan.name().into(),
                placement: Placement::Cpu,
                reason,
                boundary: None,
                input_schema: input.schema(),
                output_schema: plan.schema(),
                input_partitions: input.output_partitioning().partition_count(),
                physical_nodes: 1,
                filters: 0,
                aggregates: 1,
                input_rows_upper_bound: row_bound(&input, 0).ok(),
                output_rows_upper_bound: row_bound(&plan, 0).ok(),
                estimated_device_bytes: None,
                fusion: "CPU".into(),
            });
            for (i, child) in plan.children().into_iter().enumerate() {
                walk(child.clone(), format!("{id}.{i}"), options, report)?;
            }
            return Ok(());
        }
    }
    let mut boundary = None;
    let mut grouped = false;
    // A grouped candidate's proven groups bound.
    let mut groups = None;
    // What the cost model weighs of an aggregate, and whether it reads a
    // table snapshot.
    let mut work = None;
    let cache = options.engine.as_ref().and_then(|e| e.input_cache.as_ref());
    let candidate = if let Some(exec) = plan.downcast_ref::<CubeGroupAggregateExec>() {
        grouped = true;
        let inspection = exec.inspection();
        groups = Some(inspection.groups_upper_bound);
        Some(Ok((
            exec.plan.input.clone(),
            exec.plan.nodes.len(),
            inspection.filters,
            inspection.aggregates,
            Some(inspection.input_upper_bound),
        )))
    } else if let Some(exec) = plan.downcast_ref::<CubeAggregateExec>() {
        Some(Ok((
            exec.plan.input.clone(),
            exec.plan.nodes.len(),
            exec.plan.inspection.filters,
            exec.plan.inspection.aggregates,
            Some(exec.plan.inspection.input_upper_bound),
        )))
    } else if let Some(exec) = plan.downcast_ref::<CubeExec>() {
        boundary = Some(exec.region.boundary.clone());
        Some(Ok((
            exec.input.clone(),
            exec.region.nodes.len(),
            exec.fragment_filters(),
            0,
            row_bound(&exec.input, 0).ok(),
        )))
    } else if let Some(agg) = plan.downcast_ref::<AggregateExec>() {
        // A grouped aggregate reports why the GROUP BY placement rejects it.
        grouped = !agg.group_expr().is_true_no_grouping();
        Some(
            GlobalPlan::compile_with(
                plan.clone(),
                grouped,
                Some(&super::dictionary::DictionaryCache::default()),
            )
            .map(|p| {
                if grouped {
                    groups = Some(p.groups_upper_bound);
                }
                let workload = if grouped {
                    p.workload(cache)
                } else {
                    p.global_workload(cache, options.rewrites.filter_order)
                };
                work = Some((workload, p.snapshot.is_some()));
                (
                    p.input,
                    p.nodes.len(),
                    p.inspection.filters,
                    p.inspection.aggregates,
                    Some(p.inspection.input_upper_bound),
                )
            }),
        )
    } else if plan.is::<FilterExec>() || plan.is::<ProjectionExec>() {
        Some(
            Region::discover_with(
                plan.clone(),
                Some(&super::dictionary::DictionaryCache::default()),
            )
            .map(|(r, p)| {
                boundary = Some(r.boundary);
                let bound = row_bound(&r.input, 0).ok();
                (r.input, r.nodes.len(), p.filter_count, 0, bound)
            }),
        )
    } else {
        None
    };
    if let Some(candidate) = candidate {
        match candidate {
            Ok((input, nodes, filters, aggregates, bound)) => {
                use ::datafusion::physical_plan::ExecutionPlanProperties;
                let engine = options.engine.as_ref();
                let kept_rows = selected
                    && aggregates == 0
                    && engine.is_some_and(|e| e.row_fragments == Placement::Cpu);
                let model = engine.and_then(|e| e.cost_model.as_ref());
                // A global aggregate is placed by the cost model.
                let costed_global = !grouped && work.is_some() && model.is_some();
                // Same rule as the rewrite: only a proven bound keeps a fragment.
                let kept_small = selected
                    && !kept_rows
                    && !costed_global
                    && bound
                        .zip(engine)
                        .is_some_and(|(b, e)| b < e.min_device_rows);
                let kept_groups = selected
                    && grouped
                    && !plan.is::<CubeGroupAggregateExec>()
                    && engine.is_some_and(|e| e.group_aggregates != Placement::Device);
                // Same rule as the rewrite: a proven groups bound over the limit.
                let kept_many = selected
                    && !kept_groups
                    && groups
                        .zip(engine)
                        .is_some_and(|(g, e)| e.too_many_groups(g, bound.unwrap_or(0)));
                // Same rule as the rewrite: the cost model's estimate.
                let kept_cost = if selected && grouped && !kept_groups && !kept_many {
                    model.and_then(|m| m.group(&input, groups?, &work?.0))
                } else if selected && costed_global {
                    model.and_then(|m| {
                        let (work, snapshot) = work?;
                        m.global(&input, snapshot, &work)
                    })
                } else {
                    None
                }
                .filter(|c| {
                    !plan.is::<CubeGroupAggregateExec>()
                        && !plan.is::<CubeAggregateExec>()
                        && !c.device()
                });
                let kept =
                    kept_rows || kept_small || kept_groups || kept_many || kept_cost.is_some();
                let selected = selected && !kept;
                report.decisions.push(PlacementDecision {
                    fragment_id: id.clone(),
                    node: plan.name().into(),
                    placement: if selected {
                        Placement::Device
                    } else {
                        Placement::Cpu
                    },
                    reason: if selected {
                        reject(
                            "explicit_opt_in",
                            "eligible; runtime capacity/capabilities still checked",
                        )
                    } else if kept_rows {
                        reject(
                            POLICY,
                            "eligible row-output fragment kept on CPU by row fragment placement",
                        )
                    } else if kept_groups {
                        reject(
                            POLICY,
                            "eligible GROUP BY kept on CPU by group aggregate placement",
                        )
                    } else if kept_many {
                        reject(
                            POLICY,
                            "eligible GROUP BY kept on CPU: groups bound above max device groups",
                        )
                    } else if let Some(cost) = &kept_cost {
                        cost_reason(cost)
                    } else if kept_small {
                        reject(
                            POLICY,
                            "eligible fragment kept on CPU: input rows below min device rows",
                        )
                    } else {
                        disabled
                    },
                    boundary,
                    input_schema: input.schema(),
                    output_schema: plan.schema(),
                    input_partitions: input.output_partitioning().partition_count(),
                    physical_nodes: nodes,
                    filters,
                    aggregates,
                    input_rows_upper_bound: bound,
                    output_rows_upper_bound: if aggregates > 0 && !grouped {
                        Some(1)
                    } else {
                        bound
                    },
                    estimated_device_bytes: None,
                    fusion: if aggregates > 0 {
                        "M2 Auto; runtime preflight records actual fusion/fallback".into()
                    } else {
                        "unfused filter/project pipeline".into()
                    },
                });
                return walk(input, format!("{id}.0"), options, report);
            }
            Err(reason) => {
                use ::datafusion::physical_plan::ExecutionPlanProperties;
                report.decisions.push(PlacementDecision {
                    fragment_id: id.clone(),
                    node: plan.name().into(),
                    placement: Placement::Cpu,
                    reason: if !options.enabled || options.placement_mode == PlacementMode::CpuOnly
                    {
                        disabled
                    } else {
                        reason
                    },
                    boundary: None,
                    input_schema: plan
                        .children()
                        .first()
                        .map_or_else(|| plan.schema(), |p| p.schema()),
                    output_schema: plan.schema(),
                    input_partitions: plan
                        .children()
                        .first()
                        .map_or(0, |p| p.output_partitioning().partition_count()),
                    physical_nodes: 1,
                    filters: usize::from(plan.is::<FilterExec>()),
                    aggregates: 0,
                    input_rows_upper_bound: None,
                    output_rows_upper_bound: None,
                    estimated_device_bytes: None,
                    fusion: "CPU".into(),
                });
            }
        }
    }
    for (i, child) in plan.children().into_iter().enumerate() {
        walk(child.clone(), format!("{id}.{i}"), options, report)?;
    }
    Ok(())
}
/// Reason code of an eligible candidate the configured placement policy keeps
/// on CPU; not a failure under [`PlacementMode::RequireCandidates`].
const POLICY: &str = "placement_policy";
/// A candidate the cost model keeps on CPU; a policy choice too.
fn cost_reason(cost: &super::CostEstimate) -> Unsupported {
    reject(
        COST,
        format!("kept on CPU by the cost model: {}", cost.json()),
    )
}
pub(crate) fn require(report: &PlacementReport) -> Result<()> {
    if let Some(d) = report
        .decisions
        .iter()
        .find(|d| d.placement == Placement::Cpu && d.reason.code != POLICY && d.reason.code != COST)
    {
        return Err(DataFusionError::Context(
            format!("Cuberel required candidate {} ({})", d.fragment_id, d.node),
            Box::new(DataFusionError::External(Box::new(d.reason.clone()))),
        ));
    }
    if report.decisions.is_empty() {
        return Err(DataFusionError::Plan(
            "Cuberel required candidates: no candidate fragments".into(),
        ));
    }
    Ok(())
}
