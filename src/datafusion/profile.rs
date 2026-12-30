//! Opt-in query profiles. Record placement in the physical rule itself. The
//! task-local exists only while the caller's planning future is being polled.
use super::{
    AdapterOptions, AdmissionExec, CachedJoinResultExec, CubeAggregateExec, CubeExec,
    CubeGroupAggregateExec, CubeHashJoinExec, JoinResultCache, Placement, SharedSubplanExec,
    Unsupported,
    cost::CostEstimate,
    exec::{Admission, Budget, Engine, execution},
    global::COST,
    snapshot::metric_unit,
};
use crate::trace::QueryTrace;
use ::datafusion::{
    common::Result,
    execution::TaskContext,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::SessionContext,
};
use arrow_array::RecordBatch;
use cubecl::benchmark::Instant;
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fmt,
    fs::OpenOptions,
    io::Write,
    path::Path,
    sync::{Arc, Weak},
    time::Duration,
};

type Plan = Arc<dyn ExecutionPlan>;
struct Scope {
    trace: QueryTrace,
    result: Option<(Weak<dyn ExecutionPlan>, Journal)>,
}
tokio::task_local! { static CURRENT: RefCell<Scope>; }

/// Time a physical planning phase only during an explicit query profile.
pub(super) fn planning_span(name: &str) -> Option<crate::trace::TraceSpan> {
    CURRENT
        .try_with(|scope| scope.borrow().trace.context().span(name))
        .ok()
}

struct Journal {
    engine: Option<Arc<Engine>>,
    results: Option<JoinResultCache>,
    before: Value,
    default_reason: &'static str,
    decisions: BTreeMap<String, Value>,
}

#[derive(Default)]
pub(super) struct Capture(Option<Journal>);
impl Capture {
    pub(super) fn start(options: &AdapterOptions) -> Self {
        Self(
            CURRENT
                .try_with(|scope| {
                    let mut engine = options.engine.clone();
                    let results = options.rewrites.result_cache.clone();
                    let before = shared(engine.as_deref(), results.as_ref());
                    if let Some(engine) = &mut engine
                        && engine.trace.is_none()
                    {
                        Arc::make_mut(engine).trace = Some(scope.borrow().trace.context());
                    }
                    Journal {
                        engine,
                        results,
                        before,
                        default_reason: "native_operator",
                        decisions: BTreeMap::new(),
                    }
                })
                .ok(),
        )
    }

    pub(super) fn engine(&self, original: &Arc<Engine>) -> Arc<Engine> {
        self.0
            .as_ref()
            .and_then(|j| j.engine.as_ref())
            .unwrap_or(original)
            .clone()
    }

    pub(super) fn finish(self, plan: Plan, reason: &'static str) -> Plan {
        if let Some(mut journal) = self.0 {
            journal.default_reason = reason;
            CURRENT.with(|scope| {
                scope.borrow_mut().result = Some((Arc::downgrade(&plan), journal));
            });
        }
        plan
    }
}

/// Record the first failing gate or the successful budget reservation. The
/// ordinary path has no journal, JSON allocations or counter snapshots.
pub(super) struct Candidate<'a> {
    capture: &'a mut Capture,
    id: &'a str,
    name: &'a str,
    budget: &'a Budget,
    cost: Option<Value>,
}
impl<'a> Candidate<'a> {
    pub(super) fn new(
        capture: &'a mut Capture,
        id: &'a str,
        name: &'a str,
        budget: &'a Budget,
    ) -> Self {
        Self {
            capture,
            id,
            name,
            budget,
            cost: None,
        }
    }
    fn record(&mut self, reason: &str, detail: impl FnOnce() -> Value) {
        if let Some(log) = &mut self.capture.0 {
            log.decisions.insert(
                self.id.into(),
                json!({
                    "operator":self.name, "reason":reason, "detail":detail()
                }),
            );
        }
    }
    pub(super) fn enabled(&mut self, placement: Placement) -> bool {
        if placement == Placement::Cpu {
            self.record("placement_policy", || json!("operator class disabled"));
            return false;
        }
        true
    }
    pub(super) fn reject(&mut self, error: &Unsupported) {
        // The cost model's early refusal carries its estimate, as in `cost`.
        self.record(error.code, || {
            (error.code == COST)
                .then(|| serde_json::from_str(&error.detail).ok())
                .flatten()
                .unwrap_or_else(|| json!(error.detail))
        });
    }
    pub(super) fn rows(&mut self, upper: Option<u64>, minimum: u64) -> bool {
        if let Some(rows) = upper
            && rows < minimum
        {
            self.record(
                "below_min_rows",
                || json!({"rows_upper_bound":rows, "minimum":minimum}),
            );
            return false;
        }
        true
    }
    pub(super) fn groups(&mut self, engine: &Engine, groups: u64, rows: u64) -> bool {
        if engine.too_many_groups(groups, rows) {
            self.record("group_limit", || {
                json!({"groups_upper_bound":groups, "rows_upper_bound":rows,
                "max_groups":engine.max_device_groups,"large_group_rows":engine.large_group_rows})
            });
            return false;
        }
        true
    }
    /// Keep the candidate on CPU when its cost estimate favors CPU; no
    /// estimate (no cost model, or an operator it does not cover) passes.
    pub(super) fn cost(&mut self, cost: Option<CostEstimate>) -> bool {
        let Some(cost) = cost else { return true };
        if !cost.device() {
            self.record(COST, || cost.json());
            return false;
        }
        if self.capture.0.is_some() {
            self.cost = Some(cost.json());
        }
        true
    }
    pub(super) fn admit(&mut self, need: Admission) -> bool {
        let remaining = self.budget.remaining();
        let fits = self.budget.take(need);
        let reason = if fits {
            "accepted"
        } else if need.streams > remaining.streams {
            "stream_budget_exceeded"
        } else if need.host_bytes > remaining.host_bytes {
            "host_budget_exceeded"
        } else {
            "device_budget_exceeded"
        };
        let cost = self.cost.take();
        self.record(reason, || {
            json!({
                "required":{"streams":need.streams,"host_bytes":need.host_bytes,
                    "device_bytes":need.device_bytes},
                "available":{"streams":remaining.streams,"host_bytes":remaining.host_bytes,
                    "device_bytes":remaining.device_bytes},
                "cost":cost
            })
        });
        fits
    }
}

// Cache counters and resource high water marks belong to the shared objects,
// even when another query runs during the capture interval.
fn shared(engine: Option<&Engine>, results: Option<&JoinResultCache>) -> Value {
    let results = results.map(|c| {
        let s = c.stats();
        json!({"hits":s.hits,"misses":s.misses,"evictions":s.evictions,"entries":s.entries,
            "host_bytes":s.host_bytes,"max_host_bytes":s.max_host_bytes})
    });
    let Some(e) = engine else {
        return results.map_or(Value::Null, |results| json!({"result":results}));
    };
    let r = e.resources.snapshot();
    let l = e.resources.limits();
    json!({
        "limits":{"streams":l.max_streams,"requests":l.max_requests,"device_requests":l.max_device_requests,
            "host_bytes":l.max_host_bytes,"device_bytes":l.max_device_bytes},
        "resources":{"streams":r.active_streams,"requests":r.active_requests,
            "host_bytes":r.host_bytes,"device_bytes":r.device_bytes,
            "peak_host_bytes":r.peak_host_bytes,"peak_device_bytes":r.peak_device_bytes,
            "peak_requests":r.peak_requests,"rejected_reservations":r.rejected_reservations,
            "completed_requests":r.completed_requests,"failed_streams":r.failed_streams,
            "canceled_streams":r.canceled_streams,"poisoned":r.poisoned},
        "input": e.input_cache.as_ref().map(|c| {
            let s=c.stats();
            json!({"hits":s.hits,"misses":s.misses,"evictions":s.evictions,"entries":s.entries,
                "bytes":s.bytes,"capacity_bytes":s.capacity_bytes,"invalidations":s.invalidations})
        }),
        "build": e.resident_build_cache.as_ref().map(|c| {
            let s=c.stats();
            json!({"hits":s.hits,"misses":s.misses,"evictions":s.evictions,"entries":s.entries,
                "host_bytes":s.host_bytes,"device_bytes":s.device_bytes,
                "max_host_bytes":s.max_host_bytes,"max_device_bytes":s.max_device_bytes})
        }),
        "result": results,
    })
}

/// One freshly planned query, consumed by either explanation or execution.
pub struct ProfiledQuery {
    plan: Plan,
    /// What the rule returned.
    root: Weak<dyn ExecutionPlan>,
    task: Arc<TaskContext>,
    journal: Journal,
    trace: QueryTrace,
    planning: Duration,
}

/// The same physical plan and batches used to produce an analyzed profile.
pub struct QueryAnalysis {
    pub plan: Plan,
    pub batches: Vec<RecordBatch>,
    pub profile: QueryProfile,
}

impl ProfiledQuery {
    /// Plan a read-only SQL query using a session registered with Cuberel.
    /// Capture up to 20,000 host spans. An explicit adapter trace takes
    /// precedence for worker spans. No stream is polled by this method.
    pub async fn plan(ctx: &SessionContext, sql: &str) -> Result<Self> {
        let trace = QueryTrace::new(20_000);
        let start = Instant::now();
        let scope = Scope {
            trace: trace.clone(),
            result: None,
        };
        let (plan, root, journal) = CURRENT
            .scope(RefCell::new(scope), async {
                let span = trace.context().span("planning");
                let plan = ctx
                    .sql_with_options(
                        sql,
                        ::datafusion::prelude::SQLOptions::new()
                            .with_allow_ddl(false)
                            .with_allow_dml(false)
                            .with_allow_statements(false),
                    )
                    .await?
                    .create_physical_plan()
                    .await?;
                drop(span);
                let result = CURRENT.with(|s| s.borrow_mut().result.take());
                let Some((root, journal)) = result else {
                    return Err(execution(
                        "query profile requires a registered Cuberel adapter",
                    ));
                };
                if !root.ptr_eq(&Arc::downgrade(&admitted(&plan))) {
                    return Err(execution("physical plan changed after the Cuberel rule"));
                }
                Ok((plan, root, journal))
            })
            .await?;
        Ok(Self {
            plan,
            root,
            journal,
            task: ctx.task_ctx(),
            trace,
            planning: start.elapsed(),
        })
    }

    /// Explain placement without collecting results.
    pub fn explain_gpu(self) -> QueryProfile {
        self.report(None)
    }

    /// Execute just once, retaining DataFusion's collection errors.
    pub async fn analyze(self) -> Result<QueryAnalysis> {
        let span = self.trace.context().span("collect");
        let start = Instant::now();
        let batches = collect(self.plan.clone(), self.task.clone()).await?;
        let elapsed = start.elapsed();
        drop(span);
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        Ok(QueryAnalysis {
            plan: self.plan.clone(),
            batches,
            profile: self.report(Some((elapsed, rows))),
        })
    }

    fn report(mut self, execution: Option<(Duration, usize)>) -> QueryProfile {
        self.trace.seal();
        // A query that ran out of memory ran as another plan, without the rule.
        let plan = admitted(&self.plan);
        if !self.root.ptr_eq(&Arc::downgrade(&plan)) {
            self.journal.decisions.clear();
            self.journal.default_reason = "memory_retry";
        }
        let engine = self.journal.engine.as_deref();
        let after = shared(engine, self.journal.results.as_ref());
        let mut nodes = Vec::new();
        let mut pending = vec![(plan, "root".to_owned(), "root".to_owned())];
        while let Some((plan, id, path)) = pending.pop() {
            // Cache/share wrappers are inserted after placement. Device IDs
            // survive rebuilding and a possible hash repartition above GROUP BY.
            let fragment = fragment_id(&plan);
            let wrapper = plan.is::<CachedJoinResultExec>()
                || plan.is::<SharedSubplanExec>()
                || plan.is::<super::SharedViewsExec>()
                || plan.is::<super::DirectBuildExec>();
            let key = fragment.unwrap_or(&path);
            let decision = self.journal.decisions.get(key).filter(|d| {
                if fragment.is_some() {
                    d["reason"] == "accepted"
                } else {
                    d["operator"] == plan.name() && d["reason"] != "accepted"
                }
            });
            let reason = if let Some(d) = decision {
                d["reason"].as_str().unwrap_or("unknown")
            } else if wrapper {
                "reuse_wrapper"
            } else if plan.is::<super::clustered::ClusteredAggregateExec>() {
                "clustered_aggregate"
            } else if plan.is::<super::radix::RadixAggregateExec>() {
                "radix_aggregate"
            } else if plan.is::<super::sort::RadixSortExec>() {
                "radix_sort"
            } else if plan.is::<super::first_rows::FirstRowsExec>() {
                "first_rows"
            } else if plan.is::<super::recursion::RecursionExec>() {
                "direct_recursion"
            } else if plan.is::<super::window::DirectWindowExec>() {
                "direct_window"
            } else if plan.is::<super::fused::FusedAggregateExec>() {
                "fused_aggregate"
            } else if plan.is::<super::KeyBitmapJoinExec>() || plan.is::<super::KeyFilterExec>() {
                "key_bitmap_join"
            } else if fragment.is_some() {
                "existing_fragment"
            } else {
                self.journal.default_reason
            };
            let metrics = if execution.is_some() {
                metrics(&plan)
            } else {
                Vec::new()
            };
            nodes.push(json!({"id":id,"name":plan.name(),"fragment":fragment,
                "placement":if fragment.is_some() {"device"} else {"cpu"},
                "reason":reason,"detail":decision.map(|d| &d["detail"]),
                "description":displayable(plan.as_ref()).one_line().to_string(),
                "metrics":metrics}));
            for (index, child) in plan.children().into_iter().enumerate().rev() {
                let child_path = if wrapper {
                    key.to_owned()
                } else {
                    format!("{key}.{index}")
                };
                pending.push((child.clone(), format!("{id}.{index}"), child_path));
            }
        }
        QueryProfile(json!({
            "format":"cuberel-query-v1","mode":if execution.is_some() {"analyze"} else {"explain"},
            "backend":engine.map(|e| e.executor.client.name().to_string()),
            "profiling":engine.map(|e| format!("{:?}",e.profiling_mode)),
            "planning_ns":self.planning.as_nanos() as u64,
            "collect_ns":execution.map(|(t,_)|t.as_nanos() as u64),
            "output_rows":execution.map(|(_,n)|n), "nodes":nodes,
            "decisions":self.journal.decisions,"shared_before":self.journal.before,
            "shared_after":after, "trace":self.trace.snapshot()
        }))
    }
}

/// The plan that runs under a memory limit, or `plan` itself without one.
fn admitted(plan: &Plan) -> Plan {
    match plan.downcast_ref::<AdmissionExec>() {
        Some(admission) => admission.plan(),
        None => plan.clone(),
    }
}

fn fragment_id(plan: &Plan) -> Option<&str> {
    if let Some(e) = plan.downcast_ref::<CubeExec>() {
        Some(&e.id)
    } else if let Some(e) = plan.downcast_ref::<CubeAggregateExec>() {
        Some(&e.id)
    } else if let Some(e) = plan.downcast_ref::<CubeGroupAggregateExec>() {
        Some(&e.id)
    } else {
        plan.downcast_ref::<CubeHashJoinExec>()
            .map(|e| e.id.as_str())
    }
}

fn metrics(plan: &Plan) -> Vec<Value> {
    let mut out = Vec::new();
    if let Some(set) = plan.metrics() {
        for m in set.iter() {
            let value = m.value();
            if let Some(unit) = metric_unit(value) {
                out.push(
                    json!({"name":value.name(),"value":value.as_usize(),"unit":unit,
                    "partition":m.partition(),"labels":format!("{:?}",m.labels())}),
                );
            }
        }
    }
    out
}

/// Versioned diagnostics with no retained plan, arrays or device buffers.
#[derive(Clone, Debug)]
pub struct QueryProfile(Value);
impl QueryProfile {
    pub fn json(&self) -> &Value {
        &self.0
    }
    /// Refuse to overwrite an existing profile.
    pub fn write_new(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer(&mut writer, &self.0)?;
        writer.flush()
    }
}
impl fmt::Display for QueryProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} | backend={} | planning={} ns",
            self.0["mode"].as_str().unwrap(),
            self.0["backend"].as_str().unwrap_or("DataFusion"),
            self.0["planning_ns"]
        )?;
        if !self.0["collect_ns"].is_null() {
            write!(
                f,
                " | collect={} ns | rows={}",
                self.0["collect_ns"], self.0["output_rows"]
            )?;
        }
        writeln!(f)?;
        for n in self.0["nodes"].as_array().unwrap() {
            let depth = n["id"].as_str().unwrap().matches('.').count();
            write!(
                f,
                "{:indent$}{}  {}  {}",
                "",
                n["name"].as_str().unwrap(),
                n["placement"].as_str().unwrap(),
                n["reason"].as_str().unwrap(),
                indent = depth * 2
            )?;
            if !n["detail"].is_null() {
                write!(f, "  {}", n["detail"])?;
            }
            // Only additive metrics. Time here is partition work, never elapsed query time.
            for key in [
                "output_rows",
                "observed_launches",
                "observed_upload_bytes",
                "observed_readback_bytes",
                "elapsed_compute",
                "stream_wall",
            ] {
                if let Some(sum) = n["metrics"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|m| m["name"] == key)
                    .filter_map(|m| m["value"].as_u64())
                    .reduce(u64::saturating_add)
                {
                    let unit = if matches!(key, "elapsed_compute" | "stream_wall") {
                        "_sum_ns"
                    } else {
                        ""
                    };
                    write!(f, "  {key}{unit}={sum}")?;
                }
            }
            writeln!(f)?;
        }
        Ok(())
    }
}
