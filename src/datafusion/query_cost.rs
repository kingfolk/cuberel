//! Whole-query measurements scoped to an identical immutable memory plan.
use super::Placement;
use ::datafusion::{
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    physical_plan::{ExecutionPlan, displayable},
};
use arrow_array::{Array, ArrayRef};
use std::{
    num::NonZeroU32,
    sync::{Arc, Mutex, Weak},
};
/// Caller-selected execution conditions. "Cached" requires independent
/// evidence that the relevant entries are resident. No cache is probed here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QueryCostPhase {
    First,
    #[default]
    Steady,
    Cached,
}
#[derive(Clone, Copy, Debug)]
enum Basis {
    Phase(QueryCostPhase),
    Executions(NonZeroU32),
}

#[derive(Clone, Debug)]
pub struct QueryCostModel {
    capacity: usize,
    basis: Basis,
    entries: Arc<Mutex<Vec<Entry>>>,
    executions: Arc<Mutex<Vec<(Weak<dyn ExecutionPlan>, QueryCostChoice)>>>,
}
/// Nanoseconds per measured phase, or estimated total nanoseconds for a
/// sequence selected with [`QueryCostModel::for_executions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryCostChoice {
    pub cpu_ns: u64,
    pub adapter_ns: u64,
    pub placement: Placement,
}
impl QueryCostChoice {
    fn new(cpu_ns: u64, adapter_ns: u64) -> Self {
        Self {
            cpu_ns,
            adapter_ns,
            placement: if cpu_ns <= adapter_ns {
                Placement::Cpu
            } else {
                Placement::Device
            },
        }
    }
}

/// Capture before executing a plan, whose runtime dynamic filters may change
/// its displayed state. This key retains no strong snapshot references.
#[derive(Clone, Debug)]
pub struct QueryCostKey {
    plan: String,
    scans: Vec<Scan>,
    arrays: Vec<Weak<dyn Array>>,
}
#[derive(Debug)]
struct Entry {
    phase: QueryCostPhase,
    plan: String,
    scans: Vec<Scan>,
    arrays: Vec<Weak<dyn Array>>,
    choice: QueryCostChoice,
}
// DataSourceExec's display can omit the projection. Include partition
// boundaries and the projected schema without retaining the source data.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Scan {
    projection: Option<Vec<usize>>,
    schema: arrow_schema::SchemaRef,
    batches: Vec<Vec<usize>>,
}
fn arrays<T>(
    scans: &mut Vec<Scan>,
    p: &Arc<dyn ExecutionPlan>,
    out: &mut Vec<T>,
    capture: fn(&ArrayRef) -> T,
) -> Option<()> {
    if let Some(source) = p.downcast_ref::<DataSourceExec>() {
        let memory = source.data_source().downcast_ref::<MemorySourceConfig>()?;
        scans.push(Scan {
            projection: memory.projection().clone(),
            schema: p.schema(),
            batches: memory
                .partitions()
                .iter()
                .map(|part| part.iter().map(|b| b.num_rows()).collect())
                .collect(),
        });
        for b in memory.partitions().iter().flatten() {
            out.extend(b.columns().iter().map(capture));
        }
        return Some(());
    }
    if p.children().is_empty() {
        return None;
    }
    for child in p.children() {
        arrays(scans, child, out, capture)?;
    }
    Some(())
}
impl QueryCostModel {
    /// Store at most capacity plan measurements. The model holds weak array
    /// references and never keeps the table snapshot alive.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            basis: Basis::Phase(QueryCostPhase::Steady),
            entries: Arc::new(Mutex::new(Vec::new())),
            executions: Default::default(),
        }
    }
    /// Select a phase without changing other handles. The capacity is shared
    /// across phases. Only record timings from the selected conditions.
    pub fn for_phase(&self, phase: QueryCostPhase) -> Self {
        Self {
            basis: Basis::Phase(phase),
            executions: Default::default(),
            ..self.clone()
        }
    }
    /// Choose one placement for a first execution and its expected repeats.
    /// The caller supplies the total count, including the first execution.
    /// For each side the estimate is the First median plus `count - 1` times
    /// the Steady median. Record both phases separately via [`Self::for_phase`].
    /// This view is read-only. It never assumes a Cached entry is still valid.
    ///
    /// Only identical plans on the same snapshot match. Missing measurements
    /// or overflowing totals leave placement to the existing rules. Use this
    /// only when later calls resemble the measured steady workload, including
    /// any cache pressure and gaps between calls. No reuse is inferred.
    pub fn for_executions(&self, count: NonZeroU32) -> Self {
        Self {
            basis: Basis::Executions(count),
            executions: Default::default(),
            ..self.clone()
        }
    }

    pub(crate) fn expected_executions(&self) -> Option<NonZeroU32> {
        match self.basis {
            Basis::Executions(n) => Some(n),
            Basis::Phase(_) => None,
        }
    }

    /// Capture the original CPU plan before executing it. Runtime dynamic
    /// filters may change its displayed state after execution.
    pub fn prepare(&self, plan: &Arc<dyn ExecutionPlan>) -> Option<QueryCostKey> {
        let mut source = Vec::new();
        let mut scans = vec![];
        arrays(&mut scans, plan, &mut source, Arc::downgrade)?;
        if source.is_empty() {
            return None;
        }
        Some(QueryCostKey {
            plan: displayable(plan.as_ref()).indent(true).to_string(),
            scans,
            arrays: source,
        })
    }
    /// Convenience method for an unexecuted original CPU plan.
    /// For a plan that will execute, prepare a key first and use record_key.
    pub fn record(&self, plan: &Arc<dyn ExecutionPlan>, cpu: &[u64], adapter: &[u64]) -> bool {
        let Some(key) = self.prepare(plan) else {
            return false;
        };
        self.record_key(&key, cpu, adapter)
    }
    /// Record independently validated paired times in nanoseconds.
    /// Uses the lower median for an even sample count. Callers must keep
    /// the machine, device, partitions and adapter configuration matched.
    pub fn record_key(&self, key: &QueryCostKey, cpu: &[u64], adapter: &[u64]) -> bool {
        let Basis::Phase(phase) = self.basis else {
            return false;
        };
        if self.capacity == 0
            || cpu.is_empty()
            || cpu.len() != adapter.len()
            || cpu.contains(&0)
            || adapter.contains(&0)
            || key.arrays.iter().any(|a| a.strong_count() == 0)
        {
            return false;
        }
        let median = |values: &[u64]| {
            let mut v = values.to_vec();
            v.sort_unstable();
            v[(v.len() - 1) / 2]
        };
        let choice = QueryCostChoice::new(median(cpu), median(adapter));
        let mut entries = self.entries.lock().unwrap();
        entries.retain(|e| e.arrays.iter().all(|a| a.strong_count() != 0));
        entries.retain(|e| {
            !(e.phase == phase
                && e.plan == key.plan
                && e.scans == key.scans
                && e.arrays.len() == key.arrays.len()
                && e.arrays
                    .iter()
                    .zip(&key.arrays)
                    .all(|(a, b)| Weak::ptr_eq(a, b)))
        });
        if entries.len() >= self.capacity {
            entries.remove(0);
        }
        entries.push(Entry {
            phase,
            plan: key.plan.clone(),
            scans: key.scans.clone(),
            arrays: key.arrays.clone(),
            choice,
        });
        true
    }
    pub(crate) fn remember_execution(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        choice: QueryCostChoice,
    ) {
        let mut executions = self.executions.lock().unwrap();
        executions.retain(|(p, _)| p.strong_count() != 0);
        if executions.len() >= self.capacity.saturating_mul(4).max(1) {
            executions.remove(0);
        }
        executions.push((Arc::downgrade(plan), choice));
    }
    /// Choice applied by the optimizer to this plan instance, if tracked.
    /// Does not infer a decision from subsequently recorded measurements.
    pub fn applied_choice(&self, plan: &Arc<dyn ExecutionPlan>) -> Option<QueryCostChoice> {
        self.executions
            .lock()
            .unwrap()
            .iter()
            .find(|(p, _)| Weak::ptr_eq(p, &Arc::downgrade(plan)))
            .map(|(_, c)| *c)
    }
    pub(crate) fn execution_choice(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Option<QueryCostChoice> {
        self.applied_choice(plan).or_else(|| self.choice(plan))
    }
    pub fn choice(&self, plan: &Arc<dyn ExecutionPlan>) -> Option<QueryCostChoice> {
        let phase = match self.basis {
            Basis::Phase(phase) => phase,
            Basis::Executions(_) => QueryCostPhase::First,
        };
        if !self
            .entries
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.phase == phase)
        {
            return None;
        }
        // The borrowed plan owns the arrays throughout lookup. Weak keys
        // prevent address reuse, so no per-array strong/weak clone is needed.
        let mut source = Vec::new();
        let mut scans = vec![];
        arrays(&mut scans, plan, &mut source, Arc::as_ptr)?;
        let text = displayable(plan.as_ref()).indent(true).to_string();
        // Match both phases under one lock so eviction cannot split a lookup.
        let entries = self.entries.lock().unwrap();
        let lookup = |phase| {
            entries
                .iter()
                .find(|e| {
                    e.phase == phase
                        && e.plan == text
                        && e.scans == scans
                        && e.arrays.len() == source.len()
                        && e.arrays
                            .iter()
                            .zip(&source)
                            .all(|(a, b)| std::ptr::addr_eq(a.as_ptr(), *b))
                })
                .map(|e| e.choice)
        };
        let first = lookup(phase)?;
        let Some(count) = self.expected_executions() else {
            return Some(first);
        };
        let repeats = u64::from(count.get() - 1);
        if repeats == 0 {
            return Some(first);
        }
        let steady = lookup(QueryCostPhase::Steady)?;
        let total = |initial: u64, repeat: u64| initial.checked_add(repeat.checked_mul(repeats)?);
        Some(QueryCostChoice::new(
            total(first.cpu_ns, steady.cpu_ns)?,
            total(first.adapter_ns, steady.adapter_ns)?,
        ))
    }
}
