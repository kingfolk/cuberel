//! Whole-query measurements scoped to an identical immutable memory plan.
use super::Placement;
use ::datafusion::{
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    physical_plan::{ExecutionPlan, displayable},
};
use arrow_array::{Array, ArrayRef};
use std::sync::{Arc, Mutex, Weak};
#[derive(Clone, Debug)]
pub struct QueryCostModel {
    capacity: usize,
    entries: Arc<Mutex<Vec<Entry>>>,
    executions: Arc<Mutex<Vec<(Weak<dyn ExecutionPlan>, QueryCostChoice)>>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryCostChoice {
    pub cpu_ns: u64,
    pub adapter_ns: u64,
    pub placement: Placement,
}
/// Capture before executing a plan, whose runtime dynamic filters may change
/// its displayed state. This key retains no strong snapshot references.
#[derive(Clone, Debug)]
pub struct QueryCostKey {
    plan: String,
    arrays: Vec<Weak<dyn Array>>,
}
#[derive(Debug)]
struct Entry {
    plan: String,
    arrays: Vec<Weak<dyn Array>>,
    choice: QueryCostChoice,
}
fn arrays(p: &Arc<dyn ExecutionPlan>, out: &mut Vec<ArrayRef>) -> Option<()> {
    if let Some(source) = p.downcast_ref::<DataSourceExec>() {
        let memory = source.data_source().downcast_ref::<MemorySourceConfig>()?;
        for b in memory.partitions().iter().flatten() {
            out.extend(b.columns().iter().cloned());
        }
        return Some(());
    }
    if p.children().is_empty() {
        return None;
    }
    for child in p.children() {
        arrays(child, out)?;
    }
    Some(())
}
impl QueryCostModel {
    /// Store at most capacity plan measurements. The model holds weak array
    /// references and never keeps the table snapshot alive.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: Arc::new(Mutex::new(Vec::new())),
            executions: Default::default(),
        }
    }
    /// Capture the original CPU plan before executing it. Runtime dynamic
    /// filters may change its displayed state after execution.
    pub fn prepare(&self, plan: &Arc<dyn ExecutionPlan>) -> Option<QueryCostKey> {
        let mut source = Vec::new();
        arrays(plan, &mut source)?;
        if source.is_empty() {
            return None;
        }
        Some(QueryCostKey {
            plan: displayable(plan.as_ref()).indent(true).to_string(),
            arrays: source.iter().map(Arc::downgrade).collect(),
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
        let cpu_ns = median(cpu);
        let adapter_ns = median(adapter);
        let choice = QueryCostChoice {
            cpu_ns,
            adapter_ns,
            placement: if cpu_ns <= adapter_ns {
                Placement::Cpu
            } else {
                Placement::Device
            },
        };
        let mut entries = self.entries.lock().unwrap();
        entries.retain(|e| e.arrays.iter().all(|a| a.strong_count() != 0));
        entries.retain(|e| {
            !(e.plan == key.plan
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
            plan: key.plan.clone(),
            arrays: key.arrays.clone(),
            choice,
        });
        true
    }
    pub(crate) fn remember_cpu(&self, plan: &Arc<dyn ExecutionPlan>, choice: QueryCostChoice) {
        let mut executions = self.executions.lock().unwrap();
        executions.retain(|(p, _)| p.strong_count() != 0);
        if executions.len() >= self.capacity.saturating_mul(4).max(1) {
            executions.remove(0);
        }
        executions.push((Arc::downgrade(plan), choice));
    }
    pub(crate) fn execution_choice(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Option<QueryCostChoice> {
        self.executions
            .lock()
            .unwrap()
            .iter()
            .find(|(p, _)| Weak::ptr_eq(p, &Arc::downgrade(plan)))
            .map(|(_, c)| *c)
            .or_else(|| self.choice(plan))
    }
    pub fn choice(&self, plan: &Arc<dyn ExecutionPlan>) -> Option<QueryCostChoice> {
        let mut source = Vec::new();
        arrays(plan, &mut source)?;
        let text = displayable(plan.as_ref()).indent(true).to_string();
        let mut entries = self.entries.lock().unwrap();
        entries.retain(|e| e.arrays.iter().all(|a| a.strong_count() != 0));
        entries
            .iter()
            .find(|e| {
                e.plan == text
                    && e.arrays.len() == source.len()
                    && e.arrays
                        .iter()
                        .zip(&source)
                        .all(|(a, b)| Weak::ptr_eq(a, &Arc::downgrade(b)))
            })
            .map(|e| e.choice)
    }
}
