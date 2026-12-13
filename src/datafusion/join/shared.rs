//! Share immutable builds only while executions of the same task overlap.
use super::{BuildState, CubeHashJoinExec, SharedBuild};
use crate::datafusion::{CubeExec, exec::Engine};
use ::datafusion::{
    common::JoinType,
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::TaskContext,
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{ExecutionPlan, coalesce_partitions::CoalescePartitionsExec},
};
use std::sync::{Arc, Mutex, Weak};
#[derive(Default, Debug)]
pub(crate) struct BuildCache(Mutex<Vec<Entry>>);
#[derive(Debug)]
struct Entry {
    task: Weak<TaskContext>,
    engine: Weak<Engine>,
    source: Weak<dyn ExecutionPlan>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    state: Weak<BuildState>,
}
fn same(a: &Arc<dyn ExecutionPlan>, b: &Arc<dyn ExecutionPlan>) -> bool {
    if a.schema() != b.schema() || a.fetch().is_some() || b.fetch().is_some() {
        return false;
    }
    if let (Some(x), Some(y)) = (
        a.downcast_ref::<CoalescePartitionsExec>(),
        b.downcast_ref::<CoalescePartitionsExec>(),
    ) {
        return same(x.input(), y.input());
    }
    if let (Some(x), Some(y)) = (a.downcast_ref::<CubeExec>(), b.downcast_ref::<CubeExec>()) {
        return x.fragment.roots == y.fragment.roots && same(&x.input, &y.input);
    }
    let (Some(x), Some(y)) = (
        a.downcast_ref::<DataSourceExec>(),
        b.downcast_ref::<DataSourceExec>(),
    ) else {
        return false;
    };
    let (Some(x), Some(y)) = (
        x.data_source().downcast_ref::<MemorySourceConfig>(),
        y.data_source().downcast_ref::<MemorySourceConfig>(),
    ) else {
        return false;
    };
    x.projection() == y.projection()
        && x.partitions().len() == y.partitions().len()
        && x.partitions().iter().zip(y.partitions()).all(|(p, q)| {
            p.len() == q.len()
                && p.iter().zip(q).all(|(l, r)| {
                    l.num_rows() == r.num_rows()
                        && l.num_columns() == r.num_columns()
                        && l.columns()
                            .iter()
                            .zip(r.columns())
                            .all(|(l, r)| Arc::ptr_eq(l, r))
                })
        })
}
impl BuildCache {
    pub(super) fn get(
        &self,
        exec: &CubeHashJoinExec,
        ctx: &Arc<TaskContext>,
        create: impl FnOnce() -> SharedBuild,
    ) -> (SharedBuild, bool) {
        let j = exec.hash_join();
        if *j.join_type() != JoinType::Inner
            || j.filter().is_some()
            || CubeHashJoinExec::partitioned(j)
            || !j.on().iter().all(|(l, _)| l.is::<Column>())
            || !same(j.left(), j.left())
        {
            return (create(), false);
        }
        let keys: Vec<_> = j.on().iter().map(|(l, _)| l.clone()).collect();
        let mut entries = self.0.lock().unwrap();
        entries.retain(|e| {
            e.state.strong_count() != 0
                && e.task.strong_count() != 0
                && e.source.strong_count() != 0
                && e.engine.strong_count() != 0
        });
        for e in entries.iter() {
            if e.task.as_ptr() == Arc::as_ptr(ctx)
                && e.engine.as_ptr() == Arc::as_ptr(&exec.engine)
                && e.keys == keys
                && let Some(source) = e.source.upgrade()
                && same(&source, j.left())
                && let Some(state) = e.state.upgrade()
            {
                return (state, true);
            }
        }
        let state = create();
        if entries.len() < 64 {
            entries.push(Entry {
                task: Arc::downgrade(ctx),
                engine: Arc::downgrade(&exec.engine),
                source: Arc::downgrade(j.left()),
                keys,
                state: Arc::downgrade(&state),
            });
        }
        (state, false)
    }
}
