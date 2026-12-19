//! One device request in flight while the host gathers the next one
//! (`docs/request-readahead-plan.md`).
//!
//! The request runs on a task of its own, so it reaches the device gate, runs
//! and releases its permit whether or not its stream is polled. The stream
//! keeps at most one such request: the next is submitted only once it
//! completes, so requests, and their checked errors, keep row order.
use super::{exec::execution, observation::Observation};
use ::datafusion::common::Result;
use std::{
    future::Future,
    sync::{Arc, OnceLock},
    time::Instant,
};
use tokio::task::JoinHandle;

struct Running<T> {
    task: JoinHandle<Result<T>>,
    spawned: Instant,
    /// When the request completed.
    finished: Arc<OnceLock<Instant>>,
}

/// A stream's one request in flight. Dropping it aborts the task awaiting the
/// request; the blocking worker sees the stream's own cancellation.
pub(crate) struct InFlight<T> {
    running: Option<Running<T>>,
    observation: Arc<Observation>,
}
impl<T: Send + 'static> InFlight<T> {
    pub(crate) fn new(observation: Arc<Observation>) -> Self {
        Self {
            running: None,
            observation,
        }
    }
    /// Start `request`. The one before it must have been waited for.
    pub(crate) fn spawn(&mut self, request: impl Future<Output = Result<T>> + Send + 'static) {
        debug_assert!(self.running.is_none(), "one request in flight");
        let finished = Arc::new(OnceLock::new());
        let done = finished.clone();
        let task = tokio::spawn(async move {
            let result = request.await;
            let _ = done.set(Instant::now());
            result
        });
        self.running = Some(Running {
            task,
            spawned: Instant::now(),
            finished,
        });
    }
    /// Whether a request is in flight, or done but not waited for.
    pub(crate) fn is_some(&self) -> bool {
        self.running.is_some()
    }
    /// Whether the request in flight has completed.
    pub(crate) fn is_finished(&self) -> bool {
        self.running.as_ref().is_some_and(|r| r.task.is_finished())
    }
    /// Wait for the request in flight, if any, and return its outcome. The
    /// stream gathered since it spawned the request: that time counts as
    /// overlap up to the request's completion.
    pub(crate) async fn wait(&mut self) -> Result<Option<T>> {
        // Keep the task here while awaiting: dropping this future must leave
        // it to `Drop` rather than detach it.
        let Some(running) = &mut self.running else {
            return Ok(None);
        };
        let start = Instant::now();
        let gathered = running.finished.get().map_or(start, |&f| f.min(start));
        let overlap = gathered.saturating_duration_since(running.spawned);
        let outcome = (&mut running.task).await;
        self.running = None;
        self.observation
            .add("readahead_wait_ns", start.elapsed().as_nanos() as u64);
        self.observation
            .add("readahead_overlap_ns", overlap.as_nanos() as u64);
        outcome.map_err(execution)?.map(Some)
    }
}
impl<T> Drop for InFlight<T> {
    fn drop(&mut self) {
        if let Some(running) = &self.running {
            running.task.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{InFlight, Observation};
    use crate::datafusion::{ProfilingMode, exec::execution};
    use ::datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
    use std::{sync::Arc, time::Duration};

    fn observed() -> (ExecutionPlanMetricsSet, Arc<Observation>) {
        let set = ExecutionPlanMetricsSet::new();
        let o = Observation::new(&set, 0, ProfilingMode::Off, 0, "test");
        (set, o)
    }
    fn value(set: &ExecutionPlanMetricsSet, name: &str) -> u64 {
        set.clone_inner()
            .sum_by_name(name)
            .map_or(0, |v| v.as_usize() as u64)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn outcomes_and_overlap() {
        let (set, o) = observed();
        let mut inflight = InFlight::new(o);
        assert!(!inflight.is_finished());
        assert!(inflight.wait().await.unwrap().is_none());
        assert_eq!(value(&set, "readahead_wait_ns"), 0);
        // Host work longer than the request overlaps it only until it ends.
        inflight.spawn(async { Ok(7) });
        while !inflight.is_finished() {
            tokio::task::yield_now().await;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(inflight.wait().await.unwrap(), Some(7));
        assert!(value(&set, "readahead_overlap_ns") < 50_000_000);
        // A request longer than the host work is waited for.
        inflight.spawn(async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            Err(execution("checked"))
        });
        let error = inflight.wait().await.unwrap_err().to_string();
        assert!(error.contains("checked"), "{error}");
        assert!(value(&set, "readahead_wait_ns") > 40_000_000);
        assert!(inflight.wait().await.unwrap().is_none());
    }

    /// Dropping the stream drops the request's future, also while the stream
    /// was waiting for it.
    #[tokio::test(flavor = "multi_thread")]
    async fn drop_aborts() {
        for waiting in [false, true] {
            let (_, o) = observed();
            let mut inflight = InFlight::new(o);
            let alive = Arc::new(());
            let held = alive.clone();
            inflight.spawn(async move {
                let _held = held;
                std::future::pending::<::datafusion::common::Result<()>>().await
            });
            if waiting {
                let wait = tokio::time::timeout(Duration::from_millis(10), inflight.wait());
                assert!(wait.await.is_err());
            }
            drop(inflight);
            tokio::time::timeout(Duration::from_secs(10), async {
                while Arc::strong_count(&alive) > 1 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        }
    }
}
