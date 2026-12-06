//! Bounded copies of actual submission graphs; no backend interaction.
use crate::StageGraph;
use std::sync::Mutex;

/// A successful pipeline submission. Completion/export can still fail afterward.
#[derive(Clone, Debug)]
pub struct SubmittedStageGraph {
    pub input_rows: usize,
    pub graph: StageGraph,
}

/// Retention is per physical node/partition and cumulative across executions.
#[derive(Clone, Debug)]
pub struct CapturedPartition {
    pub partition: usize,
    pub omitted_requests: u64,
    pub requests: Vec<SubmittedStageGraph>,
}

#[derive(Debug)]
pub(crate) struct Capture {
    limit: usize,
    state: Mutex<(u64, Vec<SubmittedStageGraph>)>,
}
impl Capture {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            limit: limit.min(64),
            state: Mutex::new((0, Vec::new())),
        }
    }
    pub(crate) fn record(&self, graph: &StageGraph, input_rows: usize) {
        if self.limit == 0 {
            return;
        }
        // A poisoned diagnostic journal must not replace a query outcome.
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if state.1.len() >= self.limit || graph.stages().len() > 4096 {
            state.0 = state.0.saturating_add(1);
        } else {
            state.1.push(SubmittedStageGraph {
                input_rows,
                graph: graph.clone(),
            });
        }
    }
}
pub(crate) fn snapshot(cache: &super::observation::ObservationCache) -> Vec<CapturedPartition> {
    let Ok(cache) = cache.lock() else {
        return Vec::new();
    };
    cache
        .iter()
        .filter_map(|(&partition, observation)| {
            if observation.capture.limit == 0 {
                return None;
            }
            let state = observation.capture.state.lock().ok()?;
            Some(CapturedPartition {
                partition,
                omitted_requests: state.0,
                requests: state.1.clone(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::Capture;
    use crate::StageGraph;
    #[test]
    fn capture_is_disabled_by_default_and_bounded() {
        let off = Capture::new(0);
        off.record(&StageGraph::default(), 99);
        assert!(off.state.lock().unwrap().1.is_empty());
        let on = Capture::new(1);
        on.record(&StageGraph::default(), 4);
        on.record(&StageGraph::default(), 8);
        let state = on.state.lock().unwrap();
        assert_eq!(state.0, 1);
        assert_eq!(state.1.len(), 1);
        assert_eq!(state.1[0].input_rows, 4);
        assert_eq!(Capture::new(usize::MAX).limit, 64);
    }
}
