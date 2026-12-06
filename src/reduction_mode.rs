//! Aggregate reduction algorithms selectable by an executor.

/// Device aggregate reduction mode.
///
/// `MultiRow` accelerates eligible fused integer-state plans. Other plans
/// continue to use the existing pairwise algorithm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AggregateReductionMode {
    /// Existing pairwise reduction algorithm.
    #[default]
    Pairwise,
    /// Multi-row reduction for eligible fused integer-state plans.
    MultiRow,
}

impl crate::Executor {
    /// Select the reduction mode used by eligible device aggregates.
    pub fn with_aggregate_reduction_mode(mut self, mode: AggregateReductionMode) -> Self {
        self.aggregate_reduction = mode;
        self
    }

    /// Return this executor's configured aggregate reduction mode.
    pub fn aggregate_reduction_mode(&self) -> AggregateReductionMode {
        self.aggregate_reduction
    }
}
