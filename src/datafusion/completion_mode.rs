//! Explicit bounded SQL aggregate completion scheduling.
/// Scheduling for bounded integer global SQL aggregates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AggregateCompletionMode {
    /// Complete each batch before consuming the next (default).
    #[default]
    PerBatch,
    /// Retain at most two original batches/requests, then complete the window.
    /// Input batches are never coalesced and all original caps still apply.
    Windowed,
}
