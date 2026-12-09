//! Explicit bounded SQL aggregate completion scheduling.
/// Scheduling for bounded integer global SQL aggregates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AggregateCompletionMode {
    /// Complete each batch before consuming the next (default).
    #[default]
    PerBatch,
    /// Retain at most two original batches/requests, then complete the window.
    /// [`AdapterOptions::with_aggregate_window_requests`](super::AdapterOptions::with_aggregate_window_requests)
    /// can raise that bound. A window never coalesces its requests (each is a
    /// source batch, or a gathered request with
    /// [`AdapterOptions::with_aggregate_request_rows`](super::AdapterOptions::with_aggregate_request_rows))
    /// and all original caps still apply.
    Windowed,
}

/// Default and minimum number of requests a `Windowed` completion retains.
pub(crate) const DEFAULT_WINDOW_REQUESTS: usize = 2;
/// Upper bound for [`super::AdapterOptions::with_aggregate_window_requests`].
pub const MAX_WINDOW_REQUESTS: usize = 16;
