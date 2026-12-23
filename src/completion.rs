//! One completion boundary and per-exit count memoization. No persistent success cache.
//!
//! Completion is written once, as `async` functions. Blocking callers wrap them in
//! `block_on`; a browser, where no thread may wait for the device, awaits them.
use crate::{DeviceSelection, ExecutionError};
#[cfg(test)]
use cubecl::future::block_on;
use cubecl::{prelude::Client, server::Handle};
#[derive(Default)]
pub(crate) struct ExitContext {
    pub(crate) counts: Vec<(usize, u32)>,
}
impl ExitContext {
    pub(crate) async fn count(
        &mut self,
        selection: &DeviceSelection,
    ) -> Result<u32, ExecutionError> {
        selection.count_in(self).await
    }
}
#[cfg(test)]
pub(crate) fn synchronize(client: &Client, handles: &[Handle]) -> Result<(), ExecutionError> {
    block_on(synchronized(client, handles))
}
/// Wait until the device has written `handles`.
pub(crate) async fn synchronized(
    client: &Client,
    handles: &[Handle],
) -> Result<(), ExecutionError> {
    if !handles.is_empty() {
        let _profile = crate::profiling::scope!(crate::profiling::Metric::CompletionSyncNs);
        client
            .sync_buffers(handles.iter())
            .await
            .map_err(ExecutionError::Backend)?;
    }
    Ok(())
}
pub(crate) fn check_all(
    checks: impl IntoIterator<Item = Result<(), ExecutionError>>,
) -> Result<(), ExecutionError> {
    let mut overflows = Overflows::default();
    for result in checks {
        overflows.check(result)?;
    }
    overflows.finish()
}
/// [`check_all`] for checks that are awaited one by one: the smallest overflowing
/// row of all of them, unless one fails for another reason.
#[derive(Default)]
pub(crate) struct Overflows(Option<usize>);
impl Overflows {
    pub(crate) fn check(
        &mut self,
        result: Result<(), ExecutionError>,
    ) -> Result<(), ExecutionError> {
        match result {
            Err(ExecutionError::IntegerOverflow { row }) => {
                self.0 = Some(self.0.map_or(row, |old| old.min(row)));
                Ok(())
            }
            other => other,
        }
    }
    pub(crate) fn finish(self) -> Result<(), ExecutionError> {
        match self.0 {
            Some(row) => Err(ExecutionError::IntegerOverflow { row }),
            None => Ok(()),
        }
    }
}
