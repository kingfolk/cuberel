//! One completion boundary and per-exit count memoization. No persistent success cache.
//!
//! Completion is written once, as `async` functions. Blocking callers wrap them in
//! `block_on`; a browser, where no thread may wait for the device, awaits them.
use crate::{DeviceSelection, ExecutionError};
#[cfg(test)]
use cubecl::future::block_on;
use cubecl::{prelude::Client, server::Handle};
use std::task::Poll;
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
/// [`synchronized`] and what `read` reads of the same buffers, in the time of
/// one of them: a read waits for the work by itself. Without this, each has its
/// own round trip to the device, which takes a millisecond in a browser. An
/// error of the device counts before one of `read`.
pub(crate) async fn synchronized_with<T>(
    client: &Client,
    handles: &[Handle],
    read: impl Future<Output = Result<T, ExecutionError>>,
) -> Result<T, ExecutionError> {
    let mut wait = std::pin::pin!(synchronized(client, handles));
    let mut read = std::pin::pin!(read);
    let (mut waited, mut found) = (None, None);
    std::future::poll_fn(|context| {
        if waited.is_none()
            && let Poll::Ready(result) = wait.as_mut().poll(context)
        {
            waited = Some(result);
        }
        if found.is_none()
            && let Poll::Ready(result) = read.as_mut().poll(context)
        {
            found = Some(result);
        }
        match waited.is_some() && found.is_some() {
            true => Poll::Ready(()),
            false => Poll::Pending,
        }
    })
    .await;
    waited.expect("waited")?;
    found.expect("read")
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
