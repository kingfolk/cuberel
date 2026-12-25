//! Work of a stream that goes on while the stream does something else.
use ::datafusion::{common::Result, execution::TaskContext, prelude::SessionConfig};
use std::{future::Future, sync::Arc};

/// `context` with another configuration.
pub(crate) fn configured(context: &TaskContext, config: SessionConfig) -> Arc<TaskContext> {
    Arc::new(TaskContext::new(
        context.task_id(),
        context.session_id(),
        config,
        context.scalar_functions().clone(),
        context.higher_order_functions().clone(),
        context.aggregate_functions().clone(),
        context.window_functions().clone(),
        context.runtime_env(),
    ))
}

/// Runs by itself until it ends or is dropped. A browser has no Tokio runtime:
/// there, it runs between the other tasks of the one thread.
pub(crate) struct Task<T> {
    #[cfg(not(target_arch = "wasm32"))]
    handle: tokio::task::JoinHandle<Result<T>>,
    #[cfg(target_arch = "wasm32")]
    handle: futures::future::RemoteHandle<Result<T>>,
    #[cfg(target_arch = "wasm32")]
    finished: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + 'static> Task<T> {
    pub(crate) fn spawn(work: impl Future<Output = Result<T>> + Send + 'static) -> Self {
        let handle = tokio::spawn(work);
        Self { handle }
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.handle.is_finished()
    }

    pub(crate) async fn outcome(mut self) -> Result<T> {
        (&mut self.handle).await.map_err(super::exec::execution)?
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T> Drop for Task<T> {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

#[cfg(target_arch = "wasm32")]
impl<T: Send + 'static> Task<T> {
    pub(crate) fn spawn(work: impl Future<Output = Result<T>> + Send + 'static) -> Self {
        use std::sync::atomic::Ordering;
        let finished = std::sync::Arc::<std::sync::atomic::AtomicBool>::default();
        let done = finished.clone();
        let work = async move {
            let outcome = work.await;
            done.store(true, Ordering::Release);
            outcome
        };
        let (work, handle) = futures::FutureExt::remote_handle(work);
        wasm_bindgen_futures::spawn_local(work);
        Self { handle, finished }
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.finished.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) async fn outcome(self) -> Result<T> {
        self.handle.await
    }
}
