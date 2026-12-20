use pyo3::prelude::*;
use std::{
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
    thread::Thread,
    time::Duration,
};

/// How long Ctrl-C may go unnoticed.
const LOOK: Duration = Duration::from_millis(50);

struct Unpark(Thread);
impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// `future`'s value, while other Python threads run. A signal handler that
/// raises, as Ctrl-C does, drops the future, which stops its query.
pub fn wait<T>(py: Python<'_>, future: impl Future<Output = T> + Send) -> PyResult<T>
where
    T: Send,
{
    let mut future = pin!(future);
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    loop {
        let polled = py.detach(|| {
            let mut context = Context::from_waker(&waker);
            let polled = future.as_mut().poll(&mut context);
            if polled.is_pending() {
                std::thread::park_timeout(LOOK);
            }
            polled
        });
        match polled {
            Poll::Ready(value) => return Ok(value),
            Poll::Pending => py.check_signals()?,
        }
    }
}
