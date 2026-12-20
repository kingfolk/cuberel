//! How long a query has run, and how far it is where that is known, on a line
//! of its own that goes away.
use cuberel::db::Progress;
use std::{
    io::Write,
    sync::{
        Arc, OnceLock,
        mpsc::{Receiver, RecvTimeoutError, Sender, channel},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// Queries shorter than this show nothing.
const PATIENCE: Duration = Duration::from_millis(700);
const EVERY: Duration = Duration::from_millis(100);
const WIDTH: usize = 40;

/// Erased when dropped.
pub struct Bar {
    progress: Arc<OnceLock<Progress>>,
    stop: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Bar {
    pub fn start() -> Self {
        let (stop, stopped) = channel();
        let progress = Arc::new(OnceLock::new());
        let seen = progress.clone();
        let thread = std::thread::spawn(move || draw(&seen, &stopped));
        Self {
            progress,
            stop: Some(stop),
            thread: Some(thread),
        }
    }

    /// Show `progress` too, once the query is planned.
    pub fn follow(&self, progress: Progress) {
        let _ = self.progress.set(progress);
    }
}

impl Drop for Bar {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn draw(progress: &OnceLock<Progress>, stopped: &Receiver<()>) {
    let start = Instant::now();
    let mut wait = PATIENCE;
    let mut most = None::<f64>;
    let mut drawn = false;
    while stopped.recv_timeout(wait) == Err(RecvTimeoutError::Timeout) {
        wait = EVERY;
        if let Some(share) = progress.get().and_then(Progress::share) {
            // A query that starts again after running out of memory does not
            // go back.
            most = Some(most.map_or(share, |most| most.max(share)));
        }
        eprint!("\r{}", line(start.elapsed(), most));
        let _ = std::io::stderr().flush();
        drawn = true;
    }
    if drawn {
        eprint!("\r\x1b[K");
        let _ = std::io::stderr().flush();
    }
}

fn line(time: Duration, share: Option<f64>) -> String {
    let time = format!("{:5.1} s", time.as_secs_f64());
    let Some(share) = share else { return time };
    let full = (share * WIDTH as f64) as usize;
    format!(
        "{time} {:3.0}% [{}{}]",
        (share * 100.0).floor(),
        "#".repeat(full),
        " ".repeat(WIDTH - full)
    )
}

#[test]
fn lines() {
    let time = Duration::from_millis(1500);
    let (full, empty) = ("#".repeat(20), " ".repeat(20));
    assert_eq!(line(time, None), "  1.5 s");
    assert_eq!(
        line(time, Some(0.5)),
        format!("  1.5 s  50% [{full}{empty}]")
    );
    assert_eq!(
        line(time, Some(1.0)),
        format!("  1.5 s 100% [{full}{full}]")
    );
}
