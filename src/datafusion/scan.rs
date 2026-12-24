//! Parallel scans of immutable snapshot columns at plan time.
//!
//! Placement reads whole snapshot columns once per load: value ranges
//! ([`super::range`]), string dictionaries ([`super::dictionary`]) and key
//! uniqueness ([`super::lineage`]). Each is cached afterwards, but the first
//! query on a table waits for them, so they use every core.
//!
//! A browser has one core, and handles nothing else while a query is planned.
//! There, what can wait is done in steps: see
//! [`plan_in_steps`](super::dictionary::plan_in_steps).
use arrow_array::{Array, ArrayRef};
use std::{
    pin::Pin,
    sync::Mutex,
    task::{Context, Poll, Waker},
};

/// Rows one worker takes at a time.
pub(crate) const PIECE_ROWS: usize = 1 << 17;
/// Rows per thread below which another thread costs more than it saves.
const THREAD_ROWS: usize = 1 << 17;
/// Steps of each part of a sort, at most.
const MOST_STEPS: usize = 256;

/// `arrays` as slices of at most [`PIECE_ROWS`] rows, in order.
pub(crate) fn pieces(arrays: &[ArrayRef]) -> impl Iterator<Item = ArrayRef> + Send + '_ {
    arrays.iter().flat_map(|a| {
        (0..a.len())
            .step_by(PIECE_ROWS)
            .map(move |start| a.slice(start, PIECE_ROWS.min(a.len() - start)))
    })
}

/// `values` as (first row, chunk) pairs matching [`pieces`].
pub(crate) fn pieces_mut<T>(values: &mut [T]) -> impl Iterator<Item = (usize, &mut [T])> {
    values
        .chunks_mut(PIECE_ROWS)
        .enumerate()
        .map(|(i, chunk)| (i * PIECE_ROWS, chunk))
}

/// Hand `items` out to scoped threads, as many as `rows` is worth, each with
/// its own state from `start`; returns the states. The caller is one of the
/// threads, and a worker's panic is resumed here.
pub(crate) fn parallel<T, S: Send>(
    rows: usize,
    items: impl Iterator<Item = T> + Send,
    start: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, T) + Sync,
) -> Vec<S> {
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(rows / THREAD_ROWS)
        .max(1);
    let items = Mutex::new(items);
    let run = || {
        let mut state = start();
        loop {
            let item = items.lock().expect("scan items").next();
            let Some(item) = item else { return state };
            work(&mut state, item);
        }
    };
    if threads == 1 {
        return vec![run()];
    }
    std::thread::scope(|scope| {
        let workers: Vec<_> = (1..threads).map(|_| scope.spawn(run)).collect();
        let mut states = vec![run()];
        states.extend(workers.into_iter().map(|w| {
            w.join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        }));
        states
    })
}

/// [`parallel`], or in `steps` one item after the other, with a pause after
/// each.
pub(crate) async fn spread<T: Send, S: Send>(
    steps: bool,
    rows: usize,
    items: Vec<T>,
    start: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, T) + Sync,
) {
    if !steps {
        parallel(rows, items.into_iter(), start, work);
        return;
    }
    let mut state = start();
    for item in items {
        work(&mut state, item);
        pause().await;
    }
}

/// Gives the thread back once.
pub(crate) async fn pause() {
    let mut paused = false;
    std::future::poll_fn(|context| {
        if std::mem::replace(&mut paused, true) {
            return Poll::Ready(());
        }
        context.waker().wake_by_ref();
        Poll::Pending
    })
    .await;
}

/// What `work` results in, which pauses but waits for nothing.
pub(crate) fn finish<T>(mut work: Pin<&mut (impl Future<Output = T> + ?Sized)>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(result) = work.as_mut().poll(&mut context) {
            return result;
        }
    }
}

/// Sort by the whole element; the elements are distinct. With `steps` as in
/// [`spread`].
pub(crate) async fn sort<T: Ord + Copy + Send + Sync>(steps: bool, values: &mut Vec<T>) {
    let rows = values.len();
    // Comparisons of strings spread over a snapshot miss the caches: worth
    // a thread far sooner than a scan's rows.
    let threads = match steps {
        true => MOST_STEPS,
        false => std::thread::available_parallelism().map_or(1, usize::from),
    };
    let threads = threads.min(rows >> 14).max(1);
    if threads == 1 {
        values.sort_unstable();
        return;
    }
    // Sort runs, cut them all at the same splitters, merge each cut.
    let work = threads * THREAD_ROWS;
    let run = rows.div_ceil(threads);
    spread(
        steps,
        work,
        values.chunks_mut(run).collect(),
        || (),
        |_, run| run.sort_unstable(),
    )
    .await;
    let runs: Vec<&[T]> = values.chunks(run).collect();
    let mut samples: Vec<T> = runs
        .iter()
        .flat_map(|r| r.iter().step_by((r.len() / 64).max(1)).copied())
        .collect();
    samples.sort_unstable();
    let splitters: Vec<T> = (1..threads)
        .map(|i| samples[i * samples.len() / threads])
        .collect();
    let mut cuts: Vec<Vec<T>> = vec![Vec::new(); threads];
    spread(
        steps,
        work,
        cuts.iter_mut().enumerate().collect(),
        || (),
        |_, (i, cut)| {
            for r in &runs {
                let from = if i == 0 {
                    0
                } else {
                    r.partition_point(|v| *v < splitters[i - 1])
                };
                let to = splitters
                    .get(i)
                    .map_or(r.len(), |s| r.partition_point(|v| v < s));
                cut.extend_from_slice(&r[from..to]);
            }
            // The stable sort merges the presorted runs.
            cut.sort();
        },
    )
    .await;
    *values = cuts.concat();
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int32Array, cast::AsArray, types::Int32Type};
    use std::{pin::pin, sync::Arc};

    #[test]
    fn pieces_cover_every_row_once_in_order() {
        let long: ArrayRef = Arc::new(Int32Array::from_iter_values(0..300_000));
        let empty: ArrayRef = Arc::new(Int32Array::from(Vec::<i32>::new()));
        let arrays = [long.slice(5, 299_995), empty, long.slice(0, 5)];
        let got: Vec<i32> = pieces(&arrays)
            .flat_map(|p| p.as_primitive::<Int32Type>().values().to_vec())
            .collect();
        assert!(got.iter().copied().eq((5..300_000).chain(0..5)));
        let sums = parallel(
            300_000,
            pieces(&arrays),
            || 0i64,
            |sum, p| {
                let p = p.as_primitive::<Int32Type>();
                *sum += p.values().iter().map(|&v| i64::from(v)).sum::<i64>();
            },
        );
        assert_eq!(sums.iter().sum::<i64>(), 299_999 * 150_000);
    }

    #[test]
    fn sort_matches_the_serial_sort() {
        for n in [0u64, 1, 1000, 200_003] {
            // Distinct: an odd multiplier permutes 2^64.
            let mut values: Vec<u64> = (0..n)
                .map(|v| v.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .collect();
            let mut expected = values.clone();
            expected.sort_unstable();
            let mut stepped = values.clone();
            for _ in 0..2 {
                finish(pin!(sort(false, &mut values)));
                assert_eq!(values, expected);
                finish(pin!(sort(true, &mut stepped)));
                assert_eq!(stepped, expected);
            }
        }
    }
}
