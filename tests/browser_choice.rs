//! How the browser version chooses the CPU or the GPU for a query.
#[path = "../web/src/choice.rs"]
mod choice;
use choice::{Choices, TRIES};
use std::time::Duration;

const SQL: &str = "SELECT 1";
fn ms(time: u64) -> Duration {
    Duration::from_millis(time)
}

#[test]
fn a_query_runs_where_it_was_faster() {
    let mut choices = Choices::default();
    choices.ran(1, SQL, false, ms(50));
    choices.ran(2, SQL, false, ms(50));
    assert!(!choices.on_gpu(1), "nothing is ready");
    for (shape, took) in [(1, Some(ms(8))), (2, Some(ms(60)))] {
        assert_eq!(choices.next(), Some((shape, SQL.into(), true)));
        choices.ran(shape, SQL, false, ms(40));
        choices.tried(shape, took);
        assert!(!choices.waits(shape));
    }
    assert!(choices.on_gpu(1) && !choices.on_gpu(2));
    assert_eq!(choices.next(), None);
    choices.ran(2, SQL, false, ms(50));
    assert_eq!(choices.next(), None, "it is known by now");
    choices.forget();
    assert!(!choices.on_gpu(1));
}

/// The first run reads the file, which the GPU does not have to do again.
#[test]
fn the_first_run_on_the_cpu_is_not_the_measure() {
    let mut choices = Choices::default();
    choices.ran(1, SQL, false, ms(213));
    assert_eq!(choices.next(), Some((1, SQL.into(), true)));
    choices.ran(1, SQL, false, ms(5));
    choices.tried(1, Some(ms(9)));
    assert!(!choices.on_gpu(1));
    // Too short to try.
    choices.ran(2, SQL, false, ms(213));
    choices.ran(2, SQL, false, ms(3));
    assert!(!choices.waits(2) && !choices.on_gpu(2));
}

/// A query that comes while another is tried stops that. The next time, the
/// run on the CPU is not repeated.
#[test]
fn an_interrupted_try_goes_on() {
    let mut choices = Choices::default();
    choices.ran(1, SQL, false, ms(700));
    choices.ran(1, SQL, false, ms(460));
    assert_eq!(choices.next(), Some((1, SQL.into(), false)));
    choices.ran(1, SQL, false, ms(470));
    assert_eq!(choices.next(), Some((1, SQL.into(), false)));
    choices.tried(1, Some(ms(20)));
    assert!(choices.on_gpu(1));
}

/// Queries that leave no time to try one to the end go to the GPU once it has
/// most likely what they need, and are what is measured.
#[test]
fn queries_without_a_pause_reach_the_gpu() {
    for (took, stays) in [([9, 9], true), ([70, 9], true), ([70, 70], false)] {
        let mut choices = Choices::default();
        choices.ran(1, SQL, false, ms(60));
        for _ in 0..TRIES {
            assert!(!choices.on_gpu(1));
            choices.ran(1, SQL, false, ms(50));
            choices.starts(1);
        }
        for took in took {
            assert!(choices.on_gpu(1));
            choices.ran(1, SQL, true, ms(took));
            assert!(!choices.waits(1));
        }
        assert_eq!(choices.on_gpu(1), stays, "after {took:?} ms");
    }
    // One that fails.
    let mut choices = Choices::default();
    choices.ran(1, SQL, false, ms(60));
    (0..TRIES).for_each(|_| choices.starts(1));
    choices.tried(1, None);
    assert!(!choices.on_gpu(1) && !choices.waits(1));
}

#[test]
fn a_gpu_that_became_slower_is_left() {
    let mut choices = Choices::default();
    choices.ran(1, SQL, false, ms(50));
    choices.tried(1, Some(ms(8)));
    for (took, stays) in [(70, true), (9, true), (70, true), (80, false), (9, false)] {
        choices.ran(1, SQL, true, ms(took));
        assert_eq!(choices.on_gpu(1), stays, "after {took} ms");
    }
    // One that fails there.
    choices.ran(2, SQL, false, ms(50));
    choices.tried(2, None);
    assert!(!choices.on_gpu(2));
}

/// Only the last ones wait.
#[test]
fn few_queries_wait() {
    let mut choices = Choices::default();
    for shape in 0..40 {
        choices.ran(shape, SQL, false, ms(50));
    }
    assert_eq!((0..40).filter(|&shape| choices.waits(shape)).count(), 16);
    assert!(choices.waits(39) && !choices.waits(0));
    for shape in 40..10_000 {
        choices.ran(shape, SQL, false, ms(50));
    }
    assert!(choices.waits(9_999));
}
