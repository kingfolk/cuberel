//! Chooses the CPU or the GPU for each query by how long it took on both.
//!
//! The first run of a query on the GPU takes much longer than the later ones:
//! the browser compiles kernels, and columns are encoded and uploaded. And a
//! query that reads little, or returns many rows, is faster on the CPU even
//! then. So a query that is new runs on the CPU. When nothing else is to be
//! done, it runs on the GPU for nobody, which leaves everything there that the
//! next run needs, and tells how long that will take. From then on the query
//! runs where it was faster.
//!
//! Queries are the same if they differ only in constants.
use std::{
    collections::{HashMap, VecDeque},
    time::Duration,
};

/// The GPU does nothing in less: a request takes longer to come back.
const LEAST: Duration = Duration::from_millis(4);
/// Runs on the GPU to get it ready. The last one tells its time.
const TRIES: u32 = 3;
/// So many slower runs in a row on the GPU are no accident.
const SLOWER: u32 = 2;
/// Queries that wait to be tried, and those to remember.
const WAITING: usize = 16;
const KNOWN: usize = 4096;

struct Known {
    /// The best run on the CPU.
    cpu: Duration,
    gpu: Gpu,
}

enum Gpu {
    /// Not tried, or not to the end.
    Unknown,
    /// Faster than the CPU, but for so many runs since the last faster one.
    Faster { slower: u32 },
    /// Slower than the CPU, or it fails.
    Slower,
}

/// What is known of the queries over the tables there are.
#[derive(Default)]
pub struct Choices {
    known: HashMap<u64, Known>,
    waiting: VecDeque<(u64, String)>,
}

impl Choices {
    /// Whether the query `shape` is to run on the GPU.
    pub fn on_gpu(&self, shape: u64) -> bool {
        let known = self.known.get(&shape);
        known.is_some_and(|known| matches!(known.gpu, Gpu::Faster { .. }))
    }

    /// The query `sql` took so long, on the GPU or the CPU.
    pub fn ran(&mut self, shape: u64, sql: &str, on_gpu: bool, took: Duration) {
        if self.known.len() >= KNOWN && !self.known.contains_key(&shape) {
            self.forget();
        }
        let known = self.known.entry(shape).or_insert(Known {
            cpu: Duration::MAX,
            gpu: Gpu::Unknown,
        });
        if on_gpu {
            if let Gpu::Faster { slower } = &mut known.gpu {
                *slower = if took > known.cpu { *slower + 1 } else { 0 };
                if *slower >= SLOWER {
                    known.gpu = Gpu::Slower;
                }
            }
            return;
        }
        known.cpu = known.cpu.min(took);
        let new = matches!(known.gpu, Gpu::Unknown) && took > LEAST;
        if new && self.waiting.iter().all(|(other, _)| *other != shape) {
            self.waiting.push_back((shape, sql.to_string()));
            if self.waiting.len() > WAITING {
                self.waiting.pop_front();
            }
        }
    }

    /// A query to try on the GPU, and how often. It waits until [`Self::tried`].
    pub fn next(&self) -> Option<(u64, String, u32)> {
        let (shape, sql) = self.waiting.front()?;
        Some((*shape, sql.clone(), TRIES))
    }

    /// Its last run on the GPU took so long, or it failed.
    pub fn tried(&mut self, shape: u64, took: Option<Duration>) {
        self.waiting.retain(|(other, _)| *other != shape);
        if let Some(known) = self.known.get_mut(&shape) {
            known.gpu = match took {
                Some(took) if took < known.cpu => Gpu::Faster { slower: 0 },
                _ => Gpu::Slower,
            };
        }
    }

    /// The tables are others now.
    pub fn forget(&mut self) {
        *self = Self::default();
    }
}
