//! Chooses the CPU or the GPU for each query by how long it took on both.
//!
//! The first run of a query on the GPU takes much longer than the later ones:
//! the browser compiles kernels, and columns are encoded and uploaded. And a
//! query that reads little, or returns many rows, is faster on the CPU even
//! then. So a query that is new runs on the CPU. When nothing else is to be
//! done, it runs on both for nobody. This leaves everything on the GPU that the
//! next run needs, and tells how long that will take, and how long on the CPU
//! once the columns are read from their file. From then on the query runs where
//! it was faster.
//!
//! Queries that follow each other closely, as while a slider moves, leave no
//! time for this: each stops it. But what it has made ready stays. So after
//! some starts, the next query goes to the GPU and tells the time itself.
//!
//! Queries are the same if they differ only in constants or in the values of
//! their parameters.
use std::{
    collections::{HashMap, VecDeque},
    time::Duration,
};

/// The GPU does nothing in less: a request takes longer to come back.
const LEAST: Duration = Duration::from_millis(4);
/// Runs of a query on the GPU to get it ready. The last one tells its time.
pub const TRIES: u32 = 3;
/// So many slower runs in a row on the GPU are no accident.
const SLOWER: u32 = 2;
/// Queries that wait to be tried, and those to remember.
const WAITING: usize = 16;
const KNOWN: usize = 4096;

struct Known {
    /// The best run on the CPU.
    cpu: Duration,
    /// Whether it ran there twice. The first time, it may have read a file.
    twice: bool,
    gpu: Gpu,
}

enum Gpu {
    /// Not tried to the end, but so many runs were started.
    Unknown { starts: u32 },
    /// Faster than the CPU, but for so many runs since the last faster one.
    Faster { slower: u32 },
    /// Slower than the CPU, or it fails.
    Slower,
}

/// What is known of the queries over the tables there are. A `Q` is a query
/// with the values of its parameters.
pub struct Choices<Q> {
    known: HashMap<u64, Known>,
    waiting: VecDeque<(u64, Q)>,
}

impl<Q> Default for Choices<Q> {
    fn default() -> Self {
        Self {
            known: HashMap::new(),
            waiting: VecDeque::new(),
        }
    }
}

impl<Q: Clone> Choices<Q> {
    /// Whether the query `shape` is to run on the GPU.
    pub fn on_gpu(&self, shape: u64) -> bool {
        self.known.get(&shape).is_some_and(|known| match known.gpu {
            Gpu::Unknown { starts } => starts >= TRIES,
            Gpu::Faster { .. } => true,
            Gpu::Slower => false,
        })
    }

    /// `query` took so long, on the GPU or the CPU.
    pub fn ran(&mut self, shape: u64, query: &Q, on_gpu: bool, took: Duration) {
        if self.known.len() >= KNOWN && !self.known.contains_key(&shape) {
            self.forget();
        }
        let twice = self.known.contains_key(&shape);
        let known = self.known.entry(shape).or_insert(Known {
            cpu: Duration::MAX,
            twice: false,
            gpu: Gpu::Unknown { starts: 0 },
        });
        if on_gpu {
            let before = match known.gpu {
                Gpu::Unknown { .. } => 0,
                Gpu::Faster { slower } => slower,
                Gpu::Slower => return,
            };
            let slower = if took > known.cpu { before + 1 } else { 0 };
            known.gpu = match slower < SLOWER {
                true => Gpu::Faster { slower },
                false => Gpu::Slower,
            };
            self.waiting.retain(|(other, _)| *other != shape);
            return;
        }
        known.cpu = known.cpu.min(took);
        known.twice = twice;
        let new = matches!(known.gpu, Gpu::Unknown { .. });
        let short = known.cpu < LEAST;
        if !new {
            return;
        }
        if short {
            known.gpu = Gpu::Slower;
            self.waiting.retain(|(other, _)| *other != shape);
        } else if !self.waits(shape) {
            self.waiting.push_back((shape, query.clone()));
            if self.waiting.len() > WAITING {
                self.waiting.pop_front();
            }
        }
    }

    /// A query to try, and whether it has to run on the CPU again first, for
    /// [`Self::ran`]. It waits until [`Self::tried`].
    pub fn next(&self) -> Option<(u64, Q, bool)> {
        let (shape, query) = self.waiting.front()?;
        let again = self.known.get(shape).is_some_and(|known| !known.twice);
        Some((*shape, query.clone(), again))
    }

    /// Whether the query is still to be tried.
    pub fn waits(&self, shape: u64) -> bool {
        self.waiting.iter().any(|(other, _)| *other == shape)
    }

    /// The query starts to run on the GPU for nobody.
    pub fn starts(&mut self, shape: u64) {
        if let Some(Known {
            gpu: Gpu::Unknown { starts },
            ..
        }) = self.known.get_mut(&shape)
        {
            *starts += 1;
        }
    }

    /// Now that all is ready there, it took so long on the GPU. `None` if it
    /// fails or does not use it.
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
