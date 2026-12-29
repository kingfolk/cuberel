//! Lasso selection over a million points and more on one CPU thread, with a grid
//! as index. `index.html` compares it with WebGPU. How to run it and what came
//! out: `docs/experiments/lasso-2026-12-29.md`.
//!
//! The points are sorted by the cell of a `G` by `G` grid, row by row. For a
//! polygon, every cell is outside, inside or on an edge. So the rows inside are
//! a few long ranges, and only those of cells on an edge are tested, against
//! the edges that cross their row of cells.
use std::cell::UnsafeCell;

pub const CLASSES: usize = 16;

#[derive(Default)]
struct State {
    n: usize,
    g: usize,
    /// As they came, and sorted by cell.
    points: [Points; 2],
    starts: Vec<u32>,
    polygon: Vec<[f32; 2]>,
    /// 0: outside, 1: inside, 2: on an edge.
    cells: Vec<u8>,
    /// The same in 2 bits each.
    packed: Vec<u32>,
    /// Edges by the row of cells they cross.
    bands: Vec<u32>,
    lines: Vec<[f32; 4]>,
    first: usize,
    last: usize,
    tasks: Vec<[u32; 2]>,
    result: Vec<u32>,
}
#[derive(Default)]
struct Points {
    at: Vec<[f32; 2]>,
    time: Vec<u32>,
    /// The class in the upper half, the value in the lower one.
    attr: Vec<u32>,
    /// The classes of four more charts, in 8 bits each.
    more: Vec<u32>,
}
impl Points {
    #[inline(always)]
    fn row(&self, row: usize) -> [u32; 3] {
        [self.time[row], self.attr[row], self.more[row]]
    }
}
struct Global(UnsafeCell<Option<State>>);
unsafe impl Sync for Global {}
static STATE: Global = Global(UnsafeCell::new(None));
fn state() -> &'static mut State {
    unsafe { (*STATE.0.get()).get_or_insert_with(State::default) }
}

struct Random(u32);
impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1 << 24) as f32
    }
}

/// Make `n` points, most of them around 40 centers.
#[unsafe(no_mangle)]
pub extern "C" fn make(n: usize) {
    let s = state();
    let mut random = Random(2_463_534_242);
    let centers: Vec<[f32; 3]> = (0..40)
        .map(|_| [random.unit(), random.unit(), 0.01 + 0.08 * random.unit()])
        .collect();
    let mut p = Points::default();
    for _ in 0..n {
        let c = centers[random.next() as usize % centers.len()];
        let at = if random.next() % 4 == 0 {
            [random.unit(), random.unit()]
        } else {
            let mut bell = || (0..4).map(|_| random.unit() - 0.5).sum::<f32>();
            [c[0] + c[2] * bell(), c[1] + c[2] * bell()]
        };
        p.at.push(at.map(|v| v.rem_euclid(1.0).min(0.999_999)));
        p.time.push(random.next() % 86_400);
        p.attr
            .push((random.next() % CLASSES as u32) << 16 | random.next() % 256);
        p.more.push(random.next() & 0x0f0f_0f0f);
    }
    s.n = n;
    s.points = [p, Points::default()];
}

/// Sort the points by the cells of a grid.
#[unsafe(no_mangle)]
pub extern "C" fn index(g: usize) {
    let s = state();
    s.g = g;
    let [from, to] = &mut s.points;
    let cell = |at: &[f32; 2]| (at[1] * g as f32) as usize * g + (at[0] * g as f32) as usize;
    let cells: Vec<u32> = from.at.iter().map(|at| cell(at) as u32).collect();
    s.starts = vec![0; g * g + 1];
    for &c in &cells {
        s.starts[c as usize + 1] += 1;
    }
    for c in 0..g * g {
        s.starts[c + 1] += s.starts[c];
    }
    let mut next = s.starts.clone();
    *to = Points {
        at: vec![[0.0; 2]; s.n],
        time: vec![0; s.n],
        attr: vec![0; s.n],
        more: vec![0; s.n],
    };
    for (row, &c) in cells.iter().enumerate() {
        let place = next[c as usize] as usize;
        next[c as usize] += 1;
        to.at[place] = from.at[row];
        to.time[place] = from.time[row];
        to.attr[place] = from.attr[row];
        to.more[place] = from.more[row];
    }
    s.cells = vec![0; g * g];
    s.packed = vec![0; (g * g).div_ceil(16)];
    (s.first, s.last) = (0, 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn polygon(m: usize) -> *mut [f32; 2] {
    let s = state();
    s.polygon.resize(m, [0.0; 2]);
    s.polygon.as_mut_ptr()
}

/// Find the cells and edges of the polygon and, for the GPU, tasks of up to
/// `task` rows, if that is not 0. Returns the number of tasks.
#[unsafe(no_mangle)]
pub extern "C" fn classify(task: u32) -> usize {
    let gpu = task > 0;
    let s = state();
    let g = s.g;
    for band in s.first..s.last {
        s.cells[band * g..(band + 1) * g].fill(0);
    }
    if gpu {
        s.packed.fill(0);
    }
    let m = s.polygon.len();
    let scale = g as f32;
    let edge = |i: usize| {
        let (a, b) = (s.polygon[i], s.polygon[(i + 1) % m]);
        [a[0], a[1], b[0], b[1]]
    };
    let row = |y: f32| ((y * scale).max(0.0) as usize).min(g - 1);
    let rows = |e: &[f32; 4]| (row(e[1].min(e[3])), row(e[1].max(e[3])));
    s.bands.clear();
    s.bands.resize(g + 1, 0);
    let (mut first, mut last) = (g, 0);
    for i in 0..m {
        let (a, b) = rows(&edge(i));
        (first, last) = (first.min(a), last.max(b + 1));
        (a..=b).for_each(|band| s.bands[band + 1] += 1);
    }
    for band in 0..g {
        s.bands[band + 1] += s.bands[band];
    }
    let mut next = s.bands.clone();
    s.lines.clear();
    s.lines.resize(s.bands[g] as usize, [0.0; 4]);
    for i in 0..m {
        let e = edge(i);
        let (a, b) = rows(&e);
        for band in a..=b {
            s.lines[next[band] as usize] = e;
            next[band] += 1;
        }
    }
    (s.first, s.last) = (first, last);
    s.tasks.clear();
    let mut crossings: Vec<f32> = vec![];
    for band in first..last {
        let lines = &s.lines[s.bands[band] as usize..s.bands[band + 1] as usize];
        let cells = &mut s.cells[band * g..(band + 1) * g];
        let (low, high) = (band as f32 / scale, (band + 1) as f32 / scale);
        let middle = (low + high) / 2.0;
        crossings.clear();
        let (mut left, mut right) = (g, 0);
        for &[x0, y0, x1, y1] in lines {
            let at = |y: f32| x0 + (x1 - x0) * ((y - y0) / (y1 - y0)).clamp(0.0, 1.0);
            let (a, b) = if y0 == y1 {
                (x0, x1)
            } else {
                (at(low), at(high))
            };
            // A bit wider: rounding must not put a point into a cell that is
            // not on the edge.
            let cell = |x: f32| ((x * scale).max(0.0) as usize).min(g - 1);
            let (a, b) = (cell(a.min(b) - 1e-6), cell(a.max(b) + 1e-6));
            cells[a..=b].fill(2);
            (left, right) = (left.min(a), right.max(b + 1));
            if (y0 > middle) != (y1 > middle) {
                crossings.push(at(middle));
            }
        }
        crossings.sort_unstable_by(f32::total_cmp);
        for pair in crossings.chunks_exact(2) {
            let cell = |x: f32| ((x * scale).max(0.0) as usize).min(g - 1);
            for c in &mut cells[cell(pair[0])..=cell(pair[1])] {
                *c = (*c).max(1);
            }
        }
        if gpu {
            for c in left..right {
                s.packed[(band * g + c) / 16] |= u32::from(cells[c]) << (c % 16 * 2);
            }
            let mut c = left;
            while c < right {
                if cells[c] == 0 {
                    c += 1;
                    continue;
                }
                let from = c;
                while c < right && cells[c] != 0 {
                    c += 1;
                }
                let mut start = s.starts[band * g + from];
                let end = s.starts[band * g + c];
                while start < end {
                    let count = (end - start).min(task);
                    s.tasks.push([start, count]);
                    start += count;
                }
            }
        }
    }
    s.tasks.len()
}

fn within(at: [f32; 2], lines: &[[f32; 4]]) -> bool {
    let mut inside = false;
    for &[x0, y0, x1, y1] in lines {
        // Without a branch: which edges a point is beside cannot be foreseen.
        let crossed = (y0 > at[1]) != (y1 > at[1]);
        let left = at[0] < (x1 - x0) * (at[1] - y0) / (y1 - y0) + x0;
        inside ^= crossed & left;
    }
    inside
}

/// Count and sum in one number, with a class more for the rows that are left
/// out. Of each chart one for each of four rows that follow each other: adding
/// to the same number twice in a row would have to wait.
type Sums<const CHARTS: usize> = [[[u64; CLASSES + 1]; CHARTS]; 4];

#[inline(always)]
fn one<const CHARTS: usize>(
    sums: &mut [[u64; CLASSES + 1]; CHARTS],
    [time, attr, more]: [u32; 3],
    from: u32,
    length: u32,
    inside: bool,
) {
    let some = inside & (time.wrapping_sub(from) < length);
    let value = 1 << 40 | u64::from(attr & 0xffff);
    let mut class = attr >> 16;
    for (chart, sums) in sums.iter_mut().enumerate() {
        if chart > 0 {
            class = more >> (chart * 8 - 8);
        }
        sums[if some {
            class as usize & (CLASSES - 1)
        } else {
            CLASSES
        }] += value;
    }
}

fn add<const CHARTS: usize>(
    sums: &mut Sums<CHARTS>,
    p: &Points,
    rows: std::ops::Range<usize>,
    from: u32,
    length: u32,
) {
    let (time, attr) = (&p.time[rows.clone()], &p.attr[rows.clone()]);
    let more = if CHARTS > 1 { &p.more[rows] } else { attr };
    let all = time
        .chunks_exact(4)
        .zip(attr.chunks_exact(4))
        .zip(more.chunks_exact(4));
    for ((t, a), m) in all {
        one::<CHARTS>(&mut sums[0], [t[0], a[0], m[0]], from, length, true);
        one::<CHARTS>(&mut sums[1], [t[1], a[1], m[1]], from, length, true);
        one::<CHARTS>(&mut sums[2], [t[2], a[2], m[2]], from, length, true);
        one::<CHARTS>(&mut sums[3], [t[3], a[3], m[3]], from, length, true);
    }
    for row in time.len() / 4 * 4..time.len() {
        one::<CHARTS>(
            &mut sums[0],
            [time[row], attr[row], more[row]],
            from,
            length,
            true,
        );
    }
}

fn finish<const CHARTS: usize>(s: &mut State, sums: &Sums<CHARTS>) {
    s.result.clear();
    for chart in 0..CHARTS {
        for class in 0..CLASSES {
            let sum: u64 = sums.iter().map(|lane| lane[chart][class]).sum();
            s.result.extend([(sum >> 40) as u32, sum as u32]);
        }
    }
}

/// Only the rows of the cells the polygon touches.
#[unsafe(no_mangle)]
pub extern "C" fn indexed(from: u32, length: u32, charts: u32) {
    if charts == 1 {
        with_index::<1>(from, length)
    } else {
        with_index::<5>(from, length)
    }
}
fn with_index<const CHARTS: usize>(from: u32, length: u32) {
    let s = state();
    let (g, p) = (s.g, &s.points[1]);
    let mut sums: Sums<CHARTS> = [[[0; CLASSES + 1]; CHARTS]; 4];
    for band in s.first..s.last {
        let lines = &s.lines[s.bands[band] as usize..s.bands[band + 1] as usize];
        let cells = &s.cells[band * g..(band + 1) * g];
        let starts = &s.starts[band * g..=(band + 1) * g];
        let mut c = 0;
        while c < g {
            let kind = cells[c];
            let first = c;
            while c < g && cells[c] == kind {
                c += 1;
            }
            let rows = starts[first] as usize..starts[c] as usize;
            match kind {
                0 => {}
                1 => add::<CHARTS>(&mut sums, p, rows, from, length),
                _ => {
                    for row in rows {
                        let inside = within(p.at[row], lines);
                        one::<CHARTS>(&mut sums[row % 4], p.row(row), from, length, inside);
                    }
                }
            }
        }
    }
    finish::<CHARTS>(s, &sums);
}

/// All rows as they came, by the cell each is in.
#[unsafe(no_mangle)]
pub extern "C" fn scanned(from: u32, length: u32, charts: u32) {
    if charts == 1 {
        without_index::<1>(from, length)
    } else {
        without_index::<5>(from, length)
    }
}
fn without_index<const CHARTS: usize>(from: u32, length: u32) {
    let s = state();
    let (g, p) = (s.g, &s.points[0]);
    let mut sums: Sums<CHARTS> = [[[0; CLASSES + 1]; CHARTS]; 4];
    for (row, &at) in p.at.iter().enumerate() {
        let band = (at[1] * g as f32) as usize;
        let cell = s.cells[band * g + (at[0] * g as f32) as usize];
        let lines = || &s.lines[s.bands[band] as usize..s.bands[band + 1] as usize];
        // Without a branch, but for the few on an edge: which points are inside
        // cannot be foreseen.
        let inside = if cell == 2 {
            within(at, lines())
        } else {
            cell == 1
        };
        one::<CHARTS>(&mut sums[row % 4], p.row(row), from, length, inside);
    }
    finish::<CHARTS>(s, &sums);
}

macro_rules! arrays {
    ($($name:ident: $s:ident => $value:expr;)*) => {$(
        /// Where it is, and after 32 bits its length in bytes.
        #[unsafe(no_mangle)]
        pub extern "C" fn $name() -> u64 {
            let $s = state();
            let slice = &$value[..];
            slice.as_ptr() as u64 | (std::mem::size_of_val(slice) as u64) << 32
        }
    )*};
}
arrays! {
    raw_at: s => s.points[0].at;
    raw_time: s => s.points[0].time;
    raw_attr: s => s.points[0].attr;
    raw_more: s => s.points[0].more;
    at: s => s.points[1].at;
    time: s => s.points[1].time;
    attr: s => s.points[1].attr;
    more: s => s.points[1].more;
    packed: s => s.packed;
    bands: s => s.bands;
    lines: s => s.lines;
    tasks: s => s.tasks;
    result: s => s.result;
}
