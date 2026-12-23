//! A tuned CPU control for `fusion_probe.swift`: the same columns, dimension
//! maps, group codes and exact sums, computed the way `src/datafusion/fused.rs`
//! computes aggregates.
//!
//! - Threads take 64 Ki rows at a time from a common counter, so that slow
//!   cores do not keep the others waiting.
//! - Rows are processed 2048 at a time. The first dimension's test lists the
//!   rows that pass without a branch, each further one shortens the list, and
//!   only the rows left read the measures.
//! - The dimensions are tested in the order that is the fastest of all when
//!   tried, as `fusion_probe --best-order` does for the device.
//! - Maps are copied to 16 bits before timing: more of them stay in the cache.
//!
//! Build: `rustc -O -C target-cpu=native --edition 2024 fusion_cpu.rs -o BIN`.
//! Usage: `BIN DATA ROUNDS THREADS`, with DATA as `scripts/bench_ssb_fusion.py`
//! writes it. Prints one JSON object per query: the first run and then ROUNDS
//! more in milliseconds, and every group's sum and count. The script's
//! `--tuned-cpu` builds and runs this, and checks the groups against DuckDB's.
use std::{
    fs,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

const BLOCK: usize = 2048;
const MORSEL: usize = 64 * 1024;

fn load(path: &Path) -> Vec<i32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let word = |b: &[u8]| i32::from_le_bytes(b.try_into().unwrap());
    bytes.chunks_exact(4).map(word).collect()
}

struct Dimension {
    keys: usize,
    /// Its group code for every key, or -1; one more entry for other keys.
    map: Vec<i16>,
    base: i32,
}

impl Dimension {
    /// Every key from outside goes to the last entry.
    #[inline(always)]
    fn code(&self, key: i32) -> i16 {
        let at = (key.wrapping_sub(self.base) as u32 as usize).min(self.map.len() - 1);
        // SAFETY: `at` is at most the last position.
        unsafe { *self.map.get_unchecked(at) }
    }
}

fn permutations(of: &[usize]) -> Vec<Vec<usize>> {
    if of.is_empty() {
        return vec![vec![]];
    }
    let mut all = vec![];
    for &first in of {
        let rest: Vec<usize> = of.iter().copied().filter(|&i| i != first).collect();
        for mut order in permutations(&rest) {
            order.insert(0, first);
            all.push(order);
        }
    }
    all
}

struct Query {
    dimensions: Vec<Dimension>,
    groups: usize,
    profit: bool,
}

/// Adds the rows `from..to` to `totals`: a sum and a count per group.
fn scan(query: &Query, fact: &[Vec<i32>], from: usize, to: usize, totals: &mut [[i64; 2]]) {
    let mut rows = [0u16; BLOCK];
    let mut groups = [0i32; BLOCK];
    let (revenue, cost) = (&fact[4], &fact[5]);
    for start in (from..to).step_by(BLOCK) {
        let n = BLOCK.min(to - start);
        let mut kept = n;
        for (i, dimension) in query.dimensions.iter().enumerate() {
            let keys = &fact[dimension.keys][start..start + n];
            let mut next = 0;
            if i == 0 {
                for (row, &key) in keys.iter().enumerate() {
                    let code = dimension.code(key);
                    rows[next] = row as u16;
                    groups[next] = code.into();
                    next += usize::from(code >= 0);
                }
            } else {
                for at in 0..kept {
                    let row = rows[at];
                    // SAFETY: the list holds rows of the block only.
                    let key = unsafe { *keys.get_unchecked(usize::from(row)) };
                    let code = dimension.code(key);
                    rows[next] = row;
                    groups[next] = groups[at] + i32::from(code);
                    next += usize::from(code >= 0);
                }
            }
            kept = next;
        }
        let revenue = &revenue[start..start + n];
        let cost = &cost[start..start + n];
        for (&row, &group) in rows[..kept].iter().zip(&groups[..kept]) {
            let row = usize::from(row) % BLOCK;
            let mut value = i64::from(revenue[row]);
            if query.profit {
                value -= i64::from(cost[row]);
            }
            let total = &mut totals[group as usize];
            total[0] += value;
            total[1] += 1;
        }
    }
}

fn run(query: &Query, fact: &[Vec<i32>], threads: usize) -> Vec<[i64; 2]> {
    let next = AtomicUsize::new(0);
    let rows = fact[0].len();
    let work = || {
        let mut totals = vec![[0i64; 2]; query.groups];
        loop {
            let from = next.fetch_add(MORSEL, Ordering::Relaxed);
            if from >= rows {
                return totals;
            }
            scan(query, fact, from, rows.min(from + MORSEL), &mut totals);
        }
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        let mut totals = vec![[0i64; 2]; query.groups];
        for worker in workers {
            for (total, part) in totals.iter_mut().zip(worker.join().unwrap()) {
                total[0] += part[0];
                total[1] += part[1];
            }
        }
        totals
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, data, rounds, threads] = &args[..] else {
        panic!("usage: fusion_cpu DATA ROUNDS THREADS");
    };
    let data = Path::new(data);
    let (rounds, threads): (usize, usize) = (rounds.parse().unwrap(), threads.parse().unwrap());
    let fact: Vec<Vec<i32>> = (0..6)
        .map(|i| load(&data.join(format!("fact-{i}.i32"))))
        .collect();
    // One line per query: name, groups, mask, profit, four bases.
    let queries = fs::read_to_string(data.join("queries.txt")).unwrap();
    for line in queries.lines() {
        let mut fields = line.split_whitespace();
        let name = fields.next().unwrap();
        let numbers: Vec<i32> = fields.map(|f| f.parse().unwrap()).collect();
        let dimensions: Vec<Dimension> = (0..4)
            .filter(|i| numbers[1] >> i & 1 != 0)
            .map(|i| {
                let codes = load(&data.join(format!("{name}-map-{i}.i32")));
                let mut map: Vec<i16> = codes.iter().map(|&c| c.try_into().unwrap()).collect();
                map.push(-1);
                Dimension {
                    keys: i,
                    map,
                    base: numbers[3 + i],
                }
            })
            .collect();
        let used: Vec<usize> = dimensions.iter().map(|d| d.keys).collect();
        let mut query = Query {
            dimensions,
            groups: numbers[0] as usize,
            profit: numbers[2] != 0,
        };
        let place = |order: &[usize], query: &mut Query| {
            let at = |d: &Dimension| order.iter().position(|&i| i == d.keys);
            query.dimensions.sort_by_key(at);
        };
        let mut best = (f64::INFINITY, vec![]);
        for order in permutations(&used) {
            place(&order, &mut query);
            for _ in 0..4 {
                let start = Instant::now();
                run(&query, &fact, threads);
                let time = start.elapsed().as_secs_f64();
                if time < best.0 {
                    best = (time, order.clone());
                }
            }
        }
        place(&best.1, &mut query);
        let mut times = vec![];
        let mut result = vec![];
        for _ in 0..=rounds {
            let start = Instant::now();
            result = run(&query, &fact, threads);
            times.push(format!("{:.3}", start.elapsed().as_secs_f64() * 1e3));
        }
        let groups: Vec<String> = (result.iter().enumerate())
            .filter(|(_, [_, count])| *count > 0)
            .map(|(group, [sum, count])| format!("\"{group}\": [{sum}, {count}]"))
            .collect();
        println!(
            "{{\"query\": \"{name}\", \"threads\": {threads}, \"order\": {:?}, \
             \"tuned_cpu_ms\": [{}], \"groups\": {{{}}}}}",
            best.1,
            times.join(", "),
            groups.join(", ")
        );
    }
}
