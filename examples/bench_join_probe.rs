//! Device join probe latency: one build table, repeated probe requests.
//!
//! ```sh
//! cargo run --release --locked --all-features --example bench_join_probe -- [build_rows] [probe_rows] [hit_percent] [requests]
//! ```
use cuberel::{Executor, JoinKeyColumn, JoinKeys};
use std::time::Instant;

fn main() {
    let args: Vec<u64> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("number"))
        .collect();
    let build_rows = *args.first().unwrap_or(&180_000) as usize;
    let probe_rows = *args.get(1).unwrap_or(&262_144) as usize;
    let hit = *args.get(2).unwrap_or(&1);
    let requests = *args.get(3).unwrap_or(&16) as usize;
    let executor =
        Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap();
    let build: Vec<i64> = (0..build_rows as i64).map(|i| i * 4 + 1).collect();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let probe: Vec<i64> = (0..probe_rows)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = (state % build_rows as u64) as i64;
            if state % 100 < hit {
                r * 4 + 1
            } else {
                r * 4 + 2
            }
        })
        .collect();
    let start = Instant::now();
    let table = executor
        .join_table(&JoinKeys::new(vec![JoinKeyColumn::I64(&build)], None))
        .expect("table");
    println!(
        "build {build_rows} rows: {:.2} ms, unique={}, capacity={}",
        start.elapsed().as_secs_f64() * 1e3,
        table.unique(),
        table.capacity()
    );
    let keys = JoinKeys::new(vec![JoinKeyColumn::I64(&probe)], None);
    for i in 0..requests {
        let start = Instant::now();
        let matches = table.probe(&keys).expect("probe");
        let probe_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let first = table.probe_first(&keys).expect("probe first");
        let first_ms = start.elapsed().as_secs_f64() * 1e3;
        if i < 3 || i + 1 == requests {
            println!(
                "request {i}: probe {probe_ms:.2} ms ({} pairs), probe_first {first_ms:.2} ms ({} rows)",
                matches.probe.len(),
                first.len()
            );
        }
    }
}
