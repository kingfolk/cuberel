//! The computations that the page of web/ times, outside a browser:
//! `browser_workloads [rows]...`.
use cubecl::{Device, future::block_on};
use cuberel::Executor;
use std::time::Instant;

#[path = "../web/src/workloads.rs"]
mod workloads;
use workloads::{Columns, DeviceWorkload, Workload, median};

const RUNS: usize = 15;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sizes: Vec<usize> = Vec::new();
    for arg in std::env::args().skip(1) {
        sizes.push(arg.parse()?);
    }
    if sizes.is_empty() {
        sizes = vec![1_000_000, 4_000_000];
    }
    let threads = std::thread::available_parallelism()?.get();
    let executor = Executor::new(Device::metal(Default::default())?.client())?;
    println!("| workload | rows | 1 thread | {threads} threads | upload | GPU | first |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for rows in sizes {
        let columns = Columns::new(rows);
        let mut uploads = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            columns.upload(&executor)?;
            block_on(Device::metal(Default::default())?.client().sync())?;
            uploads.push(start.elapsed().as_secs_f64() * 1e3);
        }
        let upload = median(uploads);
        let batch = columns.upload(&executor)?;
        for workload in Workload::ALL {
            let expected = columns.on_cpu(workload, 1);
            let time = |threads| {
                median(
                    (0..RUNS)
                        .map(|_| {
                            let start = Instant::now();
                            let outcome = columns.on_cpu(workload, threads);
                            let ms = start.elapsed().as_secs_f64() * 1e3;
                            assert!(outcome.agrees(&expected), "{outcome:?} {expected:?}");
                            ms
                        })
                        .collect(),
                )
            };
            let (one, all) = (time(1), time(threads));
            let device = DeviceWorkload::new(workload)?;
            let mut runs = Vec::new();
            for _ in 0..RUNS {
                let (outcome, ms) = block_on(device.run(&executor, &batch))?;
                assert!(outcome.agrees(&expected), "{outcome:?} {expected:?}");
                runs.push(ms);
            }
            println!(
                "| {workload:?} | {} | {one:.2} | {all:.2} | {upload:.1} | {:.2} | {:.1} |",
                columns.rows(),
                median(runs[1..].to_vec()),
                runs[0]
            );
        }
    }
    Ok(())
}
