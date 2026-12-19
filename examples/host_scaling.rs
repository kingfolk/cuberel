//! DataFusion alone with different worker and partition counts, interleaved
//! in one process on the same rows (docs/roadmap-2026-12.md, CPU host).
//!
//! ```sh
//! cargo run --release --locked --all-features --example host_scaling -- IPC_DIR QUERY ROUNDS WORKERS:PARTITIONS[:OPTION]...
//! ```
//!
//! IPC_DIR is one query's directory under the benchmark's `ipc/sf{N}`. An
//! option is a session setting without its `datafusion.` prefix, such as
//! `execution.batch_size=16384`, or `q`, which runs the workers at the
//! user-interactive QoS class (macOS), which keeps them on performance cores
//! while those are free. Prints one JSON line per execution; SETTLE_S repeats the query before timing, as in `bench.py`;
//! METRICS prints every configuration's plan with its metrics once.
#[path = "support/tpch.rs"]
mod tpch;

use datafusion::{
    physical_plan::display::DisplayableExecutionPlan,
    prelude::{SessionConfig, SessionContext},
};
use std::{
    collections::BTreeSet,
    env,
    error::Error,
    time::{Duration, Instant},
};

#[cfg(target_os = "macos")]
fn user_interactive() {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
    }
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
    // SAFETY: sets the calling thread's own scheduling class; no memory is shared.
    unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
}

#[cfg(not(target_os = "macos"))]
fn user_interactive() {}

/// CPU seconds (user + system) of this process so far.
fn cpu_seconds() -> f64 {
    #[repr(C)]
    #[derive(Default)]
    struct Usage {
        times: [i64; 4],
        rest: [i64; 14],
    }
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut Usage) -> i32;
    }
    let mut usage = Usage::default();
    // SAFETY: `usage` is as large as `struct rusage` on 64-bit Unix.
    unsafe { getrusage(0, &mut usage) };
    // tv_usec is 32 bits wide on macOS, with padding above it.
    let micros = |v: i64| (v & 0xffff_ffff) as f64 / 1e6;
    usage.times[0] as f64 + micros(usage.times[1]) + usage.times[2] as f64 + micros(usage.times[3])
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [dir, query, rounds, configs @ ..] = args.as_slice() else {
        return Err("usage: IPC_DIR QUERY ROUNDS WORKERS:PARTITIONS[:OPTION]...".into());
    };
    let query: usize = query.parse()?;
    let sql = match env::var("SQL_FILE") {
        Ok(path) => std::fs::read_to_string(path)?,
        Err(_) => tpch::QUERIES[query - 1].to_string(),
    };
    let columns: BTreeSet<String> = sql
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .map(str::to_ascii_lowercase)
        .collect();
    let rows = tpch::load_ipc(std::path::Path::new(dir), 1, Some(&columns))?;
    let mut runs = Vec::new();
    for config in configs {
        let mut parts = config.split(':');
        let workers: usize = parts.next().unwrap_or("").parse()?;
        let partitions: usize = parts.next().unwrap_or("").parse()?;
        let mut runtime = tokio::runtime::Builder::new_multi_thread();
        runtime.worker_threads(workers).enable_all();
        let mut session = SessionConfig::new().with_target_partitions(partitions);
        for option in parts {
            match option.split_once('=') {
                Some((key, value)) => session
                    .options_mut()
                    .set(&format!("datafusion.{key}"), value)?,
                None if option == "q" => {
                    runtime.on_thread_start(user_interactive);
                }
                None => return Err(format!("unknown option {option}").into()),
            }
        }
        // The same batches, shared, in this many contiguous partitions.
        let tables: Vec<_> = rows
            .iter()
            .map(|table| {
                let count = match table.name {
                    "nation" | "region" => 1,
                    _ => partitions,
                };
                let batches = table.partitions.concat();
                let mut split = vec![Vec::new(); count];
                let n = batches.len().max(1);
                for (i, batch) in batches.into_iter().enumerate() {
                    split[i * count / n].push(batch);
                }
                tpch::Table {
                    name: table.name,
                    schema: table.schema.clone(),
                    partitions: split,
                }
            })
            .collect();
        runs.push((config, runtime.build()?, session, tables));
    }
    let settle = Duration::from_secs(env::var("SETTLE_S").map_or(Ok(0), |s| s.parse())?);
    let start = Instant::now();
    let mut round = 0;
    while round < rounds.parse::<usize>()? {
        let settled = start.elapsed() >= settle;
        for i in 0..runs.len() {
            let (config, runtime, session, tables) = &runs[(i + round) % runs.len()];
            let ctx = SessionContext::new_with_config(session.clone());
            tpch::register_tables(&ctx, tables)?;
            let (cpu, start) = (cpu_seconds(), Instant::now());
            let ran = runtime.block_on(tpch::run(&ctx, &sql))?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            if settled {
                if round == 0 && env::var_os("METRICS").is_some() {
                    let plan = DisplayableExecutionPlan::with_metrics(ran.plan.as_ref());
                    eprintln!("{config}\n{}", plan.indent(false));
                }
                println!(
                    r#"{{"q":{query},"config":"{config}","ms":{ms:.1},"plan_ms":{:.1},"cpu_ms":{:.0}}}"#,
                    ran.plan_ms,
                    (cpu_seconds() - cpu) * 1e3
                );
            }
        }
        round += usize::from(settled);
    }
    Ok(())
}
