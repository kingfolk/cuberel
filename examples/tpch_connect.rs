//! Run one original TPC-H query and its two variants via the public database API.
//! Invoked by benchmarks/compare/placement.py --connect. Do not explain
//! or profile before timing. An optional argument overrides sharing.
//! PAUSE_MS is a pause after every query, which is not timed.
#[path = "support/tpch.rs"]
mod tpch;

use cuberel::{Config, db::DeviceChoice};
use serde_json::json;
use std::{env, error::Error, fs, path::Path, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [mode, number, ipc, rest @ ..] = args.as_slice() else {
        return Err("usage: tpch_connect cpu|auto|metal QUERY IPC_DIR [SHARED_BYTES]".into());
    };
    let shared = match rest {
        [] => None,
        [bytes] => Some(bytes.parse::<u64>()?),
        _ => return Err("expected at most one sharing limit".into()),
    };
    let config = shared.map_or_else(Config::new, |n| Config::new().shared_subplan_limit(n));
    let db = match mode.as_str() {
        "cpu" => config.device(DeviceChoice::Cpu).connect()?,
        "auto" if shared.is_some() => config.connect()?,
        "auto" => cuberel::connect()?,
        // The device from the first run.
        "metal" => config.device(DeviceChoice::Metal).connect()?,
        _ => return Err("expected cpu, auto or metal".into()),
    };
    if mode == "auto" && db.device().name != "metal" {
        return Err(format!("expected Metal, got {:?}", db.device()).into());
    }
    let q = number.parse::<usize>()?;
    if !(1..=tpch::QUERIES.len()).contains(&q) {
        return Err("expected query number 1 through 22".into());
    }
    let variant = |v| fs::read_to_string(format!("benchmarks/tpch/variants/q{q:02}-{v}.sql"));
    let texts = [tpch::QUERIES[q - 1].to_owned(), variant(1)?, variant(2)?];
    let columns = texts
        .iter()
        .flat_map(|sql| sql.split(|c: char| !c.is_ascii_alphanumeric() && c != '_'))
        .map(str::to_ascii_lowercase)
        .collect();
    let start = Instant::now();
    for table in tpch::load_ipc(Path::new(ipc), 1, Some(&columns))? {
        db.register(
            table.name,
            table.schema,
            table.partitions.into_iter().flatten().collect(),
        )?;
    }
    let load_ms = start.elapsed().as_secs_f64() * 1e3;
    let mut samples = Vec::new();
    for (v, text) in texts.iter().enumerate() {
        for run in 1..=2 {
            let start = Instant::now();
            let rows = db.sql(text)?;
            let schema = rows.schema().clone();
            let batches = rows.collect::<Result<Vec<_>, _>>()?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            let m = db.memory();
            // Time to look at the rows.
            if let Some(pause) = env::var("PAUSE_MS").ok().and_then(|ms| ms.parse().ok()) {
                std::thread::sleep(std::time::Duration::from_millis(pause));
            }
            samples.push(json!({
                "variant": v, "run": run, "ms": ms,
                "rows": tpch::canonical_rows(&schema, &batches),
                "cached_bytes": m.cached_bytes, "peak_bytes": m.peak_bytes,
                "evicted_bytes": m.evicted_bytes, "retried_queries": m.retried_queries,
            }));
        }
    }
    // Read cumulative execution counters from the same connection. These plans
    // describe a subsequent execution, not necessarily the first one.
    let mut plans = Vec::new();
    for text in &texts {
        let profile = db.explain(text)?;
        let nodes: Vec<_> = profile.json()["nodes"]
            .as_array()
            .ok_or("missing nodes")?
            .iter()
            .filter(|n| n["placement"] == "device")
            .map(|n| json!({"name": n["name"], "cost": n["detail"]["cost"]}))
            .collect();
        let readers = profile.json()["nodes"]
            .as_array()
            .ok_or("missing nodes")?
            .iter()
            .filter(|n| n["name"] == "SharedSubplanExec")
            .count();
        plans.push(
            json!({"nodes": nodes, "shared": profile.json()["shared_before"], "readers": readers}),
        );
    }
    let threads = db.context().state().config().target_partitions();
    println!(
        "{}",
        json!({
            "device": db.device().name, "threads": threads,
            "limit_bytes": db.memory().limit_bytes, "load_ms": load_ms,
            "samples": samples, "plans": plans, "shared_override": shared,
        })
    );
    Ok(())
}
