//! Multi-column and string GROUP BY screen (C2, B4): Q1's shape on Int32
//! columns against DataFusion.
//!
//! `cargo run --release --locked --all-features --example bench_group_keys -- metal [rows] [batch] [warm]`
//!
//! A lineitem-like MemTable (`rows` rows in `batch`-row batches): Utf8View
//! `flag` (A/N/R) and `status` (F/O) as tpchgen-arrow produces them, and
//! Int32 `q`, `price`, `disc`, `ship`. Queries:
//!
//! - `q1_shape`: `GROUP BY flag, status` with Q1's filter and six aggregates
//!   (SUM / COUNT / MIN / MAX; Q1's DECIMAL arithmetic and AVG are not on
//!   the device yet).
//! - `int_keys_64k`: `GROUP BY k1, k2` over two Int32 columns, 65536 groups.
//! - `string_filter`: `WHERE status = 'O' AND flag IN ('A', 'R') GROUP BY k1`.
//!
//! Each runs on DataFusion with 1 and 4 target partitions and with the
//! Cuberel adapter (throughput preset, GROUP BY on the device) with 1 and 4.
//! One session per variant is reused across samples, as a server would; the
//! first run (which builds the snapshot dictionaries) is reported apart.
//! Every sample's sorted output must equal DataFusion's.
use cubecl::Device;
use cuberel::Executor;
use datafusion::{
    arrow::{
        array::{Int32Array, StringViewArray},
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
        util::pretty::pretty_format_batches,
    },
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::{env, error::Error, sync::Arc, time::Instant};

const QUERIES: [(&str, &str); 3] = [
    (
        "q1_shape",
        "SELECT flag, status, sum(q), sum(price), count(q), min(disc), max(disc), count(*) \
         FROM lineitem WHERE ship <= CAST(2400 AS INT) GROUP BY flag, status ORDER BY flag, status",
    ),
    (
        "int_keys_64k",
        "SELECT k1, k2, count(*), sum(q), max(price) FROM lineitem GROUP BY k1, k2 ORDER BY k1, k2",
    ),
    (
        "string_filter",
        "SELECT k1, count(*), sum(price) FROM lineitem \
         WHERE status = 'O' AND flag IN ('A', 'R') GROUP BY k1 ORDER BY k1",
    ),
];

fn generate(rows: usize, batch: usize) -> Vec<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("flag", DataType::Utf8View, false),
        Field::new("status", DataType::Utf8View, false),
        Field::new("k1", DataType::Int32, false),
        Field::new("k2", DataType::Int32, false),
        Field::new("q", DataType::Int32, false),
        Field::new("price", DataType::Int32, false),
        Field::new("disc", DataType::Int32, false),
        Field::new("ship", DataType::Int32, false),
    ]));
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut out = Vec::new();
    let mut start = 0;
    while start < rows {
        let n = batch.min(rows - start);
        let (mut flag, mut status) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut ints: [Vec<i32>; 6] = Default::default();
        for _ in 0..n {
            let r = next();
            // Like TPC-H: shipped lines are R/A and F, open ones N and O.
            let ship = (r % 2526) as i32;
            let open = ship > 1700;
            flag.push(if open {
                "N"
            } else if r & (1 << 20) == 0 {
                "R"
            } else {
                "A"
            });
            status.push(if open && ship != 1701 { "O" } else { "F" });
            ints[0].push(((r >> 24) % 256) as i32);
            ints[1].push(((r >> 32) % 256) as i32);
            ints[2].push(((r >> 40) % 50) as i32 + 1);
            ints[3].push(((r >> 13) % 100_000) as i32);
            ints[4].push(((r >> 50) % 11) as i32);
            ints[5].push(ship);
        }
        let [k1, k2, q, price, disc, ship] = ints;
        out.push(
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringViewArray::from(flag)),
                    Arc::new(StringViewArray::from(status)),
                    Arc::new(Int32Array::from(k1)),
                    Arc::new(Int32Array::from(k2)),
                    Arc::new(Int32Array::from(q)),
                    Arc::new(Int32Array::from(price)),
                    Arc::new(Int32Array::from(disc)),
                    Arc::new(Int32Array::from(ship)),
                ],
            )
            .unwrap(),
        );
        start += n;
    }
    out
}

fn context(
    batches: &[RecordBatch],
    partitions: usize,
    executor: Option<&Executor>,
) -> Result<SessionContext, Box<dyn Error>> {
    let config = SessionConfig::new().with_target_partitions(partitions);
    let ctx = match executor {
        Some(executor) => SessionContext::new_with_state(
            cuberel::datafusion::register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                cuberel::datafusion::AdapterOptions::throughput(executor.clone())
                    .with_group_aggregate_placement(cuberel::datafusion::Placement::Device),
            )
            .build(),
        ),
        None => SessionContext::new_with_config(config),
    };
    let mut parts = vec![Vec::new(); partitions];
    for (i, b) in batches.iter().enumerate() {
        parts[i % partitions].push(b.clone());
    }
    ctx.register_table(
        "lineitem",
        Arc::new(MemTable::try_new(batches[0].schema(), parts)?),
    )?;
    Ok(ctx)
}

/// Plan, run and format one query; seconds and the pretty-printed rows.
async fn run(
    ctx: &SessionContext,
    sql: &str,
    device: bool,
) -> Result<(f64, String), Box<dyn Error>> {
    let start = Instant::now();
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let out = collect(plan.clone(), ctx.task_ctx()).await?;
    let seconds = start.elapsed().as_secs_f64();
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    assert_eq!(device, shown.contains("CubeGroupAggregateExec"), "{shown}");
    Ok((seconds, pretty_format_batches(&out)?.to_string()))
}

fn median(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (
        samples[samples.len() / 2],
        samples[0],
        samples[samples.len() - 1],
    )
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    let device = match args.get(1).map(String::as_str) {
        Some("cpu") => Device::cpu()?,
        Some("metal") => Device::metal(Default::default())?,
        _ => return Err("select backend: bench_group_keys metal|cpu [rows] [batch] [warm]".into()),
    };
    let rows: usize = args.get(2).map_or(Ok(6 << 20), |s| s.parse())?;
    let batch: usize = args.get(3).map_or(Ok(8192), |s| s.parse())?;
    let warm: usize = args.get(4).map_or(Ok(10), |s| s.parse())?;
    let executor = Executor::new(device.client())?;
    let batches = generate(rows, batch);
    println!("rows={rows} batch={batch} warm={warm} backend={}", args[1]);
    println!("query,variant,first_ms,median_ms,min_ms,max_ms");
    for (name, sql) in QUERIES {
        let reference = run(&context(&batches, 1, None)?, sql, false).await?.1;
        for (variant, partitions, adapter) in [
            ("datafusion_p1", 1, None),
            ("datafusion_p4", 4, None),
            ("sql_device_p1", 1, Some(&executor)),
            ("sql_device_p4", 4, Some(&executor)),
        ] {
            let ctx = context(&batches, partitions, adapter)?;
            let (first, out) = run(&ctx, sql, adapter.is_some()).await?;
            assert_eq!(out, reference, "{name} {variant}");
            let mut samples = Vec::with_capacity(warm);
            for _ in 0..warm {
                let (seconds, out) = run(&ctx, sql, adapter.is_some()).await?;
                assert_eq!(out, reference, "{name} {variant}");
                samples.push(seconds * 1e3);
            }
            let (median, min, max) = median(&mut samples);
            println!(
                "{name},{variant},{:.1},{median:.1},{min:.1},{max:.1}",
                first * 1e3
            );
        }
    }
    Ok(())
}
