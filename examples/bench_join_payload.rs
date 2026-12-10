//! TPC-H join payload benchmark against a DataFusion CPU oracle.
//!
//! `cargo run --release --locked --all-features --example bench_join_payload -- metal|cpu [scale=1] [warm=10] [queries=18,12]`

#[cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
#[path = "support/tpch.rs"]
mod tpch;

#[cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
mod runtime {
    use super::tpch;
    use cubecl::Device;
    use cuberel::{
        Executor,
        datafusion::{AdapterOptions, CubeHashJoinExec, Placement, register},
    };
    use datafusion::{
        execution::session_state::SessionStateBuilder,
        physical_plan::ExecutionPlan,
        prelude::{SessionConfig, SessionContext},
    };
    use std::{env, error::Error, sync::Arc, time::Instant};

    fn context(
        tables: &[tpch::Table],
        executor: Option<&Executor>,
    ) -> Result<SessionContext, Box<dyn Error>> {
        let config = SessionConfig::new().with_target_partitions(1);
        let ctx = match executor {
            Some(executor) => SessionContext::new_with_state(
                register(
                    SessionStateBuilder::new_with_default_features().with_config(config),
                    AdapterOptions::throughput(executor.clone())
                        .with_min_device_rows(0)
                        .with_group_aggregate_placement(Placement::Device)
                        .with_join_placement(Placement::Device)
                        .with_row_fragment_placement(Placement::Cpu),
                )
                .build(),
            ),
            None => SessionContext::new_with_config(config),
        };
        tpch::register_tables(&ctx, tables)?;
        Ok(ctx)
    }

    fn device_joins(plan: &Arc<dyn ExecutionPlan>) -> usize {
        (if plan.is::<CubeHashJoinExec>() { 1 } else { 0 })
            + plan.children().into_iter().map(device_joins).sum::<usize>()
    }

    fn parse_queries(value: &str) -> Result<Vec<usize>, Box<dyn Error>> {
        let queries = value
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?;
        if queries.is_empty() || queries.iter().any(|&q| !(1..=22).contains(&q)) {
            return Err("queries must be comma-separated TPC-H numbers from 1 to 22".into());
        }
        Ok(queries)
    }

    pub async fn run() -> Result<(), Box<dyn Error>> {
        let args: Vec<String> = env::args().skip(1).collect();
        let backend = args.first().map(String::as_str).unwrap_or("");
        let device = match backend {
            #[cfg(feature = "cpu")]
            "cpu" => Device::cpu()?,
            #[cfg(feature = "metal")]
            "metal" => Device::metal(Default::default())?,
            _ => {
                return Err(
                    "usage: bench_join_payload metal|cpu [scale=1] [warm=10] [queries=18,12]"
                        .into(),
                );
            }
        };
        let scale: f64 = args.get(1).map_or(Ok(1.0), |s| s.parse())?;
        let warm: usize = args.get(2).map_or(Ok(10), |s| s.parse())?;
        let queries = args.get(3).map_or(Ok(vec![18, 12]), |s| parse_queries(s))?;
        let executor = Executor::new(device.client())?;
        let tables = tpch::generate(scale, 1, 8192);
        let oracle = context(&tables, None)?;
        let device_ctx = context(&tables, Some(&executor))?;
        eprintln!(
            "backend={backend} scale={scale} warm={warm} source_partitions=1 source_batch_rows=8192"
        );
        eprintln!(
            "table_rows={}",
            tables
                .iter()
                .map(|t| format!("{}={}", t.name, t.rows()))
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!("query,sample,elapsed_ns,device_joins");
        for query in queries {
            let sql = tpch::QUERIES[query - 1];
            let expected_run = tpch::run(&oracle, sql).await?;
            let expected = tpch::canonical(&expected_run.plan, &expected_run.batches);
            for sample_index in 0..=warm {
                let start = Instant::now();
                let actual_run = tpch::run(&device_ctx, sql).await?;
                let elapsed_ns = start.elapsed().as_nanos();
                let actual = tpch::canonical(&actual_run.plan, &actual_run.batches);
                if let Some(diff) = tpch::first_difference(&expected, &actual) {
                    return Err(
                        format!("Q{query} differs from DataFusion CPU oracle: {diff}").into(),
                    );
                }
                if sample_index == 0 {
                    eprintln!(
                        "Q{query} first physical plan:\n{}",
                        datafusion::physical_plan::displayable(actual_run.plan.as_ref())
                            .indent(true)
                    );
                }
                let sample = if sample_index == 0 {
                    "first".to_string()
                } else {
                    format!("warm{sample_index}")
                };
                println!(
                    "{query},{sample},{elapsed_ns},{}",
                    device_joins(&actual_run.plan)
                );
            }
        }
        Ok(())
    }
}

#[cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    runtime::run().await
}

#[cfg(not(all(feature = "datafusion", any(feature = "cpu", feature = "metal"))))]
fn main() {
    eprintln!("Enable datafusion and cpu or metal to run this example");
    std::process::exit(2);
}
