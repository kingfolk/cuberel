//! SQL LIKE benchmark for dictionary-coded Utf8View predicates.
//!
//! `cargo run --release --locked --all-features --example bench_dictionary_predicates -- metal|cpu [rows=1048576] [warm=10]`
#![cfg_attr(
    not(all(feature = "datafusion", any(feature = "cpu", feature = "metal"))),
    allow(dead_code)
)]

#[cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
mod runtime {
    use arrow_array::{Array, Int32Array, Int64Array, RecordBatch, StringViewArray};
    use arrow_schema::{DataType, Field, Schema};
    use cuberel::{
        Executor,
        datafusion::{
            AdapterOptions, CubeAggregateExec, CubeExec, CubeGroupAggregateExec, Placement,
            register,
        },
    };
    use datafusion::{
        datasource::MemTable,
        execution::session_state::SessionStateBuilder,
        physical_plan::{ExecutionPlan, collect, displayable},
        prelude::{SessionConfig, SessionContext},
    };
    use std::{env, error::Error, sync::Arc, time::Instant};

    const CASES: [(&str, &str); 2] = [
        (
            "dispersed",
            "SELECT count(*) AS n, sum(x) AS total FROM t WHERE s LIKE '%even%'",
        ),
        (
            "range",
            "SELECT count(*) AS n, sum(x) AS total FROM t WHERE s LIKE 'v00%'",
        ),
    ];

    fn make_table(rows: usize) -> Result<(Arc<Schema>, Vec<RecordBatch>), Box<dyn Error>> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Utf8View, true),
            Field::new("x", DataType::Int32, false),
        ]));
        let dictionary: Vec<String> = (0..128)
            .map(|code| format!("v{code:03}_{}", if code % 2 == 0 { "even" } else { "odd" }))
            .collect();
        let mut batches = Vec::new();
        let mut start = 0;
        while start < rows {
            let len = 8192.min(rows - start);
            let mut strings = Vec::with_capacity(len);
            let mut values = Vec::with_capacity(len);
            for i in start..start + len {
                strings.push((i % 97 != 0).then(|| dictionary[i % dictionary.len()].clone()));
                values.push((i % 2048) as i32 - 1024);
            }
            batches.push(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringViewArray::from(strings)),
                    Arc::new(Int32Array::from(values)),
                ],
            )?);
            start += len;
        }
        Ok((schema, batches))
    }

    fn expected(rows: usize, case: &str) -> (i64, Option<i64>) {
        let mut count = 0_i64;
        let mut sum = 0_i64;
        for i in 0..rows {
            if i % 97 == 0 {
                continue;
            }
            let code = i % 128;
            let matched = match case {
                "dispersed" => code % 2 == 0,
                "range" => code < 10,
                _ => unreachable!(),
            };
            if matched {
                count += 1;
                sum += (i % 2048) as i64 - 1024;
            }
        }
        (count, (count != 0).then_some(sum))
    }

    fn count_nodes(plan: &Arc<dyn ExecutionPlan>) -> usize {
        (if plan.is::<CubeExec>()
            || plan.is::<CubeAggregateExec>()
            || plan.is::<CubeGroupAggregateExec>()
        {
            1
        } else {
            0
        }) + plan.children().into_iter().map(count_nodes).sum::<usize>()
    }

    fn context(
        schema: Arc<Schema>,
        batches: Vec<RecordBatch>,
        executor: Executor,
    ) -> Result<SessionContext, Box<dyn Error>> {
        let state = register(
            SessionStateBuilder::new_with_default_features()
                .with_config(SessionConfig::new().with_target_partitions(1)),
            AdapterOptions::throughput(executor)
                .with_min_device_rows(0)
                .with_row_fragment_placement(Placement::Device)
                .with_group_aggregate_placement(Placement::Device),
        );
        let ctx = SessionContext::new_with_state(state.build());
        ctx.register_table("t", Arc::new(MemTable::try_new(schema, vec![batches])?))?;
        Ok(ctx)
    }

    async fn sample(
        ctx: &SessionContext,
        sql: &str,
    ) -> Result<(u128, Arc<dyn ExecutionPlan>, Vec<RecordBatch>), Box<dyn Error>> {
        let start = Instant::now();
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let batches = collect(plan.clone(), ctx.task_ctx()).await?;
        Ok((start.elapsed().as_nanos(), plan, batches))
    }

    pub async fn run() -> Result<(), Box<dyn Error>> {
        let args: Vec<String> = env::args().skip(1).collect();
        let backend = args.first().map(String::as_str).unwrap_or("");
        let device = match backend {
            #[cfg(feature = "cpu")]
            "cpu" => cubecl::Device::cpu()?,
            #[cfg(feature = "metal")]
            "metal" => cubecl::Device::metal(Default::default())?,
            _ => {
                return Err(
                    "usage: bench_dictionary_predicates metal|cpu [rows=1048576] [warm=10]".into(),
                );
            }
        };
        let rows: usize = args.get(1).map_or(Ok(1_048_576), |s| s.parse())?;
        let warm: usize = args.get(2).map_or(Ok(10), |s| s.parse())?;
        if rows == 0 {
            return Err("rows must be greater than zero".into());
        }
        eprintln!("backend={backend} rows={rows} warm={warm} batch=8192");
        let (schema, batches) = make_table(rows)?;
        let ctx = context(schema, batches, Executor::new(device.client())?)?;
        println!("case,sample,elapsed_ns,n,sum,device_nodes");
        for (case, sql) in CASES {
            let expected = expected(rows, case);
            for sample_index in 0..=warm {
                let (elapsed, plan, output) = sample(&ctx, sql).await?;
                if sample_index == 0 {
                    eprintln!(
                        "case={case} first physical plan:\n{}",
                        displayable(plan.as_ref()).indent(true)
                    );
                }
                if output.len() != 1 || output[0].num_rows() != 1 {
                    return Err(format!(
                        "{case}: expected one result row, got {} batches",
                        output.len()
                    )
                    .into());
                }
                let count_array = output[0]
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or("COUNT(*) result was not Int64")?;
                if count_array.is_null(0) {
                    return Err(format!("{case}: COUNT(*) unexpectedly returned NULL").into());
                }
                let n = count_array.value(0);
                let sum_array = output[0]
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or("SUM(x) result was not Int64")?;
                let sum = if sum_array.is_null(0) {
                    None
                } else {
                    Some(sum_array.value(0))
                };
                if (n, sum) != expected || (n == 0) != sum.is_none() {
                    return Err(format!("{case}: expected {expected:?}, got ({n}, {sum:?})").into());
                }
                let label = if sample_index == 0 {
                    "first".to_string()
                } else {
                    format!("warm{sample_index}")
                };
                let sum_csv = sum.map_or_else(|| "NULL".to_string(), |value| value.to_string());
                println!(
                    "{case},{label},{elapsed},{n},{sum_csv},{}",
                    count_nodes(&plan)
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
