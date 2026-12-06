//! Export a real SQL run for scripts/execution_viewer.py. No backend trace patch.
#[cfg(any(feature = "cpu", feature = "metal"))]
mod enabled {
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use cuberel::{
        Executor,
        datafusion::{
            AdapterOptions, PlacementMode, ProfilingMode, SharedResources, SnapshotMetadata,
            execution_snapshot, register,
        },
    };
    use datafusion::{
        common::ScalarValue,
        datasource::MemTable,
        execution::session_state::SessionStateBuilder,
        physical_plan::{collect, displayable},
        prelude::{SessionConfig, SessionContext},
    };
    use serde_json::Value;
    use std::{path::PathBuf, sync::Arc, time::Instant};

    fn rows(batches: &[RecordBatch]) -> Vec<Vec<ScalarValue>> {
        batches
            .iter()
            .flat_map(|b| {
                (0..b.num_rows()).map(move |r| {
                    b.columns()
                        .iter()
                        .map(|a| ScalarValue::try_from_array(a, r).unwrap())
                        .collect()
                })
            })
            .collect()
    }
    pub async fn run() -> Result<(), Box<dyn std::error::Error>> {
        let mut args = std::env::args().skip(1);
        let backend = args.next().unwrap_or_else(|| "cpu".into());
        let case = args.next().unwrap_or_else(|| "aggregate".into());
        let output = PathBuf::from(args.next().unwrap_or_else(|| "execution.json".into()));
        let limit: usize = args.next().unwrap_or_else(|| "8".into()).parse()?;
        if args.next().is_some() {
            return Err("usage: execution_snapshot BACKEND aggregate|projection|cpu-only OUTPUT.json [CAPTURE_LIMIT]".into());
        }
        let sql = match case.as_str() {
            "aggregate" | "cpu-only" => {
                "SELECT COUNT(*) AS rows, COUNT(x) AS count, SUM(x) AS sum, MIN(x) AS min, MAX(x) AS max FROM t WHERE x >= CAST(30 AS INT)"
            }
            "projection" => {
                "SELECT x AS value, x IS NULL AS missing FROM t WHERE x >= CAST(30 AS INT) ORDER BY value DESC"
            }
            _ => return Err(format!("unknown case {case}").into()),
        };
        let device = match backend.as_str() {
            #[cfg(feature = "cpu")]
            "cpu" => cubecl::Device::cpu()?,
            #[cfg(feature = "metal")]
            "metal" => cubecl::Device::metal(Default::default())?,
            _ => return Err(format!("backend {backend} not enabled").into()),
        };
        let executor =
            Executor::with_cube_size(device.client(), if backend == "cpu" { 8 } else { 64 })?;
        let resources = SharedResources::default();
        let options = AdapterOptions::with_resources(executor.clone(), resources.clone())
            .with_profiling_mode(ProfilingMode::Host)
            .with_stage_graph_capture(limit)
            .with_placement_mode(if case == "cpu-only" {
                PlacementMode::CpuOnly
            } else {
                PlacementMode::OptIn
            });
        let config = SessionConfig::new()
            .with_target_partitions(1)
            .with_batch_size(1024);
        let ctx = SessionContext::new_with_config(config.clone());
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let batches = (0..4)
            .map(|b| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int32Array::from(
                        (0..1024)
                            .map(|i| {
                                let i = b * 1024 + i;
                                if i % 7 == 0 { None } else { Some(i % 100) }
                            })
                            .collect::<Vec<_>>(),
                    ))],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        ctx.register_table("t", Arc::new(MemTable::try_new(schema, vec![batches])?))?;
        let dataframe = ctx.sql(sql).await?;
        let logical = dataframe.logical_plan().display_indent().to_string();
        let original = dataframe.create_physical_plan().await?;
        let original_text = displayable(original.as_ref()).indent(true).to_string();
        // Use a separate physical plan so CPU-oracle metrics cannot contaminate
        // the source nodes subsequently used by the captured device run.
        let oracle_plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let oracle = collect(oracle_plan, ctx.task_ctx()).await?;
        let state = register(
            SessionStateBuilder::new_with_default_features().with_config(config),
            options,
        )
        .build();
        let mut plan = original;
        for rule in state
            .physical_optimizers()
            .iter()
            .filter(|r| r.name() == "cuberel" || r.name() == "sanity_check")
        {
            plan = rule.optimize(plan, state.config_options())?;
        }
        let start = Instant::now();
        let result = collect(plan.clone(), ctx.task_ctx()).await?;
        let query_wall = start.elapsed();
        assert_eq!(
            result.first().map(RecordBatch::schema),
            oracle.first().map(RecordBatch::schema)
        );
        assert_eq!(
            rows(&result),
            rows(&oracle),
            "DataFusion CPU oracle mismatch"
        );
        let flat = rows(&result);
        let summary = format!(
            "CPU oracle matched; {} rows; first 8 rows: {:?}",
            flat.len(),
            &flat[..flat.len().min(8)]
        );
        let snapshot = execution_snapshot(
            &plan,
            SnapshotMetadata {
                backend: &backend,
                sql,
                logical_plan: &logical,
                original_plan: &original_text,
                result: &summary,
                query_wall,
            },
        )?;
        let data: Value = serde_json::from_str(snapshot.json())?;
        let fragments = data["fragments"].as_array().ok_or("missing fragments")?;
        if case != "cpu-only" {
            assert!(!fragments.is_empty(), "query did not use Cuberel");
        }
        let mut total_captured = 0;
        let mut total_omitted = 0;
        for fragment in fragments {
            for p in fragment["captures"].as_array().unwrap() {
                total_omitted += p["dropped"].as_u64().unwrap();
                for r in p["requests"].as_array().unwrap() {
                    let stages = r["stages"].as_array().unwrap();
                    for (id, s) in stages.iter().enumerate() {
                        assert!(
                            s["dependencies"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .all(|d| d.as_u64().unwrap() < (id as u64))
                        );
                    }
                    total_captured += r["kernel_launches"].as_u64().unwrap();
                    assert_eq!(
                        stages
                            .iter()
                            .filter(|s| !["Upload", "ResidentInput", "Materialize"]
                                .contains(&s["kind"].as_str().unwrap()))
                            .count() as u64,
                        r["kernel_launches"].as_u64().unwrap()
                    );
                }
            }
        }
        if total_omitted == 0 && limit > 0 {
            assert_eq!(total_captured, executor.stats().kernel_launches);
        }
        snapshot.write_new(&output)?;
        drop(result);
        drop(oracle);
        let resource_snapshot = resources.snapshot();
        assert_eq!(resource_snapshot.active_requests, 0);
        assert_eq!(resource_snapshot.host_bytes, 0);
        assert_eq!(resource_snapshot.device_bytes, 0);
        println!(
            "{}: CPU oracle passed, {} fragments, {} captured launches, {} omitted requests",
            output.display(),
            fragments.len(),
            total_captured,
            total_omitted
        );
        Ok(())
    }
}
#[cfg(any(feature = "cpu", feature = "metal"))]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    enabled::run().await
}
#[cfg(not(any(feature = "cpu", feature = "metal")))]
fn main() {
    eprintln!("Enable cpu or metal to export a real execution snapshot.");
}
