//! GROUP BY benchmark: device hash GROUP BY (executor API and SQL) against
//! CPU hash aggregation.
//!
//! `cargo run --release --locked --all-features --example bench_group_by -- metal [rows] [batch] [warm]`
//!
//! Every case aggregates `SELECT k, count(*), count(x), sum(x), min(x), max(x)
//! GROUP BY k` over nullable Int32 `k` / `x` (1% NULL keys, 10% NULL values)
//! split into `batch`-row batches, at several key cardinalities. Variants:
//!
//! - `device_e2e`: upload every batch, accumulate, materialize (sorted groups).
//! - `device_resident`: batches already uploaded; accumulate and materialize.
//! - `host_hash`: one thread, open-addressing hash aggregation over the same
//!   host slices (a lower bound for any CPU engine's per-row work).
//! - `datafusion_p1` / `datafusion_p4`: the SQL above on DataFusion 55 with 1
//!   and 4 target partitions, MemTable input, including planning.
//! - `sql_device_p1` / `sql_device_p4`: the same SQL with the Cuberel adapter
//!   (throughput preset), which places it as one `CubeGroupAggregateExec`.
//!
//! Every sample's result is checked against the host hash result, outside the
//! timed region (for the SQL variants, after `collect`). Reported values are
//! the median and min/max over `warm` samples after one warm-up.
//!
//! `GB_FUSION=0` evaluates the key and arguments as separate expression
//! kernels instead of inside the hash kernel (E3), for both the executor API
//! and SQL.
use cubecl::Device;
use cuberel::{
    Aggregate, AggregateValue, Batch, ColumnData, DataType, Executor, Field, Parameters, Schema,
    col, prepare,
};
use datafusion::{
    arrow::{
        array::{Array, Int32Array, Int64Array},
        datatypes::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema},
        record_batch::RecordBatch,
    },
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::{collections::BTreeMap, env, error::Error, sync::Arc, time::Instant};

type Groups = BTreeMap<(bool, Option<i32>), [i64; 5]>;

struct Data {
    keys: Vec<i32>,
    key_valid: Vec<u32>,
    values: Vec<i32>,
    value_valid: Vec<u32>,
}

fn generate(rows: usize, cardinality: u64) -> Data {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ cardinality;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut data = Data {
        keys: Vec::with_capacity(rows),
        key_valid: Vec::with_capacity(rows),
        values: Vec::with_capacity(rows),
        value_valid: Vec::with_capacity(rows),
    };
    for _ in 0..rows {
        let r = next();
        data.keys
            .push(((r >> 8) % cardinality) as i32 * 2_654_435 - 1_000_000);
        data.key_valid.push(u32::from(r % 100 != 0));
        data.values.push((next() % 2_000_001) as i32 - 1_000_000);
        data.value_valid.push(u32::from(r % 10 != 3));
    }
    data
}

/// Open addressing on (key or NULL) with a multiplicative hash.
fn host_hash(data: &Data, max_groups: usize) -> Groups {
    let capacity = (max_groups * 2 + 2).next_power_of_two();
    let mut slots: Vec<Option<(Option<i32>, [i64; 5])>> = vec![None; capacity];
    for i in 0..data.keys.len() {
        let key = (data.key_valid[i] != 0).then_some(data.keys[i]);
        let mut h = key.map_or(capacity - 1, |k| {
            ((k as u32).wrapping_mul(0x9e37_79b1) as usize) & (capacity - 1)
        });
        let state = loop {
            match &mut slots[h] {
                Some((k, state)) if *k == key => break state,
                Some(_) => h = (h + 1) & (capacity - 1),
                empty @ None => {
                    *empty = Some((key, [0, 0, 0, i64::MAX, i64::MIN]));
                    break &mut empty.as_mut().unwrap().1;
                }
            }
        };
        state[0] += 1;
        if data.value_valid[i] != 0 {
            let v = i64::from(data.values[i]);
            state[1] += 1;
            state[2] += v;
            state[3] = state[3].min(v);
            state[4] = state[4].max(v);
        }
    }
    slots
        .into_iter()
        .flatten()
        .map(|(k, s)| ((k.is_none(), k), s))
        .collect()
}

fn device_groups(result: &cuberel::GroupedResult) -> Groups {
    let value = |column: usize, row: usize| match &result.columns[column].1[row] {
        AggregateValue::Count(n) => *n as i64,
        AggregateValue::I64(v) => v.unwrap_or(0),
        AggregateValue::I32(v) => {
            v.map_or(if column == 3 { i64::MAX } else { i64::MIN }, i64::from)
        }
        AggregateValue::F32(_) => unreachable!(),
    };
    result
        .keys
        .iter()
        .enumerate()
        .map(|(row, &k)| ((k.is_none(), k), std::array::from_fn(|c| value(c, row))))
        .collect()
}

fn arrow_batches(data: &Data, batch: usize) -> Vec<RecordBatch> {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k", ArrowType::Int32, true),
        ArrowField::new("x", ArrowType::Int32, true),
    ]));
    let k = Int32Array::from_iter(
        data.keys
            .iter()
            .zip(&data.key_valid)
            .map(|(&v, &ok)| (ok != 0).then_some(v)),
    );
    let x = Int32Array::from_iter(
        data.values
            .iter()
            .zip(&data.value_valid)
            .map(|(&v, &ok)| (ok != 0).then_some(v)),
    );
    let all = RecordBatch::try_new(schema, vec![Arc::new(k), Arc::new(x)]).unwrap();
    (0..data.keys.len())
        .step_by(batch)
        .map(|start| all.slice(start, batch.min(data.keys.len() - start)))
        .collect()
}

/// Plan and run the SQL; the timed part of a SQL variant. Converting the
/// output to [`Groups`] for the check ([`sql_groups`]) is not timed, as the
/// device variants' [`device_groups`] is not.
async fn datafusion_batches(
    batches: &[RecordBatch],
    partitions: usize,
    adapter: Option<&Executor>,
) -> Result<Vec<RecordBatch>, Box<dyn Error>> {
    let config = SessionConfig::new().with_target_partitions(partitions);
    let ctx = match adapter {
        Some(executor) => SessionContext::new_with_state(
            cuberel::datafusion::register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                cuberel::datafusion::AdapterOptions::throughput(executor.clone())
                    .with_group_aggregate_placement(cuberel::datafusion::Placement::Device)
                    .with_max_device_groups(0)
                    .with_group_fusion(fusion()),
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
        "t",
        Arc::new(MemTable::try_new(batches[0].schema(), parts)?),
    )?;
    let plan = ctx
        .sql("SELECT k, count(*), count(x), sum(x), min(x), max(x) FROM t GROUP BY k")
        .await?
        .create_physical_plan()
        .await?;
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    assert_eq!(
        adapter.is_some(),
        shown.contains("CubeGroupAggregateExec"),
        "{shown}"
    );
    let out = collect(plan.clone(), ctx.task_ctx()).await?;
    if adapter.is_some() && env::var("GB_EXPLAIN").is_ok() {
        eprintln!(
            "{}",
            datafusion::physical_plan::display::DisplayableExecutionPlan::with_metrics(
                plan.as_ref()
            )
            .indent(true)
        );
    }
    Ok(out)
}

fn sql_groups(out: Vec<RecordBatch>) -> Groups {
    let mut groups = Groups::new();
    for b in out {
        let k = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        let col64 = |i: usize| b.column(i).as_any().downcast_ref::<Int64Array>().unwrap();
        let col32 = |i: usize| b.column(i).as_any().downcast_ref::<Int32Array>().unwrap();
        for r in 0..b.num_rows() {
            let key = k.is_valid(r).then(|| k.value(r));
            let sum = col64(3);
            let (min, max) = (col32(4), col32(5));
            groups.insert(
                (key.is_none(), key),
                [
                    col64(1).value(r),
                    col64(2).value(r),
                    if sum.is_valid(r) { sum.value(r) } else { 0 },
                    if min.is_valid(r) {
                        i64::from(min.value(r))
                    } else {
                        i64::MAX
                    },
                    if max.is_valid(r) {
                        i64::from(max.value(r))
                    } else {
                        i64::MIN
                    },
                ],
            );
        }
    }
    groups
}

fn summarize(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (
        samples[samples.len() / 2],
        samples[0],
        samples[samples.len() - 1],
    )
}

/// `GB_FUSION=0` disables E3 fusion.
fn fusion() -> bool {
    env::var("GB_FUSION").map_or(true, |v| v != "0")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    let device = match args.get(1).map(String::as_str) {
        Some("cpu") => Device::cpu()?,
        Some("metal") => Device::metal(Default::default())?,
        _ => return Err("select backend: bench_group_by metal|cpu [rows] [batch] [warm]".into()),
    };
    let rows: usize = args.get(2).map_or(Ok(8 << 20), |s| s.parse())?;
    let batch_rows: usize = args.get(3).map_or(Ok(256 << 10), |s| s.parse())?;
    let warm: usize = args.get(4).map_or(Ok(10), |s| s.parse())?;
    let executor = Executor::new(device.client())?;
    let schema = Schema::from_fields(
        &[
            Field::new("k", DataType::I32).with_nullable(true),
            Field::new("x", DataType::I32).with_nullable(true),
        ],
        &[],
    )?;
    let key = prepare(&col("k"), &schema)?;
    let x = prepare(&col("x"), &schema)?;
    let aggregates = [
        ("n", Aggregate::CountStar),
        ("valid", Aggregate::Count(x.clone())),
        ("sum", Aggregate::Sum(x.clone())),
        ("min", Aggregate::Min(x.clone())),
        ("max", Aggregate::Max(x)),
    ];
    let parameters = Parameters::new();
    println!("rows={rows} batch={batch_rows} warm={warm}");
    println!("cardinality,variant,groups,p50_ms,min_ms,max_ms");
    // Tuning knobs: `GB_CARDS=16,256` picks cardinalities, `GB_LOCAL=slots,tiles`
    // (or `0`) forces the local pre-aggregation plan, `GB_DEVICE_ONLY=1` skips
    // the CPU variants.
    let cards: Vec<u64> = env::var("GB_CARDS").map_or_else(
        |_| vec![1, 16, 32, 1024, 65_536, 1_000_000],
        |v| v.split(',').map(|c| c.parse().expect("GB_CARDS")).collect(),
    );
    let local: Option<(u32, u32)> = env::var("GB_LOCAL").ok().map(|v| {
        let mut it = v.split(',').map(|n| n.parse().expect("GB_LOCAL"));
        (it.next().unwrap(), it.next().unwrap_or(16))
    });
    let device_only = env::var("GB_DEVICE_ONLY").is_ok();
    let new_table = |max_groups: u32| -> Result<cuberel::DeviceGroupTable, Box<dyn Error>> {
        let mut table = executor.group_table(&key, &aggregates, max_groups)?;
        table.set_fusion(fusion());
        if let Some((slots, tiles)) = local {
            table.set_local_plan(slots, tiles);
        }
        Ok(table)
    };
    for cardinality in cards {
        let data = generate(rows, cardinality);
        // NULL keys form one more group.
        let max_groups = cardinality as u32 + 1;
        let expected = host_hash(&data, max_groups as usize);
        let host_batches: Vec<Batch<'_>> = (0..rows)
            .step_by(batch_rows)
            .map(|start| {
                let end = (start + batch_rows).min(rows);
                Batch::new(end - start)
                    .with_column(
                        "k",
                        ColumnData::NullableI32 {
                            values: &data.keys[start..end],
                            validity: &data.key_valid[start..end],
                        },
                    )
                    .unwrap()
                    .with_column(
                        "x",
                        ColumnData::NullableI32 {
                            values: &data.values[start..end],
                            validity: &data.value_valid[start..end],
                        },
                    )
                    .unwrap()
            })
            .collect();
        let resident: Vec<_> = host_batches
            .iter()
            .map(|b| executor.upload(b))
            .collect::<Result<_, _>>()?;
        let arrow = arrow_batches(&data, batch_rows);
        let report = |variant: &str, samples: &mut [f64]| {
            let (p50, min, max) = summarize(samples);
            println!(
                "{cardinality},{variant},{},{p50:.3},{min:.3},{max:.3}",
                expected.len()
            );
        };

        let mut e2e = Vec::new();
        let mut res = Vec::new();
        let mut host = Vec::new();
        let mut p1 = Vec::new();
        let mut p4 = Vec::new();
        let mut s1 = Vec::new();
        let mut s4 = Vec::new();
        for sample in 0..=warm {
            let t = Instant::now();
            let mut table = new_table(max_groups)?;
            for b in &host_batches {
                table.accumulate(&executor.upload(b)?, &parameters)?;
            }
            let out = table.materialize()?;
            let e2e_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(device_groups(&out), expected, "device_e2e");

            let t = Instant::now();
            let mut table = new_table(max_groups)?;
            for b in &resident {
                table.accumulate(b, &parameters)?;
            }
            let out = table.materialize()?;
            let res_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(device_groups(&out), expected, "device_resident");

            if sample != 0 {
                e2e.push(e2e_ms);
                res.push(res_ms);
            }
            if device_only {
                continue;
            }
            let t = Instant::now();
            let out = host_hash(&data, max_groups as usize);
            let host_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(out, expected, "host_hash");

            let t = Instant::now();
            let out = datafusion_batches(&arrow, 1, None).await?;
            let p1_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(sql_groups(out), expected, "datafusion_p1");

            let t = Instant::now();
            let out = datafusion_batches(&arrow, 4, None).await?;
            let p4_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(sql_groups(out), expected, "datafusion_p4");

            let t = Instant::now();
            let out = datafusion_batches(&arrow, 1, Some(&executor)).await?;
            let s1_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(sql_groups(out), expected, "sql_device_p1");

            let t = Instant::now();
            let out = datafusion_batches(&arrow, 4, Some(&executor)).await?;
            let s4_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(sql_groups(out), expected, "sql_device_p4");

            if sample != 0 {
                host.push(host_ms);
                p1.push(p1_ms);
                p4.push(p4_ms);
                s1.push(s1_ms);
                s4.push(s4_ms);
            }
        }
        report("device_e2e", &mut e2e);
        report("device_resident", &mut res);
        if !device_only {
            report("host_hash", &mut host);
            report("datafusion_p1", &mut p1);
            report("datafusion_p4", &mut p4);
            report("sql_device_p1", &mut s1);
            report("sql_device_p4", &mut s4);
        }
    }
    Ok(())
}
