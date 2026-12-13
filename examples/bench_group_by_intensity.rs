//! GROUP BY compute-intensity sweep: does the device gain more over the CPU as
//! each row needs more work, with the input held fixed?
//!
//! `cargo run --release --locked --all-features --example bench_group_by_intensity -- metal [rows] [batch] [warm] [shapes] [cardinalities]`
//!
//! Every case reads the same two nullable Int32 columns `k` / `x` (1% NULL
//! keys, 10% NULL values) in `batch`-row batches, so the bytes uploaded stay
//! the same while the work per row grows along one of two axes (`shapes` is a
//! comma list such as `k1,k4,d16`; a bare number means `k`):
//!
//! - breadth `kK`: more aggregates,
//!   `SELECT k, count(*), sum(x * a_0 + b_0), ..., sum(x * a_{K-1} + b_{K-1}) FROM t GROUP BY k`
//!   with `a_i = i + 2` and `b_i = 2 i + 1`. Each aggregate is another
//!   expression kernel, plane and pair of atomics per row. `K` is at most 11:
//!   each distinct argument binds its own planes in the accumulate kernel, and
//!   Metal allows 31 buffers.
//! - depth `dD`: one aggregate over a longer expression,
//!   `SELECT k, count(*), sum(v_D) FROM t GROUP BY k` with `v_0 = x` and
//!   `v_{j+1} = v_j * m_j + c_j`, `m_j = -1`, `c_j = j % 7 + 1`. The extra work
//!   is pure arithmetic inside one expression kernel: the planes, atomics and
//!   bytes do not change with `D`.
//!
//! On the device and in `host_hash` the constants are runtime parameters, so
//! no compiler can fold the chain; DataFusion gets them as SQL literals. The
//! constants are distinct, so no engine can share one sum between aggregates,
//! and no value can overflow I32. Variants:
//!
//! - `device_e2e`: upload every batch, accumulate, materialize.
//! - `device_resident`: batches already uploaded; accumulate and materialize.
//! - `host_hash`: one thread, open-addressing hash aggregation over the same
//!   host slices, the constants read at run time.
//! - `datafusion_p4`: the SQL above on DataFusion 55 with 4 target
//!   partitions, MemTable input, including planning; `datafusion_p4_plan` is
//!   the planning part alone (SQL to physical plan). (DataFusion's I32
//!   arithmetic wraps, so the Cuberel SQL adapter keeps this shape on the
//!   CPU; the device rows use the executor API.)
//!
//! Every sample's result is checked against the host result, outside the
//! timed region (for SQL, after `collect`). Reported values are the median
//! and min/max over `warm` samples after one warm-up.
//! `GB_FUSION=0` evaluates the key and arguments as separate expression
//! kernels instead of inside the hash kernel (E3).
use cubecl::Device;
use cuberel::{
    Aggregate, AggregateValue, Batch, ColumnData, DataType, Executor, Field, Parameters,
    PrepareLimits, Schema, col, param, prepare, prepare_with_limits,
};
use datafusion::{
    arrow::{
        array::{Array, Int32Array, Int64Array},
        datatypes::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema},
        record_batch::RecordBatch,
    },
    datasource::MemTable,
    physical_plan::collect,
    prelude::{SessionConfig, SessionContext},
};
use std::{collections::BTreeMap, env, error::Error, sync::Arc, time::Instant};

/// (NULL key last, key) -> [count(*), sum_0, ..., sum_{K-1}]; an all-NULL sum is `None`.
type Groups = BTreeMap<(bool, Option<i32>), Vec<Option<i64>>>;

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

/// One aggregate argument: `x` passed through `v = v * m + c` per step.
type Chain = Vec<(i32, i32)>;

/// Parse `kK`, `dD` or a bare `K` into the aggregate chains of that shape.
fn shape(spec: &str) -> Result<Vec<Chain>, Box<dyn Error>> {
    Ok(
        match spec.split_at(spec.find(|c: char| c.is_ascii_digit()).unwrap_or(0)) {
            ("" | "k", n) => (0..n.parse::<i32>()?)
                .map(|i| vec![(i + 2, 2 * i + 1)])
                .collect(),
            ("d", n) => vec![(0..n.parse::<i32>()?).map(|j| (-1, j % 7 + 1)).collect()],
            _ => return Err(format!("shape {spec}: expected kK or dD").into()),
        },
    )
}

/// Open addressing on (key or NULL) with a multiplicative hash.
fn host_hash(data: &Data, max_groups: usize, chains: &[Chain]) -> Groups {
    let k = chains.len();
    let capacity = (max_groups * 2 + 2).next_power_of_two();
    let mut owners: Vec<Option<Option<i32>>> = vec![None; capacity];
    // Per slot: count(*), valid count, then K sums.
    let width = 2 + k;
    let mut states = vec![0_i64; capacity * width];
    for i in 0..data.keys.len() {
        let key = (data.key_valid[i] != 0).then_some(data.keys[i]);
        let mut h = key.map_or(capacity - 1, |k| {
            ((k as u32).wrapping_mul(0x9e37_79b1) as usize) & (capacity - 1)
        });
        loop {
            match owners[h] {
                Some(owner) if owner == key => break,
                Some(_) => h = (h + 1) & (capacity - 1),
                None => {
                    owners[h] = Some(key);
                    break;
                }
            }
        }
        let state = &mut states[h * width..(h + 1) * width];
        state[0] += 1;
        if data.value_valid[i] != 0 {
            let x = data.values[i];
            state[1] += 1;
            for (sum, chain) in state[2..].iter_mut().zip(chains) {
                let v = chain.iter().fold(x, |v, &(m, c)| v * m + c);
                *sum += i64::from(v);
            }
        }
    }
    owners
        .iter()
        .enumerate()
        .filter_map(|(slot, owner)| {
            owner.map(|key| {
                let s = &states[slot * width..(slot + 1) * width];
                let valid = s[1] > 0;
                let mut row = vec![Some(s[0])];
                row.extend(s[2..].iter().map(|&v| valid.then_some(v)));
                ((key.is_none(), key), row)
            })
        })
        .collect()
}

fn device_groups(result: &cuberel::GroupedResult) -> Groups {
    result
        .keys
        .iter()
        .enumerate()
        .map(|(row, &key)| {
            let values = result
                .columns
                .iter()
                .map(|(_, column)| match &column[row] {
                    AggregateValue::Count(n) => Some(*n as i64),
                    AggregateValue::I64(v) => *v,
                    other => unreachable!("{other:?}"),
                })
                .collect();
            ((key.is_none(), key), values)
        })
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

/// Plan and run the SQL (the timed part), returning its output and planning
/// time. Converting the output for the check ([`sql_groups`]) is not timed.
async fn datafusion_batches(
    batches: &[RecordBatch],
    partitions: usize,
    chains: &[Chain],
) -> Result<(Vec<RecordBatch>, f64), Box<dyn Error>> {
    let config = SessionConfig::new()
        .with_target_partitions(partitions)
        .set_str("datafusion.sql_parser.recursion_limit", "4096");
    let ctx = SessionContext::new_with_config(config);
    let mut parts = vec![Vec::new(); partitions];
    for (i, b) in batches.iter().enumerate() {
        parts[i % partitions].push(b.clone());
    }
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(batches[0].schema(), parts)?),
    )?;
    let sums: Vec<String> = chains
        .iter()
        .map(|chain| {
            let v = chain
                .iter()
                .fold("x".to_string(), |v, (m, c)| format!("({v} * {m} + {c})"));
            format!("sum({v})")
        })
        .collect();
    let sql = format!("SELECT k, count(*), {} FROM t GROUP BY k", sums.join(", "));
    let started = Instant::now();
    let frame = ctx.sql(&sql).await?;
    let task = Arc::new(frame.task_ctx());
    let plan = frame.create_physical_plan().await?;
    let plan_ms = started.elapsed().as_secs_f64() * 1e3;
    let out = collect(plan, task).await?;
    Ok((out, plan_ms))
}

fn sql_groups(out: Vec<RecordBatch>) -> Groups {
    let mut groups = Groups::new();
    for b in out {
        let keys = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        let col64 = |i: usize| b.column(i).as_any().downcast_ref::<Int64Array>().unwrap();
        for r in 0..b.num_rows() {
            let key = keys.is_valid(r).then(|| keys.value(r));
            let row = (1..b.num_columns())
                .map(|c| {
                    let column = col64(c);
                    column.is_valid(r).then(|| column.value(r))
                })
                .collect();
            groups.insert((key.is_none(), key), row);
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

fn list(arg: Option<&String>, default: &[u64]) -> Result<Vec<u64>, Box<dyn Error>> {
    match arg {
        None => Ok(default.to_vec()),
        Some(s) => Ok(s.split(',').map(|v| v.parse()).collect::<Result<_, _>>()?),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    let device = match args.get(1).map(String::as_str) {
        Some("cpu") => Device::cpu()?,
        Some("metal") => Device::metal(Default::default())?,
        _ => {
            return Err(
                "select backend: bench_group_by_intensity metal|cpu [rows] [batch] [warm] [shapes] [cardinalities]"
                    .into(),
            );
        }
    };
    let rows: usize = args.get(2).map_or(Ok(8 << 20), |s| s.parse())?;
    let batch_rows: usize = args.get(3).map_or(Ok(256 << 10), |s| s.parse())?;
    let warm: usize = args.get(4).map_or(Ok(5), |s| s.parse())?;
    let shapes: Vec<String> = args.get(5).map_or_else(
        || ["k1", "k2", "k4", "k8", "k11"].map(String::from).to_vec(),
        |s| s.split(',').map(String::from).collect(),
    );
    let cardinalities = list(args.get(6), &[16, 65_536])?;
    let executor = Executor::new(device.client())?;
    let columns = [
        Field::new("k", DataType::I32).with_nullable(true),
        Field::new("x", DataType::I32).with_nullable(true),
    ];
    // A depth-D chain is 4D + 1 nodes deep 2D + 1.
    let limits = PrepareLimits {
        max_nodes: 4096,
        max_depth: 1024,
    };
    println!("rows={rows} batch={batch_rows} warm={warm}");
    println!("cardinality,shape,variant,groups,p50_ms,min_ms,max_ms");
    for &cardinality in &cardinalities {
        let data = generate(rows, cardinality);
        let max_groups = cardinality as u32 + 1;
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
        for k in &shapes {
            let chains = shape(k)?;
            let names = |i: usize, j: usize| (format!("m{i}_{j}"), format!("c{i}_{j}"));
            let parameter_fields: Vec<Field> = chains
                .iter()
                .enumerate()
                .flat_map(|(i, chain)| (0..chain.len()).map(move |j| (i, j)))
                .flat_map(|(i, j)| {
                    let (m, c) = names(i, j);
                    [Field::new(m, DataType::I32), Field::new(c, DataType::I32)]
                })
                .collect();
            let schema = Schema::from_fields(&columns, &parameter_fields)?;
            let key = prepare(&col("k"), &schema)?;
            let mut parameters = Parameters::new();
            let mut aggregates = vec![("n".to_string(), Aggregate::CountStar)];
            for (i, chain) in chains.iter().enumerate() {
                let mut expr = col("x");
                for (j, &(m, c)) in chain.iter().enumerate() {
                    let (m_name, c_name) = names(i, j);
                    parameters = parameters.with(&m_name, m)?.with(&c_name, c)?;
                    expr = expr * param(m_name) + param(c_name);
                }
                let prepared = prepare_with_limits(&expr, &schema, limits)?;
                aggregates.push((format!("s{i}"), Aggregate::Sum(prepared)));
            }
            let aggregates: Vec<(&str, Aggregate)> = aggregates
                .iter()
                .map(|(name, aggregate)| (name.as_str(), aggregate.clone()))
                .collect();
            let expected = host_hash(&data, max_groups as usize, &chains);
            let report = |variant: &str, samples: &mut [f64]| {
                let (p50, min, max) = summarize(samples);
                println!(
                    "{cardinality},{k},{variant},{},{p50:.3},{min:.3},{max:.3}",
                    expected.len()
                );
            };
            let (mut e2e, mut res, mut host, mut p4, mut p4_plan) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for sample in 0..=warm {
                let t = Instant::now();
                let mut table = executor.group_table(&key, &aggregates, max_groups)?;
                table.set_fusion(env::var("GB_FUSION").map_or(true, |v| v != "0"));
                for b in &host_batches {
                    table.accumulate(&executor.upload(b)?, &parameters)?;
                }
                let out = table.materialize()?;
                let e2e_ms = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(device_groups(&out), expected, "device_e2e {k}");

                let t = Instant::now();
                let mut table = executor.group_table(&key, &aggregates, max_groups)?;
                table.set_fusion(env::var("GB_FUSION").map_or(true, |v| v != "0"));
                for b in &resident {
                    table.accumulate(b, &parameters)?;
                }
                let out = table.materialize()?;
                let res_ms = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(device_groups(&out), expected, "device_resident {k}");

                let t = Instant::now();
                let got = host_hash(&data, max_groups as usize, &chains);
                let host_ms = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(got, expected, "host_hash {k}");

                let t = Instant::now();
                let (out, plan_ms) = datafusion_batches(&arrow, 4, &chains).await?;
                let p4_ms = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(sql_groups(out), expected, "datafusion_p4 {k}");

                if sample > 0 {
                    e2e.push(e2e_ms);
                    res.push(res_ms);
                    host.push(host_ms);
                    p4.push(p4_ms);
                    p4_plan.push(plan_ms);
                }
            }
            report("device_e2e", &mut e2e);
            report("device_resident", &mut res);
            report("host_hash", &mut host);
            report("datafusion_p4", &mut p4);
            report("datafusion_p4_plan", &mut p4_plan);
        }
    }
    Ok(())
}
