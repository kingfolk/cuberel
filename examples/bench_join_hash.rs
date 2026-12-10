//! Fixed CPU/native-Metal join hash harness.
//!
//! `bench_join_hash cpu|metal [rows=262144] [warm=10]`

#![cfg_attr(not(any(feature = "cpu", feature = "metal")), allow(dead_code))]

use cuberel::{Executor, JoinKeyColumn, JoinKeys};
use std::{env, error::Error, time::Instant};

enum Columns {
    I32 {
        build: Vec<i32>,
        probe: Vec<i32>,
    },
    I64 {
        build: Vec<Vec<i64>>,
        probe: Vec<Vec<i64>>,
    },
}

impl Columns {
    fn keys<'a>(&'a self, build: bool, valid: &'a [u32]) -> JoinKeys<'a> {
        let columns = match self {
            Self::I32 { build: b, probe: p } => {
                vec![JoinKeyColumn::I32(if build { b } else { p })]
            }
            Self::I64 { build: b, probe: p } => {
                let values = if build { b } else { p };
                values.iter().map(|v| JoinKeyColumn::I64(v)).collect()
            }
        };
        JoinKeys {
            columns,
            valid: Some(valid),
        }
    }
}

struct Fixture {
    columns: Columns,
    build_valid: Vec<u32>,
    probe_valid: Vec<u32>,
    expected: Vec<u32>,
}

fn wide_column(key: i64, column: usize) -> i64 {
    match column {
        0 => key,
        1 => key
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407),
        2 => key.wrapping_mul(0x1_0000_0001).wrapping_sub(12_345),
        3 => key.rotate_left(17) ^ 0x5a5a_1234_7f00_00ff,
        _ => unreachable!(),
    }
}

fn fixture(case: &str, rows: usize) -> Fixture {
    let (mut build_valid, mut probe_valid, mut expected) = (
        Vec::with_capacity(rows),
        Vec::with_capacity(rows),
        Vec::with_capacity(rows),
    );
    for i in 0..rows {
        let build_ok = i % 31 != 0;
        let probe_ok = i % 37 != 0;
        build_valid.push(u32::from(build_ok));
        probe_valid.push(u32::from(probe_ok));
        expected.push(if i % 8 == 0 && build_ok && probe_ok {
            i as u32
        } else {
            u32::MAX
        });
    }

    let columns = match case {
        "wide" => {
            let mut build = (0..4).map(|_| Vec::with_capacity(rows)).collect::<Vec<_>>();
            let mut probe = (0..4).map(|_| Vec::with_capacity(rows)).collect::<Vec<_>>();
            for i in 0..rows {
                let build_key = i as i64;
                let probe_key = if i % 8 == 0 {
                    build_key
                } else {
                    build_key + rows as i64
                };
                for column in 0..4 {
                    build[column].push(wide_column(build_key, column));
                    probe[column].push(wide_column(probe_key, column));
                }
            }
            Columns::I64 { build, probe }
        }
        "i32" => {
            let build = (0..rows).map(|i| i as i32).collect();
            let probe = (0..rows)
                .map(|i| {
                    if i % 8 == 0 {
                        i as i32
                    } else {
                        (i + rows) as i32
                    }
                })
                .collect();
            Columns::I32 { build, probe }
        }
        _ => unreachable!(),
    };
    Fixture {
        columns,
        build_valid,
        probe_valid,
        expected,
    }
}

fn device(backend: &str) -> Result<cubecl::Device, Box<dyn Error>> {
    match backend {
        #[cfg(feature = "cpu")]
        "cpu" => Ok(cubecl::Device::cpu()?),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        "metal" => Ok(cubecl::Device::metal(Default::default())?),
        _ => Err("usage: bench_join_hash cpu|metal [rows=262144] [warm=10]".into()),
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let backend = args.first().map(String::as_str).unwrap_or("");
    let rows: usize = args.get(1).map_or(Ok(262_144), |v| v.parse())?;
    let warm: usize = args.get(2).map_or(Ok(10), |v| v.parse())?;
    if rows == 0 || rows > (i32::MAX as usize) / 2 {
        return Err("rows must be in 1..=i32::MAX/2".into());
    }
    let device = device(backend)?;
    eprintln!("backend={backend} rows={rows} warm={warm} cases=wide,i32");
    println!("case,sample,build_ns,probe_ns,total_ns");

    for case in ["wide", "i32"] {
        let fixture = fixture(case, rows);
        let executor = Executor::new(device.client())?;
        let build_keys = fixture.columns.keys(true, &fixture.build_valid);
        let probe_keys = fixture.columns.keys(false, &fixture.probe_valid);
        for sample in 0..=warm {
            let start = Instant::now();
            let table = executor.join_table(&build_keys)?;
            let build_ns = start.elapsed().as_nanos();

            let start = Instant::now();
            let actual = table.probe_first(&probe_keys)?;
            let probe_ns = start.elapsed().as_nanos();
            let total_ns = build_ns + probe_ns;

            assert_eq!(actual, fixture.expected, "case={case} sample={sample}");
            let label = if sample == 0 {
                "first".to_string()
            } else {
                format!("warm{sample}")
            };
            println!("{case},{label},{build_ns},{probe_ns},{total_ns}");
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
