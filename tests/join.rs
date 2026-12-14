//! Device join table (D1) against a host nested oracle.
#![cfg(any(feature = "cpu", feature = "metal"))]
use cuberel::{Executor, JoinKeyColumn, JoinKeys, JoinMatches};
use std::collections::HashMap;

/// Deterministic xorshift.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// One side: I64 column, I32 column, validity.
#[derive(Clone)]
struct Side {
    a: Vec<i64>,
    b: Vec<i32>,
    valid: Vec<u32>,
}

impl Side {
    fn keys(&self, two: bool, nullable: bool) -> JoinKeys<'_> {
        let mut columns = vec![JoinKeyColumn::I64(&self.a)];
        if two {
            columns.push(JoinKeyColumn::I32(&self.b));
        }
        JoinKeys::new(columns, nullable.then_some(&self.valid[..]))
    }
    fn key(&self, row: usize, two: bool, nullable: bool) -> Option<(i64, i32)> {
        if nullable && self.valid[row] == 0 {
            return None;
        }
        Some((self.a[row], if two { self.b[row] } else { 0 }))
    }
}

/// `distinct` key values including the extremes and -1 (whose words are the
/// empty-slot pattern), about 1/16 NULL.
fn side(rows: usize, distinct: u64, seed: u64) -> Side {
    let mut rng = Rng(seed | 1);
    let special = [i64::MIN, i64::MAX, -1, 0, 1 << 32, (1 << 32) - 1];
    let mut s = Side {
        a: Vec::new(),
        b: Vec::new(),
        valid: Vec::new(),
    };
    for _ in 0..rows {
        let r = rng.next();
        let k = r % distinct;
        s.a.push(match k {
            k if (k as usize) < special.len() => special[k as usize],
            k => (k as i64).wrapping_mul(0x1_0000_0007).wrapping_sub(12345),
        });
        s.b.push(match (r >> 32) % 3 {
            0 => -1,
            1 => i32::MIN,
            _ => 7,
        });
        s.valid.push(u32::from(!(r >> 48).is_multiple_of(16)));
    }
    s
}

/// All pairs, sorted by (probe row, build row).
fn oracle(build: &Side, probe: &Side, two: bool, nullable: bool) -> JoinMatches {
    let mut index: HashMap<(i64, i32), Vec<u32>> = HashMap::new();
    for row in 0..build.a.len() {
        if let Some(key) = build.key(row, two, nullable) {
            index.entry(key).or_default().push(row as u32);
        }
    }
    let mut out = JoinMatches::default();
    for row in 0..probe.a.len() {
        if let Some(rows) = probe.key(row, two, nullable).and_then(|k| index.get(&k)) {
            for &b in rows {
                out.probe.push(row as u32);
                out.build.push(b);
            }
        }
    }
    out
}

/// Pairs are probe-ordered; the order of one probe row's build rows is the
/// table's, so compare them sorted within each probe row.
fn normalized(mut m: JoinMatches) -> JoinMatches {
    assert!(
        m.probe.windows(2).all(|w| w[0] <= w[1]),
        "pairs not probe-ordered"
    );
    let mut pairs: Vec<_> = m
        .probe
        .iter()
        .copied()
        .zip(m.build.iter().copied())
        .collect();
    pairs.sort_unstable();
    (m.probe, m.build) = pairs.into_iter().unzip();
    m
}

fn check(executor: &Executor, build: &Side, probe: &Side, two: bool, nullable: bool) {
    let table = executor.join_table(&build.keys(two, nullable)).unwrap();
    let expected = oracle(build, probe, two, nullable);
    let actual = table.probe(&probe.keys(two, nullable)).unwrap();
    assert_eq!(
        normalized(actual),
        expected,
        "two={two} nullable={nullable}"
    );
    // probe_first agrees with the pairs on which rows match.
    let first = table.probe_first(&probe.keys(two, nullable)).unwrap();
    for (row, &b) in first.iter().enumerate() {
        let matched = expected.probe.binary_search(&(row as u32)).is_ok();
        assert_eq!(b != u32::MAX, matched, "row {row}");
        if matched {
            assert_eq!(
                probe.key(row, two, nullable),
                build.key(b as usize, two, nullable)
            );
        }
    }
}

fn unique_build(executor: Executor) {
    // Every key distinct: the table is unique, one match at most.
    let rows = 5000;
    let mut build = side(rows, u64::MAX, 3);
    build.a = (0..rows as i64).map(|k| k * 0x1_0000_0003 - 77).collect();
    build.a[0] = -1;
    build.a[1] = i64::MIN;
    build.valid.iter_mut().for_each(|v| *v = 1);
    let table = executor.join_table(&build.keys(false, false)).unwrap();
    assert!(table.unique());
    let mut probe = side(20_000, 1, 9);
    let mut rng = Rng(11);
    probe.a = (0..20_000)
        .map(|_| {
            let r = rng.next();
            if r.is_multiple_of(4) {
                99
            } else {
                build.a[(r >> 8) as usize % rows]
            }
        })
        .collect();
    check(&executor, &build, &probe, false, false);
    check(&executor, &build, &probe, false, true);
}

fn duplicates(executor: Executor) {
    let build = side(4000, 300, 5);
    let probe = side(10_000, 400, 6);
    for two in [false, true] {
        for nullable in [false, true] {
            let table = executor.join_table(&build.keys(two, nullable)).unwrap();
            assert!(!table.unique());
            check(&executor, &build, &probe, two, nullable);
        }
    }
}

fn edges(executor: Executor) {
    let empty = side(0, 1, 1);
    let probe = side(100, 10, 2);
    // Empty build: no matches; empty probe: no pairs.
    let table = executor.join_table(&empty.keys(false, false)).unwrap();
    assert!(table.unique());
    assert_eq!(
        table.probe(&probe.keys(false, false)).unwrap(),
        JoinMatches::default()
    );
    let build = side(100, 10, 3);
    let table = executor.join_table(&build.keys(false, false)).unwrap();
    assert_eq!(
        table.probe(&empty.keys(false, false)).unwrap(),
        JoinMatches::default()
    );
    // All-NULL build keys: nothing inserted, nothing matches, no duplicates.
    let mut nulls = build.clone();
    nulls.valid.iter_mut().for_each(|v| *v = 0);
    let table = executor.join_table(&nulls.keys(false, true)).unwrap();
    assert!(table.unique());
    assert_eq!(
        table.probe(&probe.keys(false, true)).unwrap(),
        JoinMatches::default()
    );
    // Mismatched key types are rejected.
    let table = executor.join_table(&build.keys(true, false)).unwrap();
    assert!(table.probe(&probe.keys(false, false)).is_err());
}

/// Visited marks (left semi/anti joins) over several probe batches equal
/// the oracle's matched build rows; an empty probe marks nothing.
fn marks(executor: Executor) {
    let build = side(3000, 500, 7);
    for two in [false, true] {
        for nullable in [false, true] {
            let table = executor.join_table(&build.keys(two, nullable)).unwrap();
            let visited = table.visited().unwrap();
            assert!(table.read_visited(&visited).unwrap().iter().all(|v| !v));
            let mut expected = vec![false; 3000];
            for seed in [21, 22, 23] {
                let probe = side(700, 900, seed);
                table.mark(&probe.keys(two, nullable), &visited).unwrap();
                for &b in &oracle(&build, &probe, two, nullable).build {
                    expected[b as usize] = true;
                }
            }
            table
                .mark(&side(0, 1, 1).keys(two, nullable), &visited)
                .unwrap();
            let actual = table.read_visited(&visited).unwrap();
            assert_eq!(actual, expected, "two={two} nullable={nullable}");
            assert!(actual.iter().any(|v| *v) && !actual.iter().all(|v| *v));
        }
    }
    let empty = executor
        .join_table(&side(0, 1, 1).keys(false, false))
        .unwrap();
    let visited = empty.visited().unwrap();
    empty
        .mark(&side(50, 5, 2).keys(false, false), &visited)
        .unwrap();
    assert!(empty.read_visited(&visited).unwrap().is_empty());
}

/// Few distinct keys over many build rows (TPC-H Q7: 146K rows, 2 nations):
/// each key is one slot with a long chain. Pairs, first matches, marks and
/// the duplicate count match the oracle.
fn low_cardinality(executor: Executor) {
    let build = side(200_000, 3, 11);
    let probe = side(40, 5, 12);
    for nullable in [false, true] {
        let table = executor.join_table(&build.keys(false, nullable)).unwrap();
        // Every valid row shares its key with another.
        let valid = (0..build.a.len())
            .filter(|&r| build.key(r, false, nullable).is_some())
            .count();
        assert_eq!(table.duplicate_rows() as usize, valid);
        check(&executor, &build, &probe, false, nullable);
        let visited = table.visited().unwrap();
        table.mark(&probe.keys(false, nullable), &visited).unwrap();
        let mut expected = vec![false; build.a.len()];
        for &b in &oracle(&build, &probe, false, nullable).build {
            expected[b as usize] = true;
        }
        assert_eq!(table.read_visited(&visited).unwrap(), expected);
    }
    // One key with a single row next to a chained key: unique only when no
    // chain has two rows.
    let mut pair = side(2, 1, 13);
    pair.a = vec![5, 6];
    pair.valid = vec![1, 1];
    assert!(
        executor
            .join_table(&pair.keys(false, false))
            .unwrap()
            .unique()
    );
    pair.a = vec![5, 5];
    let table = executor.join_table(&pair.keys(false, false)).unwrap();
    assert_eq!(table.duplicate_rows(), 2);
}

fn resident_selection(executor: Executor) {
    use cuberel::{Batch, ColumnData, DataType, Parameters, Schema, col, param, prepare};
    let schema = Schema::new(
        &[("k", DataType::I64), ("flag", DataType::I32)],
        &[("limit", DataType::I32)],
    )
    .unwrap();
    let program = prepare(&col("flag").gt(param("limit")), &schema).unwrap();
    let build = [i64::MIN, -1, 7, i64::MAX];
    let table = executor
        .join_table(&JoinKeys::new(vec![JoinKeyColumn::I64(&build)], None))
        .unwrap();
    for n in [0, 1, 17, 8193] {
        let values: Vec<i64> = (0..n)
            .map(|i| [i64::MIN, -1, 7, i64::MAX, 99][i % 5])
            .collect();
        let flags: Vec<i32> = (0..n).map(|i| (i % 3) as i32).collect();
        let input = Batch::new(n)
            .with_column("k", ColumnData::I64(&values))
            .unwrap()
            .with_column("flag", ColumnData::I32(&flags))
            .unwrap();
        let resident = executor.upload(&input).unwrap();
        for limit in [-1_i32, 0, 9] {
            let params = Parameters::new().with("limit", limit).unwrap();
            let selection = executor
                .select_resident(&program, &resident, &params)
                .unwrap();
            let before = executor.stats();
            let pending = table
                .submit_selected_probe(&resident, &["k"], &selection)
                .unwrap();
            assert_eq!(executor.stats().readback_calls, before.readback_calls);
            let result = pending.materialize().unwrap();
            let after = executor.stats();
            assert_eq!(before.upload_bytes, after.upload_bytes);
            assert_eq!(before.upload_calls, after.upload_calls);
            let expected: Vec<_> = (0..n)
                .filter(|&i| flags[i] > limit)
                .filter_map(|i| {
                    build
                        .iter()
                        .position(|k| *k == values[i])
                        .map(|b| (i as u32, b as u32))
                })
                .collect();
            assert_eq!(
                result
                    .probe
                    .iter()
                    .copied()
                    .zip(result.build.iter().copied())
                    .collect::<Vec<_>>(),
                expected
            );
            let compact = pending.materialize_compact().unwrap();
            assert_eq!(
                compact
                    .probe
                    .iter()
                    .copied()
                    .zip(compact.build.iter().copied())
                    .collect::<Vec<_>>(),
                expected
            );
        }
        let foreign = executor.compact_mask(&vec![1; n]).unwrap();
        let before = executor.stats().allocation_calls;
        assert!(table.probe_selected(&resident, &["k"], &foreign).is_err());
        assert_eq!(executor.stats().allocation_calls, before);
    }

    // I32 resident keys, including both signed extremes, use the same
    // original-coordinate result contract as I64 keys.
    let build32 = [i32::MIN, -1, 0, i32::MAX];
    let table32 = executor
        .join_table(&JoinKeys::new(vec![JoinKeyColumn::I32(&build32)], None))
        .unwrap();
    let keys32 = [i32::MAX, 123, i32::MIN, -1, 0];
    let flags32 = [1, 1, 0, 1, 1];
    let schema32 = Schema::new(
        &[("k", DataType::I32), ("flag", DataType::I32)],
        &[("limit", DataType::I32)],
    )
    .unwrap();
    let program32 = prepare(&col("flag").gt(param("limit")), &schema32).unwrap();
    let batch32 = Batch::new(keys32.len())
        .with_column("k", ColumnData::I32(&keys32))
        .unwrap()
        .with_column("flag", ColumnData::I32(&flags32))
        .unwrap();
    let resident32 = executor.upload(&batch32).unwrap();
    let selection32 = executor
        .select_resident(
            &program32,
            &resident32,
            &Parameters::new().with("limit", 0_i32).unwrap(),
        )
        .unwrap();
    let result32 = table32
        .probe_selected(&resident32, &["k"], &selection32)
        .unwrap();
    assert_eq!(
        result32
            .probe
            .iter()
            .copied()
            .zip(result32.build.iter().copied())
            .collect::<Vec<_>>(),
        vec![(0, 3), (3, 1), (4, 2)]
    );

    // Empty build tables remain valid for selected resident probes.
    let empty_table = executor
        .join_table(&JoinKeys::new(vec![JoinKeyColumn::I32(&[])], None))
        .unwrap();
    assert!(empty_table.unique());
    assert_eq!(
        empty_table
            .probe_selected(&resident32, &["k"], &selection32)
            .unwrap(),
        JoinMatches::default()
    );

    // Different selected subsets still report the original source coordinates.
    let stable_values = [7_i64, 99, -1, 7];
    let stable_flags = [1_i32, 1, 0, 1];
    let stable_batch = Batch::new(stable_values.len())
        .with_column("k", ColumnData::I64(&stable_values))
        .unwrap()
        .with_column("flag", ColumnData::I32(&stable_flags))
        .unwrap();
    let stable_resident = executor.upload(&stable_batch).unwrap();
    let second_program = prepare(&col("flag").gt(param("limit")), &schema).unwrap();
    let second_selection = executor
        .select_resident(
            &second_program,
            &stable_resident,
            &Parameters::new().with("limit", 0_i32).unwrap(),
        )
        .unwrap();
    let result = table
        .probe_selected(&stable_resident, &["k"], &second_selection)
        .unwrap();
    let expected: Vec<_> = (0..stable_flags.len())
        .filter(|&i| stable_flags[i] > 0)
        .filter_map(|i| {
            build
                .iter()
                .position(|k| *k == stable_values[i])
                .map(|b| (i as u32, b as u32))
        })
        .collect();
    assert_eq!(
        result
            .probe
            .iter()
            .copied()
            .zip(result.build.iter().copied())
            .collect::<Vec<_>>(),
        expected
    );

    // A cloned pending result retains everything needed to materialize after
    // its source batch, selection, and join table have been dropped.
    let pending_clone = {
        let owned_values = vec![7_i64, 99, -1];
        let owned_flags = vec![1_i32, 1, 1];
        let owned_batch = Batch::new(3)
            .with_column("k", ColumnData::I64(&owned_values))
            .unwrap()
            .with_column("flag", ColumnData::I32(&owned_flags))
            .unwrap();
        let owned_resident = executor.upload(&owned_batch).unwrap();
        let owned_selection = executor
            .select_resident(
                &program,
                &owned_resident,
                &Parameters::new().with("limit", 0_i32).unwrap(),
            )
            .unwrap();
        let owned_table = executor
            .join_table(&JoinKeys::new(vec![JoinKeyColumn::I64(&build)], None))
            .unwrap();
        let pending = owned_table
            .submit_selected_probe(&owned_resident, &["k"], &owned_selection)
            .unwrap();
        pending.clone()
    };
    assert_eq!(
        pending_clone.materialize().unwrap(),
        JoinMatches {
            probe: vec![0, 2],
            build: vec![2, 1],
        }
    );

    // Invalid layout, nullable key and non-unique build are rejected before
    // the selected-probe output buffer is allocated.
    let before = executor.stats().allocation_calls;
    assert!(
        table32
            .submit_selected_probe(&resident32, &["missing"], &selection32)
            .is_err()
    );
    assert_eq!(executor.stats().allocation_calls, before);

    let nullable_schema = Schema::new(
        &[("k", DataType::I64), ("flag", DataType::I32)],
        &[("limit", DataType::I32)],
    )
    .unwrap();
    let nullable_program = prepare(&col("flag").gt(param("limit")), &nullable_schema).unwrap();
    let nullable_batch = Batch::new(1)
        .with_column(
            "k",
            ColumnData::NullableI64 {
                values: &[7],
                validity: &[0],
            },
        )
        .unwrap()
        .with_column("flag", ColumnData::I32(&[1]))
        .unwrap();
    let nullable_resident = executor.upload(&nullable_batch).unwrap();
    let nullable_selection = executor
        .select_resident(
            &nullable_program,
            &nullable_resident,
            &Parameters::new().with("limit", 0_i32).unwrap(),
        )
        .unwrap();
    let before = executor.stats().allocation_calls;
    assert!(
        table
            .submit_selected_probe(&nullable_resident, &["k"], &nullable_selection)
            .is_err()
    );
    assert_eq!(executor.stats().allocation_calls, before);

    let duplicate_build = [7_i64, 7];
    let duplicate_table = executor
        .join_table(&JoinKeys::new(
            vec![JoinKeyColumn::I64(&duplicate_build)],
            None,
        ))
        .unwrap();
    assert!(!duplicate_table.unique());
    let before = executor.stats().allocation_calls;
    assert!(
        duplicate_table
            .submit_selected_probe(&stable_resident, &["k"], &second_selection)
            .is_err()
    );
    assert_eq!(executor.stats().allocation_calls, before);
}

fn resident_selection_errors(executor: Executor) {
    use cuberel::{
        Batch, ColumnData, DataType, Parameters, ResourceBudget, Schema, col, param, prepare,
    };
    let schema = Schema::new(
        &[("k", DataType::I64), ("flag", DataType::I32)],
        &[("bias", DataType::I32), ("limit", DataType::I32)],
    )
    .unwrap();
    let overflow = prepare(&(col("flag") + param("bias")).gt(param("limit")), &schema).unwrap();
    let resident = executor
        .upload(
            &Batch::new(1)
                .with_column("k", ColumnData::I64(&[7]))
                .unwrap()
                .with_column("flag", ColumnData::I32(&[i32::MAX]))
                .unwrap(),
        )
        .unwrap();
    let params = Parameters::new()
        .with("bias", 1_i32)
        .unwrap()
        .with("limit", 0_i32)
        .unwrap();
    let selection = executor
        .select_resident(&overflow, &resident, &params)
        .unwrap();
    let table = executor
        .join_table(&JoinKeys::new(vec![JoinKeyColumn::I64(&[7])], None))
        .unwrap();
    let pending = table
        .submit_selected_probe(&resident, &["k"], &selection)
        .unwrap();
    assert!(
        pending.materialize().is_err(),
        "checked predicate failure must survive join submission"
    );
    assert!(
        pending.materialize_compact().is_err(),
        "compacted pairs preserve predicate errors"
    );

    assert!(
        pending
            .matched_selection()
            .unwrap()
            .selected_count()
            .is_err(),
        "predicate failure must survive device match compaction"
    );
    let compact_limited = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: 2048,
        max_output_rows: 1,
        max_stages: 64,
    });
    let compact_table = compact_limited
        .join_table(&JoinKeys::new(vec![JoinKeyColumn::I64(&[7])], None))
        .unwrap();
    let compact_source = compact_limited
        .upload(
            &Batch::new(1)
                .with_column("k", ColumnData::I64(&[7]))
                .unwrap()
                .with_column("flag", ColumnData::I32(&[0]))
                .unwrap(),
        )
        .unwrap();
    let compact_selection = compact_limited
        .select_resident(&overflow, &compact_source, &params)
        .unwrap();
    let compact_pending = compact_table
        .submit_selected_probe(&compact_source, &["k"], &compact_selection)
        .unwrap();
    let before_compact = compact_limited.stats().allocation_calls;
    assert!(
        compact_pending.materialize_compact().is_err(),
        "pair compaction must preflight its additional workspace"
    );
    assert_eq!(compact_limited.stats().allocation_calls, before_compact);
    assert_eq!(compact_pending.materialize().unwrap().probe, vec![0]);

    let tiny = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: 4096,
        max_output_rows: 1,
        max_stages: 64,
    });
    let limited = tiny
        .join_table(&JoinKeys::new(vec![JoinKeyColumn::I64(&[7])], None))
        .unwrap();
    let resident = executor
        .upload(
            &Batch::new(2)
                .with_column("k", ColumnData::I64(&[7, 7]))
                .unwrap()
                .with_column("flag", ColumnData::I32(&[1, 1]))
                .unwrap(),
        )
        .unwrap();
    let predicate = prepare(&col("flag").gt(param("limit")), &schema).unwrap();
    let selection = executor
        .select_resident(&predicate, &resident, &params)
        .unwrap();
    let before = executor.stats().allocation_calls;
    assert!(
        limited
            .submit_selected_probe(&resident, &["k"], &selection)
            .is_err(),
        "capacity must obey output budget before allocation"
    );
    assert_eq!(executor.stats().allocation_calls, before);
}

fn resident_join_aggregate(executor: Executor) {
    use cuberel::{
        Aggregate, AggregateValue, Batch, ColumnData, DataType, Parameters, Schema, col, param,
        prepare,
    };
    let schema = Schema::new(
        &[("k", DataType::I64), ("x", DataType::I32)],
        &[("limit", DataType::I32)],
    )
    .unwrap();
    let predicate = prepare(&col("x").gt(param("limit")), &schema).unwrap();
    let value = prepare(&col("x"), &schema).unwrap();
    for build in [vec![-1_i64, 0, 7], vec![]] {
        let table = executor
            .join_table(&JoinKeys::new(vec![JoinKeyColumn::I64(&build)], None))
            .unwrap();
        for n in [0, 1, 31, 8193] {
            let keys: Vec<_> = (0..n).map(|i| (i % 11) as i64 - 1).collect();
            let x: Vec<_> = (0..n).map(|i| (i % 17) as i32 - 8).collect();
            let source = executor
                .upload(
                    &Batch::new(n)
                        .with_column("k", ColumnData::I64(&keys))
                        .unwrap()
                        .with_column("x", ColumnData::I32(&x))
                        .unwrap(),
                )
                .unwrap();
            for limit in [-9_i32, 0, 99] {
                let params = Parameters::new().with("limit", limit).unwrap();
                let selected = executor
                    .select_resident(&predicate, &source, &params)
                    .unwrap();
                let before = executor.stats();
                let joined = table
                    .submit_selected_probe(&source, &["k"], &selected)
                    .unwrap();
                let matched = joined.matched_selection().unwrap();
                assert!(matched.belongs_to(&source));
                let aggregates = executor
                    .aggregate_selected(
                        &source,
                        &matched,
                        &[
                            ("rows", Aggregate::CountStar),
                            ("sum", Aggregate::Sum(value.clone())),
                        ],
                        &Parameters::new(),
                    )
                    .unwrap();
                assert_eq!(executor.stats().readback_calls, before.readback_calls);
                assert_eq!(executor.stats().upload_bytes, before.upload_bytes);
                let expected: Vec<_> = (0..n)
                    .filter(|&i| x[i] > limit && build.contains(&keys[i]))
                    .collect();
                let expected_sum = (!expected.is_empty())
                    .then(|| expected.iter().map(|&i| x[i] as i64).sum::<i64>());
                let actual: Vec<_> = aggregates
                    .materialize()
                    .unwrap()
                    .into_iter()
                    .map(|a| a.value)
                    .collect();
                assert_eq!(
                    actual,
                    vec![
                        AggregateValue::Count(expected.len() as u64),
                        AggregateValue::I64(expected_sum)
                    ]
                );
            }
        }
    }
}

macro_rules! backends {
    ($($name:ident),*) => {
        #[cfg(feature = "cpu")]
        mod cpu {
            $(
                #[test]
                fn $name() {
                    super::$name(cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap());
                }
            )*
        }
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        mod metal {
            $(
                #[test]
                fn $name() {
                    super::$name(cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap());
                }
            )*
        }
    };
}
backends!(
    resident_join_aggregate,
    resident_selection_errors,
    resident_selection,
    unique_build,
    duplicates,
    edges,
    marks,
    low_cardinality
);
