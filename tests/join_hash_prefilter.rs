//! Full-hash collision regression for the device join equality prefilter.
#![cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple")))]

use cuberel::{Executor, JoinKeyColumn, JoinKeys, ResourceBudget};
use std::collections::HashMap;

const HASH_SEED: u32 = 0x9e37_79b9;

fn fmix32(mut hash: u32) -> u32 {
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x85eb_ca6b);
    hash ^= hash >> 13;
    hash = hash.wrapping_mul(0xc2b2_ae35);
    hash ^= hash >> 16;
    hash
}

fn chained_hash_i64(value: i64) -> u32 {
    let bits = value as u64;
    let low = bits as u32;
    let high = (bits >> 32) as u32;
    fmix32(fmix32(HASH_SEED ^ low) ^ high)
}

/// Deterministic xorshift; at most 500,000 candidates are examined.
fn collision() -> (i64, i64) {
    let mut state = 0x243f_6a88_85a3_08d3_u64;
    let mut seen = HashMap::<u32, i64>::with_capacity(500_000);
    for _ in 0..500_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let value = state as i64;
        let hash = chained_hash_i64(value);
        if let Some(&other) = seen.get(&hash) {
            if other != value {
                assert_eq!(chained_hash_i64(other), hash);
                return (other, value);
            }
        } else {
            seen.insert(hash, value);
        }
    }
    panic!("no distinct I64 collision found in 500,000 deterministic candidates");
}

fn oracle(build: &[Option<i64>], probe: &[Option<i64>]) -> Vec<(u32, u32)> {
    let mut pairs = Vec::new();
    for (probe_row, probe_key) in probe.iter().enumerate() {
        for (build_row, build_key) in build.iter().enumerate() {
            if probe_key.is_some() && probe_key == build_key {
                pairs.push((probe_row as u32, build_row as u32));
            }
        }
    }
    pairs
}

fn collision_case(executor: Executor) {
    let (a, b) = collision();
    assert_ne!(a, b);
    assert_eq!(chained_hash_i64(a), chained_hash_i64(b));
    let missing = a.wrapping_add(1);
    assert!(missing != a && missing != b);
    let build_keys = [a, b, a, i64::MIN];
    let build_valid = [1, 1, 1, 0];
    let probe_keys = [a, b, missing, i64::MIN];
    let probe_valid = [1, 1, 1, 0];
    let build = JoinKeys {
        columns: vec![JoinKeyColumn::I64(&build_keys)],
        valid: Some(&build_valid),
    };
    let probe = JoinKeys {
        columns: vec![JoinKeyColumn::I64(&probe_keys)],
        valid: Some(&probe_valid),
    };
    let build_rows = [Some(a), Some(b), Some(a), None];
    let probe_rows = [Some(a), Some(b), Some(missing), None];
    let expected = oracle(&build_rows, &probe_rows);
    let before_build = executor.stats();
    let table = executor.join_table(&build).unwrap();
    let required = executor.stats().allocation_bytes - before_build.allocation_bytes;
    let limited = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: required - 1,
        ..ResourceBudget::UNLIMITED
    });
    let before = limited.stats();
    assert!(limited.join_table(&build).is_err());
    assert_eq!(limited.stats(), before);
    let exact = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: required,
        ..ResourceBudget::UNLIMITED
    });
    drop(exact.join_table(&build).unwrap());

    let actual = table.probe(&probe).unwrap();
    let mut actual_pairs: Vec<_> = actual.probe.into_iter().zip(actual.build).collect();
    actual_pairs.sort_unstable();
    assert_eq!(actual_pairs, expected);

    let first = table.probe_first(&probe).unwrap();
    assert!(
        matches!(first[0], 0 | 2),
        "duplicate key first row: {}",
        first[0]
    );
    assert_eq!(first[1], 1);
    assert_eq!(&first[2..], &[u32::MAX, u32::MAX]);

    let visited = table.visited().unwrap();
    table.mark(&probe, &visited).unwrap();
    assert_eq!(
        table.read_visited(&visited).unwrap(),
        [true, true, true, false]
    );
}

fn i32_control(executor: Executor) {
    let build_keys = [i32::MIN, -1, 0, i32::MAX];
    let probe_keys = [i32::MIN, -1, 0, i32::MAX, 1];
    let build = JoinKeys {
        columns: vec![JoinKeyColumn::I32(&build_keys)],
        valid: None,
    };
    let probe = JoinKeys {
        columns: vec![JoinKeyColumn::I32(&probe_keys)],
        valid: None,
    };
    let table = executor.join_table(&build).unwrap();
    assert_eq!(table.probe_first(&probe).unwrap(), [0, 1, 2, 3, u32::MAX]);

    let actual = table.probe(&probe).unwrap();
    let mut pairs: Vec<_> = actual.probe.into_iter().zip(actual.build).collect();
    pairs.sort_unstable();
    assert_eq!(pairs, [(0, 0), (1, 1), (2, 2), (3, 3)]);

    let visited = table.visited().unwrap();
    let no_match = JoinKeys {
        columns: vec![JoinKeyColumn::I32(&[1])],
        valid: None,
    };
    table.mark(&no_match, &visited).unwrap();
    assert_eq!(table.read_visited(&visited).unwrap(), [false; 4]);
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_full_i64_hash_collision_preserves_equality() {
    let executor = Executor::new(
        cubecl::Device::cpu()
            .expect("CPU runtime required")
            .client(),
    )
    .unwrap();
    collision_case(executor);
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_i32_hash_control_handles_extremes() {
    let executor = Executor::new(
        cubecl::Device::cpu()
            .expect("CPU runtime required")
            .client(),
    )
    .unwrap();
    i32_control(executor);
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_full_i64_hash_collision_preserves_equality() {
    let executor = Executor::new(
        cubecl::Device::metal(Default::default())
            .expect("native Metal device required")
            .client(),
    )
    .unwrap();
    collision_case(executor);
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_i32_hash_control_handles_extremes() {
    let executor = Executor::new(
        cubecl::Device::metal(Default::default())
            .expect("native Metal device required")
            .client(),
    )
    .unwrap();
    i32_control(executor);
}
