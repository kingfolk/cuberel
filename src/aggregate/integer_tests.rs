use super::{KernelIds, OwnedKernel, ROWS_PER_LANE};
use crate::InputValidityMode;
use crate::{
    Aggregate, AggregateReadbackMode, AggregateReductionMode, AggregateValue, Batch, ColumnData,
    DataType, ExecutionError, Executor, Field, Parameters, Schema, aggregate::fused::FusedPlan,
    col, prepare,
};
use cubecl::{Device, prelude::KernelMetadata};
use std::sync::Arc;

fn check(device: Device) {
    let e = Executor::new(device.client())
        .unwrap()
        .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow)
        .with_aggregate_readback_mode(AggregateReadbackMode::Batched);
    let schema =
        Schema::from_fields(&[Field::new("x", DataType::I32).with_nullable(true)], &[]).unwrap();
    let x = prepare(&col("x"), &schema).unwrap();
    let args = [
        ("n", Aggregate::Count(x.clone())),
        ("sum", Aggregate::Sum(x.clone())),
        ("min", Aggregate::Min(x.clone())),
        ("max", Aggregate::Max(x.clone())),
    ];
    let parameters = Parameters::new();
    let values = vec![-1_i32; 513];
    let flags = vec![1_u32; 513];
    let host = Batch::new(513)
        .with_column(
            "x",
            ColumnData::NullableI32 {
                values: &values,
                validity: &flags,
            },
        )
        .unwrap();
    let batch = e.upload(&host).unwrap();
    let plan = FusedPlan::prepare(&e, &batch, None, &args, &parameters).unwrap();
    let shape = plan.multirow.as_ref().unwrap();
    assert_eq!(shape.counts, [0, 0, 0, 0]);
    assert_eq!(shape.words, 5); // one shared count, min/max/low, high word
    assert_eq!(ROWS_PER_LANE, 8);
    // CPU may choose fewer than 64 lanes from its hardware limit. The
    // independent geometry oracle still covers 8 coalesced rows per lane.
    let first_blocks = 513_u32.div_ceil(e.cube_size() * 8);
    assert_eq!(
        plan.reduction.levels,
        [(513, first_blocks), (first_blocks, 1)]
    );
    assert_eq!(
        plan.reduction.stats.partial_state_bytes,
        u64::from(first_blocks + 1) * 20
    );
    assert_eq!(plan.launches(), (1, 1));
    let id = OwnedKernel::new(&plan, &e, false).id();
    let renamed = [
        ("rows", Aggregate::Count(x.clone())),
        ("total", Aggregate::Sum(x.clone())),
        ("low", Aggregate::Min(x.clone())),
        ("high", Aggregate::Max(x.clone())),
    ];
    let other = FusedPlan::prepare(&e, &batch, None, &renamed, &parameters).unwrap();
    assert_eq!(id, OwnedKernel::new(&other, &e, false).id());
    assert_ne!(id, OwnedKernel::new(&plan, &e, true).id());
    let mut out = plan.submit(&e, &batch, &args, &parameters).unwrap();
    assert_eq!(out.stats().reduction_launches, 2);
    assert_eq!(
        out.materialize().unwrap()[1].value,
        AggregateValue::I64(Some(-513))
    );
    let entries = &out.entries;
    for entry in entries.iter().skip(1) {
        assert_eq!(
            entries[0]
                .state
                .as_ref()
                .unwrap()
                .count
                .memory
                .clone()
                .binding()
                .id(),
            entry
                .state
                .as_ref()
                .unwrap()
                .count
                .memory
                .clone()
                .binding()
                .id()
        );
    }
    // A shared count still validates every result before exposing payloads.
    let bad = e.client.create_from_slice(&514_u32.to_ne_bytes());
    std::sync::Arc::get_mut(&mut out.entries).unwrap()[0]
        .state
        .as_mut()
        .unwrap()
        .count = bad.clone();
    std::sync::Arc::get_mut(&mut out.retained)
        .unwrap()
        .push(bad);
    assert!(matches!(
        out.materialize(),
        Err(ExecutionError::InvalidAggregateCount {
            count: 514,
            rows: 513
        })
    ));
    // Final high-word dependencies are retained even though count is shared.
    let out = other.submit(&e, &batch, &renamed, &parameters).unwrap();
    out.complete().unwrap();
    let high = out.entries[1].state.as_ref().unwrap().high.clone().unwrap();
    crate::selection::completion_tests::reject_output(&e.client, e.settings(), high);
    let before = e.stats();
    assert!(matches!(out.materialize(), Err(ExecutionError::Backend(_))));
    assert_eq!(e.stats(), before);
    // Empty and metadata-only Pairwise plans preserve their cube-one contract.
    assert!(
        crate::aggregate::ReductionPlan::new(&e.client, 0, 1, 1, 3, 3)
            .unwrap()
            .levels
            .is_empty()
    );
    assert!(crate::aggregate::ReductionPlan::new(&e.client, 1, 1, 1, 3, 3).is_err());
    // No native I64 support, input identity or parameter-value key is required.
    assert!(
        crate::aggregate::ReductionPlan::with_rows_per_lane(&e.client, u32::MAX, (64, 8), 1, 6, 6)
            .is_err()
    );
    assert!(
        crate::aggregate::ReductionPlan::with_rows_per_lane(&e.client, 1, (64, u32::MAX), 1, 6, 6)
            .is_err()
    );
    // COUNT uses validity, including false Bool values and valid NaNs.
    let bool_arg = prepare(&col("x").gt(col("x")), &schema).unwrap();
    let bool_count = [("bool", Aggregate::Count(bool_arg))];
    let p = FusedPlan::prepare(&e, &batch, None, &bool_count, &parameters).unwrap();
    assert!(p.multirow.is_some());
    assert_eq!(
        p.submit(&e, &batch, &bool_count, &parameters)
            .unwrap()
            .materialize()
            .unwrap()[0]
            .value,
        AggregateValue::Count(513)
    );
    let float_schema =
        Schema::from_fields(&[Field::new("f", DataType::F32).with_nullable(true)], &[]).unwrap();
    let float_arg = prepare(&col("f"), &float_schema).unwrap();
    let float_count = [("float", Aggregate::Count(float_arg))];
    let floats = e
        .upload(
            &Batch::new(4)
                .with_column(
                    "f",
                    ColumnData::NullableF32 {
                        values: &[f32::NAN, -0.0, f32::INFINITY, 9.0],
                        validity: &[1, 1, 1, 0],
                    },
                )
                .unwrap(),
        )
        .unwrap();
    let p = FusedPlan::prepare(&e, &floats, None, &float_count, &parameters).unwrap();
    assert!(p.multirow.is_some());
    assert_eq!(
        p.submit(&e, &floats, &float_count, &parameters)
            .unwrap()
            .materialize()
            .unwrap()[0]
            .value,
        AggregateValue::Count(3)
    );
    // F32 payload reductions retain the historical fused plan and kernel ID.
    let fs = Schema::new(&[("f", DataType::F32)], &[]).unwrap();
    let fp = prepare(&col("f"), &fs).unwrap();
    let fb = e
        .upload(
            &Batch::new(1)
                .with_column("f", ColumnData::F32(&[1.]))
                .unwrap(),
        )
        .unwrap();
    let floating = [("sum", Aggregate::Sum(fp))];
    let p = FusedPlan::prepare(&e, &fb, None, &floating, &parameters).unwrap();
    assert!(p.multirow.is_none());
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_integer_shared_count_identity_and_faults() {
    check(Device::cpu().unwrap());
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_integer_shared_count_identity_and_faults() {
    check(Device::metal(Default::default()).unwrap());
}

/// Runtime row and reduction loops: every tile size, including non-powers of
/// two and two-lane cubes, matches an independent host oracle across tails,
/// multi-level merges, NULLs and SUM values that carry into the high word.
fn tile_sweep(device: Device) {
    let schema =
        Schema::from_fields(&[Field::new("x", DataType::I32).with_nullable(true)], &[]).unwrap();
    let x = prepare(&col("x"), &schema).unwrap();
    let args = [
        ("n", Aggregate::Count(x.clone())),
        ("sum", Aggregate::Sum(x.clone())),
        ("min", Aggregate::Min(x.clone())),
        ("max", Aggregate::Max(x.clone())),
    ];
    let parameters = Parameters::new();
    let pipeline = args
        .iter()
        .fold(crate::Pipeline::new(), |p, (name, a)| {
            p.aggregate(*name, a.clone())
        })
        .fusion(crate::FusionMode::Required);
    for tile in [2_u32, 3, 8, 12, 31, 64] {
        let Ok(e) = Executor::with_cube_size(device.client(), tile) else {
            continue;
        };
        let e = e
            .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow)
            .with_aggregate_readback_mode(AggregateReadbackMode::Batched);
        let mut executed = 0;
        for rows in [1_usize, tile as usize * 8 - 1, tile as usize * 8 + 1, 5_000] {
            let values: Vec<i32> = (0..rows)
                .map(|i| match i % 7 {
                    0 => i32::MAX - i as i32,
                    1 => i32::MIN + i as i32,
                    _ => (i as i32 * 37) % 1001 - 500,
                })
                .collect();
            let flags: Vec<u32> = (0..rows).map(|i| u32::from(i % 5 != 3)).collect();
            let valid = || {
                values
                    .iter()
                    .zip(&flags)
                    .filter(|(_, f)| **f == 1)
                    .map(|(v, _)| *v)
            };
            let expected = [
                AggregateValue::Count(valid().count() as u64),
                AggregateValue::I64(valid().map(i64::from).reduce(|a, b| a + b)),
                AggregateValue::I32(valid().min()),
                AggregateValue::I32(valid().max()),
            ];
            let host = Batch::new(rows)
                .with_column(
                    "x",
                    ColumnData::NullableI32 {
                        values: &values,
                        validity: &flags,
                    },
                )
                .unwrap();
            let batch = e.upload(&host).unwrap();
            // Tiny tiles can exceed the reduction depth limit; that rejection
            // happens before any launch and is not what this test covers.
            let Ok(plan) = FusedPlan::prepare(&e, &batch, None, &args, &parameters) else {
                continue;
            };
            assert!(plan.multirow.is_some());
            executed += 1;
            let planes = plan.state_planes().len();
            let before = e.stats();
            let estimate = e.estimate_pipeline(&pipeline, &batch, &parameters).unwrap();
            let pending = e.execute_pipeline(&pipeline, &batch, &parameters).unwrap();
            // All state planes of the request come from one allocation call on
            // native CPU/Metal, and the estimate covers the padded backing.
            assert_eq!(
                e.stats().allocation_calls - before.allocation_calls,
                if planes > 1 { 1 } else { planes as u64 },
                "tile={tile} rows={rows}"
            );
            assert_eq!(
                e.stats().allocation_bytes - before.allocation_bytes,
                estimate.new_allocation_bytes()
            );
            assert_eq!(pending.residency_bytes(), estimate.retained_bytes);
            drop(pending);
            let got: Vec<_> = plan
                .submit(&e, &batch, &args, &parameters)
                .unwrap()
                .materialize()
                .unwrap()
                .into_iter()
                .map(|r| r.value)
                .collect();
            assert_eq!(got, expected, "tile={tile} rows={rows}");
        }
        assert!(executed >= 2, "tile={tile} ran {executed} cases");
    }
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_integer_runtime_loops_match_oracle_for_every_tile() {
    tile_sweep(Device::cpu().unwrap());
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_integer_runtime_loops_match_oracle_for_every_tile() {
    tile_sweep(Device::metal(Default::default()).unwrap());
}

/// A pipeline's cached launch ids equal the exact interned full ids, and the
/// cache keeps separate entries per merge, layout and executor lineage.
fn cached_ids(device: Device) {
    let dense = Executor::new(device.client())
        .unwrap()
        .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow);
    // A clone shares the lineage; Compact omits the all-valid validity plane,
    // giving the same pipeline a second layout.
    let compact = dense
        .clone()
        .with_input_validity_mode(InputValidityMode::Compact);
    let other = Executor::new(device.client())
        .unwrap()
        .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow);
    let schema =
        Schema::from_fields(&[Field::new("x", DataType::I32).with_nullable(true)], &[]).unwrap();
    let x = prepare(&col("x"), &schema).unwrap();
    let args = [
        ("sum", Aggregate::Sum(x.clone())),
        ("max", Aggregate::Max(x)),
    ];
    let parameters = Parameters::new();
    let values: Vec<i32> = (0..5000).collect();
    let flags = vec![1_u32; values.len()];
    let host = |rows: usize| {
        Batch::new(rows)
            .with_column(
                "x",
                ColumnData::NullableI32 {
                    values: &values[..rows],
                    validity: &flags[..rows],
                },
            )
            .unwrap()
    };
    let ids = Arc::new(KernelIds::default());
    let mut seen = Vec::new();
    for (e, rows, entries) in [
        (&dense, 5000, 2),
        (&dense, 4000, 2), // another batch, same layout and shape: hits
        (&compact, 5000, 4),
        (&other, 5000, 6),
    ] {
        let batch = e.upload(&host(rows)).unwrap();
        let fresh = FusedPlan::prepare(e, &batch, None, &args, &parameters).unwrap();
        let cached = FusedPlan::prepare(e, &batch, None, &args, &parameters)
            .unwrap()
            .with_kernel_ids(&ids);
        for merge in [false, true] {
            let full = OwnedKernel::new(&fresh, e, merge).id();
            assert_eq!(OwnedKernel::new(&cached, e, merge).id(), full);
            // Repeating the lookup returns the cached entry.
            assert_eq!(OwnedKernel::new(&cached, e, merge).id(), full);
            seen.push(full);
        }
        assert_eq!(ids.len(), entries);
    }
    // Partial and merge differ; Compact changes the partial's layout.
    assert_ne!(seen[0], seen[1]);
    assert_eq!(seen[0..2], seen[2..4]);
    assert_ne!(seen[0], seen[4]);
    // Another executor with equal settings compiles the same kernel.
    assert_eq!(seen[0..2], seen[6..8]);
    let out = FusedPlan::prepare(
        &dense,
        &dense.upload(&host(5000)).unwrap(),
        None,
        &args,
        &parameters,
    )
    .unwrap()
    .with_kernel_ids(&ids)
    .submit(
        &dense,
        &dense.upload(&host(5000)).unwrap(),
        &args,
        &parameters,
    )
    .unwrap();
    let values = out.materialize().unwrap();
    assert_eq!(values[0].value, AggregateValue::I64(Some(4999 * 5000 / 2)));
    assert_eq!(values[1].value, AggregateValue::I32(Some(4999)));
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_integer_cached_kernel_ids_equal_full_ids() {
    cached_ids(Device::cpu().unwrap());
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_integer_cached_kernel_ids_equal_full_ids() {
    cached_ids(Device::metal(Default::default()).unwrap());
}
