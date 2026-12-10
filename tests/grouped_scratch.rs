//! Group and join table scratch allocation boundaries on real backends.
#![cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple")))]

use cuberel::{
    Aggregate, AggregateValue, Batch, ColumnData, DataType, ExecutionError, Executor, Field,
    JoinKeyColumn, JoinKeys, Parameters, ResourceBudget, Schema, col, prepare,
};

fn group_scratch(device: cubecl::Device) {
    let executor = Executor::new(device.client()).unwrap();
    let schema = Schema::from_fields(
        &[
            Field::new("k", DataType::I32),
            Field::new("x", DataType::I32).with_nullable(true),
        ],
        &[],
    )
    .unwrap();
    let key = prepare(&col("k"), &schema).unwrap();
    let x = prepare(&col("x"), &schema).unwrap();
    let aggregates = [("rows", Aggregate::CountStar), ("sum", Aggregate::Sum(x))];
    let keys = [2, 1, 2, 3, 1];
    let values = [10, i32::MIN, -4, 7, 5];
    let validity = [1, 0, 1, 1, 1];
    let host = Batch::new(keys.len())
        .with_column("k", ColumnData::I32(&keys))
        .unwrap()
        .with_column(
            "x",
            ColumnData::NullableI32 {
                values: &values,
                validity: &validity,
            },
        )
        .unwrap();
    let batch = executor.upload(&host).unwrap();

    let before = executor.stats();
    let mut table = executor.group_table(&key, &aggregates, 8).unwrap();
    let table_bytes = table.stats().table_bytes;
    assert!(table_bytes > 0);
    let after = executor.stats();
    assert_eq!(after.allocation_calls - before.allocation_calls, 1);
    assert_eq!(
        after.allocation_bytes - before.allocation_bytes,
        table_bytes
    );

    let before = executor.stats();
    let too_small = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: table_bytes - 1,
        ..ResourceBudget::UNLIMITED
    });
    assert!(matches!(
        too_small.group_table(&key, &aggregates, 8),
        Err(ExecutionError::Budget(_))
    ));
    assert_eq!(
        executor.stats(),
        before,
        "rejection must happen before allocations"
    );

    let exact = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: table_bytes,
        ..ResourceBudget::UNLIMITED
    });
    let exact_table = exact.group_table(&key, &aggregates, 8).unwrap();
    drop(exact_table);

    table.accumulate(&batch, &Parameters::new()).unwrap();
    let actual = table.materialize().unwrap().sorted();
    assert_eq!(actual.keys, [Some(1), Some(2), Some(3)]);
    assert_eq!(
        actual.columns,
        [
            (
                "rows".to_string(),
                vec![
                    AggregateValue::Count(2),
                    AggregateValue::Count(2),
                    AggregateValue::Count(1)
                ]
            ),
            (
                "sum".to_string(),
                vec![
                    AggregateValue::I64(Some(5)),
                    AggregateValue::I64(Some(6)),
                    AggregateValue::I64(Some(7))
                ]
            ),
        ]
    );
}

fn join_scratch(device: cubecl::Device, empty_build: bool) {
    let executor = Executor::new(device.client()).unwrap();
    let build_values: &[i32] = if empty_build { &[] } else { &[7, 11, 99] };
    let build_validity: &[u32] = if empty_build { &[] } else { &[1, 1, 0] };
    let build = JoinKeys {
        columns: vec![JoinKeyColumn::I32(build_values)],
        valid: Some(build_validity),
    };
    let before = executor.stats();
    let measured_table = executor.join_table(&build).unwrap();
    let measured = executor.stats().allocation_bytes - before.allocation_bytes;
    assert!(measured > 0);
    drop(measured_table);

    let before_reject = executor.stats();
    let too_small = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: measured - 1,
        ..ResourceBudget::UNLIMITED
    });
    assert!(matches!(
        too_small.join_table(&build),
        Err(ExecutionError::Budget(_))
    ));
    assert_eq!(
        executor.stats(),
        before_reject,
        "rejection must happen before allocations"
    );

    let exact = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: measured,
        ..ResourceBudget::UNLIMITED
    });
    let exact_table = exact.join_table(&build).unwrap();
    drop(exact_table);
    // Probe on the unlimited executor: its output buffers are a separate request
    // from the exact build-table budget measured above.
    let table = executor.join_table(&build).unwrap();
    let probe_values = [7, 11, 99, 0, 11];
    let probe_validity = [1, 1, 1, 0, 1];
    let probe = JoinKeys {
        columns: vec![JoinKeyColumn::I32(&probe_values)],
        valid: Some(&probe_validity),
    };
    let expected = if empty_build {
        [u32::MAX; 5]
    } else {
        [0, 1, u32::MAX, u32::MAX, 1]
    };
    assert_eq!(table.probe_first(&probe).unwrap(), expected);
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_group_table_scratch_budget_boundary() {
    group_scratch(cubecl::Device::cpu().expect("CPU runtime required"));
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_join_table_scratch_budget_boundaries() {
    let device = cubecl::Device::cpu().expect("CPU runtime required");
    join_scratch(device.clone(), true);
    join_scratch(device, false);
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_group_table_scratch_budget_boundary() {
    group_scratch(cubecl::Device::metal(Default::default()).expect("native Metal required"));
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_join_table_scratch_budget_boundaries() {
    let device = cubecl::Device::metal(Default::default()).expect("native Metal required");
    join_scratch(device.clone(), true);
    join_scratch(device, false);
}
