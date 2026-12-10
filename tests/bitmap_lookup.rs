#![cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple")))]

use cubecl::Device;
use cuberel::{
    Aggregate, AggregateValue, Batch, ColumnData, DataType, ExecutionError, Executor, Field,
    FusionMode, Parameters, Pipeline, ResourceBudget, Schema, col, prepare,
};
use std::sync::Arc;

fn schema() -> Schema {
    Schema::from_fields(
        &[Field::new("code", DataType::I32).with_nullable(true)],
        &[],
    )
    .unwrap()
}

fn exercise(device: Device) {
    let executor = Executor::new(device.client()).unwrap();
    let schema = schema();
    let lookup = prepare(
        &col("code").in_bitmap(Arc::<[u32]>::from([0x8000_0001, 0x8000_0001])),
        &schema,
    )
    .unwrap();
    assert_eq!(lookup.output_type(), DataType::Bool);

    // Independent oracle: word 0 selects 0 and 31; word 1 selects 32 and 63.
    let codes = [0, 31, 32, 63, -1, i32::MAX, 1, 30];
    let input = Batch::new(codes.len())
        .with_column("code", ColumnData::I32(&codes))
        .unwrap();
    assert_eq!(
        executor
            .execute_mask(&lookup, &input, &Parameters::new())
            .unwrap(),
        [1, 1, 1, 1, 0, 0, 0, 0]
    );

    // NULL stays NULL; bitmap false and out-of-range values remain valid false.
    let nullable_codes = [0, 7, 31, 32, 63, 64, -9, i32::MAX];
    let validity = [1, 0, 1, 1, 1, 1, 1, 1];
    let nullable_input = Batch::new(nullable_codes.len())
        .with_column(
            "code",
            ColumnData::NullableI32 {
                values: &nullable_codes,
                validity: &validity,
            },
        )
        .unwrap();
    let predicate = executor
        .execute_predicate(&lookup, &nullable_input, &Parameters::new())
        .unwrap();
    assert_eq!(
        predicate.iter().collect::<Vec<_>>(),
        [
            Some(true),
            None,
            Some(true),
            Some(true),
            Some(true),
            Some(false),
            Some(false),
            Some(false)
        ]
    );

    let empty = prepare(&col("code").in_bitmap(Arc::<[u32]>::from([])), &schema).unwrap();
    assert_eq!(
        executor
            .execute_predicate(&empty, &input, &Parameters::new())
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        [Some(false); 8]
    );

    // Bitmap contents are runtime bindings: same shape shares identity, each execution uses its own words.
    let first = prepare(
        &col("code").in_bitmap(Arc::<[u32]>::from([1_u32, 0])),
        &schema,
    )
    .unwrap();
    let second = prepare(
        &col("code").in_bitmap(Arc::<[u32]>::from([0_u32, 1])),
        &schema,
    )
    .unwrap();
    assert_eq!(
        executor.kernel_identity(&first),
        executor.kernel_identity(&second)
    );
    let pair = [0, 32];
    let pair_input = Batch::new(2)
        .with_column("code", ColumnData::I32(&pair))
        .unwrap();
    assert_eq!(
        executor
            .execute_mask(&first, &pair_input, &Parameters::new())
            .unwrap(),
        [1, 0]
    );
    assert_eq!(
        executor
            .execute_mask(&second, &pair_input, &Parameters::new())
            .unwrap(),
        [0, 1]
    );

    // Required filter + aggregate consumes the bitmap binding through the fused pipeline path.
    let values = [0, 31, 32, 63, 1, -1];
    let host = Batch::new(values.len())
        .with_column("code", ColumnData::I32(&values))
        .unwrap();
    let batch = executor.upload(&host).unwrap();
    let code = prepare(&col("code"), &schema).unwrap();
    let pipeline = Pipeline::new()
        .filter(lookup.clone())
        .aggregate("sum", Aggregate::Sum(code))
        .fusion(FusionMode::Required);
    let before = executor.stats();
    let estimate = executor
        .estimate_pipeline(&pipeline, &batch, &Parameters::new())
        .unwrap();
    assert_eq!(
        executor.stats(),
        before,
        "estimate must not allocate or launch"
    );
    let pending = executor
        .execute_pipeline(&pipeline, &batch, &Parameters::new())
        .unwrap();
    assert!(pending.graph().is_fused());
    let result = pending.materialize().unwrap();
    assert_eq!(result.row_count, 4);
    // Sum over selected rows: 0 + 31 + 32 + 63 = 126.
    assert_eq!(result.aggregates[0].value, AggregateValue::I64(Some(126)));

    assert_eq!(estimate.lookup_bytes, 8);
    assert_eq!(
        executor.stats().allocation_bytes - before.allocation_bytes,
        estimate.new_allocation_bytes(),
        "lookup bytes participate in exact admission"
    );
    let reference = pipeline.clone().fusion(FusionMode::Unfused);
    let expected = executor
        .execute_pipeline(&reference, &batch, &Parameters::new())
        .unwrap()
        .materialize()
        .unwrap();
    assert_eq!(expected.row_count, 4);
    assert_eq!(expected.aggregates[0].value, AggregateValue::I64(Some(126)));

    // A budget one byte below the independent estimate rejects before any allocation.
    assert!(estimate.device_bytes > estimate.input_bytes);
    let before = executor.stats();
    let rejected = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: estimate.device_bytes - 1,
        ..ResourceBudget::UNLIMITED
    });
    assert!(matches!(
        rejected.execute_pipeline(&pipeline, &batch, &Parameters::new()),
        Err(ExecutionError::Budget(_))
    ));
    assert_eq!(
        executor.stats(),
        before,
        "budget rejection must add no allocations"
    );
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_bitmap_lookup_regressions() {
    exercise(Device::cpu().expect("real CPU runtime required"));
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_bitmap_lookup_regressions() {
    exercise(Device::metal(Default::default()).expect("real native Metal device required"));
}
