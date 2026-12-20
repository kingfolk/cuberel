//! Public-API coverage for the optional multi-row fused integer reduction.
#![cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple")))]

use cubecl::Device;
use cuberel::{
    Aggregate, AggregateReductionMode, AggregateValue, Batch, ColumnData, DataType, ExecutionError,
    Executor, Field, FusionMode, InputUploadMode, InputValidityMode, Parameters, Pipeline, Schema,
    col, param, prepare,
};

const VALUES: [i32; 7] = [i32::MIN, i32::MAX, -1, 1, 0, 17, -19];
// 262145 crosses 512², requiring a third Metal level (more on a CPU, with its smaller workgroups).
const DEFAULT_ROWS: [usize; 14] = [
    0, 1, 7, 8, 63, 64, 65, 511, 512, 513, 4095, 4096, 4097, 262145,
];
const CUBE3_ROWS: [usize; 6] = [23, 24, 25, 191, 192, 193];

fn schema() -> Schema {
    Schema::from_fields(
        &[
            Field::new("x", DataType::I32).with_nullable(true),
            Field::new("y", DataType::I32).with_nullable(true),
        ],
        &[Field::new("limit", DataType::I32)],
    )
    .unwrap()
}

fn query(schema: &Schema) -> Pipeline {
    let x = prepare(&col("x"), schema).unwrap();
    let y = prepare(&col("y"), schema).unwrap();
    let predicate = prepare(&col("y").lt(param("limit")), schema).unwrap();
    Pipeline::new()
        .filter(predicate)
        .aggregate("rows", Aggregate::CountStar)
        .aggregate("count_x", Aggregate::Count(x.clone()))
        .aggregate("min_x", Aggregate::Min(x.clone()))
        .aggregate("max_x", Aggregate::Max(x.clone()))
        .aggregate("sum_x", Aggregate::Sum(x.clone()))
        .aggregate("count_x_again", Aggregate::Count(x))
        .aggregate("count_y", Aggregate::Count(y.clone()))
        .aggregate("sum_y", Aggregate::Sum(y))
        .fusion(FusionMode::Required)
}

fn data(rows: usize) -> (Vec<i32>, Vec<u32>, Vec<i32>, Vec<u32>) {
    let x = (0..rows).map(|i| VALUES[i % VALUES.len()]).collect();
    let x_valid = (0..rows)
        .map(|i| u32::from(i % 5 != 1 && i % 11 != 0))
        .collect();
    let y = (0..rows)
        .map(|i| VALUES[(i * 3 + 2) % VALUES.len()])
        .collect();
    let y_valid = (0..rows).map(|i| u32::from(i % 7 != 2)).collect();
    (x, x_valid, y, y_valid)
}

fn expected(
    x: &[i32],
    x_valid: &[u32],
    y: &[i32],
    y_valid: &[u32],
    limit: i32,
) -> (u32, Vec<AggregateValue>) {
    let active = (0..y.len())
        .filter(|&i| y_valid[i] == 1 && y[i] < limit)
        .collect::<Vec<_>>();
    let kept_x = active
        .iter()
        .filter_map(|&i| (x_valid[i] == 1).then_some(x[i]))
        .collect::<Vec<_>>();
    let kept_y = active.iter().map(|&i| y[i]).collect::<Vec<_>>();
    let sum_x = kept_x.iter().map(|&v| i64::from(v)).sum::<i64>();
    let sum_y = kept_y.iter().map(|&v| i64::from(v)).sum::<i64>();
    (
        active.len() as u32,
        vec![
            AggregateValue::Count(active.len() as u64),
            AggregateValue::Count(kept_x.len() as u64),
            AggregateValue::I32(kept_x.iter().copied().min()),
            AggregateValue::I32(kept_x.iter().copied().max()),
            AggregateValue::I64((!kept_x.is_empty()).then_some(sum_x)),
            AggregateValue::Count(kept_x.len() as u64),
            AggregateValue::Count(kept_y.len() as u64),
            AggregateValue::I64((!kept_y.is_empty()).then_some(sum_y)),
        ],
    )
}

fn run_sizes(device: Device, rows: &[usize], cube_size: Option<u32>) {
    let client = device.client();
    let hw = &client.properties().hardware;
    let preferred = if hw.num_cpu_cores.is_some() { 4 } else { 64 };
    let default_cube = preferred.min(hw.max_units_per_cube).min(hw.max_cube_dim.0);
    let executor = match cube_size {
        Some(size) => Executor::with_cube_size(client, size).unwrap(),
        None => Executor::new(client).unwrap(),
    }
    .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow);
    if let Some(size) = cube_size {
        assert_eq!(executor.cube_size(), size);
    } else {
        assert_eq!(executor.cube_size(), default_cube);
    }
    let schema = schema();
    let pipeline = query(&schema);

    for (case, &n) in rows.iter().enumerate() {
        let (x, x_valid, y, y_valid) = data(n);
        let validity = if case % 2 == 0 {
            InputValidityMode::Dense
        } else {
            InputValidityMode::Compact
        };
        let upload = if case % 3 == 0 {
            InputUploadMode::Separate
        } else {
            InputUploadMode::Batched
        };
        let configured = executor
            .clone()
            .with_input_validity_mode(validity)
            .with_input_upload_mode(upload);
        assert_eq!(
            configured.aggregate_reduction_mode(),
            AggregateReductionMode::MultiRow
        );
        let batch = configured
            .upload(
                &Batch::new(n)
                    .with_column(
                        "x",
                        ColumnData::NullableI32 {
                            values: &x,
                            validity: &x_valid,
                        },
                    )
                    .unwrap()
                    .with_column(
                        "y",
                        ColumnData::NullableI32 {
                            values: &y,
                            validity: &y_valid,
                        },
                    )
                    .unwrap(),
            )
            .unwrap();
        let limit = 18;
        let params = Parameters::new().with("limit", limit).unwrap();
        let pending = configured
            .execute_pipeline(&pipeline, &batch, &params)
            .unwrap();
        assert_eq!(
            pending.graph().is_fused(),
            n != 0,
            "rows={n}, cube={cube_size:?}"
        );
        let out = pending.materialize().unwrap();
        let (expected_rows, expected_values) = expected(&x, &x_valid, &y, &y_valid, limit);
        assert_eq!(out.row_count, expected_rows, "rows={n}, cube={cube_size:?}");
        assert_eq!(
            out.aggregates
                .iter()
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>(),
            [
                "rows",
                "count_x",
                "min_x",
                "max_x",
                "sum_x",
                "count_x_again",
                "count_y",
                "sum_y",
            ],
            "rows={n}, cube={cube_size:?}"
        );
        assert_eq!(
            out.aggregates
                .iter()
                .map(|a| a.value.clone())
                .collect::<Vec<_>>(),
            expected_values,
            "rows={n}, cube={cube_size:?}, validity={validity:?}, upload={upload:?}"
        );
    }
}

fn identities(device: Device) {
    let executor = Executor::new(device.client())
        .unwrap()
        .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow);
    let schema = schema();
    let pipeline = query(&schema);
    let (x, _, y, y_valid) = data(65);
    let x_valid = vec![0; x.len()];
    let batch = executor
        .upload(
            &Batch::new(x.len())
                .with_column(
                    "x",
                    ColumnData::NullableI32 {
                        values: &x,
                        validity: &x_valid,
                    },
                )
                .unwrap()
                .with_column(
                    "y",
                    ColumnData::NullableI32 {
                        values: &y,
                        validity: &y_valid,
                    },
                )
                .unwrap(),
        )
        .unwrap();

    let out = executor
        .execute_pipeline(
            &pipeline,
            &batch,
            &Parameters::new().with("limit", 17_i32).unwrap(),
        )
        .unwrap()
        .materialize()
        .unwrap();
    let (expected_rows, mut values) = expected(&x, &x_valid, &y, &y_valid, 17);
    assert!(expected_rows > 0);
    values[1] = AggregateValue::Count(0);
    values[2] = AggregateValue::I32(None);
    values[3] = AggregateValue::I32(None);
    values[4] = AggregateValue::I64(None);
    values[5] = AggregateValue::Count(0);
    assert_eq!(out.row_count, expected_rows);
    assert_eq!(
        out.aggregates
            .iter()
            .map(|a| a.value.clone())
            .collect::<Vec<_>>(),
        values
    );

    let empty = executor
        .execute_pipeline(
            &pipeline,
            &batch,
            &Parameters::new().with("limit", i32::MIN).unwrap(),
        )
        .unwrap()
        .materialize()
        .unwrap();
    assert_eq!(empty.row_count, 0);
    assert_eq!(
        empty
            .aggregates
            .iter()
            .map(|a| a.value.clone())
            .collect::<Vec<_>>(),
        [
            AggregateValue::Count(0),
            AggregateValue::Count(0),
            AggregateValue::I32(None),
            AggregateValue::I32(None),
            AggregateValue::I64(None),
            AggregateValue::Count(0),
            AggregateValue::Count(0),
            AggregateValue::I64(None),
        ]
    );
}

fn overflow_semantics(device: Device) {
    let executor = Executor::new(device.client())
        .unwrap()
        .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow);
    let schema = Schema::from_fields(
        &[
            Field::new("x", DataType::I32),
            Field::new("y", DataType::I32),
        ],
        &[
            Field::new("limit", DataType::I32),
            Field::new("one", DataType::I32),
        ],
    )
    .unwrap();
    let one = param("one");
    let pred_overflow = prepare(&(col("x") + one.clone()).lt(param("limit")), &schema).unwrap();
    let arg_overflow = prepare(&(col("y") + one.clone()), &schema).unwrap();
    let precedence = Pipeline::new()
        .filter(pred_overflow)
        .aggregate("sum", Aggregate::Sum(arg_overflow.clone()))
        .fusion(FusionMode::Required);
    let mut x = vec![0; 513];
    x[512] = i32::MAX;
    let mut y = vec![1; 513];
    y[0] = i32::MAX;
    let batch = executor
        .upload(
            &Batch::new(513)
                .with_column("x", ColumnData::I32(&x))
                .unwrap()
                .with_column("y", ColumnData::I32(&y))
                .unwrap(),
        )
        .unwrap();
    let params = Parameters::new()
        .with("limit", 3_i32)
        .unwrap()
        .with("one", 1_i32)
        .unwrap();
    assert!(matches!(
        executor
            .execute_pipeline(&precedence, &batch, &params)
            .unwrap()
            .materialize(),
        Err(ExecutionError::IntegerOverflow { row: 512 })
    ));

    let x_program = prepare(&col("x"), &schema).unwrap();
    let sum_x = Pipeline::new()
        .aggregate("sum_x", Aggregate::Sum(x_program))
        .fusion(FusionMode::Required);
    for value in [i32::MAX, i32::MIN] {
        let values = vec![value; 513];
        let batch = executor
            .upload(
                &Batch::new(values.len())
                    .with_column("x", ColumnData::I32(&values))
                    .unwrap(),
            )
            .unwrap();
        let out = executor
            .execute_pipeline(&sum_x, &batch, &Parameters::new())
            .unwrap()
            .materialize()
            .unwrap();
        assert_eq!(out.row_count, 513);
        assert_eq!(
            out.aggregates[0].value,
            AggregateValue::I64(Some(i64::from(value) * 513))
        );
    }

    let predicate = prepare(&col("x").lt(param("limit")), &schema).unwrap();
    let active_params = Parameters::new()
        .with("limit", 1_i32)
        .unwrap()
        .with("one", 1_i32)
        .unwrap();
    let active_arg = Pipeline::new()
        .filter(predicate.clone())
        .aggregate("sum", Aggregate::Sum(arg_overflow.clone()))
        .fusion(FusionMode::Required);
    let active_batch = executor
        .upload(
            &Batch::new(2)
                .with_column("x", ColumnData::I32(&[0, 1]))
                .unwrap()
                .with_column("y", ColumnData::I32(&[i32::MAX, 1]))
                .unwrap(),
        )
        .unwrap();
    assert!(matches!(
        executor
            .execute_pipeline(&active_arg, &active_batch, &active_params)
            .unwrap()
            .materialize(),
        Err(ExecutionError::IntegerOverflow { row: 0 })
    ));

    let inactive_batch = executor
        .upload(
            &Batch::new(2)
                .with_column("x", ColumnData::I32(&[0, 2]))
                .unwrap()
                .with_column("y", ColumnData::I32(&[1, i32::MAX]))
                .unwrap(),
        )
        .unwrap();
    let out = executor
        .execute_pipeline(&active_arg, &inactive_batch, &active_params)
        .unwrap()
        .materialize()
        .unwrap();
    assert_eq!(out.row_count, 1);
    assert_eq!(out.aggregates[0].value, AggregateValue::I64(Some(2)));
}

fn exercise(device: Device) {
    run_sizes(device.clone(), &DEFAULT_ROWS, None);
    run_sizes(device.clone(), &CUBE3_ROWS, Some(3));
    identities(device.clone());
    overflow_semantics(device);
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_multirow_integer_boundaries_and_semantics() {
    exercise(Device::cpu().unwrap());
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_multirow_integer_boundaries_and_semantics() {
    exercise(Device::metal(Default::default()).unwrap());
}
