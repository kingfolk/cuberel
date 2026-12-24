//! I64 inputs, wrapping I64 arithmetic, I32 -> I64 casts, word splits and
//! checked I32 / IEEE F32 subtraction (TPC-H plan B1). Rust's wrapping and
//! checked integer primitives are the independent oracle.
use cuberel::{DataType, Error, Field, Schema, col, param, prepare};

fn field(name: &str, ty: DataType, nullable: bool) -> Field {
    Field::new(name, ty).with_nullable(nullable)
}

#[test]
fn i64_typing_casts_and_word_splits() {
    let schema = Schema::from_fields(
        &[
            field("a", DataType::I64, false),
            field("i", DataType::I32, true),
            field("f", DataType::F32, false),
        ],
        &[field("p", DataType::I64, false)],
    )
    .unwrap();
    let sum = prepare(&(col("a") + param("p")), &schema).unwrap();
    assert_eq!(sum.output_type(), DataType::I64);
    // Wrapping I64 never needs an error plane; checked I32 subtraction does.
    assert!(!sum.has_integer_arithmetic());
    assert!(
        prepare(&(col("i") - col("i")), &schema)
            .unwrap()
            .has_integer_arithmetic()
    );
    let widened = prepare(&(col("i").cast(DataType::I64) * col("a")), &schema).unwrap();
    assert_eq!(widened.output_type(), DataType::I64);
    assert!(widened.output_nullable());
    for split in [col("a").high_word(), col("a").low_word_biased()] {
        assert_eq!(
            prepare(&split, &schema).unwrap().output_type(),
            DataType::I32
        );
    }
    for invalid in [
        col("a") + col("i"),
        col("a").gt(col("i")),
        col("a").cast(DataType::I64),
        col("i").cast(DataType::F32),
        col("i").high_word(),
        col("f").low_word_biased(),
        col("f").quotient(2),
    ] {
        assert!(matches!(
            prepare(&invalid, &schema),
            Err(Error::OperandTypeMismatch { .. })
        ));
    }
    // Long division has digits of 16 bits.
    for (value, by, valid) in [
        ("i", 0, false),
        ("i", (1 << 31) - 1, true),
        ("i", 1 << 31, false),
        ("a", 0, false),
        ("a", (1 << 16) - 1, true),
        ("a", (1 << 16) + 1, false),
        ("a", 1 << 31, true),
    ] {
        let result = prepare(&col(value).quotient(by), &schema);
        let refused = matches!(result, Err(Error::InvalidDivisor { .. }));
        assert_eq!(refused, !valid, "{value} by {by}");
    }
}

#[cfg(feature = "arrow")]
#[test]
fn arrow_dates_int64_and_decimals_bind_as_device_payloads() {
    use arrow_array::{Date32Array, Decimal128Array, Int64Array, RecordBatch};
    use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
    use cuberel::arrow::{ArrowAdapterError, ArrowBatch, schema_from_arrow};
    use std::sync::Arc;

    let arrow = ArrowSchema::new(vec![
        ArrowField::new("d", ArrowType::Date32, false),
        ArrowField::new("n", ArrowType::Int64, true),
        ArrowField::new("m", ArrowType::Decimal128(15, 2), true),
    ]);
    let schema = schema_from_arrow(&arrow, &[]).unwrap();
    let types: Vec<_> = schema.columns().iter().map(|f| f.data_type()).collect();
    assert_eq!(types, [DataType::I32, DataType::I64, DataType::I64]);
    let program = prepare(
        &col("d")
            .is_null()
            .or(col("n").is_null())
            .or(col("m").is_null()),
        &schema,
    )
    .unwrap();
    let decimals = Decimal128Array::from(vec![Some(-12_345), None, Some(i128::from(i64::MAX))])
        .with_precision_and_scale(15, 2)
        .unwrap();
    let batch = RecordBatch::try_new(
        Arc::new(arrow.clone()),
        vec![
            Arc::new(Date32Array::from(vec![8766, 9131, 0])),
            Arc::new(Int64Array::from(vec![Some(i64::MIN), Some(7), None])),
            Arc::new(decimals),
        ],
    )
    .unwrap();
    let adapter = ArrowBatch::try_new(&program, &batch).unwrap();
    assert_eq!(adapter.row_count(), 3);
    // Unscaled decimals beyond I64 are an input error, never a truncation.
    let wide = Decimal128Array::from(vec![Some(i128::from(i64::MAX) + 1)])
        .with_precision_and_scale(38, 0)
        .unwrap();
    let wide_schema = ArrowSchema::new(vec![ArrowField::new(
        "m",
        ArrowType::Decimal128(38, 0),
        false,
    )]);
    let wide_program = prepare(
        &col("m").is_null(),
        &schema_from_arrow(&wide_schema, &[]).unwrap(),
    )
    .unwrap();
    let wide_batch = RecordBatch::try_new(Arc::new(wide_schema), vec![Arc::new(wide)]).unwrap();
    assert!(matches!(
        ArrowBatch::try_new(&wide_program, &wide_batch),
        Err(ArrowAdapterError::ValueRange { index: 0, .. })
    ));
}

#[cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple")))]
mod runtime {
    use super::field;
    use cubecl::Device;
    use cuberel::{
        Batch, ColumnData, DataType, ExecutionError, Executor, Expr, Parameters, Schema, col,
        param, prepare,
    };

    const A: [i64; 8] = [
        0,
        1,
        -1,
        i64::MAX,
        i64::MIN,
        0x1234_5678_9abc_def0,
        -0x0fed_cba9_8765_4321,
        4_294_967_296,
    ];
    const B: [i64; 8] = [
        5,
        i64::MAX,
        i64::MIN,
        2,
        -1,
        -77,
        0x7fff_ffff,
        -4_294_967_295,
    ];
    const I: [i32; 8] = [3, i32::MIN, i32::MAX, -9, 0, 12, -1, 40];
    const VALID: [u32; 8] = [1, 1, 0, 1, 1, 0, 1, 1];

    fn schema() -> Schema {
        Schema::from_fields(
            &[
                field("a", DataType::I64, false),
                field("b", DataType::I64, false),
                field("i", DataType::I32, true),
            ],
            &[field("p", DataType::I64, false)],
        )
        .unwrap()
    }
    fn batch() -> Batch<'static> {
        Batch::new(A.len())
            .with_column("a", ColumnData::I64(&A))
            .unwrap()
            .with_column("b", ColumnData::I64(&B))
            .unwrap()
            .with_column(
                "i",
                ColumnData::NullableI32 {
                    values: &I,
                    validity: &VALID,
                },
            )
            .unwrap()
    }

    /// Evaluate an I64 expression through its exact I32 word split.
    fn eval(executor: &Executor, expr: Expr, parameters: &Parameters) -> Vec<Option<i64>> {
        let schema = schema();
        let batch = batch();
        let high = prepare(&expr.clone().high_word(), &schema).unwrap();
        let low = prepare(&expr.low_word_biased(), &schema).unwrap();
        let high = executor
            .execute_nullable_i32(&high, &batch, parameters)
            .unwrap();
        let low = executor
            .execute_nullable_i32(&low, &batch, parameters)
            .unwrap();
        high.iter()
            .zip(low.iter())
            .map(|(h, l)| match (h, l) {
                (Some(h), Some(l)) => {
                    let x = (i128::from(h) << 32) + i128::from(l) + (1_i128 << 31);
                    Some(i64::try_from(x).expect("split recombines within I64"))
                }
                (None, None) => None,
                _ => panic!("halves share validity"),
            })
            .collect()
    }

    fn exercise(device: Device) {
        let executor = Executor::new(device.client()).unwrap();
        let p = -6_i64;
        let parameters = Parameters::new().with("p", p).unwrap();
        let all = |f: &dyn Fn(usize) -> i64| (0..A.len()).map(|r| Some(f(r))).collect::<Vec<_>>();
        assert_eq!(
            eval(&executor, col("a"), &parameters),
            all(&|r| A[r]),
            "split round trip"
        );
        assert_eq!(
            eval(&executor, col("a") + col("b"), &parameters),
            all(&|r| A[r].wrapping_add(B[r]))
        );
        assert_eq!(
            eval(&executor, col("a") - col("b"), &parameters),
            all(&|r| A[r].wrapping_sub(B[r]))
        );
        assert_eq!(
            eval(&executor, col("a") * col("b"), &parameters),
            all(&|r| A[r].wrapping_mul(B[r]))
        );
        assert_eq!(
            eval(&executor, col("b") * param("p"), &parameters),
            all(&|r| B[r].wrapping_mul(p))
        );
        // Sign-extending widening, NULL rows propagate.
        let widened: Vec<_> = (0..A.len())
            .map(|r| (VALID[r] == 1).then(|| i64::from(I[r]).wrapping_mul(A[r])))
            .collect();
        assert_eq!(
            eval(
                &executor,
                col("i").cast(DataType::I64) * col("a"),
                &parameters
            ),
            widened
        );
        // Division of the bits by a constant, also twice.
        for by in [1, 2, 3, 7, 10, 1000, 4096, 65_535, 65_536, 1 << 31] {
            assert_eq!(
                eval(&executor, col("a").quotient(by), &parameters),
                all(&|r| (A[r] as u64 / u64::from(by)) as i64),
                "by {by}"
            );
        }
        assert_eq!(
            eval(
                &executor,
                col("b").quotient(60_000).quotient(1_440),
                &parameters
            ),
            all(&|r| (B[r] as u64 / 86_400_000) as i64)
        );
        for by in [1, 2, 9, 65_537, i32::MAX as u32] {
            let program = prepare(&col("i").quotient(by), &schema()).unwrap();
            let out = executor
                .execute_nullable_i32(&program, &batch(), &Parameters::new())
                .unwrap();
            let expected: Vec<_> = (0..A.len())
                .map(|r| (VALID[r] == 1).then(|| (I[r] as u32 / by) as i32))
                .collect();
            assert_eq!(out.iter().collect::<Vec<_>>(), expected, "by {by}");
        }
        // Signed I64 comparisons.
        let schema = schema();
        let batch = batch();
        for (expr, oracle) in [
            (
                col("a").lt(col("b")),
                &(|a: i64, b: i64| a < b) as &dyn Fn(i64, i64) -> bool,
            ),
            (col("a").ge(col("b")), &|a, b| a >= b),
            (col("a").eq_expr(col("b")), &|a, b| a == b),
            (col("a").ne_expr(col("a")), &|_, _| false),
        ] {
            let program = prepare(&expr, &schema).unwrap();
            let out = executor
                .execute_predicate(&program, &batch, &Parameters::new())
                .unwrap();
            let expected: Vec<_> = (0..A.len()).map(|r| Some(oracle(A[r], B[r]))).collect();
            assert_eq!(out.iter().collect::<Vec<_>>(), expected);
        }
        // I64 values are not an output plane yet.
        let sum = prepare(&(col("a") + col("b")), &schema).unwrap();
        assert!(matches!(
            executor.execute_nullable_i32(&sum, &batch, &Parameters::new()),
            Err(ExecutionError::OutputType { .. })
        ));
    }

    fn subtraction(device: Device) {
        let executor = Executor::new(device.client()).unwrap();
        let schema = Schema::new(&[("a", DataType::I32), ("b", DataType::I32)], &[]).unwrap();
        let sub = prepare(&(col("a") - col("b")), &schema).unwrap();
        let a = [5, -5, i32::MAX, i32::MIN, 0, -1];
        let b = [7, -7, 1, 0, i32::MIN + 1, i32::MAX];
        let batch = Batch::new(a.len())
            .with_column("a", ColumnData::I32(&a))
            .unwrap()
            .with_column("b", ColumnData::I32(&b))
            .unwrap();
        let out = executor
            .execute_i32(&sub, &batch, &Parameters::new())
            .unwrap();
        let expected: Vec<_> = a.iter().zip(&b).map(|(a, b)| a - b).collect();
        assert_eq!(out, expected);
        // Overflow is a row error, reported at the overflowing row.
        for (a, b) in [(i32::MIN, 1), (i32::MAX, -1), (0, i32::MIN)] {
            assert!(a.checked_sub(b).is_none());
            let a = [1, a];
            let b = [1, b];
            let batch = Batch::new(2)
                .with_column("a", ColumnData::I32(&a))
                .unwrap()
                .with_column("b", ColumnData::I32(&b))
                .unwrap();
            assert!(matches!(
                executor.execute_i32(&sub, &batch, &Parameters::new()),
                Err(ExecutionError::IntegerOverflow { row: 1 })
            ));
        }
        let schema = Schema::new(&[("x", DataType::F32), ("y", DataType::F32)], &[]).unwrap();
        let sub = prepare(&(col("x") - col("y")), &schema).unwrap();
        let x = [1.5_f32, -0.0, 0.0, 1e30, 0.1];
        let y = [0.25_f32, 0.0, 0.0, -1e30, 0.2];
        let batch = Batch::new(x.len())
            .with_column("x", ColumnData::F32(&x))
            .unwrap()
            .with_column("y", ColumnData::F32(&y))
            .unwrap();
        let out = executor.execute(&sub, &batch, &Parameters::new()).unwrap();
        let expected: Vec<_> = x.iter().zip(&y).map(|(x, y)| (x - y).to_bits()).collect();
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected
        );
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_i64_and_subtraction() {
        exercise(Device::cpu().unwrap());
        subtraction(Device::cpu().unwrap());
    }

    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_i64_and_subtraction() {
        exercise(Device::metal(Default::default()).unwrap());
        subtraction(Device::metal(Default::default()).unwrap());
    }
}
