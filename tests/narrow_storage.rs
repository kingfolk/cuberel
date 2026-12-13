//! U8 / U16 column storage (gpudb roadmap 8b): a storage column is read only
//! through an exact zero-extending cast. Rust's `From` widenings and checked
//! arithmetic are the independent oracle.
use cuberel::{DataType, Error, Field, Schema, col, param, prepare};

fn field(name: &str, ty: DataType, nullable: bool) -> Field {
    Field::new(name, ty).with_nullable(nullable)
}

fn schema() -> Schema {
    Schema::from_fields(
        &[
            field("b", DataType::U8, false),
            field("w", DataType::U16, true),
            field("i", DataType::I32, false),
        ],
        &[field("p", DataType::I32, false)],
    )
    .unwrap()
}

#[test]
fn storage_columns_are_read_only_through_widening_casts() {
    let schema = schema();
    for (expr, ty) in [
        (col("b").cast(DataType::I32), DataType::I32),
        (col("b").cast(DataType::I64), DataType::I64),
        (col("w").cast(DataType::I32), DataType::I32),
        (col("w").cast(DataType::I64), DataType::I64),
    ] {
        let program = prepare(&expr, &schema).unwrap();
        assert_eq!(program.output_type(), ty);
    }
    let widened = prepare(&col("w").cast(DataType::I32), &schema).unwrap();
    assert!(widened.output_nullable());
    // IsNull reads only the validity.
    prepare(&col("w").is_null(), &schema).unwrap();
    for invalid in [
        col("b"),
        col("b") + col("b"),
        col("b").gt(col("b")),
        col("w").eq_expr(col("w")),
        col("b").cast(DataType::F32),
        col("b").cast(DataType::U16),
        col("i").cast(DataType::I32),
        col("i").cast(DataType::U8),
        col("b").cast(DataType::I32) + col("b"),
        col("i").gt(param("p")).select(col("b"), col("b")),
    ] {
        assert!(
            matches!(
                prepare(&invalid, &schema),
                Err(Error::OperandTypeMismatch { .. })
            ),
            "{invalid:?}"
        );
    }
}

#[cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple")))]
mod runtime {
    use super::schema;
    use cubecl::Device;
    use cuberel::{Batch, ColumnData, DataType, Executor, Parameters, col, param, prepare};

    // High bits set (128, 255, 32768, 65535) catch a sign extension; the
    // odd row count leaves a partial word at the end of each narrow plane.
    const B: [u8; 9] = [0, 1, 127, 128, 200, 255, 7, 64, 129];
    const W: [u16; 9] = [0, 65535, 32767, 32768, 1, 40000, 255, 256, 12345];
    const W_VALID: [u32; 9] = [1, 1, 0, 1, 1, 1, 0, 1, 1];
    const I: [i32; 9] = [5, -5, 0, i32::MAX - 65535, -1, 1000, 3, -70000, 42];

    fn batch() -> Batch<'static> {
        Batch::new(B.len())
            .with_column("b", ColumnData::U8(&B))
            .unwrap()
            .with_column(
                "w",
                ColumnData::NullableU16 {
                    values: &W,
                    validity: &W_VALID,
                },
            )
            .unwrap()
            .with_column("i", ColumnData::I32(&I))
            .unwrap()
    }

    fn exercise(device: Device) {
        let executor = Executor::new(device.client()).unwrap();
        let schema = schema();
        let batch = batch();
        let p = -1000;
        let parameters = Parameters::new().with("p", p).unwrap();
        let rows = 0..B.len();

        let out = executor
            .execute_i32(
                &prepare(&col("b").cast(DataType::I32), &schema).unwrap(),
                &batch,
                &parameters,
            )
            .unwrap();
        assert_eq!(out, B.map(i32::from));

        // A based storage column: value = storage + base.
        let based = prepare(&(col("b").cast(DataType::I32) + param("p")), &schema).unwrap();
        let out = executor.execute_i32(&based, &batch, &parameters).unwrap();
        assert_eq!(out, B.map(|b| i32::from(b) + p));

        let out = executor
            .execute_nullable_i32(
                &prepare(&(col("w").cast(DataType::I32) + col("i")), &schema).unwrap(),
                &batch,
                &parameters,
            )
            .unwrap();
        let expected: Vec<_> = rows
            .clone()
            .map(|r| (W_VALID[r] == 1).then(|| i32::from(W[r]).checked_add(I[r]).unwrap()))
            .collect();
        assert_eq!(out.iter().collect::<Vec<_>>(), expected);

        // Widening to I64 and comparing (I64 is not an output plane).
        let program = prepare(
            &col("w")
                .cast(DataType::I64)
                .gt(col("i").cast(DataType::I64)),
            &schema,
        )
        .unwrap();
        let out = executor
            .execute_predicate(&program, &batch, &parameters)
            .unwrap();
        let expected: Vec<_> = rows
            .clone()
            .map(|r| (W_VALID[r] == 1).then(|| i64::from(W[r]) > i64::from(I[r])))
            .collect();
        assert_eq!(out.iter().collect::<Vec<_>>(), expected);

        // A longer plane, every U16 value pattern class.
        let n = 70_001;
        let b: Vec<u8> = (0..n).map(|r| (r * 37 % 256) as u8).collect();
        let w: Vec<u16> = (0..n).map(|r| (r * 7919 % 65536) as u16).collect();
        let valid = vec![1_u32; n];
        let i = vec![0_i32; n];
        let batch = Batch::new(n)
            .with_column("b", ColumnData::U8(&b))
            .unwrap()
            .with_column(
                "w",
                ColumnData::NullableU16 {
                    values: &w,
                    validity: &valid,
                },
            )
            .unwrap()
            .with_column("i", ColumnData::I32(&i))
            .unwrap();
        let program = prepare(
            &(col("w").cast(DataType::I32) * col("b").cast(DataType::I32)),
            &schema,
        )
        .unwrap();
        let out = executor
            .execute_nullable_i32(&program, &batch, &parameters)
            .unwrap();
        let expected: Vec<_> = (0..n)
            .map(|r| Some(i32::from(w[r]) * i32::from(b[r])))
            .collect();
        assert_eq!(out.iter().collect::<Vec<_>>(), expected);
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_narrow_storage() {
        exercise(Device::cpu().unwrap());
    }

    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_narrow_storage() {
        exercise(Device::metal(Default::default()).unwrap());
    }
}
