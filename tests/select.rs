//! `Select(c, a, b)`: SQL `CASE WHEN c THEN a ELSE b END`.
use cuberel::{DataType, Error, ExprId, ExprNode, Field, Schema, col, prepare};

fn field(name: &str, ty: DataType, nullable: bool) -> Field {
    Field::new(name, ty).with_nullable(nullable)
}
fn schema() -> Schema {
    Schema::from_fields(
        &[
            field("c", DataType::I32, true),
            field("a", DataType::I32, true),
            field("b", DataType::I32, false),
            field("x", DataType::I64, false),
            field("f", DataType::F32, false),
        ],
        &[],
    )
    .unwrap()
}

#[test]
fn select_requires_a_validity_proof_for_the_selected_value() {
    let schema = schema();
    let nullable = |expr| prepare(&expr, &schema).unwrap().output_nullable();
    assert!(!nullable(col("a").is_null().select(col("b"), col("a"))));
    assert!(!nullable((!col("a").is_null()).select(col("a"), col("b"))));
    assert!(!nullable(
        col("a")
            .gt(col("b"))
            .select(col("a").cast(DataType::I64), col("x"))
    ));
    // UNKNOWN selects ELSE. Neither an unrelated check nor the opposite
    // branch proves validity.
    assert!(nullable(col("c").is_null().select(col("b"), col("a"))));
    assert!(nullable(col("a").gt(col("b")).select(col("b"), col("a"))));
    assert!(nullable(col("a").is_null().select(col("a"), col("b"))));
}

#[test]
fn select_types_and_nullability() {
    let schema = schema();
    let condition = || col("c").gt(col("b"));
    // Nullable only through a branch: a NULL condition takes the else branch.
    let program = prepare(&condition().select(col("b"), col("b")), &schema).unwrap();
    assert_eq!(program.output_type(), DataType::I32);
    assert!(!program.output_nullable());
    let program = prepare(&condition().select(col("a"), col("b")), &schema).unwrap();
    assert!(program.output_nullable());
    let program = prepare(&condition().select(col("x"), col("x")), &schema).unwrap();
    assert_eq!(program.output_type(), DataType::I64);
    // Bool branches.
    let program = prepare(
        &condition().select(col("b").gt(col("b")), col("a").is_null()),
        &schema,
    )
    .unwrap();
    assert_eq!(program.output_type(), DataType::Bool);
    for expr in [
        // Non-Bool condition, mismatched branches.
        col("b").select(col("b"), col("b")),
        condition().select(col("b"), col("x")),
        condition().select(col("f"), col("b")),
    ] {
        assert!(matches!(
            prepare(&expr, &schema),
            Err(Error::OperandTypeMismatch { .. })
        ));
    }
    // Raw graphs: forward references and bad roots are rejected.
    let forward = cuberel::Expr::from_nodes(
        vec![
            ExprNode::Column("b".into()),
            ExprNode::Select(ExprId::new(0), ExprId::new(0), ExprId::new(2)),
        ],
        ExprId::new(1),
    );
    assert!(prepare(&forward, &schema).is_err());
    let bad = cuberel::Expr::from_nodes(vec![ExprNode::Column("b".into())], ExprId::new(5));
    assert!(matches!(
        prepare(&condition().select(bad, col("b")), &schema),
        Err(Error::InvalidRoot { .. })
    ));
}

#[cfg(all(
    feature = "arrow",
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
mod runtime {
    use arrow_array::{Array, BooleanArray, Float32Array, Int32Array, Int64Array, RecordBatch};
    use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
    use cubecl::Device;
    use cuberel::{
        Executor, Parameters,
        arrow::{ArrowAdapterError, schema_from_arrow},
        col, prepare,
    };
    use std::sync::Arc;

    fn exercise(device: Device) {
        let executor = Executor::new(device.client()).unwrap();
        let n = 97;
        let c: Vec<Option<i32>> = (0..n).map(|i| (i % 5 != 0).then_some(i % 7)).collect();
        let a: Vec<Option<i32>> = (0..n).map(|i| (i % 3 != 0).then_some(i * 10)).collect();
        let b: Vec<i32> = (0..n).map(|i| -i).collect();
        let x: Vec<i64> = (0..n as i64).map(|i| i << 40).collect();
        let f: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
        let fields = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("c", ArrowType::Int32, true),
            ArrowField::new("a", ArrowType::Int32, true),
            ArrowField::new("b", ArrowType::Int32, false),
            ArrowField::new("x", ArrowType::Int64, false),
            ArrowField::new("f", ArrowType::Float32, false),
        ]));
        let input = RecordBatch::try_new(
            fields.clone(),
            vec![
                Arc::new(Int32Array::from(c.clone())),
                Arc::new(Int32Array::from(a.clone())),
                Arc::new(Int32Array::from(b.clone())),
                Arc::new(Int64Array::from(x.clone())),
                Arc::new(Float32Array::from(f.clone())),
            ],
        )
        .unwrap();
        let schema = schema_from_arrow(&fields, &[]).unwrap();
        let params = Parameters::new();
        let run = |expr: cuberel::Expr| {
            let program = prepare(&expr, &schema).unwrap();
            executor.execute_arrow(&program, &input, &params).unwrap()
        };
        // A NULL condition is not true: the else branch.
        let i32s = run(col("c").gt(col("b") - col("b")).select(col("a"), col("b")));
        let i32s = i32s.as_any().downcast_ref::<Int32Array>().unwrap();
        let expected: Vec<_> = (0..n as usize)
            .map(|i| {
                if c[i].is_some_and(|c| c > 0) {
                    a[i]
                } else {
                    Some(b[i])
                }
            })
            .collect();
        assert_eq!(i32s.iter().collect::<Vec<_>>(), expected);

        // I64 is read back through its high word (x = i << 40).
        let i64s = run(col("a")
            .is_null()
            .select(col("x"), col("x") + col("x"))
            .high_word());
        let i64s = i64s.as_any().downcast_ref::<Int32Array>().unwrap();
        let expected: Vec<_> = (0..n as usize)
            .map(|i| Some(((if a[i].is_none() { x[i] } else { x[i] * 2 }) >> 32) as i32))
            .collect();
        assert_eq!(i64s.iter().collect::<Vec<_>>(), expected);

        let f32s = run(col("b").lt(col("c")).select(col("f"), col("f") * col("f")));
        let f32s = f32s.as_any().downcast_ref::<Float32Array>().unwrap();
        let expected: Vec<_> = (0..n as usize)
            .map(|i| {
                Some(if c[i].is_some_and(|c| b[i] < c) {
                    f[i]
                } else {
                    f[i] * f[i]
                })
            })
            .collect();
        assert_eq!(f32s.iter().collect::<Vec<_>>(), expected);

        // Bool branches with NULLs on both sides; nested selects.
        let bools = run(col("a")
            .gt(col("b"))
            .select(col("c").ge(col("b") - col("b")), col("b").ge(col("b"))));
        let bools = bools.as_any().downcast_ref::<BooleanArray>().unwrap();
        let expected: Vec<_> = (0..n as usize)
            .map(|i| {
                if a[i].is_some_and(|a| a > b[i]) {
                    c[i].map(|c| c >= 0)
                } else {
                    Some(true)
                }
            })
            .collect();
        assert_eq!(bools.iter().collect::<Vec<_>>(), expected);

        let nested = run(col("c").gt(col("b") - col("b")).select(
            col("a").is_null().select(col("b"), col("a")),
            col("c").is_null().select(col("b") - col("b"), col("c")),
        ));
        let nested = nested.as_any().downcast_ref::<Int32Array>().unwrap();
        let expected: Vec<_> = (0..n as usize)
            .map(|i| {
                Some(if c[i].is_some_and(|c| c > 0) {
                    a[i].unwrap_or(b[i])
                } else {
                    c[i].unwrap_or(0)
                })
            })
            .collect();
        assert_eq!(nested.iter().collect::<Vec<_>>(), expected);

        // Both branches are evaluated: a checked I32 overflow in the branch a
        // row does not take is still a row error.
        let overflow = RecordBatch::try_new(
            fields,
            vec![
                Arc::new(Int32Array::from(vec![Some(1)])),
                Arc::new(Int32Array::from(vec![Some(i32::MAX)])),
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(Int64Array::from(vec![0])),
                Arc::new(Float32Array::from(vec![0.0])),
            ],
        )
        .unwrap();
        let program = prepare(
            &col("c").ge(col("b")).select(col("b"), col("a") + col("b")),
            &schema,
        )
        .unwrap();
        assert!(matches!(
            executor.execute_arrow(&program, &overflow, &params),
            Err(ArrowAdapterError::Execution(_))
        ));
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_select() {
        exercise(Device::cpu().expect("CPU required"));
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_select() {
        exercise(Device::metal(Default::default()).expect("Metal required"));
    }
}
