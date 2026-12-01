#![cfg(feature = "arrow")]

use arrow_array::{Float32Array, Int32Array};
use arrow_buffer::{NullBuffer, ScalarBuffer};
use cuberel::{
    DataType, Error, Field, Parameters, Schema, abi::BindingLayout, arrow::ArrowBatch, col, prepare,
};

fn schema(ty: DataType, nullable: bool) -> Schema {
    Schema::from_fields(&[Field::new("a", ty).with_nullable(nullable)], &[]).unwrap()
}

fn expected_valid(index: usize) -> bool {
    !matches!(index % 11, 1 | 4 | 9)
}

fn check_f32(offset: usize, len: usize) {
    let prefix = 19;
    let source_len = offset + len + 3;
    let source_values: Vec<f32> = (0..prefix + source_len)
        .map(|i| match i % 13 {
            0 => -0.0,
            1 => f32::from_bits(0x7fc0_1234),
            _ => i as f32 - 50.0,
        })
        .collect();
    let values = ScalarBuffer::from(source_values.clone()).slice(prefix, source_len);
    let bitmap: Vec<bool> = (0..source_len).map(expected_valid).collect();
    let nulls = NullBuffer::from(bitmap);
    let root = Float32Array::new(values, Some(nulls));
    let first = offset / 2;
    let sliced = root
        .slice(first, source_len - first)
        .slice(offset - first, len);

    let program = prepare(&col("a"), &schema(DataType::F32, true)).unwrap();
    let adapter = ArrowBatch::from_columns(&program, len, &[("a", &sliced)]).unwrap();
    let batch = adapter.as_batch().unwrap();
    let host = BindingLayout::new(&program)
        .bind_host(&batch, &Parameters::new())
        .unwrap();
    let host_values = host.columns()[0].as_f32().unwrap();
    assert_eq!(host_values.as_ptr(), sliced.values().as_ptr());
    assert_eq!(
        host_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        source_values[prefix + offset..prefix + offset + len]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    let expected: Vec<u32> = (offset..offset + len)
        .map(|i| u32::from(expected_valid(i)))
        .collect();
    if expected.contains(&0) {
        assert_eq!(host.column_validities()[0].unwrap(), expected);
    } else {
        assert!(host.column_validities()[0].is_none());
    }
}

fn check_i32(offset: usize, len: usize) {
    let prefix = 23;
    let source_len = offset + len + 3;
    let source_values: Vec<i32> = (0..prefix + source_len)
        .map(|i| (i as i32).wrapping_mul(7919).wrapping_sub(100_003))
        .collect();
    let values = ScalarBuffer::from(source_values.clone()).slice(prefix, source_len);
    let bitmap: Vec<bool> = (0..source_len).map(expected_valid).collect();
    let root = Int32Array::new(values, Some(NullBuffer::from(bitmap)));
    let first = offset / 2;
    let sliced = root
        .slice(first, source_len - first)
        .slice(offset - first, len);

    let program = prepare(&col("a"), &schema(DataType::I32, true)).unwrap();
    let adapter = ArrowBatch::from_columns(&program, len, &[("a", &sliced)]).unwrap();
    let batch = adapter.as_batch().unwrap();
    let host = BindingLayout::new(&program)
        .bind_host(&batch, &Parameters::new())
        .unwrap();
    let host_values = host.columns()[0].as_i32().unwrap();
    assert_eq!(host_values.as_ptr(), sliced.values().as_ptr());
    assert_eq!(
        host_values,
        &source_values[prefix + offset..prefix + offset + len]
    );
    let expected: Vec<u32> = (offset..offset + len)
        .map(|i| u32::from(expected_valid(i)))
        .collect();
    if expected.contains(&0) {
        assert_eq!(host.column_validities()[0].unwrap(), expected);
    } else {
        assert!(host.column_validities()[0].is_none());
    }
}

#[test]
fn dense_validity_matches_independent_logical_pattern_for_bitmap_offsets_and_lengths() {
    let lengths = [0, 1, 7, 8, 9, 31, 63, 64, 65, 127, 128, 129, 193];
    for offset in 0..=71 {
        for len in lengths {
            check_f32(offset, len);
            check_i32(offset, len);
        }
    }
}

#[test]
fn all_valid_and_absent_bitmaps_skip_dense_validity() {
    let lengths = [0, 1, 63, 64, 65, 129];
    let program = prepare(&col("a"), &schema(DataType::F32, true)).unwrap();
    let layout = BindingLayout::new(&program);
    for len in lengths {
        for array in [
            Float32Array::new(
                ScalarBuffer::from(vec![17.0_f32; len + 4]).slice(2, len),
                Some(NullBuffer::new_valid(len)),
            ),
            Float32Array::new(
                ScalarBuffer::from(vec![19.0_f32; len + 4]).slice(2, len),
                None,
            ),
        ] {
            let adapter = ArrowBatch::from_columns(&program, len, &[("a", &array)]).unwrap();
            let batch = adapter.as_batch().unwrap();
            let host = layout.bind_host(&batch, &Parameters::new()).unwrap();
            assert!(host.column_validities()[0].is_none());
            assert_eq!(
                host.columns()[0].as_f32().unwrap().as_ptr(),
                array.values().as_ptr()
            );
        }
    }
}

#[test]
fn null_bitmap_contract_handles_all_null_and_nonnullable_columns() {
    let nullable = prepare(&col("a"), &schema(DataType::I32, true)).unwrap();
    let layout = BindingLayout::new(&nullable);
    for len in [0, 1, 63, 64, 65, 129] {
        let array = Int32Array::new(
            ScalarBuffer::from(vec![-123_i32; len + 2]).slice(1, len),
            Some(NullBuffer::new_null(len)),
        );
        let adapter = ArrowBatch::from_columns(&nullable, len, &[("a", &array)]).unwrap();
        let batch = adapter.as_batch().unwrap();
        let host = layout.bind_host(&batch, &Parameters::new()).unwrap();
        if len == 0 {
            assert!(host.column_validities()[0].is_none());
        } else {
            assert_eq!(host.column_validities()[0].unwrap(), vec![0; len]);
        }
        assert_eq!(
            host.columns()[0].as_i32().unwrap().as_ptr(),
            array.values().as_ptr()
        );
    }

    let required = prepare(&col("a"), &schema(DataType::I32, false)).unwrap();
    let array = Int32Array::new(
        vec![5_i32, 6].into(),
        Some(NullBuffer::from(vec![true, false])),
    );
    assert!(matches!(
        ArrowBatch::from_columns(&required, 2, &[("a", &array)]),
        Err(cuberel::arrow::ArrowAdapterError::Input(
            Error::UnexpectedNull { .. }
        ))
    ));
}
