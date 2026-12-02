use super::ArrowBatch;
use crate::{
    DataType, Executor, Field, InputUploadMode, InputValidityMode, Parameters, Schema, col, prepare,
};
use arrow_array::{Array, Int32Array, RecordBatch};
use arrow_buffer::{BooleanBuffer, NullBuffer, ScalarBuffer};
use std::sync::Arc;
fn array(
    rows: usize,
    value_offset: usize,
    bit_offset: usize,
    valid: impl Fn(usize) -> bool,
    base: i32,
) -> Int32Array {
    let values: ScalarBuffer<i32> = (0..rows + value_offset + 9)
        .map(|i| base + i as i32 - value_offset as i32)
        .collect::<Vec<_>>()
        .into();
    let bits = BooleanBuffer::from_iter((0..rows + bit_offset + 13).map(|i| {
        if i < bit_offset || i >= bit_offset + rows {
            true
        } else {
            valid(i - bit_offset)
        }
    }));
    Int32Array::new(
        values.slice(value_offset, rows),
        Some(NullBuffer::new(bits.slice(bit_offset, rows))),
    )
}
fn exercise(device: cubecl::Device) {
    let schema = Schema::from_fields(
        &[
            Field::new("x", DataType::I32).with_nullable(true),
            Field::new("y", DataType::I32).with_nullable(true),
        ],
        &[],
    )
    .unwrap();
    let program = prepare(&(col("x") + col("y")), &schema).unwrap();
    for upload in [InputUploadMode::Separate, InputUploadMode::Batched] {
        for rows in [0, 1, 7, 31, 32, 33, 65, 129, 257] {
            let x = array(rows, 17, 3, |i| i % 3 != 0, -50);
            let y = array(rows, 7, 29, |i| i % 5 != 1, 100);
            let expected: Vec<_> = (0..rows)
                .map(|i| {
                    if i % 3 != 0 && i % 5 != 1 {
                        Some(50 + 2 * i as i32)
                    } else {
                        None
                    }
                })
                .collect();
            let input = RecordBatch::try_from_iter([
                ("x", Arc::new(x) as arrow_array::ArrayRef),
                ("y", Arc::new(y) as arrow_array::ArrayRef),
            ])
            .unwrap();
            let compact = Executor::new(device.client())
                .unwrap()
                .with_input_upload_mode(upload)
                .with_input_validity_mode(InputValidityMode::Compact);
            let dense = compact
                .clone()
                .with_input_validity_mode(InputValidityMode::Dense);
            for e in [&compact, &dense] {
                let result = e
                    .execute_arrow(&program, &input, &Parameters::new())
                    .unwrap();
                let result = result.as_any().downcast_ref::<Int32Array>().unwrap();
                assert_eq!(result.iter().collect::<Vec<_>>(), expected);
            }
            let adapter =
                ArrowBatch::try_new_with_mode(&program, &input, InputValidityMode::Compact)
                    .unwrap();
            assert!(
                adapter.columns.iter().all(|c| c.validity.is_none()),
                "compact adapter must not expand dense flags"
            );
            let host = adapter.as_batch().unwrap();
            let snapshot = compact.upload(&host).unwrap();
            // The public adapter/binding boundary still supplies dense flags.
            let legacy = ArrowBatch::try_new(&program, &input).unwrap();
            crate::abi::BindingLayout::new(&program)
                .bind_host(&legacy.as_batch().unwrap(), &Parameters::new())
                .unwrap();
            drop(legacy);
            drop(host);
            drop(adapter);
            drop(input);
            let result = dense
                .execute_resident(&program, &snapshot, &Parameters::new())
                .unwrap();
            drop(snapshot);
            let result = std::thread::spawn(move || result.materialize())
                .join()
                .unwrap()
                .unwrap();
            let crate::HostColumn::I32(result) = &result[0] else {
                panic!("expected int")
            };
            assert_eq!(
                result
                    .values()
                    .iter()
                    .zip(result.validity())
                    .map(|(&v, &valid)| if valid != 0 { Some(v) } else { None })
                    .collect::<Vec<_>>(),
                expected
            );
        }
        // An explicit all-valid NULL bitmap still needs no device validity plane.
        let input = RecordBatch::try_from_iter([
            (
                "x",
                Arc::new(array(33, 9, 13, |_| true, 1)) as arrow_array::ArrayRef,
            ),
            (
                "y",
                Arc::new(array(33, 3, 7, |_| true, 2)) as arrow_array::ArrayRef,
            ),
        ])
        .unwrap();
        let e = Executor::new(device.client())
            .unwrap()
            .with_input_upload_mode(upload)
            .with_input_validity_mode(InputValidityMode::Compact);
        e.execute_arrow(&program, &input, &Parameters::new())
            .unwrap();
        assert_eq!(e.stats().upload_bytes, 33 * 8);
        assert_eq!(e.upload_buffers(), 2);
    }
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_compact_arrow_independent_offsets_and_ownership() {
    exercise(cubecl::Device::cpu().unwrap());
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_compact_arrow_independent_offsets_and_ownership() {
    exercise(cubecl::Device::metal(Default::default()).unwrap());
}
