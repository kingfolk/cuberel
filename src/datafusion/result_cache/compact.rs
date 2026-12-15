//! Lossless private cache storage for decimals and byte views.
//! The caller detaches packed batches before retaining them.
use ::datafusion::{arrow::compute::cast, common::Result};
use arrow_array::{
    Array, BinaryViewArray, Decimal64Array, Decimal128Array, RecordBatch, StringViewArray,
};
use arrow_schema::{DataType, Schema, SchemaRef};
use std::sync::Arc;

/// Build one private storage schema per collection. Do not change native
/// Decimal64 or decimals whose declared precision needs a wider mantissa.
pub(super) fn schema(input: &SchemaRef) -> Option<SchemaRef> {
    let mut changed = false;
    let fields = input
        .fields()
        .iter()
        .map(|f| match *f.data_type() {
            DataType::Decimal128(p @ 1..=18, s) => {
                changed = true;
                Arc::new(f.as_ref().clone().with_data_type(DataType::Decimal64(p, s)))
            }
            DataType::Utf8View | DataType::BinaryView => {
                changed = true;
                let ty = if f.data_type() == &DataType::Utf8View {
                    DataType::Utf8
                } else {
                    DataType::Binary
                };
                Arc::new(f.as_ref().clone().with_data_type(ty))
            }
            _ => f.clone(),
        })
        .collect::<Vec<_>>();
    changed.then(|| Arc::new(Schema::new(fields)))
}

// arrow_cast preallocates from raw descriptors (including null slots).
// Both Utf8 and Binary use signed 32-bit offsets.
fn view_bytes(col: &dyn Array) -> Option<usize> {
    let views = if let Some(a) = col.as_any().downcast_ref::<StringViewArray>() {
        a.views()
    } else {
        col.as_any().downcast_ref::<BinaryViewArray>()?.views()
    };
    let payload = views
        .iter()
        .try_fold(0usize, |n, v| n.checked_add(*v as u32 as usize))?;
    i32::try_from(payload).ok()?;
    let offsets = col.len().checked_add(1)?.checked_mul(4)?;
    let size = offsets.checked_add(payload)?;
    let nulls = if col.nulls().is_some() {
        col.len().div_ceil(8)
    } else {
        0
    };
    (size.checked_add(nulls)? <= col.get_buffer_memory_size()).then_some(size)
}

// Count each detached buffer separately, even if the source shared it.
// Allocation alignment is reconciled against actual buffers after copying.
fn original_bytes(data: &datafusion::arrow::array::ArrayData) -> Option<usize> {
    let nulls = data.nulls().map_or(0, |n| n.inner().inner().len());
    let bytes = data
        .buffers()
        .iter()
        .try_fold(nulls, |sum, b| sum.checked_add(b.len()))?;
    data.child_data()
        .iter()
        .try_fold(bytes, |sum, child| sum.checked_add(original_bytes(child)?))
}

pub(super) fn copy_bytes(batch: &RecordBatch, storage: Option<&SchemaRef>) -> Option<u64> {
    batch
        .columns()
        .iter()
        .enumerate()
        .try_fold(256u64, |total, (i, col)| {
            let target = storage.map(|s| s.field(i).data_type());
            let nulls = col.nulls().map_or(0, |n| n.inner().inner().len());
            let bytes = match (col.data_type(), target) {
                (DataType::Decimal128(..), Some(DataType::Decimal64(..))) => {
                    col.len().checked_mul(8)?.checked_add(nulls)?
                }
                (DataType::Utf8View | DataType::BinaryView, Some(_)) => {
                    view_bytes(col.as_ref())?.checked_add(nulls)?
                }
                _ => original_bytes(&col.to_data())?,
            };
            total.checked_add(bytes as u64)
        })
}

/// Convert raw signed mantissas, never scale or round. Fall back to the
/// original batch on unexpected values, even under a null bit.
pub(super) fn pack(batch: RecordBatch, storage: Option<&SchemaRef>) -> RecordBatch {
    let Some(storage) = storage else { return batch };
    let packed = || -> Option<RecordBatch> {
        let mut columns = batch.columns().to_vec();
        for (col, field) in columns.iter_mut().zip(storage.fields()) {
            if matches!(col.data_type(), DataType::Utf8View | DataType::BinaryView) {
                view_bytes(col.as_ref())?;
                *col = cast(col, field.data_type()).ok()?;
            }
            if let DataType::Decimal64(p, s) = *field.data_type()
                && let Some(a) = col.as_any().downcast_ref::<Decimal128Array>()
            {
                let values = a
                    .values()
                    .iter()
                    .map(|&v| i64::try_from(v))
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .ok()?;
                *col = Arc::new(
                    Decimal64Array::new(values.into(), a.nulls().cloned())
                        .with_precision_and_scale(p, s)
                        .ok()?,
                );
            }
        }
        RecordBatch::try_new(storage.clone(), columns).ok()
    };
    packed().unwrap_or(batch)
}

pub(super) fn replay(batch: RecordBatch, output: &SchemaRef) -> Result<RecordBatch> {
    if batch.schema_ref() == output {
        return Ok(batch);
    }
    let (_, mut columns, _) = batch.into_parts();
    for (col, field) in columns.iter_mut().zip(output.fields()) {
        if matches!(field.data_type(), DataType::Utf8View | DataType::BinaryView)
            && col.data_type() != field.data_type()
        {
            *col = cast(col, field.data_type())?;
        }
        if let DataType::Decimal128(p, s) = *field.data_type()
            && let Some(a) = col.as_any().downcast_ref::<Decimal64Array>()
        {
            let values = a
                .values()
                .iter()
                .map(|&v| i128::from(v))
                .collect::<Vec<_>>();
            *col = Arc::new(
                Decimal128Array::new(values.into(), a.nulls().cloned())
                    .with_precision_and_scale(p, s)?,
            );
        }
    }
    Ok(RecordBatch::try_new(output.clone(), columns)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::ArrayRef;

    #[test]
    fn hidden_view_payload_is_bounded_before_cast() {
        let one = StringViewArray::from(vec!["x".repeat(16384)]);
        for n in [256, 131072] {
            let array = StringViewArray::try_new(
                vec![one.views()[0]; n].into(),
                one.data_buffers().to_vec(),
                Some(arrow_buffer::NullBuffer::new_null(n)),
            )
            .unwrap();
            assert!(view_bytes(&array).is_none());
        }
    }

    #[test]
    fn repeated_long_views_keep_the_original_representation() {
        use arrow_array::UInt32Array;
        use datafusion::arrow::compute::take;
        let long = "x".repeat(16384);
        let one = StringViewArray::from(vec![long.as_str()]);
        let indices = UInt32Array::from_iter_values(std::iter::repeat_n(0u32, 10000));
        let values = take(&one, &indices, None).unwrap();
        let batch = RecordBatch::try_from_iter([("s", values)]).unwrap();
        let storage = schema(batch.schema_ref()).unwrap();
        let packed = pack(batch.clone(), Some(&storage));
        assert_eq!(packed.schema(), batch.schema());
        assert!(Arc::ptr_eq(packed.column(0), batch.column(0)));
        assert_eq!(packed.num_rows(), 10000);
    }

    #[test]
    fn byte_views_pack_and_restore_sliced_values_and_nulls() {
        use arrow_array::{BinaryViewArray, StringViewArray};
        let s: ArrayRef = Arc::new(
            StringViewArray::from(vec![
                Some("unused"),
                Some("a long string beyond inline storage"),
                None,
                Some("短字符"),
                Some(""),
            ])
            .slice(1, 4),
        );
        let b: ArrayRef = Arc::new(
            BinaryViewArray::from(vec![
                Some(&b"unused"[..]),
                Some(&[255u8; 32][..]),
                None,
                Some(&[0, 255][..]),
                Some(&b""[..]),
            ])
            .slice(1, 4),
        );
        let weak = Arc::downgrade(&s);
        let original = RecordBatch::try_from_iter([("s", s), ("b", b)]).unwrap();
        let output = original.schema();
        let storage = schema(&output).unwrap();
        assert_eq!(storage.field(0).data_type(), &DataType::Utf8);
        assert_eq!(storage.field(1).data_type(), &DataType::Binary);
        let packed = pack(original.clone(), Some(&storage));
        let restored = replay(packed.clone(), &output).unwrap();
        assert_eq!(restored.schema(), original.schema());
        for (a, b) in restored.columns().iter().zip(original.columns()) {
            assert_eq!(a.to_data(), b.to_data());
        }
        drop(original);
        assert!(weak.upgrade().is_none());
        assert_eq!(packed.column(0).null_count(), 1);
        assert_eq!(restored.num_rows(), 4);
    }

    #[test]
    fn slices_signs_nulls_and_mixed_widths_round_trip() {
        let raw = Decimal128Array::from(vec![
            Some(0),
            Some(-999999999999999999),
            None,
            Some(999999999999999999),
        ])
        .slice(1, 3);
        let a: ArrayRef = Arc::new(raw.clone().with_precision_and_scale(18, -2).unwrap());
        let wide: ArrayRef = Arc::new(raw.with_precision_and_scale(30, 9).unwrap());
        let native: ArrayRef = Arc::new(
            Decimal64Array::from(vec![1, 2, 3])
                .with_precision_and_scale(8, 2)
                .unwrap(),
        );
        let input =
            RecordBatch::try_from_iter([("a", a), ("wide", wide), ("native", native)]).unwrap();
        let storage = schema(&input.schema()).unwrap();
        let packed = pack(input.clone(), Some(&storage));
        assert_eq!(packed.column(0).data_type(), &DataType::Decimal64(18, -2));
        assert!(Arc::ptr_eq(packed.column(1), input.column(1)));
        assert!(Arc::ptr_eq(packed.column(2), input.column(2)));
        assert_eq!(replay(packed, &input.schema()).unwrap(), input);
    }

    #[test]
    fn out_of_range_mantissa_keeps_original_batch() {
        let values: ArrayRef = Arc::new(
            Decimal128Array::from(vec![i128::from(i64::MAX) + 1])
                .with_precision_and_scale(15, 2)
                .unwrap(),
        );
        let input = RecordBatch::try_from_iter([("d", values)]).unwrap();
        let packed = pack(input.clone(), schema(&input.schema()).as_ref());
        assert!(Arc::ptr_eq(packed.column(0), input.column(0)));
        assert_eq!(replay(packed, &input.schema()).unwrap(), input);
    }
}
