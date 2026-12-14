//! Lossless cache storage for narrow decimals. Only detached batches
//! enter this module, so keeping their validity buffers cannot pin leases.
use ::datafusion::common::Result;
use arrow_array::{Array, Decimal64Array, Decimal128Array, RecordBatch};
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
            _ => f.clone(),
        })
        .collect::<Vec<_>>();
    changed.then(|| Arc::new(Schema::new(fields)))
}

/// Convert raw signed mantissas, never scale or round. Fall back to the
/// original batch on unexpected values, even under a null bit.
pub(super) fn pack(batch: RecordBatch, storage: Option<&SchemaRef>) -> RecordBatch {
    let Some(storage) = storage else { return batch };
    let packed = || -> Option<RecordBatch> {
        let mut columns = batch.columns().to_vec();
        for (col, field) in columns.iter_mut().zip(storage.fields()) {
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
