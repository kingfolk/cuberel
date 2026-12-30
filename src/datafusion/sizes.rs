//! How much memory the rows of a batch take.
use ::datafusion::arrow::{
    array::{Array, ArrayRef, AsArray, RecordBatch},
    datatypes::DataType,
};

/// The bytes of the rows of `batch`, and not of the larger arrays or buffers
/// that they are a part of.
///
/// A batch from the column cache is a slice of an array that many batches
/// share, and the text buffers of a repartitioned one are mostly empty.
/// Arrow's `get_slice_memory_size` counts all of these buffers for each batch.
pub(super) fn own_bytes(batch: &RecordBatch) -> usize {
    batch.columns().iter().map(array_bytes).sum()
}

fn array_bytes(array: &ArrayRef) -> usize {
    let rows = array.len();
    let bytes = match array.data_type() {
        DataType::Utf8View => {
            rows * size_of::<u128>() + array.as_string_view().total_buffer_bytes_used()
        }
        DataType::BinaryView => {
            rows * size_of::<u128>() + array.as_binary_view().total_buffer_bytes_used()
        }
        DataType::Struct(_) => array.as_struct().columns().iter().map(array_bytes).sum(),
        DataType::List(_) => {
            let lists = array.as_list::<i32>();
            let (start, end) = (lists.value_offsets()[0], lists.value_offsets()[rows]);
            let values = lists.values().slice(start as usize, (end - start) as usize);
            (rows + 1) * size_of::<i32>() + array_bytes(&values)
        }
        DataType::LargeList(_) => {
            let lists = array.as_list::<i64>();
            let (start, end) = (lists.value_offsets()[0], lists.value_offsets()[rows]);
            let values = lists.values().slice(start as usize, (end - start) as usize);
            (rows + 1) * size_of::<i64>() + array_bytes(&values)
        }
        DataType::FixedSizeList(_, _) => array_bytes(array.as_fixed_size_list().values()),
        DataType::Map(_, _) => {
            let maps = array.as_map();
            let (start, end) = (maps.value_offsets()[0], maps.value_offsets()[rows]);
            let entries = maps.entries().slice(start as usize, (end - start) as usize);
            let columns = entries.columns().iter().map(array_bytes);
            (rows + 1) * size_of::<i32>() + columns.sum::<usize>()
        }
        _ => {
            let bytes = array.to_data().get_slice_memory_size();
            return bytes.unwrap_or_else(|_| array.get_array_memory_size());
        }
    };
    bytes + array.nulls().map_or(0, |_| rows.div_ceil(8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::arrow::{
        array::{
            FixedSizeListArray, Int64Array, ListArray, MapArray, StringArray, StringViewArray,
            StringViewBuilder, StructArray,
        },
        buffer::{NullBuffer, OffsetBuffer},
        datatypes::{Field, Fields},
    };
    use std::sync::Arc;

    const ROWS: usize = 1000;
    const TEXT: usize = 40;

    fn texts(count: usize) -> StringViewArray {
        let text = |i| (i % 4 > 0).then(|| format!("{i:0>TEXT$}"));
        (0..count).map(text).collect()
    }

    fn bytes(array: impl Array + 'static) -> usize {
        array_bytes(&(Arc::new(array) as ArrayRef))
    }

    #[test]
    fn a_slice_counts_its_own_text() {
        let all = texts(ROWS);
        let own = |rows: usize| rows * 16 + rows / 4 * 3 * TEXT + rows.div_ceil(8);
        assert_eq!(bytes(all.clone()), own(ROWS));
        assert_eq!(bytes(all.slice(200, 80)), own(80));
        assert_eq!(bytes(all.slice(200, 0)), 0);
        assert_eq!(bytes(all.to_binary_view().slice(200, 80)), own(80));
        // Short text has no buffer.
        assert_eq!(bytes(StringViewArray::from(vec!["short"; 10])), 160);
    }

    #[test]
    fn the_empty_part_of_a_text_buffer_does_not_count() {
        let mut large = StringViewBuilder::new().with_fixed_block_size(1 << 20);
        large.append_value("0".repeat(TEXT));
        let large = large.finish();
        assert!(large.get_buffer_memory_size() >= TEXT);
        assert_eq!(bytes(large), 16 + TEXT);
    }

    #[test]
    fn text_in_other_values_counts_like_text() {
        let field = Arc::new(Field::new("item", DataType::Utf8View, true));
        let (all, part) = (texts(ROWS), bytes(texts(ROWS).slice(200, 80)));

        let fields = Fields::from(vec![field.clone()]);
        let nulls = NullBuffer::from_iter((0..ROWS).map(|i| i != 210));
        let structs = StructArray::new(fields, vec![Arc::new(all.clone())], Some(nulls));
        assert_eq!(bytes(structs.slice(200, 80)), part + 10);

        let two = || OffsetBuffer::from_lengths(vec![2; ROWS / 2]);
        let lists = ListArray::new(field.clone(), two(), Arc::new(all.clone()), None);
        assert_eq!(bytes(lists.slice(100, 40)), part + 41 * 4);

        let pairs = FixedSizeListArray::new(field, 2, Arc::new(all.clone()), None);
        assert_eq!(bytes(pairs.slice(100, 40)), part);

        let keys: ArrayRef = Arc::new(Int64Array::from_iter_values(0..ROWS as i64));
        let entries = StructArray::from(vec![
            (Arc::new(Field::new("key", DataType::Int64, false)), keys),
            (
                Arc::new(Field::new("value", DataType::Utf8View, true)),
                Arc::new(all) as _,
            ),
        ]);
        let entry = Arc::new(Field::new("entries", entries.data_type().clone(), false));
        let maps = MapArray::new(entry, two(), entries, None, false);
        assert_eq!(bytes(maps.slice(100, 40)), part + 80 * 8 + 41 * 4);
    }

    #[test]
    fn other_values_count_as_arrow_counts_them() {
        assert_eq!(bytes(Int64Array::from(vec![1; 100]).slice(10, 20)), 160);
        let text = StringArray::from(vec!["0123456789"; 100]);
        assert_eq!(bytes(text.slice(10, 20)), 200 + 21 * 4);
    }
}
