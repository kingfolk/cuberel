//! Bytes as text, checked to be UTF-8.
//!
//! Many Parquet files do not say which of their byte columns are text. The
//! check in Arrow looks at each value alone, which for text that is not ASCII
//! takes longer than all the rest of the decoding. Values that lie next to each
//! other in a page are checked together here, with SIMD.
use ::datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, AsArray, BinaryViewArray, ByteView, RecordBatch, StringViewArray,
        },
        datatypes::{DataType, Schema},
    },
    common::{Result, internal_err},
    logical_expr::ColumnarValue,
    physical_expr::PhysicalExpr,
};
use std::{
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

/// Values up to this length are part of their view.
const INLINE: usize = 12;
/// Bytes between two values that are checked with them: the length of the
/// second one, and short values.
const GAP: usize = 64;

/// The same values as text.
pub(super) fn checked(bytes: BinaryViewArray) -> Result<StringViewArray> {
    if !is_text(&bytes) {
        // Says which value it is.
        return Ok(bytes.to_string_view()?);
    }
    // SAFETY: every value was found to be UTF-8.
    Ok(unsafe { bytes.to_string_view_unchecked() })
}

fn is_text(array: &BinaryViewArray) -> bool {
    let buffers = array.data_buffers();
    let valid = |(buffer, start, end): (usize, usize, usize)| {
        let bytes = buffers.get(buffer).and_then(|b| b.get(start..end));
        bytes.is_some_and(|bytes| simdutf8::basic::from_utf8(bytes).is_ok())
    };
    // The buffer, start and end of the bytes to check next. Values start and
    // end where characters do: what is between them is ASCII.
    let mut run: Option<(usize, usize, usize)> = None;
    let mut last = 0;
    for &view in array.views() {
        let length = view as u32 as usize;
        if length <= INLINE {
            let bytes = &view.to_le_bytes()[4..4 + length];
            if !bytes.is_ascii() && std::str::from_utf8(bytes).is_err() {
                return false;
            }
            continue;
        }
        // Dictionaries repeat values.
        if view == last {
            continue;
        }
        last = view;
        let place = ByteView::from(view);
        let buffer = place.buffer_index as usize;
        let start = place.offset as usize;
        let end = start + length;
        if let Some((at, _, until)) = &mut run
            && *at == buffer
            && *until <= start
            && start - *until <= GAP
            && let Some(between) = buffers.get(buffer).and_then(|b| b.get(*until..=start))
            && let Some((first, between)) = between.split_last()
            && between.is_ascii()
            // Not in the middle of a character, if nothing is between them.
            && !(0x80..0xC0).contains(first)
        {
            *until = end;
            continue;
        }
        if run
            .replace((buffer, start, end))
            .is_some_and(|run| !valid(run))
        {
            return false;
        }
    }
    run.is_none_or(valid)
}

/// [`checked`] of a column of bytes.
#[derive(Debug, Eq)]
pub(super) struct AsText(pub(super) Arc<dyn PhysicalExpr>);

// Deriving it would move the argument.
impl PartialEq for AsText {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq(&other.0)
    }
}

impl Hash for AsText {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl fmt::Display for AsText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "as_text({})", self.0)
    }
}

impl PhysicalExpr for AsText {
    fn data_type(&self, _: &Schema) -> Result<DataType> {
        Ok(DataType::Utf8View)
    }

    fn nullable(&self, schema: &Schema) -> Result<bool> {
        self.0.nullable(schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let bytes = self.0.evaluate(batch)?.into_array(batch.num_rows())?;
        let Some(bytes) = bytes.as_binary_view_opt() else {
            return internal_err!("as_text needs a view of bytes, not {}", bytes.data_type());
        };
        let text: ArrayRef = Arc::new(checked(bytes.clone())?);
        Ok(ColumnarValue::Array(text))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.0]
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        match (children.pop(), children.is_empty()) {
            (Some(child), true) => Ok(Arc::new(Self(child))),
            _ => internal_err!("as_text has one argument"),
        }
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::arrow::buffer::Buffer;

    /// Views of `values`, each after its length as in a Parquet page, or after
    /// nothing.
    fn page(values: &[&[u8]], lengths: bool) -> BinaryViewArray {
        let (mut page, mut views) = (Vec::new(), Vec::new());
        for value in values {
            if lengths {
                page.extend((value.len() as u32).to_le_bytes());
            }
            let view = match value.len() <= INLINE {
                true => {
                    let mut view = [0; 16];
                    view[..4].copy_from_slice(&(value.len() as u32).to_le_bytes());
                    view[4..4 + value.len()].copy_from_slice(value);
                    u128::from_le_bytes(view)
                }
                false => ByteView::new(value.len() as u32, &value[..4])
                    .with_offset(page.len() as u32)
                    .as_u128(),
            };
            views.push(view);
            page.extend(*value);
        }
        BinaryViewArray::try_new(views.into(), vec![Buffer::from(page)], None).unwrap()
    }

    #[test]
    fn finds_what_the_check_of_each_value_finds() {
        // Among them lengths whose first byte continues a character.
        let pieces: Vec<Vec<u8>> = [
            "short",
            "ещё",
            "a value that is only ASCII",
            "значение по-русски, подлиннее",
            "",
            "ends with é",
            "longer and ends with é",
        ]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .chain([
            "ы".repeat(70).into_bytes(),
            "x".repeat(200).into_bytes(),
            // A character cut in two, and bytes that are never text.
            "a long value, cut: ы".as_bytes()[..20].to_vec(),
            [&"ы".as_bytes()[1..], b" the other half of it"].concat(),
            b"\xff\xfe\xfd not a text at all".to_vec(),
            b"ab\xd1".to_vec(),
        ])
        .collect();
        let good = 9;
        let mut seen = [0; 2];
        for i in 0..pieces.len().pow(3) {
            let n = pieces.len();
            let values = [i / n / n, i / n % n, i % n];
            let picked: Vec<&[u8]> = values.iter().map(|&v| pieces[v].as_slice()).collect();
            for lengths in [true, false] {
                let array = page(&picked, lengths);
                let expected = values.iter().all(|&v| v < good);
                assert_eq!(is_text(&array), expected, "{values:?} {lengths}");
                assert_eq!(checked(array.clone()).is_ok(), expected);
                // In another order, and more than once.
                let mixed = array.views().iter().rev().chain(array.views()).copied();
                let mixed: Vec<u128> = mixed.collect();
                let buffers = array.data_buffers().to_vec();
                let mixed = BinaryViewArray::try_new(mixed.into(), buffers, None).unwrap();
                assert_eq!(is_text(&mixed), expected, "{values:?} {lengths}");
                seen[usize::from(expected)] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
    }
}
