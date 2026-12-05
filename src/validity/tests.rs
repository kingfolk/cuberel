use super::{BitmapView, HostValidity};
use crate::abi::InputValidity;

const ROW_COUNTS: &[usize] = &[
    0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129, 255, 256, 257, 1025,
];

fn oracle_word(bits: &[bool], start: usize, count: usize) -> u32 {
    bits[start..start + count]
        .iter()
        .enumerate()
        .fold(0, |word, (bit, valid)| word | (u32::from(*valid) << bit))
}

fn words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_ne_bytes(*word))
        .collect()
}

fn source_bitmap(bits: &[bool]) -> Vec<u8> {
    let mut bytes = vec![0; bits.len().div_ceil(8)];
    for (index, value) in bits.iter().enumerate() {
        if *value {
            bytes[index / 8] |= 1 << (index % 8);
        }
    }
    bytes
}

#[test]
fn bitmap_offsets_and_lengths_match_naive_row_oracle() {
    for &rows in ROW_COUNTS {
        for offset in 0..=15 {
            // Deterministic pattern covers both validity values at every boundary.
            let total = offset + rows + 19;
            let logical = (0..total)
                .map(|i| ((i * 37 + i / 3 + 11) % 13) < 8)
                .collect::<Vec<_>>();
            let source = source_bitmap(&logical);
            let view = BitmapView::new(&source, offset, rows).unwrap();
            let expected = (0..rows.div_ceil(32))
                .map(|word| {
                    let start = word * 32;
                    oracle_word(
                        &logical[offset..offset + rows],
                        start,
                        (rows - start).min(32),
                    )
                })
                .collect::<Vec<_>>();
            let encoded = HostValidity::Bitmap(view)
                .encode(rows, InputValidity::Bitmap)
                .unwrap();
            assert_eq!(
                encoded.len(),
                4 * rows.div_ceil(32),
                "rows={rows}, offset={offset}"
            );
            assert_eq!(
                words(encoded.as_ref()),
                expected,
                "rows={rows}, offset={offset}"
            );
            if let Some(last) = expected.last() {
                let used = rows % 32;
                if used != 0 {
                    assert_eq!(*last >> used, 0, "rows={rows}, offset={offset}");
                }
            }

            let dense_expected = (0..rows)
                .map(|i| u32::from(logical[offset + i]))
                .collect::<Vec<_>>();
            let dense_encoded = HostValidity::Bitmap(view)
                .encode(rows, InputValidity::Dense)
                .unwrap();
            assert_eq!(
                dense_encoded.len(),
                rows * 4,
                "rows={rows}, offset={offset}"
            );
            assert_eq!(
                words(dense_encoded.as_ref()),
                dense_expected,
                "rows={rows}, offset={offset}"
            );
        }
    }
}

#[test]
fn dirty_prefix_and_tail_bits_do_not_leak_into_encoded_words() {
    for &rows in ROW_COUNTS {
        for offset in 0..=15 {
            let total = offset + rows + 7;
            let mut bits = vec![true; total];
            for (i, bit) in bits.iter_mut().enumerate().skip(offset).take(rows) {
                *bit = (i + offset) % 5 != 0;
            }
            let source = source_bitmap(&bits);
            let actual = words(
                HostValidity::Bitmap(BitmapView::new(&source, offset, rows).unwrap())
                    .encode(rows, InputValidity::Bitmap)
                    .unwrap()
                    .as_ref(),
            );
            let logical = &bits[offset..offset + rows];
            let expected = (0..rows.div_ceil(32))
                .map(|w| {
                    let start = w * 32;
                    oracle_word(logical, start, (rows - start).min(32))
                })
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "rows={rows}, offset={offset}");
        }
    }
}

#[test]
fn dense_and_bitmap_sources_pack_identically() {
    for &rows in ROW_COUNTS {
        let dense = (0..rows)
            .map(|i| u32::from((i * 19 + i / 7) % 11 < 6))
            .collect::<Vec<_>>();
        let bits = dense.iter().map(|v| *v == 1).collect::<Vec<_>>();
        let source = source_bitmap(&bits);
        let bitmap = BitmapView::new(&source, 0, rows).unwrap();
        let dense_packed = HostValidity::Dense(&dense)
            .encode(rows, InputValidity::Bitmap)
            .unwrap();
        let bitmap_packed = HostValidity::Bitmap(bitmap)
            .encode(rows, InputValidity::Bitmap)
            .unwrap();
        let expected = (0..rows.div_ceil(32))
            .map(|w| {
                let start = w * 32;
                oracle_word(&bits, start, (rows - start).min(32))
            })
            .collect::<Vec<_>>();
        assert_eq!(words(dense_packed.as_ref()), expected, "rows={rows}");
        assert_eq!(words(bitmap_packed.as_ref()), expected, "rows={rows}");
    }
}

#[test]
fn all_valid_encoding_obeys_selected_format() {
    for &rows in ROW_COUNTS {
        assert!(
            HostValidity::AllValid
                .encode(rows, InputValidity::AllValid)
                .is_none()
        );
        let dense = HostValidity::AllValid
            .encode(rows, InputValidity::Dense)
            .unwrap();
        assert_eq!(dense.len(), rows * 4);
        assert_eq!(words(dense.as_ref()), vec![1; rows]);
        let compact = HostValidity::AllValid
            .encode(rows, InputValidity::Bitmap)
            .unwrap();
        let expected = (0..rows.div_ceil(32))
            .map(|w| {
                let count = (rows - w * 32).min(32);
                if count == 32 {
                    u32::MAX
                } else {
                    (1u32 << count) - 1
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(compact.len(), 4 * rows.div_ceil(32));
        assert_eq!(words(compact.as_ref()), expected);
    }
}

#[test]
fn bitmap_view_checks_range_overflow_and_empty_end_ranges() {
    let bytes = [0b1010_0101, 0b1111_0000];
    assert!(BitmapView::new(&bytes, 0, 16).is_ok());
    assert!(BitmapView::new(&bytes, 15, 2).is_err());
    assert!(BitmapView::new(&bytes, usize::MAX, 1).is_err());
    assert!(BitmapView::new(&bytes, usize::MAX, 2).is_err());
    assert!(BitmapView::new(&bytes, 16, 0).is_ok());
    assert!(BitmapView::new(&[], 0, 0).is_ok());
}

#[test]
fn encoded_bitmap_bytes_are_owned_and_survive_source_mutation_and_drop() {
    let encoded = {
        let mut source = vec![0b1010_1101, 0b0000_0110, 0b1111_0010];
        let packed = {
            let view = BitmapView::new(&source, 3, 14).unwrap();
            let bits = (0..14)
                .map(|i| (source[(i + 3) / 8] & (1 << ((i + 3) % 8))) != 0)
                .collect::<Vec<_>>();
            let packed = HostValidity::Bitmap(view)
                .encode(14, InputValidity::Bitmap)
                .unwrap();
            assert_eq!(words(packed.as_ref()), vec![oracle_word(&bits, 0, 14)]);
            packed
        };
        let encoded_words = words(packed.as_ref());
        source.fill(0);
        drop(source);
        (packed, encoded_words)
    };
    assert_eq!(words(encoded.0.as_ref()), encoded.1);
}
