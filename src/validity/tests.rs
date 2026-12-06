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

#[test]
fn long_bitmap_views_match_row_oracle_at_every_bit_offset() {
    // Include sizes just below, at, and above the 256-word staging boundary,
    // plus a longer multi-block tail. Each input has only the bytes required
    // for its logical end; unused bits in its last byte remain deliberately set.
    for rows in [8191usize, 8192, 8193, 16385] {
        for offset in 0..=63 {
            let end = offset + rows;
            let mut source = vec![u8::MAX; end.div_ceil(8)];
            let logical = (0..rows)
                .map(|row| (row.wrapping_mul(37) + row / 11 + offset) % 17 < 9)
                .collect::<Vec<_>>();
            for (row, valid) in logical.iter().copied().enumerate() {
                let bit = offset + row;
                let mask = 1 << (bit % 8);
                if valid {
                    source[bit / 8] |= mask;
                } else {
                    source[bit / 8] &= !mask;
                }
            }

            assert_eq!(
                source.len(),
                end.div_ceil(8),
                "rows={rows}, offset={offset}"
            );
            let view = BitmapView::new(&source, offset, rows).unwrap();
            let encoded = HostValidity::Bitmap(view)
                .encode(rows, InputValidity::Bitmap)
                .unwrap();
            let expected = (0..rows.div_ceil(32))
                .map(|word| {
                    let start = word * 32;
                    oracle_word(&logical, start, (rows - start).min(32))
                })
                .collect::<Vec<_>>();

            assert_eq!(
                encoded.len(),
                rows.div_ceil(32) * 4,
                "rows={rows}, offset={offset}"
            );
            assert_eq!(
                encoded.as_ptr() as usize % 16,
                0,
                "rows={rows}, offset={offset}"
            );
            assert_eq!(
                words(encoded.as_ref()),
                expected,
                "rows={rows}, offset={offset}"
            );
            if rows % 32 != 0 {
                assert_eq!(
                    expected.last().copied().unwrap() >> (rows % 32),
                    0,
                    "rows={rows}, offset={offset}"
                );
            }
        }
    }
}

#[test]
fn bitmap_dense_and_packed_forms_agree_for_long_views() {
    for &(rows, offset) in &[(8191usize, 0usize), (8192, 8), (8193, 31), (16385, 56)] {
        let end = offset + rows;
        let mut source = vec![u8::MAX; end.div_ceil(8)];
        let dense = (0..rows)
            .map(|row| u32::from((row * 19 + row / 13 + offset) % 23 < 10))
            .collect::<Vec<_>>();
        for (row, valid) in dense.iter().copied().enumerate() {
            let bit = offset + row;
            if valid != 0 {
                source[bit / 8] |= 1 << (bit % 8);
            } else {
                source[bit / 8] &= !(1 << (bit % 8));
            }
        }

        let bitmap = BitmapView::new(&source, offset, rows).unwrap();
        let logical = dense.iter().map(|value| *value != 0).collect::<Vec<_>>();
        let expected = (0..rows.div_ceil(32))
            .map(|word| {
                let start = word * 32;
                oracle_word(&logical, start, (rows - start).min(32))
            })
            .collect::<Vec<_>>();
        let packed = HostValidity::Bitmap(bitmap)
            .encode(rows, InputValidity::Bitmap)
            .unwrap();
        let packed_dense = HostValidity::Dense(&dense)
            .encode(rows, InputValidity::Bitmap)
            .unwrap();
        assert_eq!(
            words(packed.as_ref()),
            expected,
            "rows={rows}, offset={offset}"
        );
        assert_eq!(
            words(packed_dense.as_ref()),
            expected,
            "rows={rows}, offset={offset}"
        );
        assert_eq!(packed.len(), packed_dense.len());
    }
}

#[test]
fn aligned_bitmap_encoding_owns_bytes_after_source_mutation_and_drop() {
    let rows = 8193usize;
    let offset = 24;
    let (encoded, expected) = {
        let mut source = vec![u8::MAX; (offset + rows).div_ceil(8)];
        let logical = (0..rows)
            .map(|row| (row * 29 + row / 5) % 19 < 8)
            .collect::<Vec<_>>();
        for (row, valid) in logical.iter().copied().enumerate() {
            let bit = offset + row;
            if valid {
                source[bit / 8] |= 1 << (bit % 8);
            } else {
                source[bit / 8] &= !(1 << (bit % 8));
            }
        }
        let expected = (0..rows.div_ceil(32))
            .map(|word| {
                let start = word * 32;
                oracle_word(&logical, start, (rows - start).min(32))
            })
            .collect::<Vec<_>>();
        let encoded = HostValidity::Bitmap(BitmapView::new(&source, offset, rows).unwrap())
            .encode(rows, InputValidity::Bitmap)
            .unwrap();
        source.fill(0);
        (encoded, expected)
    };

    assert_eq!(encoded.len(), rows.div_ceil(32) * 4);
    assert_eq!(encoded.as_ptr() as usize % 16, 0);
    assert_eq!(words(encoded.as_ref()), expected);
}

#[test]
fn zero_length_bitmap_views_at_source_ends_encode_empty_owned_bytes() {
    for source in [&[][..], &[0x5a][..]] {
        let end = source.len() * 8;
        let encoded = HostValidity::Bitmap(BitmapView::new(source, end, 0).unwrap())
            .encode(0, InputValidity::Bitmap)
            .unwrap();
        assert_eq!(encoded.len(), 0);
        assert_eq!(words(encoded.as_ref()), Vec::<u32>::new());
    }
}
