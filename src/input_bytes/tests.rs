use super::{copy, validity, words};
use crate::input::ColumnData;
use cubecl::bytes::Bytes;

fn expected_words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

fn expected_i32(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .map(|value| *value as u32)
        .flat_map(u32::to_ne_bytes)
        .collect()
}

fn assert_owned_bytes(actual: &Bytes, expected: &[u8]) {
    assert_eq!(&actual[..], expected);
    assert_eq!(actual.len(), expected.len());
    assert!(actual.align() >= std::mem::align_of::<u128>());
    assert_eq!(
        actual.as_ptr() as usize % std::mem::align_of::<u128>(),
        0,
        "allocation must retain u128 alignment"
    );
    assert!(actual.capacity() >= actual.len());
    assert!(
        actual.capacity() - actual.len() < std::mem::size_of::<u128>(),
        "capacity padding must be less than one u128"
    );
}

#[test]
fn copy_preserves_exact_bytes_and_owns_the_result() {
    let source = [0x00, 0x81, 0xff, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60];
    let expected = source.to_vec();
    let result = copy(&source);
    assert_owned_bytes(&result, &expected);

    let empty = copy(&[]);
    assert_owned_bytes(&empty, &[]);

    let result = {
        let mut source = [0x12, 0x34, 0x56, 0x78, 0x9a];
        let result = copy(&source);
        source.fill(0);
        result
    };
    assert_owned_bytes(&result, &[0x12, 0x34, 0x56, 0x78, 0x9a]);
}

#[test]
fn words_preserve_native_endian_words_and_nonzero_slices() {
    let backing = [
        0xdead_beefu32,
        0x8000_0000,
        0x7f80_0000,
        0xffc1_2345,
        0x0102_0304,
        0xcafe_babe,
    ];
    let slice = &backing[1..5];
    let expected = expected_words(slice);
    let result = words(slice);
    assert_owned_bytes(&result, &expected);

    let empty = words(&[]);
    assert_owned_bytes(&empty, &[]);

    let result = {
        let mut source = [0x1122_3344, 0xdead_beef, 0x8765_4321];
        let result = words(&source[1..2]);
        source.fill(0);
        result
    };
    assert_owned_bytes(&result, &expected_words(&[0xdead_beef]));
}

#[test]
fn validity_copies_dense_values_and_expands_all_ones_to_exact_lengths() {
    let dense = [0xaaaa_aaaau32, 1, 0, 1, 0xbbbb_bbbb];
    let result = validity(Some(&dense[1..4]), 3);
    assert_owned_bytes(&result, &expected_words(&[1, 0, 1]));

    let result = {
        let mut source = [7, 0, 1, 0];
        let result = validity(Some(&source[1..]), 3);
        source.fill(9);
        result
    };
    assert_owned_bytes(&result, &expected_words(&[0, 1, 0]));

    for rows in [0, 1, 3, 4, 5, 15, 16, 17, 255, 256, 257, 1025] {
        let dense: Vec<u32> = (0..rows).map(|index| (index % 2) as u32).collect();
        let dense_bytes = validity(Some(&dense), rows);
        assert_owned_bytes(&dense_bytes, &expected_words(&dense));
        assert_eq!(dense_bytes.len(), rows * std::mem::size_of::<u32>());

        let expected = expected_words(&vec![1; rows]);
        let result = validity(None, rows);
        assert_owned_bytes(&result, &expected);
        assert_eq!(result.len(), rows * std::mem::size_of::<u32>());
    }
}

#[test]
fn column_payload_bytes_preserve_i32_f32_bits_and_null_payloads() {
    let ints = [
        0xdead_beefu32 as i32,
        -0x1234,
        0x0102_0304,
        i32::MIN,
        i32::MAX,
    ];
    let int_validity = [1, 0, 1, 0, 1];
    let int_column = ColumnData::NullableI32 {
        values: &ints[1..4],
        validity: &int_validity[1..4],
    };
    let int_bytes = int_column.to_bytes();
    assert_owned_bytes(&int_bytes, &expected_i32(&ints[1..4]));
    assert_eq!(int_column.validity(), Some(&int_validity[1..4]));

    let float_bits = [
        0x1122_3344,
        0x8000_0000, // negative zero
        0x7f80_0000, // positive infinity
        0xff80_0000, // negative infinity
        0x7fc1_2345, // NaN with a payload
        0xffc5_4321, // negative NaN with a payload
        0xaabb_ccdd,
    ];
    let floats: Vec<f32> = float_bits.iter().copied().map(f32::from_bits).collect();
    let float_validity = [1, 0, 1, 0, 1, 0, 1];
    let float_column = ColumnData::NullableF32 {
        values: &floats[1..6],
        validity: &float_validity[1..6],
    };
    let float_bytes = float_column.to_bytes();
    assert_owned_bytes(&float_bytes, &expected_words(&float_bits[1..6]));
    assert_eq!(float_column.validity(), Some(&float_validity[1..6]));

    let result = {
        let mut source = [0xdead_beefu32 as i32, -1, i32::MIN, 0x0102_0304];
        let column = ColumnData::I32(&source[1..3]);
        let result = column.to_bytes();
        source.fill(0);
        result
    };
    assert_owned_bytes(&result, &expected_i32(&[-1, i32::MIN]));

    let result = {
        let source = [f32::from_bits(0x7fc0_abcd), f32::from_bits(0x8000_0000)];
        ColumnData::F32(&source).to_bytes()
    };
    assert_owned_bytes(&result, &expected_words(&[0x7fc0_abcd, 0x8000_0000]));
}
