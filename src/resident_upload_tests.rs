use super::{DeviceBatch, Executor};
use crate::{Batch, BudgetResource, ColumnData, ExecutionError, ResourceBudget};
use cubecl::{Device, server::Handle};

fn plane(client: &cubecl::prelude::Client, handle: &Handle) -> Vec<u8> {
    let read = client.read(vec![handle.clone()]).expect("direct test read");
    assert_eq!(read.len(), 1);
    read[0].to_vec()
}

fn expected_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

fn values(batch: &DeviceBatch, client: &cubecl::prelude::Client, name: &str) -> Vec<u8> {
    plane(
        client,
        batch.columns[name].values.as_ref().expect("value handle"),
    )
}

fn validity(batch: &DeviceBatch, client: &cubecl::prelude::Client, name: &str) -> Vec<u8> {
    plane(
        client,
        batch.columns[name]
            .validity
            .as_ref()
            .expect("validity handle"),
    )
}

fn exercise(device: Device) {
    let executor = Executor::new(device.client()).unwrap();
    let mut integers = vec![
        0xdead_beefu32 as i32,
        0x1122_3344,
        0x8765_4321u32 as i32,
        -7,
        0xcafe_babeu32 as i32,
        0,
    ];
    let mut integer_validity = vec![9, 1, 0, 1, 1, 8];
    let mut floats = vec![
        f32::from_bits(0xdead_beef),
        f32::from_bits(0x7fc1_2345),
        f32::from_bits(0x8000_0000),
        f32::INFINITY,
        f32::from_bits(0xffc5_4321),
        f32::from_bits(0xdead_beef),
    ];
    let mut float_validity = vec![9, 1, 0, 1, 1, 8];
    let mut plain = vec![
        0xdead_beefu32 as i32,
        0x0102_0304,
        -1,
        0x7654_3210,
        0xcafe_babeu32 as i32,
        0,
    ];
    let batch = Batch::new(4)
        .with_column(
            "i",
            ColumnData::NullableI32 {
                values: &integers[1..5],
                validity: &integer_validity[1..5],
            },
        )
        .unwrap()
        .with_column(
            "f",
            ColumnData::NullableF32 {
                values: &floats[1..5],
                validity: &float_validity[1..5],
            },
        )
        .unwrap()
        .with_column("plain", ColumnData::I32(&plain[1..5]))
        .unwrap();
    let first = executor.upload(&batch).unwrap();

    // Queue a second snapshot before either is read; it must own different bytes.
    let mut later = vec![
        0,
        0xface_0001u32 as i32,
        0xface_0002u32 as i32,
        0xface_0003u32 as i32,
        0xface_0004u32 as i32,
        0,
    ];
    let second_batch = Batch::new(4)
        .with_column("later", ColumnData::I32(&later[1..5]))
        .unwrap();
    let second = executor.upload(&second_batch).unwrap();

    drop(batch);
    drop(second_batch);
    integers[1..5].fill(0x5555_5555);
    integer_validity[1..5].fill(0);
    floats[1..5].fill(f32::from_bits(0x7f80_0001));
    float_validity[1..5].fill(0);
    plain[1..5].fill(0x3333_3333);
    later[1..5].fill(0x4444_4444);
    drop(integers);
    drop(integer_validity);
    drop(floats);
    drop(float_validity);
    drop(plain);
    drop(later);

    let stats = executor.stats();
    assert_eq!(stats.upload_calls, 2 * 4);
    assert_eq!(stats.upload_bytes, 4 * 8 * 4);
    assert_eq!(stats.allocation_calls, stats.upload_calls);
    assert_eq!(stats.allocation_bytes, stats.upload_bytes);
    assert_eq!(stats.kernel_launches, 0);
    assert_eq!(stats.count_readbacks, 0);
    assert_eq!(stats.readback_calls, 0);

    let client = executor.client.clone();
    assert_eq!(
        values(&first, &client, "i"),
        expected_words(&[0x1122_3344, 0x8765_4321, (-7i32) as u32, 0xcafe_babe])
    );
    assert_eq!(
        validity(&first, &client, "i"),
        expected_words(&[1, 0, 1, 1])
    );
    assert_eq!(
        values(&first, &client, "f"),
        expected_words(&[0x7fc1_2345, 0x8000_0000, 0x7f80_0000, 0xffc5_4321])
    );
    assert_eq!(
        validity(&first, &client, "f"),
        expected_words(&[1, 0, 1, 1])
    );
    assert_eq!(
        values(&first, &client, "plain"),
        expected_words(&[0x0102_0304, 0xffff_ffff, 0x7654_3210, 0xcafe_babe])
    );
    assert_eq!(
        validity(&first, &client, "plain"),
        expected_words(&[1, 1, 1, 1])
    );
    assert_eq!(
        values(&second, &client, "later"),
        expected_words(&[0xface_0001, 0xface_0002, 0xface_0003, 0xface_0004])
    );
    assert_eq!(
        executor.stats(),
        stats,
        "direct oracle reads do not affect executor counters"
    );

    let empty_stats = executor.stats();
    let empty = Batch::new(0)
        .with_column(
            "empty",
            ColumnData::NullableI32 {
                values: &[],
                validity: &[],
            },
        )
        .unwrap();
    let empty_snapshot = executor.upload(&empty).unwrap();
    assert_eq!(empty_snapshot.row_count(), 0);
    assert_eq!(executor.stats(), empty_stats);

    let budgeted = Executor::new(device.client())
        .unwrap()
        .with_budget(ResourceBudget {
            max_device_bytes: 15,
            ..ResourceBudget::UNLIMITED
        });
    let before_rejection = budgeted.stats();
    let rejected_batch = Batch::new(2)
        .with_column("x", ColumnData::I32(&[4, 5]))
        .unwrap();
    assert!(matches!(
        budgeted.upload(&rejected_batch),
        Err(ExecutionError::Budget(crate::BudgetError::Exceeded {
            resource: BudgetResource::DeviceBytes,
            required: 16,
            limit: 15,
        }))
    ));
    assert_eq!(
        budgeted.stats(),
        before_rejection,
        "budget rejects before upload allocation"
    );

    let mut mask = vec![1, 0, 1, 1];
    let before_compact = executor.stats();
    let compact = executor.compact_mask(&mask).unwrap();
    mask.fill(0);
    drop(mask);
    let compact_stats = executor.stats();
    assert_eq!(compact.materialize().unwrap(), [0, 2, 3]);
    let before_bad_mask = executor.stats();
    assert!(matches!(
        executor.compact_mask(&[1, 2, 0]),
        Err(ExecutionError::InvalidMaskValue { index: 1, value: 2 })
    ));
    assert_eq!(
        executor.stats(),
        before_bad_mask,
        "invalid mask performs no upload/allocation"
    );
    assert_eq!(compact_stats.upload_calls, before_compact.upload_calls + 1);
    assert_eq!(compact_stats.upload_bytes, before_compact.upload_bytes + 16);
    assert_eq!(compact_stats.upload_calls, before_bad_mask.upload_calls);
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_owned_upload_snapshots_preserve_raw_payloads() {
    exercise(Device::cpu().unwrap());
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_owned_upload_snapshots_preserve_raw_payloads() {
    exercise(Device::metal(Default::default()).unwrap());
}
