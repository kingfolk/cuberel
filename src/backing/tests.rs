use super::{BatchSource, view_key};
use crate::input_bytes::words;
use cubecl::{
    Device,
    bytes::Bytes,
    server::{MemoryLayoutDescriptor, MemoryLayoutStrategy},
};
use std::collections::{HashMap, HashSet};

const WORDS: [[u32; 1]; 3] = [[0x1020_3040], [0xa1b2_c3d4], [0x5566_7788]];

fn descriptors() -> Vec<(MemoryLayoutDescriptor, Bytes)> {
    WORDS
        .iter()
        .map(|word| {
            (
                MemoryLayoutDescriptor::new(MemoryLayoutStrategy::Contiguous, [4].into(), 1),
                words(word),
            )
        })
        .collect()
}

fn expected_bytes(word: u32) -> Vec<u8> {
    word.to_ne_bytes().to_vec()
}

fn exercise_shared_backing(device: Device) {
    let client = device.client();
    let layouts = client.create_tensors(descriptors());
    assert_eq!(layouts.len(), 3);

    let handles: Vec<_> = layouts.iter().map(|layout| layout.memory.clone()).collect();
    let first_id = handles[0].memory.clone().binding().id().value;
    let backing_size = handles[0].size();
    let alignment = client.properties().memory.alignment;
    assert_eq!(backing_size, 3 * alignment);
    assert!(handles.iter().all(|handle| {
        handle.memory.clone().binding().id().value == first_id && handle.size_in_used() == 4
    }));

    // Read each range independently so an incorrect plane offset cannot hide
    // behind the other correct payloads in one combined read.
    for (handle, [word]) in handles.iter().zip(WORDS) {
        assert_eq!(
            client.read_one(handle.clone()).unwrap().to_vec(),
            expected_bytes(word)
        );
    }

    let source = BatchSource::new(backing_size, Some(first_id));
    assert_eq!(
        source.allocations([handles[1].clone()]),
        HashMap::from([(first_id, backing_size)])
    );
    let mut siblings_and_duplicates = handles.clone();
    siblings_and_duplicates.extend(handles.iter().cloned());
    assert_eq!(
        source.allocations(siblings_and_duplicates),
        HashMap::from([(first_id, backing_size)])
    );

    let keys: Vec<_> = handles.iter().map(view_key).collect();
    assert_eq!(keys.iter().copied().collect::<HashSet<_>>().len(), 3);
    assert_eq!(view_key(&handles[0]), view_key(&handles[0].clone()));

    // This narrowed range overlaps plane zero. Retiring plane zero's exact key
    // must preserve both its distinct overlapping view and the other siblings.
    let overlapping_view = handles[0].clone().offset_start(1);
    let overlapping_key = view_key(&overlapping_view);
    assert_ne!(overlapping_key, keys[0]);
    assert_eq!(overlapping_key.0, keys[0].0);
    assert!(overlapping_key.1 < keys[0].2 && keys[0].1 < overlapping_key.2);
    let mut remaining: HashSet<_> = keys.into_iter().collect();
    assert!(remaining.remove(&view_key(&handles[0])));
    assert!(remaining.contains(&view_key(&handles[1])));
    assert!(remaining.contains(&view_key(&handles[2])));
    assert!(!remaining.contains(&view_key(&handles[0])));
    assert!(remaining.insert(overlapping_key));
    assert_eq!(remaining.len(), 3);

    let weak_backing = handles[0].memory.clone().binding().downgrade();
    drop(overlapping_view);
    drop(handles);
    drop(layouts);
    // BatchSource carries only an ID and byte count; it must not retain memory.
    assert!(source.allocations(std::iter::empty()).is_empty());
    cubecl::future::block_on(client.sync()).unwrap();
    assert!(
        weak_backing.upgrade().is_none(),
        "BatchSource must not pin its backing"
    );
}

fn exercise_independent_inputs(device: Device) {
    let client = device.client();
    let layouts: Vec<_> = WORDS
        .iter()
        .map(|word| client.create_tensor(words(word), [4].into(), 1))
        .collect();
    let handles: Vec<_> = layouts.iter().map(|layout| layout.memory.clone()).collect();
    let source = BatchSource::new(12, None);

    let mut expected = HashMap::new();
    for (handle, [word]) in handles.iter().zip(WORDS) {
        assert_eq!(
            client.read_one(handle.clone()).unwrap().to_vec(),
            expected_bytes(word)
        );
        expected.insert(handle.memory.clone().binding().id().value, 4);
    }
    assert_eq!(expected.len(), 3);

    let mut handles_and_duplicates = handles.clone();
    handles_and_duplicates.extend(handles.iter().cloned());
    assert_eq!(source.allocations(handles_and_duplicates), expected);
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_batch_source_tracks_shared_backing_ranges_and_lifetime() {
    exercise_shared_backing(Device::cpu().unwrap());
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_batch_source_tracks_shared_backing_ranges_and_lifetime() {
    exercise_shared_backing(Device::metal(Default::default()).unwrap());
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_batch_source_preserves_independent_input_charges() {
    exercise_independent_inputs(Device::cpu().unwrap());
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_batch_source_preserves_independent_input_charges() {
    exercise_independent_inputs(Device::metal(Default::default()).unwrap());
}
