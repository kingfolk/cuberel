use super::{BindingLayout, BufferDescriptor, BufferSource, InputValidity};
use crate::{DataType, Field, Schema, col, prepare};
use cubecl::{
    Device,
    prelude::{CubeCount, KernelMetadata},
};
use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    sync::{Arc, atomic::AtomicUsize},
};

fn program() -> crate::KernelProgram {
    let schema =
        Schema::from_fields(&[Field::new("x", DataType::I32).with_nullable(true)], &[]).unwrap();
    prepare(&col("x"), &schema).unwrap()
}
fn geometry() {
    let p = program();
    let dense = BindingLayout::new(&p);
    #[derive(Hash)]
    struct Legacy<'a> {
        version: u32,
        address_type: cubecl::prelude::AddressType,
        buffers: &'a Vec<super::BufferSlot>,
        scalars: &'a Vec<super::ScalarSlot>,
    }
    let legacy = Legacy {
        version: dense.version,
        address_type: dense.address_type,
        buffers: &dense.buffers,
        scalars: &dense.scalars,
    };
    let hash = |v: &dyn Fn(&mut DefaultHasher)| {
        let mut h = DefaultHasher::new();
        v(&mut h);
        h.finish()
    };
    assert_eq!(hash(&|h| dense.hash(h)), hash(&|h| legacy.hash(h)));
    for kind in [InputValidity::Bitmap, InputValidity::AllValid] {
        let l = BindingLayout::with_input_validities(&p, |_| kind);
        assert_eq!(l.version(), 5);
        assert_ne!(dense, l);
        let count = l
            .buffers()
            .iter()
            .filter(|s| matches!(s.source(), BufferSource::ColumnValidity(_)))
            .count();
        assert_eq!(count, usize::from(kind == InputValidity::Bitmap));
        let mut descriptors: Vec<_> = l
            .buffers()
            .iter()
            .map(|slot| {
                let len = if matches!(slot.source(), BufferSource::ColumnValidity(_)) {
                    5
                } else {
                    129
                };
                BufferDescriptor {
                    element_type: slot.element_type(),
                    logical_len: len,
                    allocation_bytes: len * 4,
                    byte_offset: 0,
                    end_padding_bytes: 0,
                }
            })
            .collect();
        l.validate_buffers(129, &descriptors).unwrap();
        if kind == InputValidity::Bitmap {
            let i = l
                .buffers()
                .iter()
                .position(|s| matches!(s.source(), BufferSource::ColumnValidity(_)))
                .unwrap();
            descriptors[i].logical_len = 129;
            assert!(l.validate_buffers(129, &descriptors).is_err());
            descriptors[i].logical_len = 5;
            descriptors[i].allocation_bytes = 16;
            assert!(l.validate_buffers(129, &descriptors).is_err());
        }
    }
}
fn execute(device: Device) {
    use crate::{Executor, Parameters, cubecl_abi::DeviceBuffer, emitter::ExpressionKernel};
    let p = program();
    let e = Executor::new(device.client()).unwrap();
    let client = device.client();
    let values: Vec<i32> = (0..129).map(|x| x - 64).collect();
    for kind in [InputValidity::Bitmap, InputValidity::AllValid] {
        let layout = BindingLayout::with_input_validities(&p, |_| kind);
        let kernel = ExpressionKernel::new(
            p.clone(),
            client.clone(),
            e.settings(),
            Arc::new(AtomicUsize::new(0)),
        )
        .with_layout(layout.clone());
        let dense = ExpressionKernel::new(
            p.clone(),
            client.clone(),
            e.settings(),
            Arc::new(AtomicUsize::new(0)),
        );
        assert_ne!(kernel.id(), dense.id());
        let mut inputs = Vec::new();
        let mut out = None;
        let mut valid = None;
        for slot in layout.buffers() {
            let handle = match slot.source() {
                BufferSource::Column(_) => client.create(crate::input_bytes::copy(unsafe {
                    std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), 129 * 4)
                })),
                BufferSource::ColumnValidity(_) => client.create(crate::input_bytes::words(&[
                    0x80000001, 0x00000001, 0, 0x80000000, 1,
                ])),
                BufferSource::Output => {
                    let h = client.empty(129 * 4);
                    out = Some(h.clone());
                    h
                }
                BufferSource::OutputValidity => {
                    let h = client.empty(129 * 4);
                    valid = Some(h.clone());
                    h
                }
                _ => unreachable!(),
            };
            let len = if matches!(slot.source(), BufferSource::ColumnValidity(_)) {
                5
            } else {
                129
            };
            inputs.push(unsafe { DeviceBuffer::from_raw_parts(handle, slot.element_type(), len) });
        }
        let bound = layout
            .bind_device(&client, 129, &inputs, &Parameters::new())
            .unwrap();
        unsafe {
            bound
                .launch(
                    &client,
                    e.settings(),
                    kernel,
                    CubeCount::Static(129u32.div_ceil(e.cube_size()), 1, 1),
                )
                .unwrap();
        }
        let words = |h| {
            client
                .read_one(h)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_ne_bytes(*b))
                .collect::<Vec<_>>()
        };
        let flags = words(valid.unwrap());
        let data = words(out.unwrap());
        for row in 0..129 {
            let yes = kind == InputValidity::AllValid || [0, 31, 32, 127, 128].contains(&row);
            assert_eq!(flags[row], u32::from(yes));
            assert_eq!(data[row] as i32, if yes { values[row] } else { 0 });
        }
    }
}
#[test]
fn compact_layout_lengths_and_legacy_hash() {
    geometry();
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_compact_abi_reads_word_boundaries() {
    execute(Device::cpu().unwrap());
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_compact_abi_reads_word_boundaries() {
    execute(Device::metal(Default::default()).unwrap());
}
