//! Native-endian owned input planes with the pinned Bytes maximum alignment.
use cubecl::bytes::Bytes;
use std::mem::{size_of, size_of_val};

// An empty Vec<u128> gives Bytes an owned, 16-byte-aligned allocation without
// initializing or encoding an intermediate byte Vec. Reserving enough capacity
// up front also avoids Bytes growth (including its alignment reallocation).
pub(crate) fn capacity(byte_len: usize) -> Bytes {
    Bytes::from_elems(Vec::<u128>::with_capacity(
        byte_len.div_ceil(size_of::<u128>()),
    ))
}

pub(crate) fn copy(bytes: &[u8]) -> Bytes {
    let mut owned = capacity(bytes.len());
    owned.extend_from_byte_slice(bytes);
    owned
}

pub(crate) fn words(words: &[u32]) -> Bytes {
    // SAFETY: u32 has no padding; every input word is initialized. The byte
    // slice borrows exactly the input extent and is copied before returning.
    let bytes =
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), size_of_val(words)) };
    copy(bytes)
}

pub(crate) fn validity(validity: Option<&[u32]>, rows: usize) -> Bytes {
    if let Some(validity) = validity {
        debug_assert_eq!(validity.len(), rows);
        return words(validity);
    }
    // Reuse a small initialized source block instead of creating a full-size
    // temporary Vec of all-ones words. The final tail has its exact byte length.
    const ONES: [u32; 256] = [1; 256];
    // SAFETY: the fully initialized u32 array has no padding. Native bytes match
    // the dense U32 validity ABI on both little- and big-endian hosts.
    let block =
        unsafe { std::slice::from_raw_parts(ONES.as_ptr().cast::<u8>(), size_of_val(&ONES)) };
    let mut owned = capacity(rows * size_of::<u32>());
    let mut remaining = rows;
    while remaining >= ONES.len() {
        owned.extend_from_byte_slice(block);
        remaining -= ONES.len();
    }
    owned.extend_from_byte_slice(&block[..remaining * size_of::<u32>()]);
    owned
}

#[cfg(test)]
#[path = "input_bytes/tests.rs"]
mod tests;
