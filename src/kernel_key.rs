//! Process-wide interning of full kernel identities into small exact keys.
//!
//! CubeCL computes, hashes and drops a kernel's id on the device thread for
//! every launch. Rich identities (expression graphs, layouts, aggregate specs)
//! make that serial work expensive. Callers build the full id once, off the
//! device thread, and launch with an id whose info is the full id's index here.
//! Keys are exact: equal full ids share an index and distinct ids never do.
//! The map is process-wide, so executors sharing a compute client cannot
//! alias. It grows with the number of distinct kernels, like the compile cache.
use cubecl::prelude::KernelId;
use std::{
    collections::HashMap,
    sync::{LazyLock, Mutex, PoisonError},
};

static KEYS: LazyLock<Mutex<HashMap<KernelId, u64>>> = LazyLock::new(Default::default);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct InternedKernel(u64);

/// Exact compact id for `full`, keeping its kernel type, cube dim, address
/// type and execution mode.
pub(crate) fn intern<T: 'static>(full: KernelId) -> KernelId {
    let (cube_dim, address_type, mode) = (full.cube_dim, full.address_type, full.mode);
    let index = {
        let mut keys = KEYS.lock().unwrap_or_else(PoisonError::into_inner);
        let next = keys.len() as u64;
        *keys.entry(full).or_insert(next)
    };
    KernelId::new::<T>()
        .info(InternedKernel(index))
        .cube_dim(cube_dim)
        .address_type(address_type)
        .mode(mode)
}

#[cfg(test)]
mod tests {
    use super::intern;
    use cubecl::prelude::KernelId;

    struct A;
    struct B;

    #[test]
    fn interned_ids_are_exact_and_keep_kernel_type() {
        let full = |info: (u32, &'static str)| KernelId::new::<A>().info(info);
        let x = intern::<A>(full((1, "x")));
        assert_eq!(x, intern::<A>(full((1, "x"))));
        assert_ne!(x, intern::<A>(full((2, "x"))));
        assert_ne!(x, intern::<A>(full((1, "y"))));
        // Same full id under another kernel type is a different launch id.
        assert_ne!(x, intern::<B>(full((1, "x"))));
        assert_eq!(x.type_name(), KernelId::new::<A>().type_name());
    }
}
