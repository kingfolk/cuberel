//! Process-wide interning of full kernel identities into small exact keys.
//!
//! CubeCL computes, hashes and drops a kernel's id on the device thread for
//! every launch. Rich identities (expression graphs, layouts, aggregate specs)
//! make that serial work expensive. Callers build the full id once, off the
//! device thread, and launch with an id whose info is the full id's index here.
//! Keys are exact: equal full ids share an index and distinct ids never do.
//! The map is process-wide, so executors sharing a compute client cannot
//! alias. It grows with the number of distinct kernels, like the compile cache.
use cubecl::prelude::{KernelId, KernelSettings};
use std::{
    collections::HashMap,
    sync::{LazyLock, Mutex, PoisonError},
};

static KEYS: LazyLock<Mutex<HashMap<KernelId, u64>>> = LazyLock::new(Default::default);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct InternedKernel(u64);

/// Exact compact id for `full`, keeping its kernel type and every compile
/// setting it carries: cube dim, address type, execution mode, debug info,
/// float contraction and narrow bindings.
pub(crate) fn intern<T: 'static>(full: KernelId) -> KernelId {
    let compact = KernelId::new::<T>()
        .with_cube_dim(full.cube_dim())
        .with_address_type(full.address_type())
        .with_mode(full.mode())
        .with_debug_info(full.debug_info())
        .with_float_contraction(full.float_contraction())
        .with_narrow_bindings(full.narrow_bindings());
    let index = {
        let mut keys = KEYS.lock().unwrap_or_else(PoisonError::into_inner);
        let next = keys.len() as u64;
        *keys.entry(full).or_insert(next)
    };
    compact.with_info(InternedKernel(index))
}

/// Builds a kernel id from the settings the kernel compiles with.
pub(crate) trait WithSettings {
    /// The same id with every setting of `settings` that changes the compiled
    /// kernel, as CubeCL's generated kernels set them.
    fn with_settings(self, settings: &KernelSettings) -> KernelId;
}

impl WithSettings for KernelId {
    fn with_settings(self, settings: &KernelSettings) -> KernelId {
        self.with_cube_dim(settings.cube_dim)
            .with_address_type(settings.address_type)
            .with_mode(settings.execution_mode)
            .with_debug_info(settings.debug_info)
            .with_float_contraction(settings.float_contraction)
            .with_narrow_bindings(settings.narrow_bindings)
    }
}

#[cfg(test)]
mod tests {
    use super::intern;
    use cubecl::prelude::KernelId;

    struct A;
    struct B;

    #[test]
    fn interned_ids_are_exact_and_keep_kernel_type() {
        let full = |info: (u32, &'static str)| KernelId::new::<A>().with_info(info);
        let x = intern::<A>(full((1, "x")));
        assert_eq!(x, intern::<A>(full((1, "x"))));
        assert_ne!(x, intern::<A>(full((2, "x"))));
        assert_ne!(x, intern::<A>(full((1, "y"))));
        // Same full id under another kernel type is a different launch id.
        assert_ne!(x, intern::<B>(full((1, "x"))));
        assert_eq!(x.type_name(), KernelId::new::<A>().type_name());
    }
}
