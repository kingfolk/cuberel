use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::UnsafeCell,
    ptr::null_mut,
};

/// Memory from the operating system's allocator, without its long pauses on a
/// Mac and with less work for small blocks there. Programs that run queries on
/// one should use it:
///
/// ```
/// #[global_allocator]
/// static ALLOCATOR: cuberel::Allocator = cuberel::Allocator;
/// ```
///
/// When a block of 40 KiB or more has to grow and cannot do so where it is, the
/// allocator of macOS asks the kernel to map its pages at the new place, rather
/// than to copy the bytes. The threads of a process wait for each other there.
/// When several grow their buffers at the same time, as in a `GROUP BY` with
/// many groups, one call can take hundreds of milliseconds: a query of 80 ms
/// took between 80 ms and 4 s. This one copies the bytes, which takes no longer
/// when there is only one thread.
///
/// Planning a query takes many blocks of a few dozen bytes, most of them for a
/// moment. A thread keeps up to 1 MiB of the blocks of up to 1 KiB that it
/// frees, 16 KiB of each size, and uses them again: planning then takes a third
/// less time.
///
/// Elsewhere it is [`System`]. A program can have only one global allocator, so
/// this crate does not set it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Allocator;

/// Bytes from which blocks are copied here. The allocator of macOS copies
/// smaller ones itself.
const LARGE: usize = 32 << 10;

/// Whether a block of `old` bytes gets another place for `new`. One that loses
/// less than half stays where it is.
fn moves(old: usize, new: usize) -> bool {
    old.min(new) >= LARGE && (new > old || new <= old / 2)
}

/// Small blocks have a multiple of this many bytes, and are aligned to it.
const STEP: usize = 16;
/// How many sizes they have.
const SIZES: usize = 64;
/// Bytes of the blocks of one size that a thread keeps.
const KEPT: usize = 16 << 10;

/// The size of the block for `layout`, in steps, if it is a small one.
fn small(layout: Layout) -> Option<usize> {
    let steps = layout.size().div_ceil(STEP);
    let small = cfg!(target_vendor = "apple") && layout.align() <= STEP && steps <= SIZES;
    small.then_some(steps)
}

/// What [`System`] is asked for as a block of `steps`, which are 1 to [`SIZES`].
const fn block_of(steps: usize) -> Layout {
    match Layout::from_size_align(steps * STEP, STEP) {
        Ok(layout) => layout,
        Err(_) => panic!("a small block has a valid layout"),
    }
}

/// Free blocks of one size. Each starts with the address of the next.
#[derive(Clone, Copy)]
struct List {
    first: *mut u8,
    count: usize,
}

/// The free blocks of a thread by their steps, less one.
struct Free([List; SIZES]);

impl Free {
    /// A free block of `steps`, or null.
    fn take(&mut self, steps: usize) -> *mut u8 {
        let list = &mut self.0[steps - 1];
        let block = list.first;
        if !block.is_null() {
            // SAFETY: a block of the list is not in use, and `keep` wrote the
            // address of the next at its start.
            list.first = unsafe { block.cast::<*mut u8>().read() };
            list.count -= 1;
        }
        block
    }

    /// Keeps `block`, of `steps`, unless there are enough of them.
    ///
    /// # Safety
    /// It is one of [`System`] for [`block_of`] `steps`, and not in use.
    unsafe fn keep(&mut self, block: *mut u8, steps: usize) -> bool {
        let list = &mut self.0[steps - 1];
        let kept = (list.count + 1) * steps * STEP <= KEPT;
        if kept {
            // SAFETY: it has 16 bytes or more, is aligned to them, and nobody
            // else uses it.
            unsafe { block.cast::<*mut u8>().write(list.first) };
            list.first = block;
            list.count += 1;
        }
        kept
    }
}

impl Drop for Free {
    fn drop(&mut self) {
        for steps in 1..=SIZES {
            loop {
                let block = self.take(steps);
                if block.is_null() {
                    break;
                }
                // SAFETY: `keep` got it with this layout.
                unsafe { System.dealloc(block, block_of(steps)) };
            }
        }
    }
}

thread_local! {
    /// `std` promises that this takes no memory from the global allocator.
    static FREE: UnsafeCell<Free> = const {
        UnsafeCell::new(Free([List { first: null_mut(), count: 0 }; SIZES]))
    };
}

/// `f` of the free blocks of this thread, or nothing while it ends.
fn free<T>(f: impl FnOnce(&mut Free) -> T) -> Option<T> {
    // SAFETY: only `f` has them: they are of this thread, and neither `take`
    // nor `keep` gets here again.
    FREE.try_with(|free| f(unsafe { &mut *free.get() })).ok()
}

// SAFETY: every block is one of `System`: a small one with the layout
// `block_of` its steps, which its own layout tells, and any other with the
// layout that the caller knows. A block in a list is not in use.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(steps) = small(layout) else {
            // SAFETY: as the caller promises.
            return unsafe { System.alloc(layout) };
        };
        match free(|free| free.take(steps)) {
            Some(block) if !block.is_null() => block,
            // SAFETY: the caller promises that the size is not 0.
            _ => unsafe { System.alloc(block_of(steps)) },
        }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        let Some(steps) = small(layout) else {
            // SAFETY: as the caller promises.
            return unsafe { System.dealloc(block, layout) };
        };
        // SAFETY: a small block has the layout `block_of` its steps, and the
        // caller does not use it any more.
        unsafe {
            if free(|free| free.keep(block, steps)) != Some(true) {
                System.dealloc(block, block_of(steps));
            }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if small(layout).is_none() {
            // SAFETY: as the caller promises.
            return unsafe { System.alloc_zeroed(layout) };
        }
        // SAFETY: as the caller promises, and the block has as many bytes.
        unsafe {
            let block = self.alloc(layout);
            if !block.is_null() {
                block.write_bytes(0, layout.size());
            }
            block
        }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller promises that `size` fits the alignment.
        let new = unsafe { Layout::from_size_align_unchecked(size, layout.align()) };
        let copied = match (small(layout), small(new)) {
            (Some(old), Some(new)) if old == new => return block,
            (None, None) => cfg!(target_vendor = "apple") && moves(layout.size(), size),
            _ => true,
        };
        if !copied {
            // SAFETY: as the caller promises, and both are blocks of `System`
            // with the layout that the caller knows.
            return unsafe { System.realloc(block, layout, size) };
        }
        // SAFETY: the caller promises that `size` is not 0. Both blocks have
        // the bytes that are copied, and the new one is no part of the old one,
        // which is not used any more.
        unsafe {
            let to = self.alloc(new);
            if !to.is_null() {
                to.copy_from_nonoverlapping(block, layout.size().min(size));
                self.dealloc(block, layout);
            }
            to
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_keep_their_bytes() {
        for align in [1, 8, 64, 1 << 14] {
            let layout = |size| Layout::from_size_align(size, align).unwrap();
            let mut size = 100;
            // SAFETY: sizes are not 0, and every block is used with its layout.
            unsafe {
                let mut block = Allocator.alloc_zeroed(layout(size));
                assert!((0..size).all(|at| *block.add(at) == 0));
                (0..size).for_each(|at| *block.add(at) = (at % 251) as u8);
                for next in [
                    101,
                    112,
                    113,
                    20,
                    1024,
                    1025,
                    1000,
                    LARGE - 1,
                    LARGE,
                    LARGE + 1,
                    5 * LARGE,
                    40 * LARGE,
                    39 * LARGE,
                    18 * LARGE,
                    LARGE,
                    3 * LARGE,
                    LARGE / 2,
                    1,
                    LARGE,
                ] {
                    block = Allocator.realloc(block, layout(size), next);
                    assert!(!block.is_null() && block.addr().is_multiple_of(align));
                    let kept = size.min(next);
                    assert!((0..kept).all(|at| *block.add(at) == (at % 251) as u8));
                    (kept..next).for_each(|at| *block.add(at) = (at % 251) as u8);
                    size = next;
                }
                Allocator.dealloc(block, layout(size));
            }
        }
    }

    #[test]
    fn small_blocks_are_used_again() {
        let layout = Layout::from_size_align(40, 8).unwrap();
        // SAFETY: the size is not 0, every block is used with its layout, and
        // freed once.
        let used = |count: usize| unsafe {
            let blocks: Vec<_> = (0..count).map(|_| Allocator.alloc(layout)).collect();
            let mut places: Vec<_> = blocks.iter().map(|b| b.expose_provenance()).collect();
            for (i, &block) in blocks.iter().enumerate() {
                block.write_bytes(i as u8, 40);
            }
            for (i, &block) in blocks.iter().enumerate() {
                assert!((0..40).all(|at| *block.add(at) == i as u8));
            }
            let zeroed = Allocator.alloc_zeroed(layout);
            assert!((0..40).all(|at| *zeroed.add(at) == 0));
            Allocator.dealloc(zeroed, layout);
            // Another thread may free them, and ends with those it keeps.
            let addresses = places.clone();
            std::thread::scope(|scope| {
                let half = count / 2;
                scope.spawn(move || {
                    for &block in &addresses[..half] {
                        Allocator.dealloc(std::ptr::with_exposed_provenance_mut(block), layout);
                    }
                });
            });
            for &block in &blocks[count / 2..] {
                Allocator.dealloc(block, layout);
            }
            places.sort_unstable();
            places.dedup();
            assert_eq!(places.len(), count, "a block was given out twice");
        };
        // Fewer than a thread keeps, and more.
        for count in [10, 200, 2000, 200] {
            used(count);
        }
        if cfg!(target_vendor = "apple") {
            let kept = free(|free| free.0.map(|list| list.count));
            assert!(
                kept.unwrap()
                    .iter()
                    .zip(1..)
                    .all(|(&n, steps)| n * steps * STEP <= KEPT)
            );
            assert!(kept.unwrap()[2] > 0);
        }
    }
}
