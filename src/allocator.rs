use std::alloc::{GlobalAlloc, Layout, System};

/// Memory from the operating system's allocator, without its long pauses on a
/// Mac. Programs that run large queries there should use it:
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

// SAFETY: every block is one of `System`, with the layout that the caller knows.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as the caller promises.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        // SAFETY: as the caller promises.
        unsafe { System.dealloc(block, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as the caller promises.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if !cfg!(target_vendor = "apple") || !moves(layout.size(), size) {
            // SAFETY: as the caller promises.
            return unsafe { System.realloc(block, layout, size) };
        }
        // SAFETY: the caller promises that `size` is not 0 and fits the
        // alignment. Both blocks have the bytes that are copied, and the new
        // one is no part of the old one, which is not used any more.
        unsafe {
            let new = System.alloc(Layout::from_size_align_unchecked(size, layout.align()));
            if !new.is_null() {
                new.copy_from_nonoverlapping(block, layout.size().min(size));
                System.dealloc(block, layout);
            }
            new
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
}
