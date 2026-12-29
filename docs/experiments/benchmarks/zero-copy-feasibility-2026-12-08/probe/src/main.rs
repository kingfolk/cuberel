//! Feasibility probes for wrapping host memory as an MTLBuffer with
//! newBufferWithBytesNoCopy on Apple Silicon.
use arrow_array::{Array, Int32Array};
use arrow_buffer::{Buffer, MutableBuffer};
use block2::RcBlock;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;
type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

const PAGE: usize = 16384;

fn wrap(dev: &Dev, ptr: *const u8, len: usize, on_free: Option<Arc<AtomicUsize>>) -> Option<Buf> {
    let block = RcBlock::new(move |_p: NonNull<c_void>, _l: usize| {
        if let Some(c) = &on_free {
            c.fetch_add(1, Ordering::SeqCst);
        }
    });
    unsafe {
        dev.newBufferWithBytesNoCopy_length_options_deallocator(
            NonNull::new(ptr as *mut c_void).unwrap(),
            len,
            MTLResourceOptions::StorageModeShared,
            Some(&block),
        )
    }
}

fn shared(dev: &Dev, len: usize) -> Buf {
    dev.newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
        .unwrap()
}

/// GPU blit `len` bytes from `src+off` into `dst`, commit and wait. Returns
/// Err on a command buffer error.
fn blit(q: &Queue, src: &Buf, off: usize, dst: &Buf, len: usize) -> Result<(), String> {
    autoreleasepool(|_| {
        let cb = q.commandBuffer().unwrap();
        let enc = cb.blitCommandEncoder().unwrap();
        unsafe {
            enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(src, off, dst, 0, len)
        };
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        match cb.error() {
            Some(e) => Err(format!("{e:?}")),
            None => Ok(()),
        }
    })
}

fn contents(b: &Buf) -> *mut u8 {
    b.contents().as_ptr() as *mut u8
}

fn mmap(len: usize) -> *mut u8 {
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        );
        assert_ne!(p, libc::MAP_FAILED);
        p as *mut u8
    }
}

fn fill(p: *mut u8, len: usize, seed: u8) {
    for i in 0..len {
        unsafe { *p.add(i) = (i as u8).wrapping_mul(31).wrapping_add(seed) };
    }
}

/// Wrap [ptr, ptr+len) and verify a GPU blit of exactly that range.
fn probe(dev: &Dev, q: &Queue, label: &str, base: *const u8, wrap_len: usize, off: usize, len: usize) {
    let src = unsafe { std::slice::from_raw_parts(base.add(off), len) };
    match wrap(dev, base, wrap_len, None) {
        None => println!("  {label:<48} wrap -> nil"),
        Some(b) => {
            let dst = shared(dev, len.max(1));
            let r = blit(q, &b, off, &dst, len);
            let ok = r.is_ok()
                && unsafe { std::slice::from_raw_parts(contents(&dst), len) } == src;
            println!(
                "  {label:<48} wrap ok (MTLBuffer.length={}), GPU read {}",
                b.length(),
                match r {
                    Ok(()) if ok => "matches".to_string(),
                    Ok(()) => "MISMATCH".to_string(),
                    Err(e) => format!("error {e}"),
                }
            );
        }
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn us(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e6
}

fn main() {
    let dev: Dev = MTLCreateSystemDefaultDevice().expect("device");
    let q: Queue = dev.newCommandQueue().unwrap();
    println!("device: {}  hasUnifiedMemory={}", dev.name(), dev.hasUnifiedMemory());

    // ---------------------------------------------------------------- A
    println!("\n[A] host allocation alignment (fraction of 40 allocations whose ptr % 16384 == 0)");
    for &size in &[4 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20, 32 << 20] {
        let mut mb = 0;
        let mut vec = 0;
        let mut keep_mb = Vec::new();
        let mut keep_v = Vec::new();
        for _ in 0..40 {
            let b: Buffer = MutableBuffer::from_len_zeroed(size).into();
            if b.as_ptr() as usize % PAGE == 0 {
                mb += 1;
            }
            keep_mb.push(b);
            let a = Int32Array::from(vec![1i32; size / 4]);
            if a.values().inner().as_ptr() as usize % PAGE == 0 {
                vec += 1;
            }
            keep_v.push(a);
        }
        println!(
            "  {:>6} KiB  MutableBuffer {:>2}/40   Int32Array::from(Vec) {:>2}/40",
            size >> 10,
            mb,
            vec
        );
    }

    // ---------------------------------------------------------------- B
    println!("\n[B] newBufferWithBytesNoCopy constraints");
    let region = mmap(64 * PAGE);
    fill(region, 64 * PAGE, 7);
    probe(&dev, &q, "page ptr, len = 4 pages", region, 4 * PAGE, 0, 4 * PAGE);
    probe(&dev, &q, "page ptr, len = 4 pages - 100", region, 4 * PAGE - 100, 0, 4 * PAGE - 100);
    probe(&dev, &q, "page ptr, len = 12 bytes", region, 12, 0, 12);
    probe(&dev, &q, "ptr = page + 64, len = 1 page", unsafe { region.add(64) }, PAGE, 0, PAGE);
    probe(&dev, &q, "ptr = page + 12 (3-row i32 slice), len 1 page", unsafe { region.add(12) }, PAGE, 0, PAGE);

    // Round a malloc'd Arrow buffer out to its enclosing pages.
    for &size in &[64 << 10, 1 << 20, 4 << 20] {
        let b: Buffer = {
            let mut m = MutableBuffer::from_len_zeroed(size);
            fill(m.as_mut_ptr(), size, 3);
            m.into()
        };
        let p = b.as_ptr() as usize;
        let base = p & !(PAGE - 1);
        let end = (p + size + PAGE - 1) & !(PAGE - 1);
        probe(
            &dev,
            &q,
            &format!("Arrow {} KiB rounded to pages (off {})", size >> 10, p - base),
            base as *const u8,
            end - base,
            p - base,
            size,
        );
        // And the 3-row offset slice that the F6 fixture produces.
        let s = b.slice(12);
        let sp = s.as_ptr() as usize;
        probe(
            &dev,
            &q,
            &format!("Arrow {} KiB slice(12) rounded (off {})", size >> 10, sp - base),
            base as *const u8,
            end - base,
            sp - base,
            size - 12,
        );
    }

    // Lifetime: does the deallocator wait for in-flight GPU work?
    println!("\n[C] deallocator timing");
    {
        let freed = Arc::new(AtomicUsize::new(0));
        let len = 32 << 20;
        let mem = mmap(len);
        fill(mem, len, 1);
        let dst = shared(&dev, len);
        let cb = autoreleasepool(|_| {
            let b = wrap(&dev, mem, len, Some(freed.clone())).unwrap();
            let cb = q.commandBuffer().unwrap();
            let enc = cb.blitCommandEncoder().unwrap();
            unsafe { enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&b, 0, &dst, 0, len) };
            enc.endEncoding();
            cb.commit();
            drop(b);
            cb
        });
        println!("  after dropping our MTLBuffer, GPU in flight: freed={}", freed.load(Ordering::SeqCst));
        cb.waitUntilCompleted();
        println!("  after waitUntilCompleted, command buffer still held: freed={}", freed.load(Ordering::SeqCst));
        drop(cb);
        // Completed command buffers release their resources asynchronously.
        for _ in 0..100 {
            if freed.load(Ordering::SeqCst) != 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        println!("  after dropping the command buffer:               freed={}", freed.load(Ordering::SeqCst));
    }

    // ---------------------------------------------------------------- E
    println!("\n[E] re-wrapping the same pages, and GPU full-read bandwidth, median µs");
    println!("  {:>8} | {:>9} {:>9} {:>9} | {:>11} {:>11}", "size", "1st wrap", "2nd wrap", "3rd wrap", "readPooled", "readWrapped");
    for &size in &[1usize << 20, 8 << 20, 32 << 20] {
        let iters = 15;
        let (mut w1, mut w2, mut w3, mut rp, mut rw) = (vec![], vec![], vec![], vec![], vec![]);
        let pool = shared(&dev, size);
        unsafe { std::ptr::write_bytes(contents(&pool), 1, size) };
        let sink = shared(&dev, size);
        for i in 0..iters {
            let mem = mmap(size);
            fill(mem, size, i as u8);
            for out in [&mut w1, &mut w2, &mut w3] {
                let t = Instant::now();
                let b = wrap(&dev, mem, size, None).unwrap();
                blit(&q, &b, size - 4, &tiny_e(&dev), 4).unwrap();
                out.push(us(t));
                drop(b);
            }
            let b = wrap(&dev, mem, size, None).unwrap();
            blit(&q, &b, 0, &sink, size).unwrap();
            let t = Instant::now();
            blit(&q, &b, 0, &sink, size).unwrap();
            rw.push(us(t));
            let t = Instant::now();
            blit(&q, &pool, 0, &sink, size).unwrap();
            rp.push(us(t));
            drop(b);
            unsafe { libc::munmap(mem as *mut _, size) };
        }
        println!("  {:>5} KiB | {:>9.1} {:>9.1} {:>9.1} | {:>11.1} {:>11.1}", size >> 10, median(w1), median(w2), median(w3), median(rp), median(rw));
    }

    // ---------------------------------------------------------------- D
    println!("\n[D] cost per batch, median µs (fresh producer memory each iteration)");
    println!(
        "  {:>8} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>11} | {:>9}",
        "size", "memcpy", "+touch", "wrap", "+touch", "wrapCache", "+touch", "fullBlit"
    );
    let tiny = shared(&dev, 16);
    for &size in &[64 << 10, 256 << 10, 1 << 20, 4 << 20, 8 << 20, 32 << 20] {
        let iters = if size >= 8 << 20 { 25 } else { 60 };
        let pool = shared(&dev, size);
        // Warm the pooled destination so its pages are resident.
        unsafe { std::ptr::write_bytes(contents(&pool), 0, size) };
        let mut copy = Vec::new();
        let mut copy_touch = Vec::new();
        let mut nc = Vec::new();
        let mut nc_touch = Vec::new();
        let mut full_pool = Vec::new();
        for i in 0..iters {
            // Producer memory: fresh pages, filled by the "producer" (not timed).
            let mem = mmap(size);
            fill(mem, size, i as u8);

            let t = Instant::now();
            unsafe { std::ptr::copy_nonoverlapping(mem, contents(&pool), size) };
            copy.push(us(t));
            let t = Instant::now();
            unsafe { std::ptr::copy_nonoverlapping(mem, contents(&pool), size) };
            blit(&q, &pool, 0, &tiny, 4).unwrap();
            copy_touch.push(us(t));

            let t = Instant::now();
            let b = wrap(&dev, mem, size, None).unwrap();
            nc.push(us(t));
            drop(b);
            let t = Instant::now();
            let b = wrap(&dev, mem, size, None).unwrap();
            blit(&q, &b, size - 4, &tiny, 4).unwrap();
            nc_touch.push(us(t));
            drop(b);

            let t = Instant::now();
            let dst = &pool;
            blit(&q, &tiny, 0, dst, 4).unwrap();
            full_pool.push(us(t));
            unsafe { libc::munmap(mem as *mut _, size) };
        }
        // Cached wrap: same producer memory every query (MemTable warm runs).
        let mem = mmap(size);
        fill(mem, size, 9);
        let cached = wrap(&dev, mem, size, None).unwrap();
        blit(&q, &cached, 0, &tiny, 4).unwrap();
        let mut cache_touch = Vec::new();
        for _ in 0..iters {
            let t = Instant::now();
            blit(&q, &cached, size - 4, &tiny, 4).unwrap();
            cache_touch.push(us(t));
        }
        println!(
            "  {:>5} KiB | {:>9.1} {:>9.1} | {:>9.1} {:>9.1} | {:>9} {:>11.1} | {:>9.1}",
            size >> 10,
            median(copy),
            median(copy_touch),
            median(nc),
            median(nc_touch),
            "-",
            median(cache_touch),
            median(full_pool),
        );
    }
    println!("  memcpy     = copy fresh producer pages into a resident pooled MTLBuffer (today's write_pitched)");
    println!("  +touch     = the same, then a 4-byte GPU blit + wait reading that buffer");
    println!("  wrap       = newBufferWithBytesNoCopy over the fresh producer pages, then release");
    println!("  +touch     = wrap, 4-byte GPU blit from its last page + wait, release");
    println!("  wrapCache  +touch = an already wrapped buffer reused, 4-byte blit + wait");
    println!("  fullBlit   = empty-ish GPU round trip baseline (4-byte blit + wait)");
}

fn tiny_e(dev: &Dev) -> Buf { shared(dev, 16) }
