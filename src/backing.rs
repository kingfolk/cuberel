//! Per-snapshot ownership metadata. Never stores a handle or pins device memory.
use cubecl::server::Handle;
use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct BatchSource {
    pub(crate) input_bytes: u64,
    // A shared upload owns its entire requested backing while any plane lives.
    // Separate inputs keep the historical logical per-plane charge instead.
    backing: Option<usize>,
}
impl BatchSource {
    pub(crate) fn new(input_bytes: u64, backing: Option<usize>) -> Self {
        Self {
            input_bytes,
            backing,
        }
    }
    pub(crate) fn allocations(
        &self,
        handles: impl IntoIterator<Item = Handle>,
    ) -> HashMap<usize, u64> {
        // Per allocation: the largest live view, and the whole backing once two
        // distinct views share it (grouped aggregate state owns its padding).
        let mut seen: HashMap<usize, (u64, u64, (u64, u64), bool)> = HashMap::new();
        for handle in handles {
            let id = handle.memory.clone().binding().id().value;
            let (_, start, end) = view_key(&handle);
            let bytes = if self.backing == Some(id) {
                self.input_bytes
            } else {
                handle.size_in_used()
            };
            let backing = handle.size();
            seen.entry(id)
                .and_modify(|(max, _, view, shared)| {
                    *max = (*max).max(bytes);
                    *shared |= *view != (start, end);
                })
                .or_insert((bytes, backing, (start, end), false));
        }
        seen.into_iter()
            .map(|(id, (max, backing, _, shared))| {
                let grouped = shared && self.backing != Some(id);
                (id, if grouped { backing.max(max) } else { max })
            })
            .collect()
    }
}

// Dataflow retirement is range-specific, whereas output alias rejection remains
// allocation-wide. Never retire a sibling just because its allocation is shared.
pub(crate) fn view_key(handle: &Handle) -> (usize, u64, u64) {
    let (id, start, end) = handle.clone().binding().claim_key();
    (id.value, start, end)
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
#[path = "backing/tests.rs"]
mod tests;
