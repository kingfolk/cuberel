//! The least and the greatest string of each group.
//!
//! A state holds the first bytes of its string as a number, which decides most
//! comparisons, and the string's Arrow view. While a block is open, the views
//! point into the batches that were read; the strings that are left are copied
//! once, when the block is scattered.
use super::keys::{Arena, bytes, long};
use arrow_array::{ArrayRef, StringViewArray};
use arrow_buffer::{Buffer, NullBuffer};
use std::{ops::Deref, sync::Arc};

/// Bytes [`Text::order`] holds.
const HEAD: usize = 16;

#[derive(Clone, Copy, Debug)]
pub(super) struct Text {
    /// The first bytes, zeros after a shorter string. Numbers that differ are in
    /// the order of their strings.
    order: u128,
    view: u128,
}

/// The view of no string: its padding is not zero.
const NONE: u128 = u128::MAX << 32;

impl Text {
    /// What every string comes before, or after when looking for the greatest.
    pub(super) fn none(greatest: bool) -> Self {
        Self {
            // No UTF-8 has these bytes.
            order: if greatest { 0 } else { u128::MAX },
            view: NONE,
        }
    }

    #[inline]
    fn new<B: Deref<Target = [u8]>>(view: u128, buffers: &[B]) -> Self {
        let order = if long(view as u64) {
            let text = bytes(buffers, view as u64, (view >> 64) as u64);
            match text.first_chunk::<HEAD>() {
                Some(head) => u128::from_be_bytes(*head),
                None => {
                    let mut head = [0; HEAD];
                    head[..text.len()].copy_from_slice(text);
                    u128::from_be_bytes(head)
                }
            }
        } else {
            view.swap_bytes() << 32
        };
        Self { order, view }
    }

    fn len(&self) -> usize {
        self.view as u32 as usize
    }

    /// Once the buffers it points into come after `base` others.
    #[inline]
    fn rebase(mut self, base: u32) -> Self {
        if long(self.view as u64) {
            self.view += u128::from(base) << 64;
        }
        self
    }

    /// Move the bytes of a long string to `arena`.
    fn keep<B: Deref<Target = [u8]>>(&mut self, from: &[B], arena: &mut Arena) {
        let head = self.view as u64;
        if long(head) {
            let at = arena.add(bytes(from, head, (self.view >> 64) as u64));
            self.view = u128::from(at) << 64 | u128::from(head);
        }
    }

    /// Whether to take it for `best`; both point into `buffers`.
    #[inline]
    fn beats<const GREATEST: bool, B: Deref<Target = [u8]>>(
        &self,
        best: &Self,
        buffers: &[B],
    ) -> bool {
        if self.order != best.order {
            return (self.order > best.order) == GREATEST;
        }
        self.beats_long::<GREATEST, B>(best, buffers)
    }

    /// The same when the first bytes do not tell.
    #[inline(never)]
    fn beats_long<const GREATEST: bool, B: Deref<Target = [u8]>>(
        &self,
        best: &Self,
        buffers: &[B],
    ) -> bool {
        if best.view == NONE || self.view == NONE {
            return self.view != NONE;
        }
        let (a, b) = (self.len(), best.len());
        // The shorter one is then the beginning of the other.
        let order = if a.min(b) <= HEAD {
            a.cmp(&b)
        } else {
            let rest = |t: &Self| &bytes(buffers, t.view as u64, (t.view >> 64) as u64)[HEAD..];
            rest(self).cmp(rest(best))
        };
        if GREATEST {
            order.is_gt()
        } else {
            order.is_lt()
        }
    }
}

/// The strings an open block may point to.
#[derive(Default)]
pub(super) struct Pinned {
    buffers: Vec<Buffer>,
    /// The last array of each aggregate and where its buffers start.
    last: Vec<Option<(StringViewArray, u32)>>,
}

impl Pinned {
    /// Keep the buffers of `array`, an argument of `aggregate`; returns how
    /// many come before them.
    fn add(&mut self, aggregate: usize, array: &StringViewArray) -> u32 {
        if self.last.len() <= aggregate {
            self.last.resize(aggregate + 1, None);
        }
        // Batches of one cached column share the list.
        let buffers = array.data_buffers();
        if let Some((last, base)) = &self.last[aggregate]
            && std::ptr::eq(last.data_buffers(), buffers)
        {
            return *base;
        }
        let base = self.buffers.len() as u32;
        self.buffers.extend_from_slice(buffers);
        self.last[aggregate] = Some((array.clone(), base));
        base
    }

    pub(super) fn clear(&mut self) {
        self.buffers.clear();
        self.last.clear();
    }

    /// Add the rows of `array`, one per entry of `groups`, to `states`.
    pub(super) fn update(
        &mut self,
        aggregate: usize,
        greatest: bool,
        states: &mut [Text],
        groups: &[u32],
        array: &StringViewArray,
        nulls: Option<&NullBuffer>,
    ) {
        let base = self.add(aggregate, array);
        match greatest {
            true => update::<true>(states, groups, array, nulls, base, &self.buffers),
            false => update::<false>(states, groups, array, nulls, base, &self.buffers),
        }
    }

    /// Copy what `states` point to into `arena`.
    pub(super) fn keep(&self, states: &mut [Text], arena: &mut Arena) {
        for state in states {
            state.keep(&self.buffers, arena);
        }
    }
}

fn update<const GREATEST: bool>(
    states: &mut [Text],
    groups: &[u32],
    array: &StringViewArray,
    nulls: Option<&NullBuffer>,
    base: u32,
    buffers: &[Buffer],
) {
    let own = &buffers[base as usize..];
    let rows = groups.iter().zip(array.views().iter());
    let mut add = |(&group, &view): (&u32, &u128)| {
        let best = &mut states[group as usize];
        // Without a look at the bytes of a long string.
        let head = (view as u64 >> 32) as u32;
        let (head, least) = (head.swap_bytes(), (best.order >> 96) as u32);
        if head != least && (head > least) != GREATEST {
            return;
        }
        let text = Text::new(view, own).rebase(base);
        if text.beats::<GREATEST, _>(best, buffers) {
            *best = text;
        }
    };
    match nulls {
        None => rows.for_each(add),
        Some(nulls) => {
            let rows = rows.zip(nulls).filter(|(_, valid)| *valid);
            rows.for_each(|(row, _)| add(row));
        }
    }
}

/// Partial states of groups, each with how many buffers come before its own,
/// as the states of `total` groups over `buffers`.
pub(super) fn merge<'a, B: Deref<Target = [u8]>>(
    greatest: bool,
    parts: impl Iterator<Item = (&'a [Text], &'a [u32], u32)>,
    total: usize,
    buffers: &[B],
) -> Vec<Text> {
    let mut merged = vec![Text::none(greatest); total];
    for (states, groups, base) in parts {
        let rows = groups.iter().zip(states);
        match greatest {
            true => {
                rows.for_each(|(&g, s)| take::<true, B>(&mut merged[g as usize], s, base, buffers))
            }
            false => {
                rows.for_each(|(&g, s)| {
                    take::<false, B>(&mut merged[g as usize], s, base, buffers)
                });
            }
        }
    }
    merged
}

#[inline]
fn take<const GREATEST: bool, B: Deref<Target = [u8]>>(
    best: &mut Text,
    state: &Text,
    base: u32,
    buffers: &[B],
) {
    let state = state.rebase(base);
    if state.beats::<GREATEST, B>(best, buffers) {
        *best = state;
    }
}

/// Copy the long strings of `states` from one arena to another.
pub(super) fn relocate(states: &mut [Text], from: &Arena, to: &mut Arena) {
    for state in states {
        state.keep(from.chunks(), to);
    }
}

/// `states` over `buffers` as an array: NULL for a group without a string.
pub(super) fn array(states: &[Text], buffers: &Arc<[Buffer]>) -> ArrayRef {
    let nulls: NullBuffer = states.iter().map(|s| s.view != NONE).collect();
    let nulls = Some(nulls).filter(|n| n.null_count() > 0);
    let view = |s: &Text| if s.view == NONE { 0 } else { s.view };
    let views: Vec<u128> = states.iter().map(view).collect();
    let buffers = match views.iter().any(|&v| long(v as u64)) {
        true => buffers.clone(),
        false => Arc::from([]),
    };
    // SAFETY: every view is of a valid string array's value, unchanged when it
    // is short. The bytes of a long one were copied whole to where it points
    // now.
    Arc::new(unsafe { StringViewArray::new_unchecked(views.into(), buffers, nulls) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Array, cast::AsArray};

    #[test]
    fn strings_are_in_the_order_of_their_bytes() {
        let texts = [
            "",
            "\0",
            "\0\0",
            "a",
            "a\0",
            "ab",
            "abcdefghijkl",
            "abcdefghijkl\0",
            "abcdefghijklm",
            "abcdefghijklmno",
            "abcdefghijklmno\0",
            "abcdefghijklmno\0\0",
            "abcdefghijklmnop",
            "abcdefghijklmnop\0",
            "abcdefghijklmnopq",
            "abcdefghijklmnopqa",
            "abcdefghijklmnopz",
            "abd",
            "é",
            "\u{10FFFF}\u{10FFFF}\u{10FFFF}\u{10FFFF}",
            "\u{10FFFF}\u{10FFFF}\u{10FFFF}\u{10FFFF}\u{10FFFF}",
        ];
        assert!(texts.is_sorted());
        for greatest in [false, true] {
            for (i, a) in texts.iter().enumerate() {
                for (j, b) in texts.iter().enumerate() {
                    let array = StringViewArray::from(vec![Some(*a), None, Some(*b)]);
                    let mut pinned = Pinned::default();
                    let mut states = vec![Text::none(greatest); 2];
                    let nulls = array.nulls().cloned();
                    pinned.update(0, greatest, &mut states, &[0; 3], &array, nulls.as_ref());
                    let mut arena = Arena::default();
                    pinned.keep(&mut states, &mut arena);
                    // The strings of a second part come after those of another.
                    let parts = [(&states[1..], &[0u32][..], 0), (&states[..], &[0, 1], 1)];
                    let mut buffers = vec![Buffer::from(b"0123456789abcdefgh".to_vec())];
                    buffers.extend(arena.into_buffers());
                    let merged = merge(greatest, parts.into_iter(), 2, &buffers);
                    let result = super::array(&merged, &buffers.into());
                    let result = result.as_string_view();
                    let best = if greatest { i.max(j) } else { i.min(j) };
                    assert_eq!(result.value(0), texts[best], "{a:?} {b:?}");
                    assert!(result.is_null(1));
                }
            }
        }
    }
}
