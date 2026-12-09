//! Input-only validity representation. Bitmap bits are normalized independently
//! from value slice offsets; all device words use native-endian U32 storage.
use crate::{Batch, ColumnData, ExecutionError, Executor, abi::InputValidity};
use cubecl::bytes::Bytes;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InputValidityMode {
    /// Preserve dense U32 validity planes, including all-valid inputs.
    #[default]
    Dense,
    /// Pack nullable input bits and omit validity planes for all-valid columns.
    Compact,
}
impl Executor {
    pub fn with_input_validity_mode(mut self, mode: InputValidityMode) -> Self {
        self.input_validity = mode;
        self
    }
    pub fn input_validity_mode(&self) -> InputValidityMode {
        self.input_validity
    }
    pub(crate) fn input_kind(
        &self,
        batch: &Batch<'_>,
        name: &str,
        data: ColumnData<'_>,
    ) -> InputValidity {
        if self.input_validity == InputValidityMode::Dense {
            InputValidity::Dense
        } else if batch.validity(name, data).has_null() {
            InputValidity::Bitmap
        } else {
            InputValidity::AllValid
        }
    }
    pub(crate) fn input_bytes_batch(&self, batch: &Batch<'_>) -> Result<u64, ExecutionError> {
        if self.input_validity == InputValidityMode::Dense {
            return self.input_bytes(batch.row_count() as u64, &batch.value_widths());
        }
        let mut bytes = 0;
        for (name, data) in batch.columns() {
            let sizes = [
                crate::budget::mul(
                    batch.row_count() as u64,
                    data.data_type().size_bytes(),
                    "compact input values",
                )?,
                if self.input_kind(batch, name, data) == InputValidity::Bitmap {
                    (batch.row_count() as u64).div_ceil(32) * 4
                } else {
                    0
                },
            ];
            for size in sizes {
                if size == 0 {
                    continue;
                }
                let charged = if self.input_upload == crate::InputUploadMode::Batched {
                    if !matches!(self.client.name(), "cpu" | "metal") {
                        return Err(ExecutionError::UnsupportedDevice {
                            reason: "batched input layout is verified only on native CPU/Metal",
                        });
                    }
                    let alignment = self.client.properties().memory.alignment;
                    if !alignment.is_power_of_two() || alignment > isize::MAX as u64 {
                        return Err(ExecutionError::UnsupportedDevice {
                            reason: "invalid input backing alignment",
                        });
                    }
                    size.checked_next_multiple_of(alignment).ok_or(
                        crate::BudgetError::Overflow {
                            component: "compact input alignment",
                        },
                    )?
                } else {
                    size
                };
                bytes = crate::budget::add(bytes, charged, "compact input backing")?;
            }
        }
        if self.input_upload == crate::InputUploadMode::Batched {
            let max = self
                .client
                .properties()
                .memory
                .max_page_size
                .min(isize::MAX as u64)
                .min(u64::from(u32::MAX));
            if bytes > max {
                return Err(ExecutionError::InputBackingTooLarge {
                    required: bytes,
                    max,
                });
            }
        }
        Ok(bytes)
    }
}

/// Private checked borrowed bitmap, originating from Arrow's validated NullBuffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BitmapView<'a> {
    bytes: &'a [u8],
    offset: usize,
    rows: usize,
}
impl<'a> BitmapView<'a> {
    #[cfg(any(feature = "arrow", test))]
    pub(crate) fn new(bytes: &'a [u8], offset: usize, rows: usize) -> Result<Self, crate::Error> {
        if offset
            .checked_add(rows)
            .is_none_or(|end| end.div_ceil(8) > bytes.len())
        {
            return Err(crate::Error::InvalidValidityBitmap {
                offset,
                rows,
                bytes: bytes.len(),
            });
        }
        Ok(Self {
            bytes,
            offset,
            rows,
        })
    }
    pub(crate) fn word(self, start: usize, count: usize) -> u32 {
        debug_assert!(count <= 32 && start + count <= self.rows);
        let bit = self.offset + start;
        let byte = bit / 8;
        let shift = bit % 8;
        if count == 32 {
            // A full logical word guarantees these four bytes, and guarantees
            // the fifth byte exactly when the source starts between bits.
            let low = u32::from_le_bytes(self.bytes[byte..byte + 4].try_into().unwrap());
            return if shift == 0 {
                low
            } else {
                (low >> shift) | (u32::from(self.bytes[byte + 4]) << (32 - shift))
            };
        }
        let end = (bit + count).div_ceil(8);
        let mut bits = 0u64;
        for (i, b) in self.bytes[byte..end].iter().enumerate() {
            bits |= u64::from(*b) << (i * 8);
        }
        let mask = if count == 32 {
            u32::MAX
        } else {
            (1u32 << count) - 1
        };
        ((bits >> shift) as u32) & mask
    }
    pub(crate) fn has_null(self) -> bool {
        (0..self.rows).step_by(32).any(|i| {
            let n = (self.rows - i).min(32);
            let all = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
            self.word(i, n) != all
        })
    }
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum HostValidity<'a> {
    AllValid,
    Dense(&'a [u32]),
    Bitmap(BitmapView<'a>),
}
impl HostValidity<'_> {
    pub(crate) fn has_null(self) -> bool {
        match self {
            Self::AllValid => false,
            Self::Dense(v) => v.contains(&0),
            Self::Bitmap(v) => v.has_null(),
        }
    }
    pub(crate) fn encode(self, rows: usize, kind: InputValidity) -> Option<Bytes> {
        if kind == InputValidity::AllValid {
            return None;
        }
        if kind == InputValidity::Dense {
            return Some(match self {
                Self::AllValid => crate::input_bytes::validity(None, rows),
                Self::Dense(v) => crate::input_bytes::validity(Some(v), rows),
                Self::Bitmap(v) => {
                    let mut b = crate::input_bytes::capacity(rows * 4);
                    for i in 0..rows {
                        b.extend_from_byte_slice(&v.word(i, 1).to_ne_bytes());
                    }
                    b
                }
            });
        }
        let mut b = crate::input_bytes::capacity(rows.div_ceil(32) * 4);
        // Arrow bitmaps are little-bit-endian. Whole byte-aligned words already
        // have the native U32 ABI on little-endian hosts; copy only full words.
        // The masked tail is always encoded separately, never borrowed or padded
        // with bytes beyond the validated logical view.
        if let Self::Bitmap(view) = self
            && cfg!(target_endian = "little")
            && view.offset.is_multiple_of(8)
        {
            let bytes = rows / 32 * 4;
            let start = view.offset / 8;
            b.extend_from_byte_slice(&view.bytes[start..start + bytes]);
            if !rows.is_multiple_of(32) {
                b.extend_from_byte_slice(&view.word(rows / 32 * 32, rows % 32).to_ne_bytes());
            }
            return Some(b);
        }
        // Keep scratch bounded independently of input size and amortize Bytes
        // extension over 256 words for shifted bitmaps and dense flag packing.
        let mut block = [0u8; 1024];
        let mut used = 0;
        let mut first = 0;
        // Shifted bitmaps on little-endian hosts: a full logical word is the
        // eight source bytes at its first bit shifted right, as `word` computes
        // it. Load them as one u64 while all eight lie inside the source; the
        // remaining full words and the masked tail go through `word` below.
        if let Self::Bitmap(view) = self
            && cfg!(target_endian = "little")
        {
            let shift = view.offset % 8;
            let base = view.offset / 8;
            let full = rows / 32;
            // Word `w` reads bytes `base + 4w .. base + 4w + 8`.
            let fast = full.min((view.bytes.len().saturating_sub(base + 4)) / 4);
            for chunk in (0..fast).step_by(block.len() / 4) {
                let words = (fast - chunk).min(block.len() / 4);
                for (w, out) in block[..words * 4]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    let at = base + (chunk + w) * 4;
                    let bits = u64::from_le_bytes(view.bytes[at..at + 8].try_into().unwrap());
                    out.copy_from_slice(&((bits >> shift) as u32).to_ne_bytes());
                }
                b.extend_from_byte_slice(&block[..words * 4]);
            }
            first = fast * 32;
        }
        for start in (first..rows).step_by(32) {
            let count = (rows - start).min(32);
            let word = match self {
                Self::Bitmap(v) => v.word(start, count),
                Self::Dense(v) => v[start..start + count]
                    .iter()
                    .enumerate()
                    .fold(0, |word, (i, flag)| word | (*flag << i)),
                Self::AllValid => {
                    if count == 32 {
                        u32::MAX
                    } else {
                        (1u32 << count) - 1
                    }
                }
            };
            block[used..used + 4].copy_from_slice(&word.to_ne_bytes());
            used += 4;
            if used == block.len() {
                b.extend_from_byte_slice(&block);
                used = 0;
            }
        }
        b.extend_from_byte_slice(&block[..used]);
        Some(b)
    }
}

#[cfg(test)]
mod tests;
