//! Explicit host input submission policy and pre-allocation backing geometry.
use crate::{BudgetError, ExecutionError, Executor};

/// Host input transport. Both modes retain dense value/U32-validity planes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InputUploadMode {
    /// One independent allocation and create call per input plane.
    #[default]
    Separate,
    /// One aligned shared backing and create_tensors call per nonempty batch.
    /// Verified on the pinned CPU/native Metal runtimes; includes backing padding
    /// in admission and residency. Does not change kernel ABI or completion.
    Batched,
}

impl Executor {
    /// Select input submission for future snapshots/host requests on this clone.
    pub fn with_input_upload_mode(mut self, mode: InputUploadMode) -> Self {
        self.input_upload = mode;
        self
    }
    pub fn input_upload_mode(&self) -> InputUploadMode {
        self.input_upload
    }
    pub(crate) fn input_bytes(&self, rows: u64, columns: usize) -> Result<u64, ExecutionError> {
        if self.input_upload == InputUploadMode::Separate {
            return Ok(crate::budget::upload_bytes(rows, columns)?);
        }
        if rows == 0 || columns == 0 {
            return Ok(0);
        }
        if !matches!(self.client.name(), "cpu" | "metal") {
            return Err(ExecutionError::UnsupportedDevice {
                reason: "batched input layout is verified only on native CPU/Metal",
            });
        }
        let memory = &self.client.properties().memory;
        layout_bytes(rows, columns, memory.alignment, memory.max_page_size)
    }
}

fn layout_bytes(
    rows: u64,
    columns: usize,
    alignment: u64,
    max_page: u64,
) -> Result<u64, ExecutionError> {
    if rows == 0 || columns == 0 {
        return Ok(0);
    }
    if !alignment.is_power_of_two() || alignment > isize::MAX as u64 {
        return Err(ExecutionError::UnsupportedDevice {
            reason: "invalid input backing alignment",
        });
    }
    let plane = crate::budget::mul(rows, 4, "batched input plane")?;
    let aligned = plane
        .checked_next_multiple_of(alignment)
        .ok_or(BudgetError::Overflow {
            component: "batched input alignment",
        })?;
    let count = crate::budget::mul(columns as u64, 2, "batched input planes")?;
    let required = crate::budget::mul(aligned, count, "batched input backing")?;
    let max = max_page.min(isize::MAX as u64).min(u64::from(u32::MAX));
    if required > max {
        return Err(ExecutionError::InputBackingTooLarge { required, max });
    }
    Ok(required)
}

#[cfg(test)]
mod tests {
    use super::layout_bytes;
    use crate::{BudgetError, ExecutionError};
    #[test]
    fn batched_geometry_includes_every_aligned_plane_and_checks_limits() {
        assert_eq!(layout_bytes(1, 2, 16, 64).unwrap(), 64);
        assert_eq!(layout_bytes(5, 2, 16, 128).unwrap(), 128);
        assert_eq!(layout_bytes(8, 2, 16, 128).unwrap(), 128);
        assert!(matches!(
            layout_bytes(5, 2, 16, 127),
            Err(ExecutionError::InputBackingTooLarge {
                required: 128,
                max: 127
            })
        ));
        assert_eq!(layout_bytes(0, 2, 0, 0).unwrap(), 0);
        assert_eq!(layout_bytes(5, 0, 0, 0).unwrap(), 0);
        assert!(matches!(
            layout_bytes(1, 1, 0, u64::MAX),
            Err(ExecutionError::UnsupportedDevice { .. })
        ));
        assert!(matches!(
            layout_bytes(u64::MAX, 1, 16, u64::MAX),
            Err(ExecutionError::Budget(BudgetError::Overflow { .. }))
        ));
        assert!(layout_bytes(1, usize::MAX, 16, u64::MAX).is_err());
    }
}
