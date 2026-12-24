//! Rows that a filter and projection leave in device memory, for a caller that
//! uses them there, such as a page that draws them.
use std::sync::{Arc, Mutex};

use cubecl::server::Handle;

/// One column of [`DeviceRows`]. The device memory is free again when the last
/// clone of its handles is dropped.
#[derive(Clone, Debug)]
pub struct DeviceColumn {
    pub data_type: crate::DataType,
    /// 4 bytes for each row: I32, F32, or for Bool a U32 that is 0 or 1.
    pub values: Handle,
    /// If the column can have NULLs: a U32 for each row, 0 where it has one.
    pub validity: Option<Handle>,
}

/// One batch of a result; see [`super::CubeExec::collect_on_device`].
#[derive(Clone, Debug)]
pub struct DeviceRows {
    /// Not 0.
    pub row_count: u32,
    pub columns: Vec<DeviceColumn>,
}

/// Where a stream leaves its rows instead of returning them.
pub(crate) type DeviceSink = Arc<Mutex<Vec<DeviceRows>>>;
