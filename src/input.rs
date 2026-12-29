use std::{collections::BTreeMap, mem::size_of_val};

use crate::{DataType, Error, InputKind};

/// Borrowed initialized host columns; this is not an Arrow or device buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColumnData<'a> {
    F32(&'a [f32]),
    /// Dense 0/1 validity, one initialized payload per row (including NULLs).
    NullableF32 {
        values: &'a [f32],
        validity: &'a [u32],
    },
    I32(&'a [i32]),
    NullableI32 {
        values: &'a [i32],
        validity: &'a [u32],
    },
    I64(&'a [i64]),
    NullableI64 {
        values: &'a [i64],
        validity: &'a [u32],
    },
    /// Narrow storage; see [`DataType::U8`].
    U8(&'a [u8]),
    NullableU8 {
        values: &'a [u8],
        validity: &'a [u32],
    },
    U16(&'a [u16]),
    NullableU16 {
        values: &'a [u16],
        validity: &'a [u32],
    },
}

impl<'a> ColumnData<'a> {
    pub fn as_f32(self) -> Option<&'a [f32]> {
        match self {
            Self::F32(v) | Self::NullableF32 { values: v, .. } => Some(v),
            _ => None,
        }
    }
    pub fn as_i32(self) -> Option<&'a [i32]> {
        match self {
            Self::I32(v) | Self::NullableI32 { values: v, .. } => Some(v),
            _ => None,
        }
    }
    pub fn as_i64(self) -> Option<&'a [i64]> {
        match self {
            Self::I64(v) | Self::NullableI64 { values: v, .. } => Some(v),
            _ => None,
        }
    }
    pub fn validity(self) -> Option<&'a [u32]> {
        match self {
            Self::NullableF32 { validity, .. }
            | Self::NullableI32 { validity, .. }
            | Self::NullableI64 { validity, .. }
            | Self::NullableU8 { validity, .. }
            | Self::NullableU16 { validity, .. } => Some(validity),
            _ => None,
        }
    }
    /// The same payload without its dense validity.
    pub(crate) fn values_only(self) -> Self {
        match self {
            Self::F32(v) | Self::NullableF32 { values: v, .. } => Self::F32(v),
            Self::I32(v) | Self::NullableI32 { values: v, .. } => Self::I32(v),
            Self::I64(v) | Self::NullableI64 { values: v, .. } => Self::I64(v),
            Self::U8(v) | Self::NullableU8 { values: v, .. } => Self::U8(v),
            Self::U16(v) | Self::NullableU16 { values: v, .. } => Self::U16(v),
        }
    }
    pub(crate) fn to_bytes(self) -> cubecl::bytes::Bytes {
        let (pointer, length) = self.value_extent();
        let pointer = pointer as *const u8;
        // SAFETY: I32/I64/F32/U8/U16 have no padding and all payloads (including NULL
        // rows) are initialized by ColumnData's slice contract. Read only the
        // borrowed slice extent, then copy it into independent owned storage.
        let bytes = unsafe { std::slice::from_raw_parts(pointer, length) };
        crate::input_bytes::copy(bytes)
    }
    /// Start address and byte length of the value payload.
    pub(crate) fn value_extent(self) -> (usize, usize) {
        match self {
            Self::F32(v) | Self::NullableF32 { values: v, .. } => {
                (v.as_ptr() as usize, size_of_val(v))
            }
            Self::I32(v) | Self::NullableI32 { values: v, .. } => {
                (v.as_ptr() as usize, size_of_val(v))
            }
            Self::I64(v) | Self::NullableI64 { values: v, .. } => {
                (v.as_ptr() as usize, size_of_val(v))
            }
            Self::U8(v) | Self::NullableU8 { values: v, .. } => {
                (v.as_ptr() as usize, size_of_val(v))
            }
            Self::U16(v) | Self::NullableU16 { values: v, .. } => {
                (v.as_ptr() as usize, size_of_val(v))
            }
        }
    }

    pub fn data_type(self) -> DataType {
        match self {
            Self::F32(_) | Self::NullableF32 { .. } => DataType::F32,
            Self::I32(_) | Self::NullableI32 { .. } => DataType::I32,
            Self::I64(_) | Self::NullableI64 { .. } => DataType::I64,
            Self::U8(_) | Self::NullableU8 { .. } => DataType::U8,
            Self::U16(_) | Self::NullableU16 { .. } => DataType::U16,
        }
    }
    pub fn len(self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::NullableF32 { values, .. } => values.len(),
            Self::I32(v) | Self::NullableI32 { values: v, .. } => v.len(),
            Self::I64(v) | Self::NullableI64 { values: v, .. } => v.len(),
            Self::U8(v) | Self::NullableU8 { values: v, .. } => v.len(),
            Self::U16(v) | Self::NullableU16 { values: v, .. } => v.len(),
        }
    }
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }
}

/// Explicit row count also permits parameter-only programs and empty batches.
#[derive(Clone, Debug)]
pub struct Batch<'a> {
    row_count: usize,
    columns: BTreeMap<String, ColumnData<'a>>,
    pub(crate) bitmaps: BTreeMap<String, crate::validity::BitmapView<'a>>,
    /// Immutable owners of value payloads (Arrow buffers), keyed by column.
    /// Used only when they cover exactly the borrowed values; see `value_bytes`.
    #[cfg(feature = "arrow")]
    pub(crate) shared_values: BTreeMap<String, bytes::Bytes>,
}

impl<'a> Batch<'a> {
    pub fn new(row_count: usize) -> Self {
        Self {
            row_count,
            columns: BTreeMap::new(),
            bitmaps: BTreeMap::new(),
            #[cfg(feature = "arrow")]
            shared_values: BTreeMap::new(),
        }
    }
    /// Upload bytes for one column's values. Shares a registered immutable
    /// owner when it covers exactly this payload; otherwise copies into
    /// aligned owned storage.
    ///
    /// A shared owner needs no particular alignment: CubeCL reads it in place
    /// as `&[u8]` (the Metal and CPU writes are byte copies), and only a
    /// mutable access would copy it into `MAX_ALIGN` storage first. Arrow
    /// slices are only element-aligned, so a 16-byte rule would never share
    /// an offset slice.
    pub(crate) fn value_bytes(&self, name: &str, data: ColumnData<'_>) -> cubecl::bytes::Bytes {
        #[cfg(feature = "arrow")]
        if let Some(owner) = self.shared_values.get(name) {
            let (address, length) = data.value_extent();
            if owner.as_ptr() as usize == address && owner.len() == length {
                return cubecl_common::bytes::Bytes::from_shared(
                    owner.clone(),
                    cubecl_common::bytes::AllocationProperty::Native,
                );
            }
        }
        data.to_bytes()
    }
    pub fn row_count(&self) -> usize {
        self.row_count
    }
    /// Value element sizes of the columns, in column order.
    pub(crate) fn value_widths(&self) -> Vec<u64> {
        self.columns
            .values()
            .map(|data| data.data_type().size_bytes())
            .collect()
    }
    pub(crate) fn columns(&self) -> impl Iterator<Item = (&str, ColumnData<'a>)> {
        self.columns
            .iter()
            .map(|(name, data)| (name.as_str(), *data))
    }
    pub(crate) fn column(&self, name: &str) -> Option<ColumnData<'a>> {
        self.columns.get(name).copied()
    }
    pub(crate) fn validity(
        &self,
        name: &str,
        data: ColumnData<'a>,
    ) -> crate::validity::HostValidity<'a> {
        self.bitmaps
            .get(name)
            .copied()
            .map(crate::validity::HostValidity::Bitmap)
            .unwrap_or_else(|| {
                data.validity().map_or(
                    crate::validity::HostValidity::AllValid,
                    crate::validity::HostValidity::Dense,
                )
            })
    }
    pub(crate) fn with_existing_column(
        mut self,
        name: &str,
        source: &Batch<'a>,
    ) -> Result<Self, Error> {
        self = self.with_column(name, source.column(name).expect("validated input"))?;
        if let Some(bitmap) = source.bitmaps.get(name) {
            self.bitmaps.insert(name.into(), *bitmap);
        }
        Ok(self)
    }
    pub fn with_column(
        mut self,
        name: impl Into<String>,
        data: ColumnData<'a>,
    ) -> Result<Self, Error> {
        let name = name.into();
        validate_new_name(&self.columns, &name, InputKind::Column)?;
        if data.len() != self.row_count {
            return Err(Error::ColumnLengthMismatch {
                name,
                expected: self.row_count,
                actual: data.len(),
            });
        }
        if let Some(validity) = data.validity() {
            if validity.len() != data.len() {
                return Err(Error::ValidityLengthMismatch {
                    name,
                    expected: data.len(),
                    actual: validity.len(),
                });
            }
            if let Some((index, &value)) =
                validity.iter().enumerate().find(|(_, value)| **value > 1)
            {
                return Err(Error::InvalidValidity { name, index, value });
            }
        }
        self.columns.insert(name, data);
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ScalarValue {
    F32(f32),
    NullableF32(Option<f32>),
    I32(i32),
    NullableI32(Option<i32>),
    I64(i64),
    NullableI64(Option<i64>),
}

/// The type, whether it is NULL, and the bits of a [`ScalarValue`].
pub(crate) type ScalarBits = (DataType, bool, u64);

impl ScalarValue {
    /// Equal only for the same value, also of floats.
    #[cfg(feature = "datafusion")]
    pub(crate) fn bits(self) -> ScalarBits {
        let float = |v: f32| u64::from(v.to_bits());
        let (null, bits) = match self {
            Self::F32(v) => (false, float(v)),
            Self::I32(v) => (false, v as u64),
            Self::I64(v) => (false, v as u64),
            Self::NullableF32(v) => (v.is_none(), v.map_or(0, float)),
            Self::NullableI32(v) => (v.is_none(), v.unwrap_or(0) as u64),
            Self::NullableI64(v) => (v.is_none(), v.unwrap_or(0) as u64),
        };
        (self.data_type(), null, bits)
    }
    pub fn data_type(self) -> DataType {
        match self {
            Self::F32(_) | Self::NullableF32(_) => DataType::F32,
            Self::I32(_) | Self::NullableI32(_) => DataType::I32,
            Self::I64(_) | Self::NullableI64(_) => DataType::I64,
        }
    }
}

impl From<i64> for ScalarValue {
    fn from(value: i64) -> Self {
        Self::I64(value)
    }
}
impl From<Option<i64>> for ScalarValue {
    fn from(value: Option<i64>) -> Self {
        Self::NullableI64(value)
    }
}

impl From<f32> for ScalarValue {
    fn from(value: f32) -> Self {
        Self::F32(value)
    }
}
impl From<Option<f32>> for ScalarValue {
    fn from(value: Option<f32>) -> Self {
        Self::NullableF32(value)
    }
}
impl From<Option<i32>> for ScalarValue {
    fn from(value: Option<i32>) -> Self {
        Self::NullableI32(value)
    }
}
impl From<i32> for ScalarValue {
    fn from(value: i32) -> Self {
        Self::I32(value)
    }
}

/// Named host scalars. Construct a new set to rebind a prepared program.
#[derive(Clone, Debug, Default)]
pub struct Parameters {
    values: BTreeMap<String, ScalarValue>,
}

impl Parameters {
    pub fn new() -> Self {
        Self::default()
    }
    pub(crate) fn value(&self, name: &str) -> Option<ScalarValue> {
        self.values.get(name).copied()
    }
    pub fn with(
        mut self,
        name: impl Into<String>,
        value: impl Into<ScalarValue>,
    ) -> Result<Self, Error> {
        let name = name.into();
        validate_new_name(&self.values, &name, InputKind::Parameter)?;
        self.values.insert(name, value.into());
        Ok(self)
    }
}

fn validate_new_name<V>(
    values: &BTreeMap<String, V>,
    name: &str,
    kind: InputKind,
) -> Result<(), Error> {
    if name.is_empty() {
        return Err(Error::EmptyName { kind });
    }
    if values.contains_key(name) {
        return Err(Error::DuplicateName {
            kind,
            name: name.into(),
        });
    }
    Ok(())
}
