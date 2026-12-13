use std::{collections::BTreeSet, fmt};

use crate::{Error, InputKind};

/// Logical expression types. F32, checked I32 and wrapping I64 inputs are
/// supported. Bool is currently an expression result type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    F32,
    I32,
    /// Boolean expression result; boolean inputs are not supported yet.
    Bool,
    /// Two's-complement 64-bit integer with wrapping arithmetic. Usable as an
    /// input and inside expressions; expression outputs are not supported yet.
    I64,
    /// Unsigned 8-bit column storage. Input only: a program reads it solely
    /// through an exact zero-extending `Cast` to I32 or I64.
    U8,
    /// Unsigned 16-bit column storage, read like [`Self::U8`].
    U16,
}

impl DataType {
    /// Bytes of one device payload; Bool payloads are U32 words.
    pub(crate) const fn size_bytes(self) -> u64 {
        match self {
            Self::I64 => 8,
            Self::U8 => 1,
            Self::U16 => 2,
            _ => 4,
        }
    }
    /// A narrow storage type ([`Self::U8`] / [`Self::U16`]).
    pub(crate) const fn is_storage(self) -> bool {
        matches!(self, Self::U8 | Self::U16)
    }
}

impl fmt::Display for DataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::F32 => "f32",
            Self::I32 => "i32",
            Self::Bool => "bool",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
        })
    }
}

/// Position of a column in a program's schema, not a global column identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColumnId(pub(crate) usize);

impl ColumnId {
    pub fn index(self) -> usize {
        self.0
    }
}

/// Position of a parameter in a program's schema, not a global parameter identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ParameterId(pub(crate) usize);

impl ParameterId {
    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    name: String,
    data_type: DataType,
    nullable: bool,
}

impl Field {
    pub fn new(name: impl Into<String>, data_type: DataType) -> Self {
        Self {
            name: name.into(),
            data_type,
            nullable: false,
        }
    }
    pub fn with_nullable(mut self, nullable: bool) -> Self {
        self.nullable = nullable;
        self
    }
    pub fn is_nullable(&self) -> bool {
        self.nullable
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn data_type(&self) -> DataType {
        self.data_type
    }
}

/// Owned declarations for the column and scalar-parameter namespaces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schema {
    columns: Vec<Field>,
    parameters: Vec<Field>,
}

impl Schema {
    pub fn new(
        columns: &[(&str, DataType)],
        parameters: &[(&str, DataType)],
    ) -> Result<Self, Error> {
        let columns: Vec<_> = columns
            .iter()
            .map(|&(name, ty)| Field::new(name, ty))
            .collect();
        let parameters: Vec<_> = parameters
            .iter()
            .map(|&(name, ty)| Field::new(name, ty))
            .collect();
        Self::from_fields(&columns, &parameters)
    }

    /// Declare nullability explicitly. Schema::new keeps non-nullable defaults.
    pub fn from_fields(columns: &[Field], parameters: &[Field]) -> Result<Self, Error> {
        Ok(Self {
            columns: fields(columns, InputKind::Column)?,
            parameters: fields(parameters, InputKind::Parameter)?,
        })
    }

    pub fn columns(&self) -> &[Field] {
        &self.columns
    }
    pub fn parameters(&self) -> &[Field] {
        &self.parameters
    }
    pub fn column_id(&self, name: &str) -> Option<ColumnId> {
        self.columns
            .iter()
            .position(|f| f.name == name)
            .map(ColumnId)
    }
    pub fn parameter_id(&self, name: &str) -> Option<ParameterId> {
        self.parameters
            .iter()
            .position(|f| f.name == name)
            .map(ParameterId)
    }
}

fn fields(declarations: &[Field], kind: InputKind) -> Result<Vec<Field>, Error> {
    let mut names = BTreeSet::new();
    let mut fields = Vec::with_capacity(declarations.len());
    for field in declarations {
        let name = field.name.as_str();
        if name.is_empty() {
            return Err(Error::EmptyName { kind });
        }
        if !names.insert(name) {
            return Err(Error::DuplicateName {
                kind,
                name: name.into(),
            });
        }
        fields.push(field.clone());
    }
    Ok(fields)
}
