//! The columns of a table: what queries call them and what its files do.
use super::{decode, encode};
use ::datafusion::error::Result;
use arrow_schema::{Schema, SchemaRef};
use serde_json::{Map, Value, json};
use std::{collections::BTreeSet, sync::Arc};

/// A file never changes, so a column that is renamed keeps the name it has in
/// the files, and one that is added has a name that no file uses for something
/// else. A file without a column has NULL for it.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    /// As queries see them.
    pub(super) schema: SchemaRef,
    /// The name of each column in the files.
    pub(super) stored: Vec<String>,
    /// The expression of each DEFAULT.
    pub(super) defaults: Vec<Option<String>>,
    /// Names that files may have for columns that were dropped.
    pub(super) dropped: BTreeSet<String>,
}

impl Layout {
    pub(super) fn new(schema: SchemaRef, defaults: Vec<Option<String>>) -> Self {
        debug_assert_eq!(schema.fields().len(), defaults.len());
        Self {
            stored: names(&schema),
            schema,
            defaults,
            dropped: BTreeSet::new(),
        }
    }

    /// For a table whose files are all written anew.
    pub(super) fn fresh(&self) -> Self {
        Self::new(self.schema.clone(), self.defaults.clone())
    }

    pub(super) fn renamed(&self) -> bool {
        let fields = self.schema.fields().iter();
        fields
            .zip(&self.stored)
            .any(|(f, stored)| f.name() != stored)
    }

    /// The columns under the names that the files have.
    pub(super) fn stored_schema(&self) -> SchemaRef {
        if !self.renamed() {
            return self.schema.clone();
        }
        let fields = self.schema.fields().iter().zip(&self.stored);
        let fields: Vec<_> = fields
            .map(|(field, stored)| field.as_ref().clone().with_name(stored))
            .collect();
        Arc::new(Schema::new(fields))
    }

    /// A name for a new column in the files. `unique` tells it from others.
    pub(super) fn free(&self, name: &str, unique: u64) -> String {
        let taken =
            |name: &str| self.dropped.contains(name) || self.stored.iter().any(|s| s == name);
        let mut free = name.to_owned();
        while taken(&free) {
            free = format!("{free}#{unique}");
        }
        free
    }

    /// Whether [`FORMAT_1`](super::FORMAT_1) can say it.
    pub(super) fn is_plain(&self) -> bool {
        !self.renamed() && self.dropped.is_empty() && self.defaults.iter().all(Option::is_none)
    }

    pub(super) fn write(&self, table: &mut Map<String, Value>) -> Result<()> {
        table.insert("schema".into(), encode(&self.schema)?.into());
        if self.is_plain() {
            return Ok(());
        }
        let columns = self.stored.iter().zip(&self.defaults);
        let columns: Vec<_> = columns
            .map(|(stored, default)| json!({ "stored": stored, "default": default }))
            .collect();
        table.insert("columns".into(), columns.into());
        table.insert("dropped".into(), json!(self.dropped));
        Ok(())
    }

    /// `None` for what [`Self::write`] does not write.
    pub(super) fn read(table: &Value) -> Option<Self> {
        let schema = table["schema"].as_str().and_then(decode)?;
        let count = schema.fields().len();
        let Some(columns) = table.get("columns") else {
            return Some(Self::new(schema, vec![None; count]));
        };
        let columns = columns.as_array().filter(|c| c.len() == count)?;
        let stored = columns
            .iter()
            .map(|c| Some(c["stored"].as_str()?.to_owned()));
        let defaults = columns.iter().map(|c| match &c["default"] {
            Value::Null => Some(None),
            default => Some(Some(default.as_str()?.to_owned())),
        });
        let dropped = table["dropped"].as_array()?.iter();
        Some(Self {
            stored: stored.collect::<Option<_>>()?,
            defaults: defaults.collect::<Option<_>>()?,
            dropped: dropped
                .map(|d| Some(d.as_str()?.to_owned()))
                .collect::<Option<_>>()?,
            schema,
        })
    }
}

fn names(schema: &Schema) -> Vec<String> {
    schema.fields().iter().map(|f| f.name().clone()).collect()
}
