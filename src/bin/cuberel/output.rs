//! Results as text.
use cuberel::db::{Error, Rows};
use datafusion::arrow::{
    array::{Array, ArrayRef, RecordBatch, StringArray},
    csv,
    datatypes::{DataType, Field, Schema},
    error::ArrowError,
    json::{
        WriterBuilder as JsonBuilder,
        writer::{JsonArray, JsonFormat, LineDelimited, Writer as JsonWriter},
    },
    util::{
        display::{ArrayFormatter, FormatOptions},
        pretty::pretty_format_batches_with_options,
    },
};
use std::{io::Write, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Table,
    Csv,
    Json,
    JsonLines,
}

impl Format {
    pub const NAMES: &str = "table, csv, json or jsonl";

    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "table" => Self::Table,
            "csv" => Self::Csv,
            "json" => Self::Json,
            "jsonl" => Self::JsonLines,
            _ => return None,
        })
    }
}

/// Why writing a result ended early.
pub enum Ended {
    Query(Error),
    Output(std::io::Error),
}

impl From<ArrowError> for Ended {
    fn from(error: ArrowError) -> Self {
        match error {
            ArrowError::IoError(_, e) => Self::Output(e),
            other => Self::Output(std::io::Error::other(other)),
        }
    }
}
impl From<std::io::Error> for Ended {
    fn from(error: std::io::Error) -> Self {
        Self::Output(error)
    }
}
impl From<Error> for Ended {
    fn from(error: Error) -> Self {
        Self::Query(error)
    }
}

fn options() -> FormatOptions<'static> {
    FormatOptions::default().with_null("NULL")
}

/// Write `rows` to `out`; returns how many there were. `max_rows` bounds a
/// table, which is held in memory; the other formats are written as they come.
pub fn write(
    rows: Rows,
    format: Format,
    max_rows: usize,
    out: &mut dyn Write,
) -> Result<usize, Ended> {
    let schema = rows.schema().clone();
    // A statement without columns has nothing to show.
    if schema.fields().is_empty() {
        for batch in rows {
            batch?;
        }
        return Ok(0);
    }
    match format {
        Format::Table => table(rows, max_rows, out),
        Format::Csv => {
            let mut writer = csv::WriterBuilder::new().build(&mut *out);
            // The header comes with the first batch, also of an empty result.
            let empty = RecordBatch::new_empty(schema);
            writer.write(&flat(&empty)?)?;
            each(rows, |batch| writer.write(&flat(batch)?))
        }
        Format::Json => json::<JsonArray>(rows, &mut *out),
        Format::JsonLines => json::<LineDelimited>(rows, &mut *out),
    }
}

fn each(
    rows: Rows,
    mut write: impl FnMut(&RecordBatch) -> Result<(), ArrowError>,
) -> Result<usize, Ended> {
    let mut count = 0;
    for batch in rows {
        let batch = batch?;
        count += batch.num_rows();
        write(&batch)?;
    }
    Ok(count)
}

fn json<F: JsonFormat>(rows: Rows, out: &mut dyn Write) -> Result<usize, Ended> {
    let mut writer: JsonWriter<_, F> = JsonBuilder::new()
        .with_explicit_nulls(true)
        .build(&mut *out);
    let count = each(rows, |batch| writer.write(batch))?;
    writer.finish()?;
    drop(writer);
    if std::any::type_name::<F>() != std::any::type_name::<LineDelimited>() {
        writeln!(out)?;
    }
    Ok(count)
}

/// `batch` with nested columns as text, which is all CSV has.
fn flat(batch: &RecordBatch) -> Result<RecordBatch, ArrowError> {
    if !batch.columns().iter().any(|c| c.data_type().is_nested()) {
        return Ok(batch.clone());
    }
    let mut fields = Vec::new();
    let mut columns: Vec<ArrayRef> = Vec::new();
    for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
        if !column.data_type().is_nested() {
            fields.push(field.clone());
            columns.push(column.clone());
            continue;
        }
        let options = options();
        let text = ArrayFormatter::try_new(column.as_ref(), &options)?;
        let values: StringArray = (0..column.len())
            .map(|row| (!column.is_null(row)).then(|| text.value(row).to_string()))
            .collect();
        fields.push(Arc::new(Field::new(field.name(), DataType::Utf8, true)));
        columns.push(Arc::new(values));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
}

fn table(rows: Rows, max_rows: usize, out: &mut dyn Write) -> Result<usize, Ended> {
    let schema = rows.schema().clone();
    // Plans read better as they are than in a box.
    let plan = schema.fields().len() == 2 && schema.field(0).name() == "plan_type";
    let mut shown = vec![RecordBatch::new_empty(schema)];
    let (mut count, mut held) = (0, 0);
    for batch in rows {
        let batch = batch?;
        count += batch.num_rows();
        let take = batch.num_rows().min(max_rows - held);
        if take > 0 {
            shown.push(batch.slice(0, take));
            held += take;
        }
    }
    if plan {
        for batch in &shown {
            for row in 0..batch.num_rows() {
                let options = options();
                let kind = ArrayFormatter::try_new(batch.column(0), &options)?;
                let text = ArrayFormatter::try_new(batch.column(1), &options)?;
                let text = text.value(row).to_string();
                writeln!(out, "{}:\n{}\n", kind.value(row), text.trim_end())?;
            }
        }
        return Ok(count);
    }
    writeln!(
        out,
        "{}",
        pretty_format_batches_with_options(&shown, &options())?
    )?;
    if count > held {
        writeln!(out, "{held} of {count} rows")?;
    }
    Ok(count)
}
