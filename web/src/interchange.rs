//! Tables and results in the Arrow IPC format, which `apache-arrow` for
//! JavaScript reads and writes.

use datafusion::{
    arrow::{
        array::{RecordBatch, RecordBatchOptions},
        compute::{BatchCoalescer, cast},
        datatypes::{DataType, Schema, SchemaRef},
        error::ArrowError,
        ipc::{
            reader::{FileReader, StreamReader},
            writer::StreamWriter,
        },
    },
    parquet::{
        arrow::ArrowWriter,
        basic::{Compression, ZstdLevel},
        errors::ParquetError,
        file::properties::WriterProperties,
    },
};
use std::{io::Cursor, sync::Arc};

/// The rows of a stream or a file, in batches of `batch_rows`.
pub(crate) fn read(
    bytes: Vec<u8>,
    batch_rows: usize,
) -> Result<(SchemaRef, Vec<RecordBatch>), ArrowError> {
    let is_file = bytes.starts_with(b"ARROW1");
    let bytes = Cursor::new(bytes);
    let (schema, batches): (_, Box<dyn Iterator<Item = _>>) = if is_file {
        let reader = FileReader::try_new(bytes, None)?;
        (reader.schema(), Box::new(reader))
    } else {
        let reader = StreamReader::try_new(bytes, None)?;
        (reader.schema(), Box::new(reader))
    };
    // JavaScript writes most strings as dictionaries, which few operators take.
    let schema = with_types(&schema, |t| match t {
        DataType::Dictionary(_, values) => values.as_ref().clone(),
        other => other.clone(),
    });
    let mut whole = BatchCoalescer::new(schema.clone(), batch_rows);
    for batch in batches {
        whole.push_batch(as_schema(&batch?, &schema)?)?;
    }
    whole.finish_buffered_batch()?;
    let batches = std::iter::from_fn(|| whole.next_completed_batch()).collect();
    Ok((schema, batches))
}

/// A stream of `batches`. JavaScript does not know the view types.
pub(crate) fn write(schema: &SchemaRef, batches: &[RecordBatch]) -> Result<Vec<u8>, ArrowError> {
    let schema = with_types(schema, |t| match t {
        DataType::Utf8View => DataType::Utf8,
        DataType::BinaryView => DataType::Binary,
        other => other.clone(),
    });
    let mut writer = StreamWriter::try_new(Vec::new(), &schema)?;
    for batch in batches {
        writer.write(&as_schema(batch, &schema)?)?;
    }
    writer.into_inner()
}

/// `batches` as a Parquet file.
pub(crate) fn write_parquet(
    schema: SchemaRef,
    batches: &[RecordBatch],
) -> Result<Vec<u8>, ParquetError> {
    let compression = Compression::ZSTD(ZstdLevel::default());
    let properties = WriterProperties::builder().set_compression(compression);
    let mut writer = ArrowWriter::try_new(Vec::new(), schema, Some(properties.build()))?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.into_inner()
}

fn with_types(schema: &SchemaRef, change: impl Fn(&DataType) -> DataType) -> SchemaRef {
    let fields = schema.fields().iter();
    let fields = fields.map(|f| f.as_ref().clone().with_data_type(change(f.data_type())));
    Arc::new(Schema::new(fields.collect::<Vec<_>>()))
}

/// The columns of `batch`, cast to the types of `schema`.
fn as_schema(batch: &RecordBatch, schema: &SchemaRef) -> Result<RecordBatch, ArrowError> {
    let columns = batch.columns().iter().zip(schema.fields());
    let columns = columns.map(|(column, field)| cast(column, field.data_type()));
    let rows = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    RecordBatch::try_new_with_options(schema.clone(), columns.collect::<Result<_, _>>()?, &rows)
}
