//! Between Arrow values and Python's.
use crate::UserError;
use ::cuberel::db::{ParamValues, ScalarValue};
use arrow_array::{
    Array, RecordBatch,
    cast::AsArray,
    types::{
        Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type, DecimalType, Float16Type,
        Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
        UInt32Type, UInt64Type,
    },
};
use arrow_schema::{DataType, SchemaRef, TimeUnit};
use datafusion::arrow::util::{
    display::{ArrayFormatter, FormatOptions},
    pretty::pretty_format_batches_with_options,
};
use pyo3::{
    IntoPyObjectExt,
    exceptions::PyTypeError,
    prelude::*,
    types::{PyBytes, PyDict, PyList, PyTuple},
};
use std::collections::{HashMap, VecDeque};

/// Days from 1 January of year 1 to 1970.
const EPOCH: i64 = 719_163;

fn scalar(value: &Bound<'_, PyAny>) -> PyResult<ScalarValue> {
    if value.is_none() {
        return Ok(ScalarValue::Null);
    }
    // A bool is an int too, so it comes first.
    if let Ok(value) = value.extract::<bool>() {
        return Ok(ScalarValue::from(value));
    }
    if let Ok(value) = value.extract::<i64>() {
        return Ok(ScalarValue::from(value));
    }
    if let Ok(value) = value.extract::<String>() {
        return Ok(ScalarValue::from(value));
    }
    if let Ok(value) = value.cast::<PyBytes>() {
        return Ok(ScalarValue::Binary(Some(value.as_bytes().to_vec())));
    }
    let datetime = value.py().import("datetime")?;
    let days = |date: &Bound<'_, PyAny>| -> PyResult<i64> {
        Ok(date.call_method0("toordinal")?.extract::<i64>()? - EPOCH)
    };
    if value.is_instance(&datetime.getattr("datetime")?)? {
        let zone = value.getattr("tzinfo")?;
        let utc = match zone.is_none() {
            true => value.clone(),
            false => value.call_method1(
                "astimezone",
                (datetime.getattr("timezone")?.getattr("utc")?,),
            )?,
        };
        let part = |name: &str| -> PyResult<i64> { utc.getattr(name)?.extract() };
        let seconds =
            ((days(&utc)? * 24 + part("hour")?) * 60 + part("minute")?) * 60 + part("second")?;
        let zone = (!zone.is_none()).then(|| "UTC".into());
        return Ok(ScalarValue::TimestampMicrosecond(
            Some(seconds * 1_000_000 + part("microsecond")?),
            zone,
        ));
    }
    if value.is_instance(&datetime.getattr("date")?)? {
        return Ok(ScalarValue::Date32(Some(days(value)? as i32)));
    }
    // After decimals and dates, which would lose digits or fail.
    let decimal = value.py().import("decimal")?.getattr("Decimal")?;
    if value.is_instance(&decimal)? {
        return Ok(ScalarValue::from(value.str()?.to_string()));
    }
    if let Ok(value) = value.extract::<f64>() {
        return Ok(ScalarValue::from(value));
    }
    Err(PyTypeError::new_err(format!(
        "a parameter cannot be a {}",
        value.get_type().name()?
    )))
}

/// A list for `$1`, `$2` or a dict for `$name`.
pub fn parameters(given: &Bound<'_, PyAny>) -> PyResult<ParamValues> {
    if let Ok(given) = given.cast::<PyDict>() {
        let values = given
            .iter()
            .map(|(name, value)| Ok((name.extract()?, scalar(&value)?)))
            .collect::<PyResult<HashMap<String, ScalarValue>>>()?;
        return Ok(values.into());
    }
    if given.is_instance_of::<pyo3::types::PyString>() {
        return Err(PyTypeError::new_err("parameters must be a list or a dict"));
    }
    let values = given
        .try_iter()?
        .map(|value| scalar(&value?))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(values.into())
}

/// The first `limit` rows as a text table.
pub fn table(
    schema: &SchemaRef,
    batches: &VecDeque<RecordBatch>,
    limit: usize,
) -> PyResult<String> {
    let mut shown = vec![RecordBatch::new_empty(schema.clone())];
    let mut left = limit;
    for batch in batches {
        let take = left.min(batch.num_rows());
        shown.push(batch.slice(0, take));
        left -= take;
    }
    let options = FormatOptions::default().with_null("NULL");
    let table = pretty_format_batches_with_options(&shown, &options)
        .map_err(|e| UserError::new_err(e.to_string()))?;
    let more = batches.iter().map(RecordBatch::num_rows).sum::<usize>() > limit;
    Ok(match more {
        true => format!("{table}\nThe first {limit} rows"),
        false => table.to_string(),
    })
}

/// Append `batch`'s rows as tuples.
pub fn rows<'py>(
    py: Python<'py>,
    batch: &RecordBatch,
    rows: &mut Vec<Bound<'py, PyTuple>>,
) -> PyResult<()> {
    let columns = batch
        .columns()
        .iter()
        .map(|column| values(py, column.as_ref()))
        .collect::<PyResult<Vec<_>>>()?;
    for row in 0..batch.num_rows() {
        rows.push(PyTuple::new(py, columns.iter().map(|column| &column[row]))?);
    }
    Ok(())
}

/// The elements of `array` as Python values.
fn values<'py>(py: Python<'py>, array: &dyn Array) -> PyResult<Vec<Bound<'py, PyAny>>> {
    // `value` is only asked for rows that are not NULL.
    let each = |value: &dyn Fn(usize) -> PyResult<Bound<'py, PyAny>>| {
        (0..array.len())
            .map(|row| match array.is_null(row) {
                true => Ok(py.None().into_bound(py)),
                false => value(row),
            })
            .collect::<PyResult<Vec<_>>>()
    };
    macro_rules! numbers {
        ($type:ty) => {{
            let array = array.as_primitive::<$type>();
            each(&|row| array.value(row).into_bound_py_any(py))
        }};
    }
    macro_rules! decimals {
        ($type:ty, $scale:expr) => {{
            let array = array.as_primitive::<$type>();
            let decimal = py.import("decimal")?.getattr("Decimal")?;
            each(&|row| {
                let text = <$type as DecimalType>::format_decimal(
                    array.value(row),
                    <$type as DecimalType>::MAX_PRECISION,
                    $scale,
                );
                decimal.call1((text,))
            })
        }};
    }
    match array.data_type() {
        DataType::Null => Ok(vec![py.None().into_bound(py); array.len()]),
        DataType::Boolean => {
            let array = array.as_boolean();
            each(&|row| array.value(row).into_bound_py_any(py))
        }
        DataType::Int8 => numbers!(Int8Type),
        DataType::Int16 => numbers!(Int16Type),
        DataType::Int32 => numbers!(Int32Type),
        DataType::Int64 => numbers!(Int64Type),
        DataType::UInt8 => numbers!(UInt8Type),
        DataType::UInt16 => numbers!(UInt16Type),
        DataType::UInt32 => numbers!(UInt32Type),
        DataType::UInt64 => numbers!(UInt64Type),
        DataType::Float16 => {
            let array = array.as_primitive::<Float16Type>();
            each(&|row| array.value(row).to_f64().into_bound_py_any(py))
        }
        DataType::Float32 => numbers!(Float32Type),
        DataType::Float64 => numbers!(Float64Type),
        DataType::Decimal32(_, scale) => decimals!(Decimal32Type, *scale),
        DataType::Decimal64(_, scale) => decimals!(Decimal64Type, *scale),
        DataType::Decimal128(_, scale) => decimals!(Decimal128Type, *scale),
        DataType::Decimal256(_, scale) => decimals!(Decimal256Type, *scale),
        DataType::Utf8 => {
            let array = array.as_string::<i32>();
            each(&|row| array.value(row).into_bound_py_any(py))
        }
        DataType::LargeUtf8 => {
            let array = array.as_string::<i64>();
            each(&|row| array.value(row).into_bound_py_any(py))
        }
        DataType::Utf8View => {
            let array = array.as_string_view();
            each(&|row| array.value(row).into_bound_py_any(py))
        }
        DataType::Binary => {
            let array = array.as_binary::<i32>();
            each(&|row| Ok(PyBytes::new(py, array.value(row)).into_any()))
        }
        DataType::LargeBinary => {
            let array = array.as_binary::<i64>();
            each(&|row| Ok(PyBytes::new(py, array.value(row)).into_any()))
        }
        DataType::BinaryView => {
            let array = array.as_binary_view();
            each(&|row| Ok(PyBytes::new(py, array.value(row)).into_any()))
        }
        DataType::FixedSizeBinary(_) => {
            let array = array.as_fixed_size_binary();
            each(&|row| Ok(PyBytes::new(py, array.value(row)).into_any()))
        }
        DataType::Date32 | DataType::Date64 => {
            let days = datafusion::arrow::compute::cast(array, &DataType::Date32).map_err(wrong)?;
            let days = days.as_primitive::<arrow_array::types::Date32Type>();
            let date = py.import("datetime")?.getattr("date")?;
            each(&|row| date.call_method1("fromordinal", (i64::from(days.value(row)) + EPOCH,)))
        }
        DataType::Timestamp(_, zone) => timestamps(py, array, zone.as_deref(), &each),
        DataType::Time32(_) | DataType::Time64(_) => {
            let target = DataType::Time64(TimeUnit::Microsecond);
            let time = datafusion::arrow::compute::cast(array, &target).map_err(wrong)?;
            let time = time.as_primitive::<arrow_array::types::Time64MicrosecondType>();
            let class = py.import("datetime")?.getattr("time")?;
            each(&|row| {
                let (seconds, micros) = (time.value(row) / 1_000_000, time.value(row) % 1_000_000);
                class.call1((seconds / 3600, seconds / 60 % 60, seconds % 60, micros))
            })
        }
        DataType::Duration(_) => {
            let target = DataType::Duration(TimeUnit::Microsecond);
            let span = datafusion::arrow::compute::cast(array, &target).map_err(wrong)?;
            let span = span.as_primitive::<arrow_array::types::DurationMicrosecondType>();
            let class = py.import("datetime")?.getattr("timedelta")?;
            each(&|row| class.call1((0, 0, span.value(row))))
        }
        DataType::List(_) => {
            let array = array.as_list::<i32>();
            each(&|row| list(py, array.value(row).as_ref()))
        }
        DataType::LargeList(_) => {
            let array = array.as_list::<i64>();
            each(&|row| list(py, array.value(row).as_ref()))
        }
        DataType::FixedSizeList(..) => {
            let array = array.as_fixed_size_list();
            each(&|row| list(py, array.value(row).as_ref()))
        }
        DataType::Struct(fields) => {
            let array = array.as_struct();
            let columns = (array.columns().iter())
                .map(|column| values(py, column.as_ref()))
                .collect::<PyResult<Vec<_>>>()?;
            each(&|row| {
                let dict = PyDict::new(py);
                for (field, column) in fields.iter().zip(&columns) {
                    dict.set_item(field.name(), &column[row])?;
                }
                Ok(dict.into_any())
            })
        }
        DataType::Dictionary(_, value) => {
            let plain = datafusion::arrow::compute::cast(array, value).map_err(wrong)?;
            values(py, plain.as_ref())
        }
        // Intervals, maps and unions have no plain counterpart: their text.
        _ => {
            let options = FormatOptions::default();
            let text = ArrayFormatter::try_new(array, &options).map_err(wrong)?;
            each(&|row| text.value(row).to_string().into_bound_py_any(py))
        }
    }
}

fn wrong(error: arrow_schema::ArrowError) -> PyErr {
    UserError::new_err(error.to_string())
}

fn list<'py>(py: Python<'py>, array: &dyn Array) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyList::new(py, values(py, array)?)?.into_any())
}

fn timestamps<'py>(
    py: Python<'py>,
    array: &dyn Array,
    zone: Option<&str>,
    each: &dyn Fn(
        &dyn Fn(usize) -> PyResult<Bound<'py, PyAny>>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let target = DataType::Timestamp(TimeUnit::Microsecond, zone.map(Into::into));
    let time = datafusion::arrow::compute::cast(array, &target).map_err(wrong)?;
    let time = time.as_primitive::<arrow_array::types::TimestampMicrosecondType>();
    let datetime = py.import("datetime")?;
    let utc = datetime.getattr("timezone")?.getattr("utc")?;
    let span = datetime.getattr("timedelta")?;
    let class = datetime.getattr("datetime")?;
    let start = match zone {
        Some(_) => class.call1((1970, 1, 1, 0, 0, 0, 0, &utc))?,
        None => class.call1((1970, 1, 1))?,
    };
    let zone = zone.map(|zone| named_zone(py, zone)).transpose()?;
    each(&|row| {
        let at = start.add(span.call1((0, 0, time.value(row)))?)?;
        match &zone {
            Some(zone) => at.call_method1("astimezone", (zone,)),
            None => Ok(at),
        }
    })
}

/// "Europe/Berlin", "UTC" or "+02:00".
fn named_zone<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let datetime = py.import("datetime")?;
    if name.eq_ignore_ascii_case("utc") {
        return datetime.getattr("timezone")?.getattr("utc");
    }
    if let Some(sign) = name.chars().next().filter(|c| "+-".contains(*c)) {
        let digits: String = name.chars().filter(char::is_ascii_digit).collect();
        let part = |at: std::ops::Range<usize>| digits.get(at).and_then(|d| d.parse::<i64>().ok());
        let minutes = part(0..2).unwrap_or(0) * 60 + part(2..4).unwrap_or(0);
        let minutes = if sign == '-' { -minutes } else { minutes };
        let span = datetime.getattr("timedelta")?.call1((0, minutes * 60))?;
        return datetime.getattr("timezone")?.call1((span,));
    }
    py.import("zoneinfo")?.getattr("ZoneInfo")?.call1((name,))
}
