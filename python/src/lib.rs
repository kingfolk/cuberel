//! The `cuberel` Python module: connections, and results that hand their rows
//! to any library that reads Arrow streams.
mod convert;
mod wait;

use ::cuberel::{
    Config,
    db::{self, DeviceChoice, ErrorKind, Rows},
};
use arrow_array::{
    RecordBatch, RecordBatchIterator, RecordBatchReader,
    ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader},
};
use arrow_schema::{ArrowError, SchemaRef};
use pyo3::{
    create_exception,
    exceptions::{PyException, PyKeyboardInterrupt, PyTypeError, PyValueError},
    prelude::*,
    types::{PyCapsule, PyList, PyTuple},
};
use std::{
    collections::VecDeque,
    ffi::CStr,
    path::PathBuf,
    sync::{Mutex, OnceLock},
    time::Duration,
};
use wait::wait;

// Of the blocks that Rust allocates in this module, not of Python's.
#[global_allocator]
static ALLOCATOR: ::cuberel::Allocator = ::cuberel::Allocator;

const STREAM: &CStr = c"arrow_array_stream";
/// Rows shown by `print(result)`.
const SHOWN: usize = 20;

create_exception!(cuberel, Error, PyException, "A statement failed.");
create_exception!(
    cuberel,
    UserError,
    Error,
    "The statement, the data or the settings are at fault."
);
create_exception!(
    cuberel,
    ResourceError,
    Error,
    "Out of memory, disk or time. A larger limit may help."
);
create_exception!(
    cuberel,
    InternalError,
    Error,
    "A bug in Cuberel. Its attribute `report` has what a bug report needs."
);

fn failed(py: Python<'_>, error: db::Error) -> PyErr {
    let message = error.to_string();
    match error.kind() {
        ErrorKind::User => UserError::new_err(message),
        ErrorKind::Resource => ResourceError::new_err(message),
        ErrorKind::Interrupted => PyKeyboardInterrupt::new_err(message),
        ErrorKind::Internal => {
            let raised = InternalError::new_err(message);
            let report = error.report().unwrap_or_default();
            // The message alone is still worth raising.
            let _ = raised.value(py).setattr("report", report);
            raised
        }
    }
}

/// A number of bytes, or text such as "4GB". Units are powers of 1024.
fn bytes(limit: &Bound<'_, PyAny>) -> PyResult<u64> {
    if let Ok(bytes) = limit.extract::<u64>() {
        return Ok(bytes);
    }
    let text: String = limit.extract()?;
    db::parse_size(&text)
        .ok_or_else(|| PyValueError::new_err(format!("memory_limit cannot be {text:?}")))
}

/// Open the database in the directory `path`, or make one there. Without a
/// path its tables are in memory.
///
/// Every setting has a default that suits the machine: all processors, 60% of
/// the memory, and the Metal device of a Mac.
#[pyfunction]
#[pyo3(signature = (path=None, *, read_only=false, memory_limit=None, threads=None, device="auto", timeout=None, spill_directory=None))]
#[allow(clippy::too_many_arguments)]
fn connect(
    py: Python<'_>,
    path: Option<PathBuf>,
    read_only: bool,
    memory_limit: Option<&Bound<'_, PyAny>>,
    threads: Option<usize>,
    device: &str,
    timeout: Option<f64>,
    spill_directory: Option<PathBuf>,
) -> PyResult<Connection> {
    let mut config = Config::new().read_only(read_only).device(match device {
        "auto" => DeviceChoice::Auto,
        "cpu" => DeviceChoice::Cpu,
        "metal" => DeviceChoice::Metal,
        _ => {
            return Err(PyValueError::new_err(format!(
                "device cannot be {device:?}"
            )));
        }
    });
    if let Some(limit) = memory_limit {
        config = config.memory_limit(bytes(limit)?);
    }
    if let Some(threads) = threads {
        config = config.threads(threads);
    }
    if let Some(seconds) = timeout {
        let timeout = Duration::try_from_secs_f64(seconds)
            .map_err(|_| PyValueError::new_err(format!("timeout cannot be {seconds}")))?;
        config = config.timeout(timeout);
    }
    if let Some(path) = spill_directory {
        config = config.spill_directory(path);
    }
    let database = py
        .detach(|| match path {
            Some(path) => config.open(path),
            None => config.connect(),
        })
        .map_err(|e| failed(py, e))?;
    Ok(Connection { database })
}

/// `connect().sql(query)` on a database that this module opens once.
#[pyfunction]
#[pyo3(signature = (query, parameters=None))]
fn sql(py: Python<'_>, query: &str, parameters: Option<&Bound<'_, PyAny>>) -> PyResult<Result> {
    static SHARED: OnceLock<::cuberel::Connection> = OnceLock::new();
    let database = match SHARED.get() {
        Some(database) => database.clone(),
        None => {
            let opened = py.detach(::cuberel::connect).map_err(|e| failed(py, e))?;
            SHARED.get_or_init(|| opened).clone()
        }
    };
    Connection { database }.sql(py, query, parameters)
}

/// An open database. Threads may share it.
#[pyclass(frozen, module = "cuberel")]
struct Connection {
    database: ::cuberel::Connection,
}

#[pymethods]
impl Connection {
    /// Run one SQL statement.
    ///
    /// A query's rows are computed as they are read; any other statement has
    /// taken effect when this returns. `parameters` is a list for `$1`, `$2`
    /// or a dict for `$name`.
    #[pyo3(signature = (query, parameters=None))]
    fn sql(
        &self,
        py: Python<'_>,
        query: &str,
        parameters: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Result> {
        let values = parameters.map(convert::parameters).transpose()?;
        let rows = wait(py, async {
            match values {
                Some(values) => self.database.sql_with_async(query, values).await,
                None => self.database.sql_async(query).await,
            }
        })?
        .map_err(|e| failed(py, e))?;
        Ok(Result {
            schema: rows.schema().clone(),
            state: Mutex::new(State {
                rows: Some(rows),
                ready: VecDeque::new(),
            }),
        })
    }

    /// Make `data` a table named `name`, in place of a table of that name.
    ///
    /// `data` is anything that exports Arrow: a pyarrow Table or RecordBatch,
    /// a Polars or pandas DataFrame, or a cuberel Result. It is gone with the
    /// connection; `CREATE TABLE ... AS SELECT * FROM name` keeps it.
    fn register(&self, py: Python<'_>, name: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let reader = reader(data)?;
        let schema = reader.schema();
        // The exporter may need the interpreter, so it stays attached.
        let batches = reader
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| UserError::new_err(e.to_string()))?;
        self.database
            .register(name, schema, batches)
            .map_err(|e| failed(py, e))
    }

    /// Which device queries use and why, as `(name, reason)`.
    #[getter]
    fn device(&self) -> (&'static str, &str) {
        let device = self.database.device();
        (device.name, &device.reason)
    }

    /// Stop every query of this connection, from another thread.
    fn interrupt(&self) {
        self.database.interrupt();
    }

    fn __repr__(&self) -> String {
        let device = self.database.device().name;
        let limit = self.database.memory().limit_bytes >> 20;
        format!("<cuberel.Connection device={device} memory_limit={limit}MiB>")
    }
}

/// Batches of any object with the Arrow PyCapsule interface.
fn reader(data: &Bound<'_, PyAny>) -> PyResult<RecordBatchStreamReader> {
    let method = "__arrow_c_stream__";
    let data = match data.hasattr(method)? {
        true => data.clone(),
        // A RecordBatch exports one array; pyarrow makes a stream of it.
        false if data.hasattr("__arrow_c_array__")? => {
            let pyarrow = data.py().import("pyarrow")?;
            let batch = pyarrow.call_method1("record_batch", (data,))?;
            let batches = PyList::new(data.py(), [batch])?;
            (pyarrow.getattr("Table")?).call_method1("from_batches", (batches,))?
        }
        false => {
            return Err(PyTypeError::new_err(format!(
                "cannot read Arrow data from {}; it has no {method}",
                data.get_type().name()?
            )));
        }
    };
    let capsule = data.call_method0(method)?;
    let capsule = capsule.cast::<PyCapsule>()?;
    let stream = capsule.pointer_checked(Some(STREAM))?.cast();
    // SAFETY: a capsule of this name holds an initialized stream, which this
    // moves out, leaving a released one for the capsule's destructor.
    let stream = unsafe { FFI_ArrowArrayStream::from_raw(stream.as_ptr()) };
    RecordBatchStreamReader::try_new(stream).map_err(|e| UserError::new_err(e.to_string()))
}

struct State {
    /// None when a reader took them, or after an error.
    rows: Option<Rows>,
    /// Batches read ahead, for `print`.
    ready: VecDeque<RecordBatch>,
}

/// The rows of a statement. They are computed while they are read, and can be
/// read once.
#[pyclass(frozen, module = "cuberel")]
struct Result {
    schema: SchemaRef,
    state: Mutex<State>,
}

impl Result {
    fn next(&self, py: Python<'_>) -> PyResult<Option<RecordBatch>> {
        let mut state = self.lock()?;
        if let Some(batch) = state.ready.pop_front() {
            return Ok(Some(batch));
        }
        let rows = state
            .rows
            .as_mut()
            .ok_or_else(|| UserError::new_err("the rows of this result were already read"))?;
        match wait(py, rows.next_batch()) {
            Ok(None) => Ok(None),
            Ok(Some(Ok(batch))) => Ok(Some(batch)),
            Ok(Some(Err(e))) => {
                state.rows = None;
                Err(failed(py, e))
            }
            // Ctrl-C: the rows would go on from the middle.
            Err(e) => {
                state.rows = None;
                Err(e)
            }
        }
    }

    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, State>> {
        self.state
            .try_lock()
            .map_err(|_| UserError::new_err("another thread reads this result"))
    }
}

/// Hands a result on as an Arrow stream, whose reader may be any thread.
struct Stream {
    schema: SchemaRef,
    ready: VecDeque<RecordBatch>,
    rows: Rows,
}

impl Iterator for Stream {
    type Item = std::result::Result<RecordBatch, ArrowError>;
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(batch) = self.ready.pop_front() {
            return Some(Ok(batch));
        }
        let batch = self.rows.next()?;
        Some(batch.map_err(|e| ArrowError::ExternalError(Box::new(e))))
    }
}

#[pymethods]
impl Result {
    /// The Arrow PyCapsule interface: `pyarrow.table(result)`,
    /// `polars.from_arrow(result)` and others read it without a copy.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        // The interface lets a producer ignore a wish it cannot meet.
        let _ = requested_schema;
        let mut state = self.lock()?;
        let rows = state
            .rows
            .take()
            .ok_or_else(|| UserError::new_err("the rows of this result were already read"))?;
        let stream = Stream {
            schema: self.schema.clone(),
            ready: std::mem::take(&mut state.ready),
            rows,
        };
        let schema = stream.schema.clone();
        let reader = RecordBatchIterator::new(stream, schema);
        let stream = FFI_ArrowArrayStream::new(Box::new(reader));
        PyCapsule::new_with_value(py, stream, STREAM)
    }

    /// All rows as a pyarrow Table.
    fn arrow<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        // Reading here, not in pyarrow, keeps Ctrl-C and the error types.
        let batches = slf.get().all(py)?;
        let pyarrow = py.import("pyarrow")?;
        let reader =
            RecordBatchIterator::new(batches.into_iter().map(Ok), slf.get().schema.clone());
        let capsule =
            PyCapsule::new_with_value(py, FFI_ArrowArrayStream::new(Box::new(reader)), STREAM)?;
        let reader = pyarrow.getattr("RecordBatchReader")?;
        reader
            .call_method1("_import_from_c_capsule", (capsule,))?
            .call_method0("read_all")
    }

    /// All rows as a pandas DataFrame. Needs pyarrow.
    fn df<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::arrow(slf)?.call_method0("to_pandas")
    }

    /// All rows as a Polars DataFrame.
    fn pl<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let table = Batches {
            schema: slf.get().schema.clone(),
            batches: slf.get().all(slf.py())?,
        };
        (slf.py().import("polars")?).call_method1("DataFrame", (table,))
    }

    /// All rows as a list of tuples of Python values.
    fn fetchall<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        let mut rows = Vec::new();
        while let Some(batch) = self.next(py)? {
            convert::rows(py, &batch, &mut rows)?;
        }
        Ok(rows)
    }

    /// The names of the columns.
    #[getter]
    fn columns(&self) -> Vec<String> {
        let fields = self.schema.fields().iter();
        fields.map(|field| field.name().clone()).collect()
    }

    /// The first rows as a table. They can still be read.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        if self.lock()?.rows.is_none() {
            return Ok("<cuberel.Result, already read>".into());
        }
        let mut seen = VecDeque::new();
        let mut count = 0;
        while count <= SHOWN {
            let Some(batch) = self.next(py)? else { break };
            count += batch.num_rows();
            seen.push_back(batch);
        }
        let text = convert::table(&self.schema, &seen, SHOWN);
        // In front of what was read ahead before.
        let mut state = self.lock()?;
        let later = std::mem::take(&mut state.ready);
        state.ready = seen.into_iter().chain(later).collect();
        text
    }
}

impl Result {
    fn all(&self, py: Python<'_>) -> PyResult<Vec<RecordBatch>> {
        let mut batches = Vec::new();
        while let Some(batch) = self.next(py)? {
            batches.push(batch);
        }
        Ok(batches)
    }
}

/// Finished batches for one reader.
#[pyclass(frozen)]
struct Batches {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
}

#[pymethods]
impl Batches {
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        let batches = self.batches.clone().into_iter().map(Ok);
        let reader = RecordBatchIterator::new(batches, self.schema.clone());
        let stream = FFI_ArrowArrayStream::new(Box::new(reader));
        PyCapsule::new_with_value(py, stream, STREAM)
    }
}

#[pymodule]
fn cuberel(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("Error", py.get_type::<Error>())?;
    module.add("UserError", py.get_type::<UserError>())?;
    module.add("ResourceError", py.get_type::<ResourceError>())?;
    module.add("InternalError", py.get_type::<InternalError>())?;
    module.add_class::<Connection>()?;
    module.add_class::<Result>()?;
    module.add_function(wrap_pyfunction!(connect, module)?)?;
    module.add_function(wrap_pyfunction!(sql, module)?)
}
