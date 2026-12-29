//! Prototype of cuberel in a browser. SQL runs on one thread, best that of a
//! worker; filters, aggregates and joins of integers run on WebGPU.
#![cfg(target_arch = "wasm32")]

use choice::{Choices, TRIES};
use cubecl::{
    Device,
    benchmark::Instant,
    device::WgpuDevice,
    wgpu::{
        AutoGraphicsApi, RuntimeOptions, WgpuSetup, try_init_setup_async,
        wgpu::web_sys::OffscreenCanvas,
    },
};
use cuberel::{
    AggregateReadbackMode, AggregateReductionMode, Executor, InputValidityMode,
    datafusion::{
        AdapterOptions, AggregateCompletionMode, ColumnCache, CubeExec, InputCache, JoinBuildCache,
        MAX_WINDOW_REQUESTS, ParquetTable, Placement::Device as OnGpu, THROUGHPUT_RADIX_SORT_ROWS,
        plan_in_steps, query_shape, register, uses_device, without_tasks,
    },
};
use datafusion::{
    arrow::{
        array::{ArrayRef, AsArray, Float32Array, Int32Array, RecordBatch, StringArray},
        compute::{SortColumn, cast, concat_batches, lexsort_to_indices, take_arrays},
        datatypes::{
            DataType::{self, Date32},
            FieldRef, Float32Type,
        },
        error::ArrowError,
        util::display::array_value_to_string,
    },
    catalog::TableProvider,
    common::{Result as DataFusionResult, TableReference},
    dataframe::DataFrame,
    datasource::MemTable,
    execution::{SessionStateBuilder, context::SQLOptions, object_store::ObjectStoreUrl},
    object_store::path::Path,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use draw::{Plot, Points};
use files::Blob;
use futures::future::{AbortHandle, Abortable};
use query::Query;
use std::{
    cell::{OnceCell, RefCell},
    sync::Arc,
    time::Duration,
};
use wasm_bindgen::{JsCast, prelude::*};
use workloads::{Columns, DeviceWorkload, Workload, median};

mod choice;
mod draw;
mod files;
mod interchange;
mod pace;
mod query;
mod trips;
mod workloads;

/// Rows of a batch of the table, and so of one device request.
const BATCH_ROWS: usize = 1 << 20;
/// Where the files of [`files::shared`] are.
const FILES: &str = "browser://files/";
/// Rows of a result that go to the page.
const SHOWN_ROWS: usize = 100;
/// GPU memory for the columns that stay there.
const RESIDENT_BYTES: u64 = 512 << 20;
/// Memory and GPU memory for the tables of joins that later queries use again.
const JOIN_BYTES: (u64, u64) = (256 << 20, 256 << 20);
/// Memory for the decoded columns of files. All of wasm has at most 4 GiB.
const COLUMN_BYTES: u64 = 1 << 30;

/// Rows of the table `products`.
const PRODUCTS: u32 = 20_000;

/// Where the operators run that a GPU can take.
#[wasm_bindgen]
#[derive(Clone, Copy)]
pub enum Place {
    Cpu,
    /// On the GPU, which gets the columns anew for every query.
    Gpu,
    /// On the GPU, where the columns of earlier queries are still in memory.
    GpuResident,
    /// On the CPU, or like [`Place::GpuResident`]: where earlier runs were faster.
    Best,
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(message: &str);
}

#[wasm_bindgen(start)]
fn start() {
    unsafe extern "C" {
        fn __wasm_call_ctors();
    }
    // SAFETY: once, before anything else. CubeCL registers its compiler in these
    // constructors; without this call, each call from the page runs them again.
    unsafe { __wasm_call_ctors() };
    std::panic::set_hook(Box::new(|panic| {
        let message = panic.to_string();
        console_error(&message);
        if let Some((_, error)) = message.split_once("wgpu error: ") {
            GPU_ERROR.with_borrow_mut(|first| _ = first.get_or_insert(error.to_string()));
        }
    }));
}

thread_local! {
    /// The first error of the running query that WebGPU did not return to its
    /// caller. The work it refused is skipped, and the results are wrong.
    static GPU_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// The outcome of `work`, unless WebGPU refused a part of it.
async fn guarded<T>(work: impl Future<Output = Result<T, JsError>>) -> Result<T, JsError> {
    GPU_ERROR.take();
    let result = work.await;
    match GPU_ERROR.take() {
        Some(error) => Err(JsError::new(&format!("WebGPU: {error}"))),
        None => result,
    }
}

fn failure(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}

/// The plan of a query that a session has read.
async fn planned(query: DataFusionResult<DataFrame>) -> Result<Arc<dyn ExecutionPlan>, JsError> {
    let plan = query.map_err(failure)?.create_physical_plan().await;
    plan.map(without_tasks).map_err(failure)
}

/// One query on one of the two sessions.
#[wasm_bindgen(getter_with_clone)]
pub struct Answer {
    pub columns: Vec<String>,
    /// The first rows, cell by cell.
    pub cells: Vec<String>,
    pub rows: usize,
    pub milliseconds: f64,
    pub plan: String,
    /// Whether it ran in one of the sessions with a GPU.
    pub gpu: bool,
    pub kernel_launches: u32,
    pub uploaded_bytes: f64,
    pub read_bytes: f64,
    batch: RecordBatch,
}

#[wasm_bindgen]
impl Answer {
    /// Whether both have the same rows, in any order.
    pub fn equals(&self, other: &Answer) -> bool {
        self.batch.columns() == other.batch.columns()
            || matches!((sorted(&self.batch), sorted(&other.batch)), (Ok(a), Ok(b)) if a == b)
    }
}

/// The columns of `batch`, with its rows in the order of their values.
fn sorted(batch: &RecordBatch) -> Result<Vec<ArrayRef>, ArrowError> {
    let columns = batch.columns().iter();
    let columns: Vec<_> = columns
        .map(|values| SortColumn {
            values: values.clone(),
            options: None,
        })
        .collect();
    take_arrays(batch.columns(), &lexsort_to_indices(&columns, None)?, None)
}

/// One [`Workload`] on both sides, without SQL: medians in milliseconds.
#[wasm_bindgen(getter_with_clone)]
pub struct Measurement {
    pub workload: String,
    pub cpu: f64,
    /// With the columns in GPU memory, until the result is back.
    pub gpu: f64,
    /// The first run, which compiles the kernels.
    pub gpu_first: f64,
    /// Of all columns.
    pub upload: f64,
    pub equal: bool,
}

/// What [`Database::draw`] has drawn.
#[wasm_bindgen(getter_with_clone)]
pub struct Drawing {
    pub columns: Vec<String>,
    /// The smallest and the largest value of x, then of y.
    pub bounds: Vec<f32>,
    pub rows: f64,
    /// Until the GPU has all it needs to draw.
    pub milliseconds: f64,
    /// Whether the rows stayed in GPU memory.
    pub direct: bool,
    /// From the GPU, by the query for the bounds as well.
    pub read_bytes: f64,
}

struct Gpu {
    executor: Executor,
    setup: WgpuSetup,
    uploading: SessionContext,
    resident: SessionContext,
}

/// Tables in one session for each [`Place`].
#[wasm_bindgen]
pub struct Database {
    cpu: SessionContext,
    /// Or why there is none.
    gpu: Result<Gpu, String>,
    /// Of the Parquet files, for all sessions.
    columns: ColumnCache,
    /// The running query.
    running: RefCell<Option<AbortHandle>>,
    /// For [`Place::Best`].
    choices: RefCell<Choices<Query>>,
    /// The query that runs to get the GPU ready.
    trying: RefCell<Option<AbortHandle>>,
    plot: RefCell<Option<Plot>>,
}

#[wasm_bindgen]
impl Database {
    /// Without WebGPU, `gpu_error` says why, and only [`Place::Cpu`] works.
    pub async fn open() -> Result<Database, JsError> {
        // Not the throughput preset, whose GROUP BY on the CPU spawns tasks.
        // The sessions differ only in where the operators run.
        let cpu = AdapterOptions::planning_only()
            .with_radix_sorts(THROUGHPUT_RADIX_SORT_ROWS)
            .with_direct_windows(true)
            .with_direct_recursion(true);
        let cpu = session(cpu, 8192)?;
        let gpu = match device().await {
            Ok((executor, setup)) => {
                // Each wait for the GPU takes a few milliseconds here.
                let few_waits = executor
                    .clone()
                    .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow)
                    .with_input_validity_mode(InputValidityMode::Compact)
                    .with_aggregate_readback_mode(AggregateReadbackMode::Batched);
                let options = AdapterOptions::with_executor(few_waits)
                    .with_aggregate_completion_mode(AggregateCompletionMode::Windowed)
                    .with_aggregate_window_requests(MAX_WINDOW_REQUESTS)
                    // With this, columns stored in 8 or 16 bits stay in GPU memory too.
                    .with_aggregate_request_rows(BATCH_ROWS)
                    .with_group_aggregate_placement(OnGpu)
                    .with_join_placement(OnGpu)
                    .with_radix_sorts(THROUGHPUT_RADIX_SORT_ROWS)
                    .with_direct_windows(true)
                    .with_direct_recursion(true);
                let cache = InputCache::new(RESIDENT_BYTES);
                let joins = JoinBuildCache::new(JOIN_BYTES.0, JOIN_BYTES.1, 16);
                Ok(Gpu {
                    uploading: session(options.clone(), BATCH_ROWS)?,
                    resident: session(
                        options.with_input_cache(cache).with_join_build_cache(joins),
                        BATCH_ROWS,
                    )?,
                    executor,
                    setup,
                })
            }
            Err(error) => Err(error),
        };
        Ok(Self {
            cpu,
            gpu,
            columns: ColumnCache::new(COLUMN_BYTES).with_array_rows(BATCH_ROWS),
            running: RefCell::default(),
            choices: RefCell::default(),
            trying: RefCell::default(),
            plot: RefCell::default(),
        })
    }

    fn sessions(&self) -> impl Iterator<Item = &SessionContext> {
        let gpu = self.gpu.iter().flat_map(|g| [&g.uploading, &g.resident]);
        std::iter::once(&self.cpu).chain(gpu)
    }

    /// The session for `place`, and its device.
    fn session(&self, place: Place) -> Result<(&SessionContext, Option<&Executor>), JsError> {
        match (place, &self.gpu) {
            (Place::Cpu, _) | (Place::Best, Err(_)) => Ok((&self.cpu, None)),
            (Place::Gpu, Ok(gpu)) => Ok((&gpu.uploading, Some(&gpu.executor))),
            (Place::GpuResident | Place::Best, Ok(gpu)) => Ok((&gpu.resident, Some(&gpu.executor))),
            (_, Err(error)) => Err(failure(error)),
        }
    }

    /// The table `sales` of made-up rows, and `products` with what it sells.
    pub fn add_sales(&self, rows: usize) -> Result<(), JsError> {
        for (name, batches) in [("sales", sales(rows)?), ("products", vec![products()?])] {
            let table = MemTable::try_new(batches[0].schema(), vec![batches]).map_err(failure)?;
            self.add(name, Arc::new(table))?;
        }
        Ok(())
    }

    /// The table `trips` of made-up taxi trips, for `demo.html`.
    pub fn add_trips(&self, rows: usize) -> Result<(), JsError> {
        let batches = trips::trips(rows, BATCH_ROWS).map_err(failure)?;
        let table = MemTable::try_new(batches[0].schema(), vec![batches]).map_err(failure)?;
        self.add("trips", Arc::new(table))?;
        Ok(())
    }

    /// A Parquet file as table `name`: a `File`, another `Blob`, or a URL.
    /// Queries read only the columns they need, and keep them. Returns the
    /// names and types of the file's columns.
    pub async fn add_parquet(&self, name: String, source: JsValue) -> Result<Vec<String>, JsError> {
        let files = files::shared();
        let file = file_of(&name);
        let before = files.entry(&Path::from(file.as_str())).ok();
        let open = async {
            let path = match source.as_string() {
                Some(url) => files.add_url(&file, &url).await.map_err(failure)?,
                None => files.add_blob(&file, source.unchecked_into::<Blob>()),
            };
            let url = format!("{FILES}{path}");
            let table = ParquetTable::try_new(&self.cpu.state(), url, self.columns.clone()).await;
            self.add(&name, Arc::new(table.map_err(failure)?))
        };
        let columns = open.await;
        if columns.is_err() {
            // An earlier table of this name still reads its file.
            files.restore(&Path::from(file.as_str()), before);
        }
        columns
    }

    /// The rows of an Arrow IPC stream or file as table `name`. Returns the
    /// names and types of the columns.
    pub fn add_arrow(&self, name: String, bytes: Vec<u8>) -> Result<Vec<String>, JsError> {
        let (schema, batches) = interchange::read(bytes, BATCH_ROWS).map_err(failure)?;
        let table = MemTable::try_new(schema, vec![batches]).map_err(failure)?;
        self.add(&name, Arc::new(table))
    }

    /// Forget the table `name`.
    pub fn remove(&self, name: &str) -> Result<(), JsError> {
        self.deregister(name)?;
        files::shared().restore(&Path::from(file_of(name)), None);
        Ok(())
    }

    /// The names of all tables.
    pub fn tables(&self) -> Vec<String> {
        let schema = self
            .cpu
            .catalog("datafusion")
            .and_then(|c| c.schema("public"));
        let mut names = schema.map(|s| s.table_names()).unwrap_or_default();
        names.sort();
        names
    }

    /// The table `name` as a Parquet file.
    pub async fn parquet(&self, name: String) -> Result<Vec<u8>, JsError> {
        let work = async {
            let table = self.cpu.table(TableReference::bare(name.as_str())).await;
            let plan = table.map_err(failure)?.create_physical_plan().await;
            let plan = plan.map_err(failure)?;
            let batches = collect(plan.clone(), self.cpu.task_ctx()).await;
            let batches = batches.map_err(failure)?;
            interchange::write_parquet(plan.schema(), &batches).map_err(failure)
        };
        self.cancellable(work).await
    }

    fn deregister(&self, name: &str) -> Result<(), JsError> {
        self.stop_trying();
        self.choices.borrow_mut().forget();
        for session in self.sessions() {
            let name = TableReference::bare(name);
            session.deregister_table(name).map_err(failure)?;
        }
        Ok(())
    }

    /// Register `table` in each session. Returns the names and types of its columns.
    fn add(&self, name: &str, table: Arc<dyn TableProvider>) -> Result<Vec<String>, JsError> {
        self.deregister(name)?;
        for session in self.sessions() {
            let name = TableReference::bare(name);
            session
                .register_table(name, table.clone())
                .map_err(failure)?;
        }
        let schema = table.schema();
        let columns = schema.fields().iter();
        Ok(columns
            .map(|f| format!("{} {}", f.name(), f.data_type()))
            .collect())
    }

    /// Stop the running query, which then fails.
    pub fn cancel(&self) {
        if let Some(running) = self.running.borrow_mut().take() {
            running.abort();
        }
    }

    #[wasm_bindgen(getter)]
    pub fn gpu_error(&self) -> Option<String> {
        self.gpu.as_ref().err().cloned()
    }

    /// One query at a time.
    pub async fn sql(&self, sql: String, place: Place) -> Result<Answer, JsError> {
        let query = Query::from(sql);
        let run = async |place| self.query(&query, place).await;
        self.cancellable(self.placed(&query, place, run)).await
    }

    /// The rows of one query as an Arrow IPC stream. `parameters` is an array
    /// for `$1` and `$2`, an object for `$name` and `$other`, or undefined.
    pub async fn arrow(
        &self,
        sql: String,
        place: Place,
        parameters: JsValue,
    ) -> Result<Vec<u8>, JsError> {
        let query = Query::new(sql, &parameters).map_err(failure)?;
        let run = async |place| {
            let (session, _) = self.session(place)?;
            let start = Instant::now();
            // A table that a statement creates would be in one session only.
            let only_queries = SQLOptions::new()
                .with_allow_ddl(false)
                .with_allow_dml(false)
                .with_allow_statements(false);
            let plan = planned(query.read(session, only_queries).await).await?;
            let batches = collect(plan.clone(), session.task_ctx()).await;
            let batches = batches.map_err(failure)?;
            let took = start.elapsed();
            let bytes = interchange::write(&plan.schema(), &batches).map_err(failure)?;
            Ok((bytes, took))
        };
        self.cancellable(self.placed(&query, place, run)).await
    }

    /// Get the GPU ready for a query that [`Place::Best`] ran on the CPU, for
    /// when nothing else is to be done: the next query stops it. Returns
    /// whether there may be more.
    pub async fn prepare(&self) -> bool {
        let next = self.choices.borrow().next();
        let (Some((shape, query, again)), Ok(gpu)) = (next, &self.gpu) else {
            return false;
        };
        let (handle, registration) = AbortHandle::new_pair();
        self.trying.replace(Some(handle));
        let run = async |session: &SessionContext| {
            let start = Instant::now();
            let plan = planned(query.read(session, SQLOptions::new()).await).await?;
            let rows = collect(plan, session.task_ctx()).await;
            rows.map(|_| start.elapsed()).map_err(failure)
        };
        let work = guarded(async {
            let read = async || query.read(&gpu.resident, SQLOptions::new()).await;
            let plan = async || planned(read().await).await;
            if !uses_device(&plan_in_steps(plan).await?) {
                return Ok(None);
            }
            if again {
                // Kept even if the next query stops the rest.
                let took = run(&self.cpu).await?;
                self.choices.borrow_mut().ran(shape, &query, false, took);
                if !self.choices.borrow().waits(shape) {
                    return Ok(None);
                }
            }
            let mut took = None;
            for _ in 0..TRIES {
                self.choices.borrow_mut().starts(shape);
                took = Some(run(&gpu.resident).await?);
            }
            Ok(took)
        });
        let tried = Abortable::new(pace::paced(work), registration).await;
        self.trying.replace(None);
        if let Ok(took) = tried {
            self.choices.borrow_mut().tried(shape, took.unwrap_or(None));
        }
        self.choices.borrow().next().is_some()
    }

    /// What `run` returns at `place`, besides how long it took there. For
    /// [`Place::Best`], that is where the query was faster, and the CPU if the
    /// GPU fails.
    async fn placed<T>(
        &self,
        query: &Query,
        place: Place,
        run: impl AsyncFn(Place) -> Result<(T, Duration), JsError>,
    ) -> Result<T, JsError> {
        let (Place::Best, Ok(_)) = (place, &self.gpu) else {
            return Ok(run(place).await?.0);
        };
        let Some(shape) = query_shape(&query.sql) else {
            return Ok(run(Place::Cpu).await?.0);
        };
        if self.choices.borrow().on_gpu(shape) {
            if let Ok((result, took)) = guarded(run(Place::GpuResident)).await {
                self.choices.borrow_mut().ran(shape, query, true, took);
                return Ok(result);
            }
            self.choices.borrow_mut().tried(shape, None);
        }
        let (result, took) = run(Place::Cpu).await?;
        self.choices.borrow_mut().ran(shape, query, false, took);
        Ok(result)
    }

    fn stop_trying(&self) {
        if let Some(trying) = self.trying.borrow_mut().take() {
            trying.abort();
        }
    }

    /// The canvas for [`Self::draw`], instead of an earlier one.
    pub fn set_canvas(&self, canvas: OffscreenCanvas) -> Result<(), JsError> {
        let gpu = self.gpu.as_ref().map_err(failure)?;
        self.plot.replace(Some(Plot::new(&gpu.setup, canvas)?));
        Ok(())
    }

    /// Draw a point for each row of a query with two numeric columns, x and y.
    /// `bounds` are the ends of the axes as in [`Drawing::bounds`], by default
    /// those of the rows.
    pub async fn draw(&self, sql: String, bounds: Option<Vec<f32>>) -> Result<Drawing, JsError> {
        self.cancellable(self.drawing(sql, bounds)).await
    }

    async fn cancellable<T>(
        &self,
        work: impl Future<Output = Result<T, JsError>>,
    ) -> Result<T, JsError> {
        self.stop_trying();
        let (handle, registration) = AbortHandle::new_pair();
        self.running.replace(Some(handle));
        let result = Abortable::new(pace::paced(guarded(work)), registration).await;
        self.running.replace(None);
        result.unwrap_or_else(|_| Err(JsError::new("the query was cancelled")))
    }

    async fn drawing(&self, sql: String, bounds: Option<Vec<f32>>) -> Result<Drawing, JsError> {
        let gpu = self.gpu.as_ref().map_err(failure)?;
        let before = gpu.executor.stats();
        let start = Instant::now();
        let session = &gpu.resident;
        let sql = sql.trim().trim_end_matches(';');
        let plan = planned(session.sql(sql).await).await?;
        let schema = plan.schema();
        let numeric = |f: &FieldRef| f.data_type().is_numeric() || f.data_type() == &Date32;
        if schema.fields().len() != 2 || !schema.fields().iter().all(numeric) {
            return Err(JsError::new("a drawing needs two numeric columns, x and y"));
        }
        let kept = match plan.downcast_ref::<CubeExec>() {
            Some(exec) => exec.collect_on_device(session.task_ctx()).await,
            None => Ok(None),
        };
        let kept = kept.map_err(failure)?;
        let direct = kept.is_some();
        let points = match kept {
            Some(batches) => {
                let client = Device::Wgpu(WgpuDevice::default()).client();
                let points = batches.iter().map(|b| Points::of_rows(&client, b));
                points.collect::<Result<Vec<_>, _>>()?
            }
            None => {
                let batches = collect(plan.clone(), session.task_ctx()).await;
                let batches = batches.map_err(failure)?;
                let batch = concat_batches(&schema, &batches).map_err(failure)?;
                let axis = |i| floats(batch.column(i)).map_err(failure);
                let (x, y) = (axis(0)?, axis(1)?);
                vec![Points::of_floats(&gpu.setup.device, &x, &y)]
            }
        };
        let bounds = match bounds {
            Some(bounds) => bounds,
            None => bounds_of(session, sql).await?,
        };
        let plot = self.plot.borrow();
        let plot = plot.as_ref().ok_or_else(|| JsError::new("no canvas"))?;
        let points: Vec<_> = points.into_iter().filter(|p| p.rows != 0).collect();
        let [x0, x1, y0, y1] = bounds[..] else {
            return Err(JsError::new("no bounds"));
        };
        plot.draw(&points, [x0, x1], [y0, y1])?;
        let after = gpu.executor.stats();
        Ok(Drawing {
            columns: schema.fields().iter().map(|f| f.name().clone()).collect(),
            bounds,
            rows: points.iter().map(|p| f64::from(p.rows)).sum(),
            milliseconds: start.elapsed().as_secs_f64() * 1e3,
            direct,
            read_bytes: (after.readback_bytes - before.readback_bytes) as f64,
        })
    }

    async fn query(&self, query: &Query, place: Place) -> Result<(Answer, Duration), JsError> {
        let (session, executor) = self.session(place)?;
        let before = executor.map(Executor::stats).unwrap_or_default();
        let start = Instant::now();
        let plan = planned(query.read(session, SQLOptions::new()).await).await?;
        let batches = collect(plan.clone(), session.task_ctx())
            .await
            .map_err(failure)?;
        let took = start.elapsed();
        let milliseconds = took.as_secs_f64() * 1e3;
        let after = executor.map(Executor::stats).unwrap_or_default();

        let batch = concat_batches(&plan.schema(), &batches).map_err(failure)?;
        let mut cells = Vec::new();
        for row in 0..batch.num_rows().min(SHOWN_ROWS) {
            for column in batch.columns() {
                cells.push(array_value_to_string(column, row).map_err(failure)?);
            }
        }
        let answer = Answer {
            columns: plan
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect(),
            cells,
            rows: batch.num_rows(),
            milliseconds,
            plan: displayable(plan.as_ref()).indent(true).to_string(),
            gpu: executor.is_some(),
            kernel_launches: (after.kernel_launches - before.kernel_launches) as u32,
            uploaded_bytes: (after.upload_bytes - before.upload_bytes) as f64,
            read_bytes: (after.readback_bytes - before.readback_bytes) as f64,
            batch,
        };
        Ok((answer, took))
    }

    /// Every [`Workload`] on `rows` rows, `runs` times.
    pub async fn measure(&self, rows: usize, runs: usize) -> Result<Vec<Measurement>, JsError> {
        guarded(self.measurements(rows, runs)).await
    }

    async fn measurements(&self, rows: usize, runs: usize) -> Result<Vec<Measurement>, JsError> {
        let executor = &self.gpu.as_ref().map_err(failure)?.executor;
        let client = Device::Wgpu(WgpuDevice::default()).client();
        let columns = Columns::new(rows);
        let mut uploads = Vec::new();
        for _ in 0..runs.min(5) {
            let start = Instant::now();
            columns.upload(executor).map_err(failure)?;
            client.sync().await.map_err(failure)?;
            uploads.push(start.elapsed().as_secs_f64() * 1e3);
        }
        let upload = median(uploads);
        let batch = columns.upload(executor).map_err(failure)?;
        let mut measurements = Vec::new();
        for workload in Workload::ALL {
            let device = DeviceWorkload::new(workload).map_err(failure)?;
            let (gpu_result, gpu_first) = device.run(executor, &batch).await.map_err(failure)?;
            let (mut cpu, mut gpu, mut equal) = (Vec::new(), Vec::new(), true);
            for _ in 0..runs {
                let start = Instant::now();
                let expected = columns.on_cpu(workload, 1);
                cpu.push(start.elapsed().as_secs_f64() * 1e3);
                let (outcome, ms) = device.run(executor, &batch).await.map_err(failure)?;
                gpu.push(ms);
                equal &= outcome.agrees(&expected) && gpu_result.agrees(&expected);
            }
            measurements.push(Measurement {
                workload: format!("{workload:?}"),
                cpu: median(cpu),
                gpu: median(gpu),
                gpu_first,
                upload,
                equal,
            });
        }
        Ok(measurements)
    }
}

thread_local! {
    /// CubeCL sets up a device once; later databases use the same one.
    static DEVICE: OnceCell<(Executor, WgpuSetup)> = const { OnceCell::new() };
}

/// The GPU of the browser, or why there is none.
async fn device() -> Result<(Executor, WgpuSetup), String> {
    if let Some(known) = DEVICE.with(|d| d.get().cloned()) {
        return Ok(known);
    }
    let device = WgpuDevice::default();
    let setup = try_init_setup_async::<AutoGraphicsApi>(&device, RuntimeOptions::default())
        .await
        .map_err(|e| e.to_string())?;
    let executor = Executor::new(Device::Wgpu(device).client()).map_err(|e| e.to_string())?;
    Ok(DEVICE.with(|d| d.get_or_init(|| (executor, setup)).clone()))
}

/// The name of the file of a table. Any table has one of its own, that is the
/// same in a URL.
fn file_of(table: &str) -> String {
    let mut file = String::new();
    for c in table.chars() {
        match c {
            '0'..='9' | 'A'..='Z' | 'a'..='z' | '_' | '-' => file.push(c),
            other => file += &format!(".{:x}.", other as u32),
        }
    }
    file + ".parquet"
}

/// The smallest and the largest value of the first column, then of the second.
async fn bounds_of(session: &SessionContext, sql: &str) -> Result<Vec<f32>, JsError> {
    let bounds = format!("SELECT min(x), max(x), min(y), max(y) FROM ({sql}) AS t(x, y)");
    let bounds = session.sql(&bounds).await.map_err(failure)?;
    let bounds = bounds.collect().await.map_err(failure)?;
    let bounds = concat_batches(&bounds[0].schema(), &bounds).map_err(failure)?;
    let bounds = bounds.columns().iter().map(|c| Ok(floats(c)?[0]));
    bounds.collect::<Result<_, ArrowError>>().map_err(failure)
}

/// The numbers of a column, NaN for NULL.
fn floats(column: &ArrayRef) -> Result<Vec<f32>, ArrowError> {
    // Only integers can be cast from a date.
    let days = match column.data_type() {
        Date32 => cast(column, &DataType::Int32)?,
        _ => column.clone(),
    };
    let values = cast(&days, &DataType::Float32)?;
    let values = values.as_primitive::<Float32Type>().iter();
    Ok(values.map(|v| v.unwrap_or(f32::NAN)).collect())
}

fn session(options: AdapterOptions, batch_rows: usize) -> Result<SessionContext, JsError> {
    // There is no runtime to spawn the tasks of further partitions on.
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(batch_rows);
    let builder = SessionStateBuilder::new()
        .with_default_features()
        .with_config(config);
    let session = SessionContext::new_with_state(register(builder, options).build());
    let url = ObjectStoreUrl::parse(FILES).map_err(failure)?;
    session.register_object_store(url.as_ref(), files::shared());
    Ok(session)
}

/// One row for each product of [`sales`].
fn products() -> Result<RecordBatch, JsError> {
    let ids = 0..PRODUCTS as i32;
    let column = |values: Vec<i32>| Arc::new(Int32Array::from(values)) as ArrayRef;
    let batch = RecordBatch::try_from_iter([
        ("product_id", column(ids.clone().collect())),
        ("category", column(ids.clone().map(|i| i % 37).collect())),
        ("cost", column(ids.map(|i| i * 7 % 5000).collect())),
    ]);
    batch.map_err(failure)
}

/// The same made-up rows every time.
fn sales(rows: usize) -> Result<Vec<RecordBatch>, JsError> {
    const CITIES: [&str; 5] = ["Beijing", "Shanghai", "Shenzhen", "Hangzhou", "Chengdu"];
    let mut state = 0x9e37_79b9_u32;
    let mut random = |below: u32| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state % below) as i32
    };
    let mut batches = Vec::new();
    for start in (0..rows.max(1)).step_by(BATCH_ROWS) {
        let ids = start..rows.min(start + BATCH_ROWS);
        let mut ints = |below| -> ArrayRef {
            Arc::new(Int32Array::from_iter_values(
                ids.clone().map(|_| random(below)),
            ))
        };
        let (day, amount, fee, city) = (ints(365), ints(10_000), ints(100), ints(5));
        let product = ints(PRODUCTS);
        let city = city.as_any().downcast_ref::<Int32Array>().unwrap();
        let id = Int32Array::from_iter_values(ids.clone().map(|i| i as i32));
        let price = Float32Array::from_iter_values(ids.clone().map(|i| (i % 997) as f32 * 0.5));
        let city = StringArray::from_iter_values(city.values().iter().map(|&c| CITIES[c as usize]));
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(id) as ArrayRef),
            ("day", day),
            ("amount", amount),
            ("fee", fee),
            ("price", Arc::new(price)),
            ("city", Arc::new(city)),
            ("product", product),
        ]);
        batches.push(batch.map_err(failure)?);
    }
    Ok(batches)
}
