//! Prototype of cuberel in a browser. SQL runs on one thread, best that of a
//! worker; filters, aggregates and joins of 32-bit integers run on WebGPU.
#![cfg(target_arch = "wasm32")]

use cubecl::{
    Device,
    benchmark::Instant,
    device::WgpuDevice,
    wgpu::{AutoGraphicsApi, RuntimeOptions, try_init_setup_async},
};
use cuberel::{
    AggregateReadbackMode, AggregateReductionMode, Executor, InputValidityMode,
    datafusion::{
        AdapterOptions, AggregateCompletionMode, ColumnCache, InputCache, MAX_WINDOW_REQUESTS,
        ParquetTable, Placement::Device as OnGpu, register,
    },
};
use datafusion::{
    arrow::{
        array::{ArrayRef, Float32Array, Int32Array, RecordBatch, StringArray},
        compute::{SortColumn, concat_batches, lexsort_to_indices, take_arrays},
        error::ArrowError,
        util::display::array_value_to_string,
    },
    catalog::TableProvider,
    common::TableReference,
    datasource::MemTable,
    execution::{SessionStateBuilder, object_store::ObjectStoreUrl},
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use files::Blob;
use futures::future::{AbortHandle, Abortable};
use std::{
    cell::{OnceCell, RefCell},
    sync::Arc,
};
use wasm_bindgen::{JsCast, prelude::*};
use workloads::{Columns, DeviceWorkload, Workload, median};

mod files;
mod pace;
mod workloads;

/// Rows of a batch of the table, and so of one device request.
const BATCH_ROWS: usize = 1 << 20;
/// Where the files of [`files::shared`] are.
const FILES: &str = "browser://files/";
/// Rows of a result that go to the page.
const SHOWN_ROWS: usize = 100;
/// GPU memory for the columns that stay there.
const RESIDENT_BYTES: u64 = 512 << 20;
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

/// One query on one of the two sessions.
#[wasm_bindgen(getter_with_clone)]
pub struct Answer {
    pub columns: Vec<String>,
    /// The first rows, cell by cell.
    pub cells: Vec<String>,
    pub rows: usize,
    pub milliseconds: f64,
    pub plan: String,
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

struct Gpu {
    executor: Executor,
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
}

#[wasm_bindgen]
impl Database {
    /// Without WebGPU, `gpu_error` says why, and only [`Place::Cpu`] works.
    pub async fn open() -> Result<Database, JsError> {
        // Not the throughput preset, whose GROUP BY on the CPU spawns tasks.
        // The sessions differ only in where the operators run.
        let cpu = session(AdapterOptions::planning_only(), 8192)?;
        let gpu = match device().await {
            Ok(executor) => {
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
                    .with_join_placement(OnGpu);
                let cache = InputCache::new(RESIDENT_BYTES);
                Ok(Gpu {
                    uploading: session(options.clone(), BATCH_ROWS)?,
                    resident: session(options.with_input_cache(cache), BATCH_ROWS)?,
                    executor,
                })
            }
            Err(error) => Err(error),
        };
        Ok(Self {
            cpu,
            gpu,
            columns: ColumnCache::new(COLUMN_BYTES).with_array_rows(BATCH_ROWS),
            running: RefCell::default(),
        })
    }

    fn sessions(&self) -> impl Iterator<Item = &SessionContext> {
        let gpu = self.gpu.iter().flat_map(|g| [&g.uploading, &g.resident]);
        std::iter::once(&self.cpu).chain(gpu)
    }

    /// The table `sales` of made-up rows, and `products` with what it sells.
    pub fn add_sales(&self, rows: usize) -> Result<(), JsError> {
        for (name, batches) in [("sales", sales(rows)?), ("products", vec![products()?])] {
            let table = MemTable::try_new(batches[0].schema(), vec![batches]).map_err(failure)?;
            self.add(name, Arc::new(table))?;
        }
        Ok(())
    }

    /// A Parquet file as table `name`: a `File`, another `Blob`, or a URL.
    /// Queries read only the columns they need, and keep them. Returns the
    /// names and types of the file's columns.
    pub async fn add_parquet(&self, name: String, source: JsValue) -> Result<Vec<String>, JsError> {
        let files = files::shared();
        let file = format!("{name}.parquet");
        let path = match source.as_string() {
            Some(url) => files.add_url(&file, &url).await.map_err(failure)?,
            None => files.add_blob(&file, source.unchecked_into::<Blob>()),
        };
        let url = format!("{FILES}{path}");
        let table = ParquetTable::try_new(&self.cpu.state(), url, self.columns.clone()).await;
        let table: Arc<dyn TableProvider> = Arc::new(table.map_err(failure)?);
        let schema = table.schema();
        let columns = schema
            .fields()
            .iter()
            .map(|f| format!("{} {}", f.name(), f.data_type()));
        let columns = columns.collect();
        self.add(&name, table)?;
        Ok(columns)
    }

    fn add(&self, name: &str, table: Arc<dyn TableProvider>) -> Result<(), JsError> {
        for session in self.sessions() {
            let name = TableReference::bare(name);
            session.deregister_table(name.clone()).map_err(failure)?;
            session
                .register_table(name, table.clone())
                .map_err(failure)?;
        }
        Ok(())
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
        let (handle, registration) = AbortHandle::new_pair();
        self.running.replace(Some(handle));
        let query = pace::paced(guarded(self.query(sql, place)));
        let result = Abortable::new(query, registration).await;
        self.running.replace(None);
        result.unwrap_or_else(|_| Err(JsError::new("the query was cancelled")))
    }

    async fn query(&self, sql: String, place: Place) -> Result<Answer, JsError> {
        let (session, executor) = match (place, &self.gpu) {
            (Place::Cpu, _) => (&self.cpu, None),
            (Place::Gpu, Ok(gpu)) => (&gpu.uploading, Some(&gpu.executor)),
            (Place::GpuResident, Ok(gpu)) => (&gpu.resident, Some(&gpu.executor)),
            (_, Err(error)) => return Err(failure(error)),
        };
        let before = executor.map(Executor::stats).unwrap_or_default();
        let start = Instant::now();
        let plan = session.sql(&sql).await.map_err(failure)?;
        let plan = plan.create_physical_plan().await.map_err(failure)?;
        let batches = collect(plan.clone(), session.task_ctx())
            .await
            .map_err(failure)?;
        let milliseconds = start.elapsed().as_secs_f64() * 1e3;
        let after = executor.map(Executor::stats).unwrap_or_default();

        let batch = concat_batches(&plan.schema(), &batches).map_err(failure)?;
        let mut cells = Vec::new();
        for row in 0..batch.num_rows().min(SHOWN_ROWS) {
            for column in batch.columns() {
                cells.push(array_value_to_string(column, row).map_err(failure)?);
            }
        }
        Ok(Answer {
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
            kernel_launches: (after.kernel_launches - before.kernel_launches) as u32,
            uploaded_bytes: (after.upload_bytes - before.upload_bytes) as f64,
            read_bytes: (after.readback_bytes - before.readback_bytes) as f64,
            batch,
        })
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
    static EXECUTOR: OnceCell<Executor> = const { OnceCell::new() };
}

/// The GPU of the browser, or why there is none.
async fn device() -> Result<Executor, String> {
    if let Some(executor) = EXECUTOR.with(|e| e.get().cloned()) {
        return Ok(executor);
    }
    let device = WgpuDevice::default();
    try_init_setup_async::<AutoGraphicsApi>(&device, RuntimeOptions::default())
        .await
        .map_err(|e| e.to_string())?;
    let executor = Executor::new(Device::Wgpu(device).client()).map_err(|e| e.to_string())?;
    Ok(EXECUTOR.with(|e| e.get_or_init(|| executor).clone()))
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
