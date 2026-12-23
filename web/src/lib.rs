//! Prototype of cuberel in a browser. SQL runs on the only thread of the page;
//! filters and projections of 32-bit integers run on WebGPU.
#![cfg(target_arch = "wasm32")]

use cubecl::{
    Device,
    benchmark::Instant,
    device::WgpuDevice,
    wgpu::{AutoGraphicsApi, RuntimeOptions, try_init_setup_async},
};
use cuberel::{
    Batch, ColumnData, DataType as DeviceType, Executor, Parameters, Pipeline, Schema, col,
    datafusion::{AdapterOptions, InputCache, register},
    param, prepare,
};
use datafusion::{
    arrow::{
        array::{ArrayRef, Float32Array, Int32Array, RecordBatch, StringArray},
        compute::concat_batches,
        util::display::array_value_to_string,
    },
    datasource::MemTable,
    execution::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::{cell::OnceCell, sync::Arc};
use wasm_bindgen::prelude::*;

/// Rows of a batch of the table, and so of one device request.
const BATCH_ROWS: usize = 1 << 20;
/// Rows of a result that go to the page.
const SHOWN_ROWS: usize = 100;
/// GPU memory for the columns that stay there.
const RESIDENT_BYTES: u64 = 512 << 20;

/// Where filters and projections run.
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
    std::panic::set_hook(Box::new(|panic| console_error(&panic.to_string())));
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
    /// Whether both have the same rows in the same order.
    pub fn equals(&self, other: &Answer) -> bool {
        self.batch.columns() == other.batch.columns()
    }
}

/// The same computation on both sides, without SQL.
#[wasm_bindgen]
pub struct Comparison {
    pub rows: usize,
    pub cpu_milliseconds: f64,
    pub upload_milliseconds: f64,
    /// Without the upload.
    pub gpu_milliseconds: f64,
    pub equal: bool,
}

struct Gpu {
    executor: Executor,
    uploading: SessionContext,
    resident: SessionContext,
}

/// The table `sales` in one session for each [`Place`].
#[wasm_bindgen]
pub struct Database {
    cpu: SessionContext,
    /// Or why there is none.
    gpu: Result<Gpu, String>,
}

#[wasm_bindgen]
impl Database {
    /// Without WebGPU, `gpu_error` says why, and only [`Place::Cpu`] works.
    pub async fn open(rows: usize) -> Result<Database, JsError> {
        let batches = sales(rows)?;
        // Not the throughput preset, whose GROUP BY spawns tasks. The sessions
        // differ only in where filters and projections run.
        let cpu = session(AdapterOptions::planning_only(), 8192, &batches)?;
        let gpu = match device().await {
            Ok(executor) => {
                let options = AdapterOptions::with_executor(executor.clone());
                let cache = InputCache::new(RESIDENT_BYTES);
                Ok(Gpu {
                    uploading: session(options.clone(), BATCH_ROWS, &batches)?,
                    resident: session(options.with_input_cache(cache), BATCH_ROWS, &batches)?,
                    executor,
                })
            }
            Err(error) => Err(error),
        };
        Ok(Self { cpu, gpu })
    }

    #[wasm_bindgen(getter)]
    pub fn gpu_error(&self) -> Option<String> {
        self.gpu.as_ref().err().cloned()
    }

    pub async fn sql(&self, sql: String, place: Place) -> Result<Answer, JsError> {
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

    /// `price * quantity * (1 - discount)` of the rows with `discount < 0.05`,
    /// in `F32`. SQL keeps floating-point arithmetic on the CPU, so this uses
    /// the device API below it.
    pub async fn revenue(&self, rows: usize) -> Result<Comparison, JsError> {
        let executor = &self.gpu.as_ref().map_err(failure)?.executor;
        let price: Vec<f32> = (0..rows).map(|i| (i % 9973) as f32 * 0.25).collect();
        let quantity: Vec<f32> = (0..rows).map(|i| (i % 50 + 1) as f32).collect();
        let discount: Vec<f32> = (0..rows).map(|i| (i % 11) as f32 * 0.01).collect();

        let start = Instant::now();
        let expected: Vec<f32> = (0..rows)
            .filter(|&i| discount[i] < 0.05)
            .map(|i| price[i] * quantity[i] * (1.0 - discount[i]))
            .collect();
        let cpu_milliseconds = start.elapsed().as_secs_f64() * 1e3;

        let f32s = [
            ("price", DeviceType::F32),
            ("quantity", DeviceType::F32),
            ("discount", DeviceType::F32),
        ];
        let limits = [("one", DeviceType::F32), ("limit", DeviceType::F32)];
        let schema = Schema::new(&f32s, &limits).map_err(failure)?;
        let filter = prepare(&col("discount").lt(param("limit")), &schema).map_err(failure)?;
        let revenue = col("price") * col("quantity") * (param("one") - col("discount"));
        let revenue = prepare(&revenue, &schema).map_err(failure)?;
        let batch = Batch::new(rows)
            .with_column("price", ColumnData::F32(&price))
            .and_then(|b| b.with_column("quantity", ColumnData::F32(&quantity)))
            .and_then(|b| b.with_column("discount", ColumnData::F32(&discount)))
            .map_err(failure)?;
        let parameters = Parameters::new()
            .with("one", 1.0_f32)
            .and_then(|p| p.with("limit", 0.05_f32))
            .map_err(failure)?;
        let pipeline = Pipeline::new().filter(filter).project("revenue", revenue);
        let start = Instant::now();
        let batch = executor.upload(&batch).map_err(failure)?;
        let client = Device::Wgpu(WgpuDevice::default()).client();
        client.sync().await.map_err(failure)?;
        let upload_milliseconds = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let result = executor
            .execute_pipeline(&pipeline, &batch, &parameters)
            .map_err(failure)?
            .materialize_async()
            .await
            .map_err(failure)?;
        let gpu_milliseconds = start.elapsed().as_secs_f64() * 1e3;

        let cuberel::HostColumn::F32(column) = result.projections[0].data() else {
            return Err(failure("the projection is not F32"));
        };
        let actual = column.values();
        Ok(Comparison {
            rows: actual.len(),
            cpu_milliseconds,
            upload_milliseconds,
            gpu_milliseconds,
            // WGSL allows a few units in the last place.
            equal: actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() <= b.abs() * 1e-6),
        })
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

fn session(
    options: AdapterOptions,
    batch_rows: usize,
    batches: &[RecordBatch],
) -> Result<SessionContext, JsError> {
    // There is no runtime to spawn the tasks of further partitions on.
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(batch_rows);
    let builder = SessionStateBuilder::new()
        .with_default_features()
        .with_config(config);
    let session = SessionContext::new_with_state(register(builder, options).build());
    let table = MemTable::try_new(batches[0].schema(), vec![batches.to_vec()]).map_err(failure)?;
    session
        .register_table("sales", Arc::new(table))
        .map_err(failure)?;
    Ok(session)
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
        ]);
        batches.push(batch.map_err(failure)?);
    }
    Ok(batches)
}
