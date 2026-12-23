//! What the page times on the CPU and on the GPU. `examples/browser_workloads.rs`
//! runs the same outside a browser, so the two can be compared.
use cubecl::benchmark::Instant;
use cuberel::{
    Aggregate, AggregateValue, Batch, ColumnData, DataType, DeviceBatch, Error, Executor, Expr,
    HostColumn, Parameters, Pipeline, Schema, col, param, prepare,
};

const LANES: usize = 16;

/// A computation over the rows of [`Columns`]. None but the last returns rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Workload {
    /// `sum(amount) WHERE day < 180`, in integers.
    Sum,
    /// `sum(price * quantity * (1 - discount)) WHERE discount < 0.05`.
    Revenue,
    /// The sum of a polynomial of the price, 32 operations a row.
    Polynomial32,
    /// 120 operations a row.
    Polynomial120,
    /// The rows of `Revenue` instead of their sum.
    Rows,
}

impl Workload {
    pub const ALL: [Self; 5] = [
        Self::Sum,
        Self::Revenue,
        Self::Polynomial32,
        Self::Polynomial120,
        Self::Rows,
    ];
    /// Of the polynomial: each is a multiplication and an addition.
    fn terms(self) -> usize {
        match self {
            Self::Polynomial120 => 60,
            _ => 16,
        }
    }
}

pub struct Columns {
    day: Vec<i32>,
    amount: Vec<i32>,
    price: Vec<f32>,
    quantity: Vec<f32>,
    discount: Vec<f32>,
}

/// The sum, and how many rows the result has when it is not only the sum.
#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    pub value: f64,
    pub rows: usize,
}
impl Outcome {
    /// Sums in F32 depend on their order.
    pub fn agrees(&self, other: &Self) -> bool {
        self.rows == other.rows
            && (self.value - other.value).abs() <= 1e-3 * other.value.abs().max(1.0)
    }
}

impl Columns {
    /// `rows` is rounded up to a multiple of 16.
    pub fn new(rows: usize) -> Self {
        let rows = rows.next_multiple_of(LANES);
        let mut state = 0x9e37_79b9_u32;
        let mut random = |below: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state % below
        };
        let mut ints = |below| -> Vec<i32> { (0..rows).map(|_| random(below) as i32).collect() };
        let (day, amount, quantity, discount) = (ints(365), ints(10_000), ints(50), ints(11));
        let floats = |v: Vec<i32>, unit: f32| v.into_iter().map(|v| v as f32 * unit).collect();
        Self {
            price: amount.iter().map(|&v| v as f32 * 1e-4).collect(),
            quantity: floats(quantity, 1.0),
            discount: floats(discount, 0.01),
            day,
            amount,
        }
    }
    pub fn rows(&self) -> usize {
        self.day.len()
    }

    pub fn upload(&self, executor: &Executor) -> Result<DeviceBatch, Box<dyn std::error::Error>> {
        let batch = Batch::new(self.rows())
            .with_column("day", ColumnData::I32(&self.day))?
            .with_column("amount", ColumnData::I32(&self.amount))?
            .with_column("price", ColumnData::F32(&self.price))?
            .with_column("quantity", ColumnData::F32(&self.quantity))?
            .with_column("discount", ColumnData::F32(&self.discount))?;
        Ok(executor.upload(&batch)?)
    }

    /// Plain loops that LLVM turns into SIMD instructions.
    pub fn on_cpu(&self, workload: Workload, threads: usize) -> Outcome {
        let part = self.rows().div_ceil(threads).next_multiple_of(LANES);
        let run = |i: usize| {
            let (from, to) = (i * part, ((i + 1) * part).min(self.rows()));
            self.part(workload, from.min(to)..to)
        };
        if threads == 1 {
            return run(0);
        }
        std::thread::scope(|scope| {
            let parts: Vec<_> = (0..threads).map(|i| scope.spawn(move || run(i))).collect();
            parts.into_iter().fold(Outcome::default(), |all, part| {
                let part = part.join().unwrap();
                Outcome {
                    value: all.value + part.value,
                    rows: all.rows + part.rows,
                }
            })
        })
    }
    fn part(&self, workload: Workload, rows: std::ops::Range<usize>) -> Outcome {
        fn lanes<T>(values: &[T]) -> &[[T; LANES]] {
            values.as_chunks::<LANES>().0
        }
        let price = lanes(&self.price[rows.clone()]);
        let quantity = lanes(&self.quantity[rows.clone()]);
        let discount = lanes(&self.discount[rows.clone()]);
        let mut sums = [0.0_f32; LANES];
        match workload {
            Workload::Sum => {
                let mut total = 0_i64;
                let day = lanes(&self.day[rows.clone()]);
                // The sum of one block of rows fits I32.
                for (day, amount) in day.chunks(4096).zip(lanes(&self.amount[rows]).chunks(4096)) {
                    let mut sums = [0_i32; LANES];
                    for (day, amount) in day.iter().zip(amount) {
                        for i in 0..LANES {
                            // A mask: LLVM makes a branch of an `if` here.
                            sums[i] += amount[i] & -i32::from(day[i] < 180);
                        }
                    }
                    total += sums.iter().map(|&s| i64::from(s)).sum::<i64>();
                }
                return Outcome {
                    value: total as f64,
                    rows: 0,
                };
            }
            Workload::Revenue => {
                for ((p, q), d) in price.iter().zip(quantity).zip(discount) {
                    for i in 0..LANES {
                        let value = p[i] * q[i] * (1.0 - d[i]);
                        sums[i] += if d[i] < 0.05 { value } else { 0.0 };
                    }
                }
            }
            Workload::Polynomial32 | Workload::Polynomial120 => {
                for (p, d) in price.iter().zip(discount) {
                    let mut value = [1.0_f32; LANES];
                    for _ in 0..workload.terms() {
                        for i in 0..LANES {
                            value[i] = value[i] * p[i] + 0.5;
                        }
                    }
                    for i in 0..LANES {
                        sums[i] += if d[i] < 0.05 { value[i] } else { 0.0 };
                    }
                }
            }
            Workload::Rows => {
                let mut kept = vec![0.0; rows.len() + 1];
                let mut count = 0;
                for ((p, q), d) in price.iter().zip(quantity).zip(discount) {
                    for i in 0..LANES {
                        // Always written, but only counted when it is kept.
                        kept[count] = p[i] * q[i] * (1.0 - d[i]);
                        count += usize::from(d[i] < 0.05);
                    }
                }
                kept.truncate(count);
                return read(&std::hint::black_box(kept));
            }
        }
        Outcome {
            value: sums.iter().map(|&s| f64::from(s)).sum(),
            rows: 0,
        }
    }
}

/// The caller of a query looks at its rows, in both places.
fn read(values: &[f32]) -> Outcome {
    let mut sums = [0.0_f32; LANES];
    let (chunks, rest) = values.as_chunks::<LANES>();
    for chunk in chunks {
        for i in 0..LANES {
            sums[i] += chunk[i];
        }
    }
    Outcome {
        value: sums.iter().chain(rest).map(|&s| f64::from(s)).sum(),
        rows: values.len(),
    }
}

/// A [`Workload`] prepared for the device.
pub struct DeviceWorkload {
    pipeline: Pipeline,
    parameters: Parameters,
}
impl DeviceWorkload {
    pub fn new(workload: Workload) -> Result<Self, Box<dyn std::error::Error>> {
        let columns = [
            ("day", DataType::I32),
            ("amount", DataType::I32),
            ("price", DataType::F32),
            ("quantity", DataType::F32),
            ("discount", DataType::F32),
        ];
        let limits = [
            ("days", DataType::I32),
            ("one", DataType::F32),
            ("half", DataType::F32),
            ("limit", DataType::F32),
        ];
        let schema = Schema::new(&columns, &limits)?;
        let program = |expr: &Expr| -> Result<_, Error> { prepare(expr, &schema) };
        let revenue = col("price") * col("quantity") * (param("one") - col("discount"));
        let cheap = Pipeline::new().filter(program(&col("discount").lt(param("limit")))?);
        let pipeline = match workload {
            Workload::Sum => Pipeline::new()
                .filter(program(&col("day").lt(param("days")))?)
                .aggregate("sum", Aggregate::Sum(program(&col("amount"))?)),
            Workload::Revenue => cheap.aggregate("sum", Aggregate::Sum(program(&revenue)?)),
            Workload::Polynomial32 | Workload::Polynomial120 => {
                let value = (0..workload.terms())
                    .fold(param("one"), |v, _| v * col("price") + param("half"));
                cheap.aggregate("sum", Aggregate::Sum(program(&value)?))
            }
            Workload::Rows => cheap.project("revenue", program(&revenue)?),
        };
        Ok(Self {
            pipeline,
            parameters: Parameters::new()
                .with("days", 180_i32)?
                .with("one", 1.0_f32)?
                .with("half", 0.5_f32)?
                .with("limit", 0.05_f32)?,
        })
    }
    /// The result on the host, and the milliseconds to get it there.
    pub async fn run(
        &self,
        executor: &Executor,
        batch: &DeviceBatch,
    ) -> Result<(Outcome, f64), Box<dyn std::error::Error>> {
        let start = Instant::now();
        let result = executor
            .execute_pipeline(&self.pipeline, batch, &self.parameters)?
            .materialize_async()
            .await?;
        let outcome = match result.aggregates.first().map(|a| &a.value) {
            Some(AggregateValue::I64(sum)) => Outcome {
                value: sum.unwrap_or(0) as f64,
                rows: 0,
            },
            Some(AggregateValue::F32(sum)) => Outcome {
                value: sum.unwrap_or(0.0).into(),
                rows: 0,
            },
            Some(other) => return Err(format!("unexpected {other:?}").into()),
            None => match result.projections[0].data() {
                HostColumn::F32(column) => read(column.values()),
                other => return Err(format!("unexpected {other:?}").into()),
            },
        };
        Ok((outcome, start.elapsed().as_secs_f64() * 1e3))
    }
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}
