//! TPC-H data, queries and plan coverage shared by `examples/tpch.rs` and
//! `tests/tpch.rs`. See `docs/experiments/tpch-plan.md`.
#![allow(dead_code)]

use cuberel::datafusion::{AdapterOptions, Placement, placement_report};
use datafusion::{
    arrow::{array::RecordBatch, datatypes::SchemaRef, error::ArrowError},
    common::Result,
    datasource::{MemTable, memory::MemorySourceConfig, source::DataSourceExec},
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::SessionContext,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use tpchgen::generators::{
    CustomerGenerator, LineItemGenerator, NationGenerator, OrderGenerator, PartGenerator,
    PartSuppGenerator, RegionGenerator, SupplierGenerator,
};
use tpchgen_arrow::{
    CustomerArrow, LineItemArrow, NationArrow, OrderArrow, PartArrow, PartSuppArrow, RegionArrow,
    SupplierArrow,
};

/// The 22 queries, `QUERIES[n - 1]` is Qn.
pub const QUERIES: [&str; 22] = [
    include_str!("../../benchmarks/tpch/q01.sql"),
    include_str!("../../benchmarks/tpch/q02.sql"),
    include_str!("../../benchmarks/tpch/q03.sql"),
    include_str!("../../benchmarks/tpch/q04.sql"),
    include_str!("../../benchmarks/tpch/q05.sql"),
    include_str!("../../benchmarks/tpch/q06.sql"),
    include_str!("../../benchmarks/tpch/q07.sql"),
    include_str!("../../benchmarks/tpch/q08.sql"),
    include_str!("../../benchmarks/tpch/q09.sql"),
    include_str!("../../benchmarks/tpch/q10.sql"),
    include_str!("../../benchmarks/tpch/q11.sql"),
    include_str!("../../benchmarks/tpch/q12.sql"),
    include_str!("../../benchmarks/tpch/q13.sql"),
    include_str!("../../benchmarks/tpch/q14.sql"),
    include_str!("../../benchmarks/tpch/q15.sql"),
    include_str!("../../benchmarks/tpch/q16.sql"),
    include_str!("../../benchmarks/tpch/q17.sql"),
    include_str!("../../benchmarks/tpch/q18.sql"),
    include_str!("../../benchmarks/tpch/q19.sql"),
    include_str!("../../benchmarks/tpch/q20.sql"),
    include_str!("../../benchmarks/tpch/q21.sql"),
    include_str!("../../benchmarks/tpch/q22.sql"),
];

/// One generated table: `partitions[i]` is MemTable partition `i`.
#[derive(Clone)]
pub struct Table {
    pub name: &'static str,
    pub schema: SchemaRef,
    pub partitions: Vec<Vec<RecordBatch>>,
}

impl Table {
    pub fn rows(&self) -> usize {
        self.partitions
            .iter()
            .flatten()
            .map(RecordBatch::num_rows)
            .sum()
    }
}

fn collect_parts<I>(
    columns: Option<&BTreeSet<String>>,
    name: &'static str,
    schema: SchemaRef,
    parts: usize,
    make: impl Fn(i32, i32) -> I,
) -> Table
where
    I: Iterator<Item = std::result::Result<RecordBatch, ArrowError>>,
{
    let indices: Vec<_> = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, field)| columns.is_none_or(|set| set.contains(field.name())))
        .map(|(i, _)| i)
        .collect();
    let schema = Arc::new(schema.project(&indices).expect("valid input columns"));
    let parts = parts.max(1) as i32;
    let partitions = (1..=parts)
        .filter(|_| !indices.is_empty())
        .map(|part| {
            make(part, parts)
                .map(|b| {
                    b.expect("tpchgen batch")
                        .project(&indices)
                        .expect("input projection")
                })
                .collect()
        })
        .collect();
    Table {
        name,
        schema,
        partitions,
    }
}

/// Generate all eight tables at `scale` with `partitions` MemTable partitions
/// (nation and region always have one) and at most `batch_rows` rows per batch.
/// tpchgen splits a table into parts deterministically, so the data does not
/// depend on `partitions`.
pub fn generate(scale: f64, partitions: usize, batch_rows: usize) -> Vec<Table> {
    generate_columns(scale, partitions, batch_rows, None)
}

/// Keep only the requested source fields in memory during generation.
/// For the fixed benchmark SQL with explicit column references only.
pub fn generate_columns(
    scale: f64,
    partitions: usize,
    batch_rows: usize,
    columns: Option<&BTreeSet<String>>,
) -> Vec<Table> {
    let b = batch_rows;
    vec![
        collect_parts(columns, "nation", NationArrow::schema_ref(), 1, |_, _| {
            NationArrow::new(NationGenerator::new(scale, 1, 1)).with_batch_size(b)
        }),
        collect_parts(columns, "region", RegionArrow::schema_ref(), 1, |_, _| {
            RegionArrow::new(RegionGenerator::new(scale, 1, 1)).with_batch_size(b)
        }),
        collect_parts(
            columns,
            "part",
            PartArrow::schema_ref(),
            partitions,
            |p, n| PartArrow::new(PartGenerator::new(scale, p, n)).with_batch_size(b),
        ),
        collect_parts(
            columns,
            "supplier",
            SupplierArrow::schema_ref(),
            partitions,
            |p, n| SupplierArrow::new(SupplierGenerator::new(scale, p, n)).with_batch_size(b),
        ),
        collect_parts(
            columns,
            "partsupp",
            PartSuppArrow::schema_ref(),
            partitions,
            |p, n| PartSuppArrow::new(PartSuppGenerator::new(scale, p, n)).with_batch_size(b),
        ),
        collect_parts(
            columns,
            "customer",
            CustomerArrow::schema_ref(),
            partitions,
            |p, n| CustomerArrow::new(CustomerGenerator::new(scale, p, n)).with_batch_size(b),
        ),
        collect_parts(
            columns,
            "orders",
            OrderArrow::schema_ref(),
            partitions,
            |p, n| OrderArrow::new(OrderGenerator::new(scale, p, n)).with_batch_size(b),
        ),
        collect_parts(
            columns,
            "lineitem",
            LineItemArrow::schema_ref(),
            partitions,
            |p, n| LineItemArrow::new(LineItemGenerator::new(scale, p, n)).with_batch_size(b),
        ),
    ]
    .into_iter()
    .filter(|table| !table.partitions.is_empty())
    .collect()
}

/// Register every table as an immutable MemTable (the snapshot device
/// placement needs for its row bounds).
pub fn register_tables(ctx: &SessionContext, tables: &[Table]) -> Result<()> {
    for t in tables {
        ctx.register_table(
            t.name,
            Arc::new(MemTable::try_new(t.schema.clone(), t.partitions.clone())?),
        )?;
    }
    Ok(())
}

/// A planned and executed query.
pub struct Run {
    pub plan: Arc<dyn ExecutionPlan>,
    pub batches: Vec<RecordBatch>,
    /// SQL parsing through physical optimization (adapter rewrite included).
    pub plan_ms: f64,
}

pub async fn run(ctx: &SessionContext, sql: &str) -> Result<Run> {
    let start = std::time::Instant::now();
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let plan_ms = start.elapsed().as_secs_f64() * 1e3;
    let batches = collect(plan.clone(), ctx.task_ctx()).await?;
    Ok(Run {
        plan,
        batches,
        plan_ms,
    })
}

/// Output schema (names and types, no metadata) and rows as display strings,
/// in output order. Every TPC-H query orders its output or returns one row.
pub fn canonical(plan: &Arc<dyn ExecutionPlan>, batches: &[RecordBatch]) -> Vec<String> {
    canonical_rows(&plan.schema(), batches)
}

/// The connection API exposes the output schema without the physical plan.
pub fn canonical_rows(schema: &SchemaRef, batches: &[RecordBatch]) -> Vec<String> {
    use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
    let mut out = vec![
        schema
            .fields()
            .iter()
            .map(|f| format!("{}:{}", f.name(), f.data_type()))
            .collect::<Vec<_>>()
            .join("|"),
    ];
    let options = FormatOptions::default().with_null("NULL");
    for batch in batches {
        let formatters: Vec<_> = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options).expect("formatter"))
            .collect();
        for row in 0..batch.num_rows() {
            out.push(
                formatters
                    .iter()
                    .map(|f| f.value(row).to_string())
                    .collect::<Vec<_>>()
                    .join("|"),
            );
        }
    }
    out
}

/// The first differing line of two canonical results, or `None` if equal.
pub fn first_difference(expected: &[String], actual: &[String]) -> Option<String> {
    if expected == actual {
        return None;
    }
    let i = expected
        .iter()
        .zip(actual)
        .position(|(a, b)| a != b)
        .unwrap_or(expected.len().min(actual.len()));
    Some(format!(
        "line {i} of {} expected / {} actual:\n  expected: {:?}\n  actual:   {:?}",
        expected.len(),
        actual.len(),
        expected.get(i),
        actual.get(i)
    ))
}

/// Device coverage of one executed plan (A2).
#[derive(Clone, Debug, Default)]
pub struct Coverage {
    /// Physical operators, excluding Cuberel nodes.
    pub cpu_operators: usize,
    /// Cuberel nodes by name.
    pub device_nodes: BTreeMap<String, usize>,
    /// Rows the plan's sources produced.
    pub scanned_rows: u64,
    /// Rows Cuberel nodes consumed.
    pub device_input_rows: u64,
    /// Candidates left on CPU, by `Unsupported` code.
    pub rejections: BTreeMap<String, usize>,
    /// Distinct `node: detail` texts per rejection code.
    pub rejection_details: BTreeMap<String, BTreeSet<String>>,
    /// `fragment_id code: node: detail` for every candidate left on CPU, in
    /// plan order.
    pub cpu_decisions: Vec<String>,
}

impl Coverage {
    pub fn device_operators(&self) -> usize {
        self.device_nodes.values().sum()
    }
}

fn metric(plan: &Arc<dyn ExecutionPlan>, name: &str) -> u64 {
    plan.metrics()
        .and_then(|m| m.sum_by_name(name))
        .map_or(0, |v| v.as_usize() as u64)
}

fn walk(plan: &Arc<dyn ExecutionPlan>, coverage: &mut Coverage) {
    let name = plan.name();
    if name.starts_with("Cube") {
        *coverage.device_nodes.entry(name.to_string()).or_default() += 1;
        coverage.device_input_rows += metric(plan, "input_rows");
    } else {
        coverage.cpu_operators += 1;
    }
    if plan.children().is_empty() {
        // Memory sources record no row metrics: count their snapshot.
        if let Some(memory) = plan
            .downcast_ref::<DataSourceExec>()
            .and_then(|s| s.data_source().downcast_ref::<MemorySourceConfig>())
        {
            coverage.scanned_rows += memory
                .partitions()
                .iter()
                .flatten()
                .map(|b| b.num_rows() as u64)
                .sum::<u64>();
        }
    }
    for child in plan.children() {
        walk(child, coverage);
    }
}

/// Coverage of an executed (rewritten) plan; `options` are the adapter's.
pub fn coverage(plan: &Arc<dyn ExecutionPlan>, options: &AdapterOptions) -> Result<Coverage> {
    let mut c = Coverage::default();
    walk(plan, &mut c);
    for d in placement_report(plan.clone(), options)?.decisions {
        if d.placement == Placement::Cpu {
            *c.rejections.entry(d.reason.code.to_string()).or_default() += 1;
            c.rejection_details
                .entry(d.reason.code.to_string())
                .or_default()
                .insert(format!("{}: {}", d.node, d.reason.detail));
            c.cpu_decisions.push(format!(
                "{} {}: {}: {}",
                d.fragment_id, d.reason.code, d.node, d.reason.detail
            ));
        }
    }
    Ok(c)
}

pub fn indent(plan: &Arc<dyn ExecutionPlan>) -> String {
    displayable(plan.as_ref()).indent(true).to_string()
}
/// Read DuckDB's exported columns with the same logical types as tpchgen.
/// Keep consecutive batches together so clustered inputs retain their order.
pub fn load_ipc(
    directory: &std::path::Path,
    partitions: usize,
    columns: Option<&BTreeSet<String>>,
) -> Result<Vec<Table>> {
    use datafusion::arrow::{
        compute::{CastOptions, cast_with_options},
        ipc::reader::FileReader,
    };
    let mut tables = Vec::new();
    for (name, source) in [
        ("nation", NationArrow::schema_ref()),
        ("region", RegionArrow::schema_ref()),
        ("supplier", SupplierArrow::schema_ref()),
        ("partsupp", PartSuppArrow::schema_ref()),
        ("part", PartArrow::schema_ref()),
        ("customer", CustomerArrow::schema_ref()),
        ("orders", OrderArrow::schema_ref()),
        ("lineitem", LineItemArrow::schema_ref()),
    ] {
        let fields = source
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(i, f)| {
                columns
                    .is_none_or(|set| set.contains(f.name()))
                    .then_some(i)
            })
            .collect::<Vec<_>>();
        if fields.is_empty() {
            continue;
        }
        let schema = Arc::new(source.project(&fields)?);
        let file = std::fs::File::open(directory.join(format!("{name}.arrow")))?;
        let reader = FileReader::try_new(file, None)?;
        let indices = schema
            .fields()
            .iter()
            .map(|f| reader.schema().index_of(f.name()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let count = if matches!(name, "nation" | "region") {
            1
        } else {
            partitions.max(1)
        };
        let n = reader.num_batches().max(1);
        let mut parts = vec![Vec::new(); count];
        for (i, batch) in reader.enumerate() {
            let batch = batch?;
            let data = indices
                .iter()
                .zip(schema.fields())
                .map(|(&index, field)| {
                    cast_with_options(
                        batch.column(index),
                        field.data_type(),
                        &CastOptions {
                            safe: false,
                            ..Default::default()
                        },
                    )
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            parts[i * count / n].push(RecordBatch::try_new(schema.clone(), data)?);
        }
        tables.push(Table {
            name,
            schema,
            partitions: parts,
        });
    }
    Ok(tables)
}
