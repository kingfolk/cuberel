//! Joins of a fused aggregate (`src/datafusion/fused/lookup.rs`): a fact table
//! filtered and grouped by the rows of small tables gives DataFusion's rows.
#![cfg(feature = "datafusion")]
use arrow_array::{
    ArrayRef, Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch, StringArray,
    StringViewArray,
};
use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const ROWS: usize = 200_000;
const CUSTOMERS: i64 = 3_000;
const PARTS: i32 = 20_000;
const FIRST_DAY: i32 = 9_000;
/// An odd size for the tables' batches.
const BATCH: i32 = 7_000;

/// The same for the same `i`, without a pattern.
fn random(i: usize) -> usize {
    let mut x = i as u64 ^ 0x9E37_79B9_7F4A_7C15;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)) as usize
}

fn decimals(digits: u8, rows: impl Iterator<Item = Option<i128>>) -> ArrayRef {
    let array: Decimal128Array = rows.collect();
    Arc::new(array.with_precision_and_scale(digits, 2).unwrap())
}

fn batch(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
    let columns = columns.into_iter().map(|(name, array)| (name, array, true));
    RecordBatch::try_from_iter_with_nullable(columns).unwrap()
}

/// Sales of customers and parts on days, some of which the other tables do
/// not have.
fn facts() -> RecordBatch {
    let each = |f: fn(usize) -> usize| (0..ROWS).map(move |i| f(random(i)));
    batch(vec![
        (
            "customer",
            Arc::new(Int64Array::from_iter(
                each(|r| r % 3_300).map(|c| (c % 50 != 3).then_some(c as i64 - 100)),
            )),
        ),
        (
            "part",
            Arc::new(Int32Array::from_iter_values(
                each(|r| r / 7 % 21_000).map(|p| p as i32),
            )),
        ),
        (
            "day",
            Arc::new(Date32Array::from_iter_values(
                each(|r| r / 11 % 800).map(|d| FIRST_DAY + d as i32),
            )),
        ),
        (
            "store",
            Arc::new(Int32Array::from_iter(
                each(|r| r / 13 % 9).map(|s| (s > 0).then_some(s as i32)),
            )),
        ),
        (
            "price",
            decimals(15, each(|r| r / 17 % 100_000).map(|p| Some(p as i128))),
        ),
        (
            "cost",
            decimals(
                15,
                each(|r| r / 19 % 90_000).map(|c| (c % 11 > 0).then_some(c as i128)),
            ),
        ),
        // In one block only, more than a word holds.
        (
            "huge",
            decimals(
                38,
                (0..ROWS).map(|i| {
                    let huge = if i / 2048 == 5 { 1 << 70 } else { 1 };
                    Some(huge * (random(i) % 1000) as i128)
                }),
            ),
        ),
    ])
}

fn customers() -> RecordBatch {
    let rows = 0..CUSTOMERS as usize;
    batch(vec![
        (
            "id",
            Arc::new(Int64Array::from_iter(
                rows.clone().map(|i| (i % 97 != 5).then_some(i as i64)),
            )),
        ),
        (
            "nation",
            Arc::new(StringViewArray::from_iter(rows.clone().map(|i| {
                match random(i) % 25 {
                    0 => None,
                    n => Some(format!("the nation number {n}")),
                }
            }))),
        ),
        (
            "city",
            Arc::new(StringArray::from_iter_values(
                rows.clone().map(|i| format!("city {}", random(i) % 600)),
            )),
        ),
        (
            "region",
            Arc::new(Int32Array::from_iter_values(
                rows.clone().map(|i| (random(i) % 25 / 5) as i32),
            )),
        ),
        (
            "name",
            Arc::new(StringArray::from_iter_values(
                // The first ones say nothing about how many there are.
                rows.map(|i| format!("name {}", if i % 1024 < 512 { 0 } else { i })),
            )),
        ),
    ])
}

fn parts() -> RecordBatch {
    let rows = 0..PARTS;
    batch(vec![
        ("id", Arc::new(Int32Array::from_iter_values(rows.clone()))),
        (
            "brand",
            Arc::new(StringArray::from_iter_values(
                rows.clone()
                    .map(|i| format!("B{}", random(i as usize) % 40)),
            )),
        ),
        // The first rows of each batch say nothing about the others.
        (
            "serial",
            Arc::new(Int32Array::from_iter_values(
                rows.map(|i| if i % BATCH < 1_100 { 1 } else { i }),
            )),
        ),
    ])
}

fn days() -> RecordBatch {
    let rows = 0..730;
    batch(vec![
        (
            "day",
            Arc::new(Date32Array::from_iter_values(
                rows.clone().map(|d| FIRST_DAY + d),
            )),
        ),
        (
            "year",
            Arc::new(Int32Array::from_iter_values(
                rows.clone().map(|d| 1994 + d / 365),
            )),
        ),
        (
            "month",
            Arc::new(StringArray::from_iter_values(
                rows.map(|d| format!("month {}", d / 31 % 12)),
            )),
        ),
    ])
}

/// `partitions` of `batch`.
fn table(batch: &RecordBatch, partitions: usize) -> Arc<MemTable> {
    let mut parts = vec![vec![]; partitions];
    let size = BATCH as usize;
    for (i, start) in (0..batch.num_rows()).step_by(size).enumerate() {
        let rows = size.min(batch.num_rows() - start);
        parts[i % partitions].push(batch.slice(start, rows));
    }
    Arc::new(MemTable::try_new(batch.schema(), parts).unwrap())
}

/// Every aggregate that can be is fused. The sales are never the build.
fn options() -> AdapterOptions {
    AdapterOptions::planning_only()
        .with_collected_builds(1 << 20)
        .with_fused_aggregates(1)
}

fn context(options: Option<AdapterOptions>) -> SessionContext {
    let builder = SessionStateBuilder::new_with_default_features()
        .with_config(SessionConfig::new().with_target_partitions(4));
    let ctx = SessionContext::new_with_state(match options {
        Some(options) => register(builder, options).build(),
        None => builder.build(),
    });
    let tables = [
        ("sales", facts(), 4),
        ("customers", customers(), 1),
        ("parts", parts(), 2),
        ("days", days(), 1),
        // Of every key two rows.
        ("twice", batch_twice(), 1),
    ];
    for (name, batch, partitions) in tables {
        ctx.register_table(name, table(&batch, partitions)).unwrap();
    }
    ctx
}

fn batch_twice() -> RecordBatch {
    let ids = (0..600).map(|i| i / 2);
    batch(vec![
        (
            "id",
            Arc::new(Int64Array::from_iter_values(ids.clone().map(i64::from))),
        ),
        (
            "kind",
            Arc::new(Int32Array::from_iter_values(ids.map(|i| i % 3))),
        ),
    ])
}

fn shown(plan: &Arc<dyn ExecutionPlan>) -> String {
    displayable(plan.as_ref()).indent(true).to_string()
}

async fn plan(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let frame = ctx.sql(sql).await.unwrap_or_else(|e| panic!("{e}\n{sql}"));
    frame.create_physical_plan().await.unwrap()
}

async fn result(ctx: &SessionContext, plan: Arc<dyn ExecutionPlan>) -> String {
    let text = shown(&plan);
    let batches = collect(plan, ctx.task_ctx())
        .await
        .unwrap_or_else(|e| panic!("{e}\n{text}"));
    let table = pretty_format_batches(&batches).unwrap().to_string();
    let mut lines: Vec<&str> = table.lines().collect();
    lines.sort_unstable();
    lines.join("\n")
}

async fn answer(ctx: &SessionContext, sql: &str) -> String {
    result(ctx, plan(ctx, sql).await).await
}

/// Queries, each with how many joins its aggregate looks up itself, and whether
/// a device does as well. `STAR` joins the sales with the tables it names.
const QUERIES: &[(&str, usize, bool)] = &[
    (
        "SELECT sum(price), year, brand FROM STAR(days, parts, customers) \
         WHERE region = 1 AND brand < 'B2' GROUP BY year, brand",
        3,
        true,
    ),
    // Two columns of one table, a NULL among them.
    (
        "SELECT nation, year, region, count(*), count(cost), sum(price - cost), min(price), \
         max(cost), avg(price) FROM STAR(days, customers) \
         WHERE price > 500.00 AND month = 'month 3' GROUP BY nation, year, region",
        2,
        true,
    ),
    // A key of the sales' own.
    (
        "SELECT store, year, count(*), sum(cost) FROM STAR(customers, days) WHERE region > 1 \
         GROUP BY store, year",
        2,
        false,
    ),
    (
        "SELECT count(*), sum(price * cost) FROM STAR(days) \
         WHERE year = 1995 AND store BETWEEN 2 AND 5",
        1,
        true,
    ),
    // More groups than a byte counts.
    (
        "SELECT city, sum(price) FROM STAR(customers) GROUP BY city",
        1,
        true,
    ),
    // Some blocks need more than a word.
    (
        "SELECT brand, region, sum(huge), max(huge), count(*) FROM STAR(parts, customers) \
         WHERE store > 3 GROUP BY brand, region",
        2,
        false,
    ),
    // No row on either side.
    (
        "SELECT year, sum(price) FROM STAR(days) WHERE month = 'none' GROUP BY year",
        1,
        true,
    ),
    (
        "SELECT sum(price), count(*) FROM STAR(days) WHERE year = 1",
        1,
        true,
    ),
    // A key with one value, which DataFusion takes for an order of the rows.
    (
        "SELECT year, brand, sum(price) FROM STAR(days, parts) WHERE brand = 'B7' \
         GROUP BY year, brand",
        2,
        true,
    ),
    (
        "SELECT year, count(*) FROM STAR(days) WHERE year = 1995 GROUP BY year",
        1,
        true,
    ),
    FEW_SALES,
    // Only whether there is a row, of which there may be more than one.
    (
        "SELECT store, count(*) FROM sales WHERE customer IN (SELECT id FROM twice) \
         GROUP BY store",
        1,
        false,
    ),
    (
        "SELECT count(*), sum(price) FROM sales WHERE customer IN (SELECT id FROM twice)",
        1,
        true,
    ),
    // Every one is a row of the result.
    (
        "SELECT kind, count(*), sum(price) FROM STAR(twice) GROUP BY kind",
        0,
        false,
    ),
    // A test over both sides, and a sum of a joined column.
    (
        "SELECT year, count(*) FROM STAR(days) WHERE store = 3 OR month = 'month 2' GROUP BY year",
        0,
        false,
    ),
    (
        "SELECT store, sum(region) FROM STAR(customers) GROUP BY store",
        0,
        false,
    ),
    // Too many groups, which the sample tells.
    (
        "SELECT part, city, count(*) FROM STAR(customers) GROUP BY part, city",
        0,
        false,
    ),
];

/// Of the largest table fewer rows are left than of the others.
const FEW_SALES: (&str, usize, bool) = (
    "SELECT nation, brand, count(*), sum(cost) FROM STAR(days, customers, parts) \
     WHERE price < 3.00 AND year = 1995 GROUP BY nation, brand",
    3,
    true,
);

/// `sql` with its `STAR` written out.
fn expand(sql: &str) -> String {
    let Some((before, rest)) = sql.split_once("STAR(") else {
        return sql.into();
    };
    let (tables, after) = rest.split_once(')').unwrap();
    let joined = tables
        .split(", ")
        .fold("sales".to_string(), |right, table| {
            let on = match table {
                "days" => "sales.day = days.day",
                "parts" => "part = parts.id",
                "customers" => "customer = customers.id",
                "twice" => "customer = twice.id",
                _ => unreachable!(),
            };
            format!("({right} JOIN {table} ON {on})")
        });
    format!("{before}{joined}{after}")
}

fn lookups(plan: &str) -> usize {
    let Some((_, joins)) = plan.split_once(", joins=[") else {
        return 0;
    };
    joins.split_once(']').unwrap().0.split(", ").count()
}

#[tokio::test]
async fn same_rows_as_datafusion() {
    let plain = context(None);
    let ours = context(Some(options()));
    for (sql, joins, _) in QUERIES {
        let sql = &expand(sql);
        let plan = plan(&ours, sql).await;
        let text = shown(&plan);
        assert_eq!(lookups(&text), *joins, "{sql}\n{text}");
        let expected = answer(&plain, sql).await;
        assert_eq!(result(&ours, plan).await, expected, "{sql}\n{text}");
    }
}

/// A join collects the fewer rows, those of the largest table: they are looked
/// up from there all the same.
#[tokio::test]
async fn largest_table_collected() {
    let (sql, joins, _) = FEW_SALES;
    let sql = &expand(sql);
    let without = AdapterOptions::planning_only().with_collected_builds(1 << 20);
    let text = shown(&plan(&context(Some(without)), sql).await);
    assert!(text.contains("CollectLeft"), "{text}");
    assert!(text.contains("on=[(part@"), "{text}");
    let text = shown(&plan(&context(Some(options())), sql).await);
    assert_eq!(lookups(&text), joins, "{text}");
}

/// A table with more groups than its sample shows: the joins run on their own.
#[tokio::test]
async fn more_groups_than_estimated() {
    let plain = context(None);
    let ours = context(Some(options()));
    let sql = &expand("SELECT serial, count(*), sum(price) FROM STAR(parts, days) GROUP BY serial");
    let plan = plan(&ours, sql).await;
    assert_eq!(lookups(&shown(&plan)), 2, "{}", shown(&plan));
    assert_eq!(result(&ours, plan).await, answer(&plain, sql).await);
}

/// A plan without an exchange can be run again, also at the same time.
#[tokio::test]
async fn runs_more_than_once() {
    let ours = context(Some(options()));
    let sql = &expand("SELECT year, sum(price) FROM STAR(days) GROUP BY year");
    let plan = plan(&ours, sql).await;
    let partial = plan.children()[0].children()[0].clone();
    assert_eq!(lookups(&shown(&partial)), 1, "{}", shown(&plan));
    let expected = answer(&context(None), sql).await;
    let total = |batches: Vec<RecordBatch>| batches.iter().map(|b| b.num_rows()).sum::<usize>();
    let (a, b) = tokio::join!(
        collect(partial.clone(), ours.task_ctx()),
        collect(partial.clone(), ours.task_ctx())
    );
    assert_eq!(total(a.unwrap()), total(b.unwrap()));
    assert_eq!(result(&ours, plan).await, expected);
}

/// The joins of an aggregate on a device.
#[cfg(any(feature = "cpu", feature = "metal"))]
mod device {
    use super::*;
    use cuberel::{
        Executor,
        datafusion::{CostModel, InputCache, Placement, placement_report},
    };

    fn placed(executor: &Executor) -> AdapterOptions {
        AdapterOptions::with_executor(executor.clone())
            .with_collected_builds(1 << 20)
            .with_fused_aggregates(1)
            .with_group_aggregate_placement(Placement::Device)
            .with_join_placement(Placement::Cpu)
    }

    fn on_device(plan: &str) -> bool {
        plan.contains("CubeGroupAggregateExec") && plan.contains(", joins=[")
    }

    pub(super) async fn same_rows(executor: Executor) {
        let plain = context(None);
        let streamed = context(Some(placed(&executor)));
        let inputs = InputCache::new(1 << 30);
        let resident = context(Some(placed(&executor).with_input_cache(inputs.clone())));
        for (sql, joins, device) in QUERIES {
            let sql = &expand(sql);
            let expected = answer(&plain, sql).await;
            // The second time over what the first one uploaded.
            for ctx in [&streamed, &resident, &resident] {
                let plan = plan(ctx, sql).await;
                let text = shown(&plan);
                assert_eq!(on_device(&text), *device, "{sql}\n{text}");
                if *device {
                    assert_eq!(lookups(&text), *joins, "{sql}\n{text}");
                }
                assert_eq!(result(ctx, plan).await, expected, "{sql}\n{text}");
            }
        }
        assert!(inputs.stats().hits > 0);
        // More values than a table numbers: the CPU runs it.
        let sql =
            &expand("SELECT serial, year, sum(price) FROM STAR(parts, days) GROUP BY serial, year");
        let plan = plan(&streamed, sql).await;
        assert!(on_device(&shown(&plan)), "{}", shown(&plan));
        assert_eq!(result(&streamed, plan).await, answer(&plain, sql).await);
    }

    pub(super) async fn cheaper_side(executor: Executor) {
        let plain = context(None);
        for (cost, device) in [(0.0, false), (1e6, true)] {
            let mut model = CostModel::default();
            model.star.cpu.fixed_ms = cost;
            model.star.cpu.per_million = [cost; 3];
            let options = placed(&executor).with_cost_model(Some(model));
            let ours = context(Some(options.clone()));
            for (sql, joins, _) in QUERIES.iter().filter(|(_, _, device)| *device) {
                let sql = &expand(sql);
                let plan = plan(&ours, sql).await;
                let text = shown(&plan);
                assert_eq!(on_device(&text), device, "{text}");
                assert_eq!(text.contains("FusedAggregateExec"), !device, "{text}");
                assert_eq!(lookups(&text), *joins, "{text}");
                // The report weighs the operator that runs, joins included.
                let report = placement_report(plan.clone(), &options).unwrap();
                let weighed = |detail: &str| detail.contains("\"looked_up\":");
                let kept = (report.decisions.iter())
                    .any(|d| d.reason.code == "cost_model" && weighed(&d.reason.detail));
                assert_eq!(kept, !device, "{report}\n{text}");
                assert_eq!(result(&ours, plan).await, answer(&plain, sql).await);
            }
        }
        // The CPU filters every row of the large table.
        let mut model = CostModel::default();
        for side in [&mut model.star.device, &mut model.star.resident] {
            (side.fixed_ms, side.per_million) = (1.0, [0.0; 3]);
        }
        (model.star.cpu.fixed_ms, model.star.cpu.per_million) = (0.0, [0.0, 0.0, 1e3]);
        model.star.narrow = model.star.cpu;
        let ours = context(Some(placed(&executor).with_cost_model(Some(model))));
        for (filter, device) in [("", false), ("AND store BETWEEN 2 AND 5", true)] {
            let sql = expand(&format!(
                "SELECT sum(price) FROM STAR(days) WHERE year = 1995 {filter}"
            ));
            let text = shown(&plan(&ours, &sql).await);
            assert_eq!(on_device(&text), device, "{text}");
        }
    }
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cpu_device_looks_rows_up() {
    let executor = cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap();
    device::same_rows(executor.clone()).await;
    device::cheaper_side(executor).await;
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metal_device_looks_rows_up() {
    let device = cubecl::Device::metal(Default::default()).unwrap();
    let executor = cuberel::Executor::new(device.client()).unwrap();
    device::same_rows(executor.clone()).await;
    device::cheaper_side(executor).await;
}
