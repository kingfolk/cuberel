//! `ORDER BY an aggregate LIMIT k` over many groups on the device, which
//! returns only those that can be among the first `k`.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{
    ArrayRef, Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch, StringArray,
    TimestampMillisecondArray,
};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement::Device, register},
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable, execution_plan::reset_plan_states},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const ROWS: i64 = 60_000;
const GROUPS: i64 = 20_000;

/// A number below `n` that looks random.
fn mix(row: i64, seed: i64, n: i64) -> i64 {
    let mixed = (row + seed * 1_000_003).wrapping_mul(0x5851_f42d_4c95_7f2d);
    ((mixed as u64 >> 33) % n as u64) as i64
}

fn table() -> RecordBatch {
    let rows = 0..ROWS;
    // Some groups have no value, so that their sum is NULL.
    let valid = |r: &i64| mix(*r, 1, GROUPS) % 50 != 0 && r % 7 != 0;
    let key = rows
        .clone()
        .map(|r| (r % 501 != 0).then(|| mix(r, 1, GROUPS) as i32 - 100));
    let small = rows.clone().map(|r| (r % 37) as i32);
    let int = rows
        .clone()
        .map(|r| valid(&r).then(|| (mix(r, 2, 2000) - 1000) as i32));
    let long = rows
        .clone()
        .map(|r| valid(&r).then(|| mix(r, 3, 1 << 30) - 5_000_000_000));
    let wide = rows.clone().map(|r| Some(mix(r, 4, 1 << 30) * 30_000_000));
    let day = rows
        .clone()
        .map(|r| valid(&r).then(|| 19_000 + mix(r, 5, 4000) as i32));
    let price = rows
        .clone()
        .map(|r| valid(&r).then(|| i128::from(mix(r, 6, 500_000))));
    let price = Decimal128Array::from_iter(price).with_precision_and_scale(12, 2);
    let time = rows
        .clone()
        .map(|r| valid(&r).then(|| 1_700_000_000_000 + mix(r, 8, 1 << 31)));
    let name = rows.map(|r| (r % 11 != 0).then(|| format!("name {}", mix(r, 7, 9000))));
    let columns: [(&str, ArrayRef); 9] = [
        ("k", Arc::new(Int32Array::from_iter(key))),
        ("g", Arc::new(Int32Array::from_iter_values(small))),
        ("v", Arc::new(Int32Array::from_iter(int))),
        ("l", Arc::new(Int64Array::from_iter(long))),
        ("w", Arc::new(Int64Array::from_iter(wide))),
        ("d", Arc::new(Date32Array::from_iter(day))),
        ("p", Arc::new(price.unwrap())),
        ("t", Arc::new(TimestampMillisecondArray::from_iter(time))),
        ("s", Arc::new(StringArray::from_iter(name))),
    ];
    RecordBatch::try_from_iter_with_nullable(columns.into_iter().map(|(n, c)| (n, c, n != "g")))
        .unwrap()
}

fn context(options: Option<AdapterOptions>, table: &RecordBatch) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(1);
    let mut builder = SessionStateBuilder::new_with_default_features().with_config(config);
    if let Some(options) = options {
        builder = register(builder, options);
    }
    let ctx = SessionContext::new_with_state(builder.build());
    let table = MemTable::try_new(table.schema(), vec![vec![table.clone()]]).unwrap();
    ctx.register_table("t", Arc::new(table)).unwrap();
    ctx
}

fn metric(plan: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
    let own = plan.metrics().map_or(0, |metrics| {
        let named = metrics.iter().filter(|m| m.value().name() == name);
        named.map(|m| m.value().as_usize()).sum()
    });
    let below = plan.children().into_iter().map(|c| metric(c, name));
    own + below.sum::<usize>()
}

/// What the device returns: only the first groups, all of them after a look at
/// their ranks, or all of them because the plan says so.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Read {
    First,
    All,
    Unplanned,
}
use Read::*;

const QUERIES: &[(&str, Read)] = &[
    (
        "k, sum(v) AS a FROM t GROUP BY k ORDER BY a DESC NULLS LAST, k LIMIT 10",
        First,
    ),
    (
        "k, sum(v) AS a FROM t GROUP BY k ORDER BY a NULLS LAST, k LIMIT 10",
        First,
    ),
    (
        "k, sum(v) AS a FROM t GROUP BY k ORDER BY a DESC, k LIMIT 7",
        First,
    ),
    (
        "k, sum(v) AS a FROM t GROUP BY k ORDER BY a NULLS FIRST, k DESC LIMIT 7",
        First,
    ),
    (
        "k, sum(v) AS a FROM t GROUP BY k ORDER BY a DESC NULLS LAST, k LIMIT 900 OFFSET 30",
        First,
    ),
    (
        "k, sum(l) AS a, count(*) AS n FROM t GROUP BY k ORDER BY a DESC NULLS LAST, k LIMIT 12",
        First,
    ),
    (
        "k, sum(l) AS a, count(*) AS n FROM t GROUP BY k ORDER BY a NULLS LAST, k LIMIT 12",
        First,
    ),
    (
        "count(*) AS n, k, sum(p) AS a FROM t GROUP BY k ORDER BY a DESC NULLS LAST, k LIMIT 25",
        First,
    ),
    (
        "sum(p) + 1 AS more, k FROM t GROUP BY k ORDER BY sum(p) DESC NULLS LAST, k LIMIT 25",
        First,
    ),
    (
        "k, count(*) AS n, max(d) AS m FROM t GROUP BY k ORDER BY n DESC, k LIMIT 3",
        First,
    ),
    (
        "k, count(*) AS n FROM t GROUP BY k ORDER BY n DESC, k LIMIT 3",
        First,
    ),
    (
        "k, count(v) AS n FROM t WHERE g < 36 GROUP BY k ORDER BY n DESC, k LIMIT 3",
        First,
    ),
    (
        "k, max(v) AS m FROM t GROUP BY k ORDER BY m, k LIMIT 5",
        First,
    ),
    (
        "k, min(v) AS m, sum(l) AS a FROM t GROUP BY k ORDER BY m DESC NULLS LAST, k LIMIT 5",
        First,
    ),
    (
        "k, min(d) AS m FROM t GROUP BY k ORDER BY m, k LIMIT 5",
        First,
    ),
    (
        "k, min(p) AS m FROM t GROUP BY k ORDER BY m, k LIMIT 5",
        First,
    ),
    (
        "k, g, count(*) AS n FROM t GROUP BY k, g ORDER BY sum(p) DESC NULLS LAST, k, g LIMIT 5",
        First,
    ),
    (
        "k, count(*) AS n FROM t GROUP BY k ORDER BY n, k LIMIT 5",
        First,
    ),
    (
        "k, min(t) AS m FROM t GROUP BY k ORDER BY m, k LIMIT 5",
        First,
    ),
    (
        "date_bin(INTERVAL '1 minute', t) AS b, max(t) AS m, count(*) AS n FROM t GROUP BY 1 ORDER BY m DESC NULLS LAST, b LIMIT 5",
        First,
    ),
    // Too many groups have the same value as the last one.
    (
        "k, g, count(*) AS n FROM t GROUP BY k, g ORDER BY n, k, g LIMIT 5",
        All,
    ),
    // Too many are wanted, or there are too few in all.
    (
        "k, sum(v) AS a FROM t GROUP BY k ORDER BY a DESC, k LIMIT 6000",
        All,
    ),
    (
        "s, sum(v) AS a FROM t GROUP BY s ORDER BY a DESC, s LIMIT 10",
        All,
    ),
    // Not an order by one value of 64 bits.
    (
        "k, sum(w) AS a FROM t GROUP BY k ORDER BY a DESC, k LIMIT 10",
        Unplanned,
    ),
    (
        "k, sum(v) AS a FROM t GROUP BY k ORDER BY k LIMIT 10",
        Unplanned,
    ),
    (
        "k, sum(v) AS a FROM t GROUP BY k ORDER BY a % 100, k LIMIT 10",
        Unplanned,
    ),
    (
        "k, avg(v) AS a FROM t GROUP BY k ORDER BY a DESC, k LIMIT 10",
        Unplanned,
    ),
    (
        "k, sum(v) AS a FROM t GROUP BY k HAVING sum(v) < 1000 ORDER BY a DESC, k LIMIT 10",
        Unplanned,
    ),
    (
        "k, sum(v) AS a FROM t GROUP BY k ORDER BY a DESC, k",
        Unplanned,
    ),
];

async fn check(executor: Executor) {
    let table = table();
    let expected = context(None, &table);
    let options = AdapterOptions::with_executor(executor).with_group_aggregate_placement(Device);
    let device = context(Some(options), &table);
    let mut wrong = Vec::new();
    for &(sql, read) in QUERIES {
        let sql = format!("SELECT {sql}");
        let rows = expected.sql(&sql).await.unwrap().collect().await.unwrap();
        let plan = device.sql(&sql).await.unwrap();
        let mut plan = plan.create_physical_plan().await.unwrap();
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        if !shown.contains("CubeGroupAggregateExec") {
            wrong.push(format!("not on the device: {sql}\n{shown}"));
            continue;
        }
        for _ in 0..2 {
            plan = reset_plan_states(plan).unwrap();
            let found = collect(plan.clone(), device.task_ctx()).await.unwrap();
            let [found, rows] =
                [&found, &rows].map(|b| pretty_format_batches(b).unwrap().to_string());
            if found != rows {
                wrong.push(format!("{sql}\n{shown}\n{found}\nnot\n{rows}"));
                break;
            }
        }
        let was = match (
            shown.contains("first_groups="),
            metric(&plan, "first_groups_read"),
        ) {
            (false, _) => Unplanned,
            (true, 0) => All,
            (true, _) => First,
        };
        if was != read {
            wrong.push(format!("{was:?}, not {read:?}: {sql}\n{shown}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}

#[cfg(feature = "cpu")]
#[tokio::test]
async fn first_groups_cpu() {
    check(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test]
async fn first_groups_metal() {
    let device = cubecl::Device::metal(Default::default()).unwrap();
    check(Executor::new(device.client()).unwrap()).await;
}
