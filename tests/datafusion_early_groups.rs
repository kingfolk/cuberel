//! GROUP BYs that add up a join's large input before it, that make grouping
//! sets of the groups of all columns, or that compute a regular expression once
//! for each value, against DataFusion's own results
//! (`docs/experiments/heldout-2026-12.md`,
//! `docs/experiments/grouping-sets-2026-12-30.md`,
//! `docs/experiments/regex-groups-2026-12-31.md`).
#![cfg(feature = "datafusion")]
use arrow_array::{
    ArrayRef, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array, RecordBatch,
    StringViewArray,
};
use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const PARTITIONS: usize = 4;

fn add(ctx: &SessionContext, name: &str, columns: Vec<(&str, ArrayRef)>) {
    let batch = RecordBatch::try_from_iter_with_nullable(
        columns.into_iter().map(|(name, array)| (name, array, true)),
    )
    .unwrap();
    let rows = batch.num_rows();
    let chunk = rows.div_ceil(PARTITIONS * 3);
    let mut parts = vec![vec![]; PARTITIONS];
    for (i, start) in (0..rows).step_by(chunk).enumerate() {
        parts[i % PARTITIONS].push(batch.slice(start, chunk.min(rows - start)));
    }
    let table = MemTable::try_new(batch.schema(), parts).unwrap();
    ctx.register_table(name, Arc::new(table)).unwrap();
}

fn ints(values: impl Iterator<Item = Option<i64>>) -> ArrayRef {
    Arc::new(values.collect::<Int64Array>())
}

fn strings(values: impl Iterator<Item = Option<String>>) -> ArrayRef {
    Arc::new(values.collect::<StringViewArray>())
}

/// `cust` has `customers` rows, two of them of one key, two without a key and
/// several of one name. The orders of `ord` are of a customer, an unknown one
/// or none, and those of unknown ones hold values that sums and quotients
/// cannot take.
fn tables(ctx: &SessionContext, customers: i64) {
    let nations = || 0..10i64;
    let name = |i| Some(format!("nation {}", i % 7));
    add(
        ctx,
        "nation",
        vec![
            ("n_key", ints(nations().map(Some))),
            ("n_name", strings(nations().map(name))),
        ],
    );
    let of = || 0..customers;
    let key = |i| match i {
        3 | 4 => None,
        7 => Some(24),
        _ => Some(i * 3),
    };
    let name = |i: i64| (i % 13 != 0).then(|| format!("customer number {}", i - i % 3));
    let note = |i: i64| Some(format!("a comment long enough to have a buffer, {i}"));
    add(
        ctx,
        "cust",
        vec![
            (
                "c_nation",
                ints(of().map(|i| (i % 50 != 1).then_some(i % 11))),
            ),
            ("c_key", ints(of().map(key))),
            ("c_name", strings(of().map(name))),
            ("c_note", strings(of().map(note))),
            ("c_bal", ints(of().map(|i| Some(i * i % 1000)))),
        ],
    );
    let rows = customers * 50;
    let at = |i: i64| i.wrapping_mul(7_919) % (customers * 4);
    // Keys end at three times the customers.
    let unknown = |i: i64| at(i) >= customers * 3;
    let some = |i: i64| i % 17 != 0;
    let days = |i: i64| if unknown(i) { 0 } else { i % 100 + 1 };
    let all = || 0..rows;
    let decimal = |values: Vec<Option<i128>>| -> ArrayRef {
        let values = Decimal128Array::from(values);
        Arc::new(values.with_precision_and_scale(15, 2).unwrap())
    };
    add(
        ctx,
        "ord",
        vec![
            ("o_key", ints(all().map(Some))),
            (
                "o_cust",
                ints(all().map(|i| (i % 19 != 0).then_some(at(i)))),
            ),
            (
                "o_big",
                ints(all().map(|i| Some(if unknown(i) { i64::MAX } else { i }))),
            ),
            ("o_days", ints(all().map(|i| Some(days(i))))),
            (
                "o_small",
                Arc::new(
                    all()
                        .map(|i| some(i).then_some(i as i32 * 31 - 900))
                        .collect::<Int32Array>(),
                ),
            ),
            (
                // Sums of quarters are exact in any order.
                "o_float",
                Arc::new(
                    all()
                        .map(|i| some(i).then_some(i as f64 / 4.0))
                        .collect::<Float64Array>(),
                ),
            ),
            (
                "o_price",
                decimal(
                    all()
                        .map(|i| some(i).then_some(i128::from(i) * 977))
                        .collect(),
                ),
            ),
            (
                "o_part",
                decimal(all().map(|i| Some(i128::from(i) % 11)).collect()),
            ),
            (
                "o_date",
                Arc::new(all().map(|i| Some((i % 9) as i32)).collect::<Date32Array>()),
            ),
            (
                // Equal zeros with different strings.
                "o_zero",
                Arc::new(
                    all()
                        .map(|i| Some([0.0, -0.0, 1.5, f64::NAN][i as usize % 4]))
                        .collect::<Float64Array>(),
                ),
            ),
            (
                "o_text",
                strings(all().map(|i| Some(format!("order {}", i % 300)))),
            ),
        ],
    );
    add(
        ctx,
        "line",
        vec![
            ("l_order", ints((0..rows * 4).map(|i| Some(i / 4)))),
            (
                "l_count",
                ints((0..rows * 4).map(|i| (i % 5 != 0).then_some(i))),
            ),
        ],
    );
}

fn config() -> SessionConfig {
    SessionConfig::new().with_target_partitions(PARTITIONS)
}

fn adapter(customers: i64, options: AdapterOptions) -> SessionContext {
    let builder = SessionStateBuilder::new_with_default_features().with_config(config());
    let ctx = SessionContext::new_with_state(register(builder, options).build());
    tables(&ctx, customers);
    ctx
}

async fn run(ctx: &SessionContext, sql: &str) -> (String, String) {
    let plan = ctx.sql(sql).await.unwrap();
    let plan = plan.create_physical_plan().await.unwrap();
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    let batches = collect(plan, ctx.task_ctx())
        .await
        .unwrap_or_else(|e| panic!("{e}\n{sql}\n{shown}"));
    (shown, pretty_format_batches(&batches).unwrap().to_string())
}

/// The GROUP BYs of a plan.
fn aggregates(plan: &str) -> usize {
    plan.matches("mode=Final").count()
}

/// Added up before the join.
const EARLY: &[&str] = &[
    // Several customers of one name, and those without one.
    "SELECT c_name, count(*) AS n, sum(o_price) AS s FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY c_name ORDER BY c_name",
    // Every function, of every type of argument.
    "SELECT c_note, count(o_small) AS a, sum(o_small) AS b, avg(o_small) AS c, avg(o_float) AS d, \
     avg(o_price) AS e, min(o_text) AS f, max(o_big) AS g, min(o_date) AS h, sum(o_float) AS i \
     FROM ord JOIN cust ON c_key = o_cust GROUP BY c_note ORDER BY c_note",
    // Arithmetic that cannot fail.
    "SELECT c_name, sum(o_price * (1 - o_part)) AS a, sum(o_price + o_part) AS b, \
     max(o_float * 2) AS c FROM cust JOIN ord ON c_key = o_cust GROUP BY c_name ORDER BY c_name",
    // Rows of some of the aggregates only, and of none.
    "SELECT c_name, count(*) FILTER (WHERE o_days > 50) AS a, \
     sum(o_price) FILTER (WHERE o_text < 'order 2') AS b, \
     avg(o_small) FILTER (WHERE o_days < 0) AS c \
     FROM cust JOIN ord ON c_key = o_cust GROUP BY c_name ORDER BY c_name",
    // The key among the groups, from either side.
    "SELECT c_key, c_note, max(o_days) AS m FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY c_key, c_note ORDER BY c_key, c_note",
    "SELECT o_cust, c_note, count(*) AS n FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY o_cust, c_note ORDER BY o_cust, c_note",
    // An integer of the orders besides.
    "SELECT c_name, o_date, count(*) AS n FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY c_name, o_date ORDER BY c_name, o_date",
    // Through more joins, on either side of the one that is chosen.
    "SELECT c_note, n_name, sum(o_price) AS s FROM nation JOIN cust ON n_key = c_nation \
     JOIN ord ON c_key = o_cust GROUP BY c_note, n_name ORDER BY c_note, n_name",
    "SELECT c_name, count(l_count) AS n, max(l_count) AS m FROM cust JOIN ord ON c_key = o_cust \
     JOIN line ON l_order = o_key GROUP BY c_name ORDER BY c_name",
    // Filtered tables, columns computed after, and a limit.
    "SELECT upper(c_name) AS u, s * 2 AS t FROM (SELECT c_name, sum(o_price) AS s FROM cust \
     JOIN ord ON c_key = o_cust WHERE o_days <= 90 AND c_bal >= 0 GROUP BY c_name) \
     WHERE s > 1000 ORDER BY t DESC, u LIMIT 15",
];

/// Left as they are.
const LATE: &[&str] = &[
    // They fail for the orders of no customer.
    "SELECT c_name, sum(o_big) AS s FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY c_name ORDER BY c_name",
    "SELECT c_name, max(o_small / o_days) AS s FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY c_name ORDER BY c_name",
    // Both tables' columns in one argument.
    "SELECT c_name, max(o_days + c_bal) AS s FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY c_name ORDER BY c_name",
    "SELECT c_name, count(*) FILTER (WHERE o_days < c_bal) AS n FROM cust \
     JOIN ord ON c_key = o_cust GROUP BY c_name ORDER BY c_name",
    // A pair of rows is more than a match of keys, or less.
    "SELECT c_name, count(*) AS n FROM cust JOIN ord ON c_key = o_cust AND o_days < c_bal \
     GROUP BY c_name ORDER BY c_name",
    "SELECT c_name, count(o_key) AS n FROM cust LEFT JOIN ord ON c_key = o_cust \
     GROUP BY c_name ORDER BY c_name",
    // States that are not merged from results.
    "SELECT c_name, count(DISTINCT o_days) AS n FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY c_name ORDER BY c_name",
    "SELECT c_name, bit_xor(o_days) AS n FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY c_name ORDER BY c_name",
    // DataFusion asks for a match alone.
    "SELECT DISTINCT c_name, c_note FROM cust JOIN ord ON c_key = o_cust ORDER BY c_name, c_note",
    // Integers, and a string of the orders.
    "SELECT c_bal, count(*) AS n FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY c_bal ORDER BY c_bal",
    "SELECT c_name, o_text, count(*) AS n FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY c_name, o_text ORDER BY c_name, o_text",
    // Fewer orders than customers.
    "SELECT c_name, count(*) AS n FROM cust JOIN ord ON c_key = o_cust WHERE o_float < -1 \
     GROUP BY c_name",
    // As many keys as rows.
    "SELECT o_text, count(*) AS n FROM ord JOIN cust ON o_key = c_key \
     GROUP BY o_text ORDER BY o_text",
];

/// GROUP BYs with several sets, over the groups of all their columns.
const SETS: &[&str] = &[
    // Every function, and columns that are NULL themselves.
    "SELECT o_date, o_text, count(*) AS n, count(o_small) AS a, sum(o_small) AS b, \
     avg(o_small) AS c, avg(o_float) AS d, avg(o_price) AS e, min(o_text) AS f, max(o_big) AS g, \
     min(o_date) AS h, sum(o_float) AS i, sum(o_price) AS j \
     FROM ord GROUP BY CUBE (o_date, o_text) ORDER BY o_date, o_text, n",
    "SELECT o_date, o_cust % 5 AS k, grouping(o_date) AS x, grouping(o_cust % 5) AS y, count(*) AS n \
     FROM ord GROUP BY ROLLUP (o_date, o_cust % 5) ORDER BY o_date, k, x, y",
    // Without a set of all columns, with one of none, and with one twice.
    "SELECT o_date, o_days % 3 AS k, c_nation, sum(o_price) AS s \
     FROM cust JOIN ord ON c_key = o_cust \
     GROUP BY GROUPING SETS ((o_date, c_nation), (o_days % 3), (), (o_days % 3)) \
     ORDER BY o_date, k, c_nation, s",
    // Rows of some of the aggregates only, and of none.
    "SELECT o_date, o_text, count(*) FILTER (WHERE o_days > 50) AS a, \
     avg(o_small) FILTER (WHERE o_days < 0) AS b \
     FROM ord GROUP BY ROLLUP (o_date, o_text) ORDER BY o_date, o_text, a",
    // No rows at all, which the estimate does not see.
    "SELECT o_date, count(*) AS n, sum(o_small) AS s FROM cust JOIN ord ON c_key = o_cust + 90000 \
     GROUP BY ROLLUP (o_date)",
    // A checked sum, whose groups of all columns are among the sets.
    "SELECT o_date, o_days, sum(o_key) AS s FROM ord GROUP BY ROLLUP (o_date, o_days) \
     HAVING sum(o_key) > 100 ORDER BY o_date, o_days, s",
];

/// The same as DataFusion leaves them.
const PLAIN_SETS: &[&str] = &[
    // A sum of some rows may not fit where that of more does.
    "SELECT o_date, o_days, sum(o_key) AS s FROM ord GROUP BY GROUPING SETS ((o_date), (o_days)) \
     ORDER BY o_date, o_days",
    "SELECT o_date, count(DISTINCT o_days) AS n FROM ord GROUP BY ROLLUP (o_date) ORDER BY o_date, n",
    // As many groups as rows.
    "SELECT o_key, o_date, count(*) AS n FROM ord GROUP BY ROLLUP (o_key, o_date) \
     ORDER BY o_key, o_date, n",
];

/// GROUP BYs of what a regular expression makes of a column, over the groups of
/// that column.
const COMPUTED: &[&str] = &[
    // Every function.
    "SELECT regexp_replace(o_text, '^order (.).*$', '\\1') AS k, count(*) AS n, count(o_small) AS a, \
     sum(o_small) AS b, avg(o_small) AS c, avg(o_float) AS d, avg(o_price) AS e, min(o_text) AS f, \
     max(o_big) AS g, min(o_date) AS h, sum(o_price * (1 - o_part)) AS i, \
     count(*) FILTER (WHERE o_days > 50) AS j \
     FROM ord GROUP BY 1 ORDER BY 1",
    // Below other functions, beside other columns, and twice.
    "SELECT upper(regexp_replace(o_text, 'r.*(.)$', '\\1')) AS k, o_date, \
     length(regexp_replace(o_text, '1+', '')) AS l, sum(o_float) AS s \
     FROM ord GROUP BY 1, 2, 3 ORDER BY 1, 2, 3",
    // Computed in a query below, of two columns and with NULLs, and nothing to
    // add up.
    "SELECT k, count(*) AS n, min(l) AS m FROM (SELECT \
     regexp_replace(CASE WHEN o_date = 3 THEN NULL ELSE o_text END, '[0-9]$', '') AS k, \
     length(o_text) + 1 AS l FROM ord) GROUP BY k HAVING count(*) > 1 ORDER BY k",
    "SELECT DISTINCT regexp_like(o_text, '[67]$') AS k FROM ord ORDER BY k",
];

/// One over a join, whose large input is added up before it as well.
const COMPUTED_JOIN: &str = "SELECT regexp_replace(c_name, '[0-9]$', '') AS k, sum(o_price) AS s \
     FROM cust JOIN ord ON c_key = o_cust GROUP BY 1 ORDER BY 1";

/// The same computed for every row.
const COMPUTED_LATE: &[&str] = &[
    // Few rows for each value, of one column and of two.
    "SELECT regexp_replace(c_name, '[0-9]$', '') AS k, count(*) AS n FROM cust GROUP BY 1 ORDER BY 1",
    "SELECT regexp_replace(c_note, '[0-9]+$', '') AS k, count(*) AS n FROM cust GROUP BY 1 ORDER BY 1",
    "SELECT regexp_replace(o_text, 'order', o_float::varchar) AS k, count(*) AS n \
     FROM ord GROUP BY 1 ORDER BY 1",
    // Zeros that make one group and have two strings.
    "SELECT regexp_replace(o_zero::varchar, '0$', '') AS k, count(*) AS n FROM ord GROUP BY 1 ORDER BY 1",
    // Cheap, and a sum that is checked.
    "SELECT upper(o_text) AS k, count(*) AS n FROM ord GROUP BY 1 ORDER BY 1",
    "SELECT regexp_replace(o_text, '^order (.).*$', '\\1') AS k, sum(o_key) AS s \
     FROM ord GROUP BY 1 ORDER BY 1",
];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn early_groups() {
    const CUSTOMERS: i64 = 400;
    let plain = SessionContext::new_with_config(config());
    tables(&plain, CUSTOMERS);
    let options = || AdapterOptions::throughput_cpu().with_late_columns(0);
    let early = adapter(CUSTOMERS, options().with_early_groups(1));
    let off = adapter(CUSTOMERS, options().with_early_groups(0));
    let few = adapter(CUSTOMERS, options());
    let mut wrong = vec![];
    let rewritten = EARLY.iter().chain(SETS).chain(COMPUTED).map(|q| (*q, 1));
    let kept = LATE
        .iter()
        .chain(PLAIN_SETS)
        .chain(COMPUTED_LATE)
        .map(|q| (*q, 0));
    for (sql, more) in rewritten.chain([(COMPUTED_JOIN, 2)]).chain(kept) {
        let (_, expected) = run(&plain, sql).await;
        let (own, got) = run(&off, sql).await;
        assert_eq!(got, expected, "{sql}\n{own}");
        let (plan, got) = run(&early, sql).await;
        assert_eq!(got, expected, "{sql}\n{plan}");
        if aggregates(&plan) != aggregates(&own) + more {
            wrong.push(format!("{sql}\n{plan}"));
        }
        let (plan, _) = run(&few, sql).await;
        assert_eq!(aggregates(&plan), aggregates(&own), "{sql}\n{plan}");
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Where the rule does not apply, a join whose build has many groups keeps its partitions,
/// and one of few groups or few rows for each does not.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn groups_keep_their_partitions() {
    const CUSTOMERS: i64 = 6000;
    let plain = SessionContext::new_with_config(config());
    tables(&plain, CUSTOMERS);
    let options = AdapterOptions::throughput_cpu();
    let off = adapter(CUSTOMERS, options.clone().with_early_groups(0));
    let ctx = adapter(CUSTOMERS, options);
    let join = "FROM cust JOIN ord ON c_key = o_cust";
    let cases = [
        (
            format!(
                "SELECT c_note, max(o_days + c_bal) AS m {join} WHERE o_key < 150000 GROUP BY c_note ORDER BY c_note"
            ),
            true,
        ),
        (
            format!(
                "SELECT c_nation, max(o_days + c_bal) AS m {join} GROUP BY c_nation ORDER BY c_nation"
            ),
            false,
        ),
        (
            format!(
                "SELECT o_text, max(o_days + c_bal) AS m {join} GROUP BY o_text ORDER BY o_text"
            ),
            false,
        ),
    ];
    for (sql, partitioned) in cases {
        let (_, expected) = run(&plain, &sql).await;
        let (plan, got) = run(&ctx, &sql).await;
        assert_eq!(got, expected, "{sql}\n{plan}");
        let kept = plan.contains("HashJoinExec: mode=Partitioned");
        assert_eq!(kept, partitioned, "{sql}\n{plan}");
        let (plan, _) = run(&off, &sql).await;
        assert!(plan.contains("mode=CollectLeft"), "{sql}\n{plan}");
    }
}
