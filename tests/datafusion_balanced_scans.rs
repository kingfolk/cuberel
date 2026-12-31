//! Memory scans whose partitions share one list of rows
//! ([`cuberel::datafusion::BalancedScanExec`]).
#![cfg(feature = "datafusion")]
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringViewArray, cast::AsArray};
use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::{compute::concat_batches, datatypes::Int64Type, util::pretty::pretty_format_batches},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{
        ExecutionPlan, ExecutionPlanProperties, collect, displayable,
        execution_plan::reset_plan_states,
    },
    prelude::{SessionConfig, SessionContext, col},
};
use futures::StreamExt;
use std::{collections::BTreeSet, sync::Arc};

const ROWS: i64 = 100_000;
const PARTITIONS: usize = 4;

fn table() -> MemTable {
    let batch = |of: std::ops::Range<i64>| {
        let ids = Arc::new(Int64Array::from_iter_values(of.clone())) as ArrayRef;
        let keys = Arc::new(Int64Array::from_iter_values(of.clone().map(|i| i % 1000)));
        let text = of.map(|i| (i % 7 != 0).then(|| format!("a text of some length {i}")));
        let text = Arc::new(text.collect::<StringViewArray>()) as ArrayRef;
        RecordBatch::try_from_iter_with_nullable([
            ("id", ids, false),
            ("k", keys, false),
            ("s", text, true),
        ])
        .unwrap()
    };
    // The first partition has most rows, in batches longer than a piece, and
    // the last has none.
    let parts = vec![
        vec![batch(0..70_000), batch(70_000..70_000)],
        vec![batch(70_000..70_001), batch(70_001..90_000)],
        vec![batch(90_000..ROWS)],
        vec![],
    ];
    MemTable::try_new(parts[0][0].schema(), parts).unwrap()
}

fn context(table: MemTable) -> SessionContext {
    // Without the rewrites that read a scan themselves.
    context_with(table, 0)
}

fn context_with(table: MemTable, fused_aggregates: u64) -> SessionContext {
    let options = AdapterOptions::throughput_cpu()
        .with_balanced_scans(1)
        .with_fused_aggregates(fused_aggregates);
    let config = SessionConfig::new().with_target_partitions(PARTITIONS);
    let builder = SessionStateBuilder::new()
        .with_config(config)
        .with_default_features();
    let ctx = SessionContext::new_with_state(register(builder, options).build());
    ctx.register_table("t", Arc::new(table)).unwrap();
    ctx
}

async fn plan(ctx: &SessionContext, sql: &str) -> (Arc<dyn ExecutionPlan>, String) {
    let plan = ctx.sql(sql).await.unwrap();
    let plan = plan.create_physical_plan().await.unwrap();
    let text = displayable(plan.as_ref()).indent(true).to_string();
    (plan, text)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn balanced_scans_read_each_row_once() {
    let ctx = context(table());
    let plain = SessionContext::new();
    plain.register_table("t", Arc::new(table())).unwrap();
    for sql in [
        "SELECT count(*), sum(id), sum(id * id) FROM t WHERE id % 3 <> 1",
        "SELECT k, count(*) AS n, sum(id) AS s FROM t GROUP BY k ORDER BY k",
        "SELECT a.k, count(*) AS n FROM t a JOIN t b ON a.id = b.id + 5 GROUP BY a.k ORDER BY a.k",
        "SELECT s FROM t WHERE k = 5 ORDER BY s",
    ] {
        let (plan, text) = plan(&ctx, sql).await;
        assert!(text.contains("BalancedScanExec"), "{sql}\n{text}");
        let expected = plain.sql(sql).await.unwrap().collect().await.unwrap();
        let expected = pretty_format_batches(&expected).unwrap().to_string();
        // Twice in one execution's context, and in another's.
        let task = ctx.task_ctx();
        for task in [task.clone(), task, ctx.task_ctx()] {
            let again = reset_plan_states(plan.clone()).unwrap();
            let got = collect(again, task).await.unwrap();
            let got = pretty_format_batches(&got).unwrap().to_string();
            assert_eq!(got, expected, "{sql}\n{text}");
        }
    }
}

/// The scan of `sql`'s plan.
async fn scan(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let (mut at, text) = plan(ctx, sql).await;
    while at.name() != "BalancedScanExec" {
        at = at.children().first().expect(&text).to_owned().clone();
    }
    at
}

#[tokio::test]
async fn a_partition_takes_what_others_leave() {
    let ctx = context(table());
    let scan = scan(&ctx, "SELECT id FROM t WHERE id >= 0 ORDER BY id").await;
    let ids = |batch: &RecordBatch| {
        batch
            .column(0)
            .as_primitive::<Int64Type>()
            .values()
            .to_vec()
    };
    // The last partition of the table has no rows; here it has all the others
    // do not take.
    let task = ctx.task_ctx();
    let mut first = scan.execute(0, task.clone()).unwrap();
    let mut seen: Vec<i64> = ids(&first.next().await.unwrap().unwrap());
    let mut last = scan.execute(PARTITIONS - 1, task.clone()).unwrap();
    while let Some(batch) = last.next().await {
        seen.extend(ids(&batch.unwrap()));
    }
    assert!(first.next().await.is_none());
    assert_eq!(seen.len() as i64, ROWS);
    assert_eq!(seen.into_iter().collect::<BTreeSet<_>>().len() as i64, ROWS);
    // Opened again before every other was: a new scan, of all rows.
    let mut rows = 0;
    for partition in 0..PARTITIONS {
        let mut stream = scan.execute(partition, task.clone()).unwrap();
        while let Some(batch) = stream.next().await {
            rows += batch.unwrap().num_rows() as i64;
        }
    }
    assert_eq!(rows, ROWS);
}

#[tokio::test]
async fn some_scans_keep_their_partitions() {
    let ctx = context(table());
    for sql in [
        // Each group allocates its string.
        "SELECT k, min(s) FROM t GROUP BY k",
        "SELECT k, max(s) FROM t WHERE id > 5 GROUP BY k",
        "SELECT k, first_value(id ORDER BY s) FROM t GROUP BY k",
        // A table made of these rows has them in this order.
        "SELECT id, k + 1 FROM t WHERE k < 500",
        // A scan with a limit stops at it.
        "SELECT id FROM t LIMIT 10",
    ] {
        let (_, text) = plan(&ctx, sql).await;
        assert!(!text.contains("BalancedScanExec"), "{sql}\n{text}");
    }
    let sorted = table().with_sort_order(vec![vec![col("id").sort(true, false)]]);
    let ctx = context(sorted);
    let (_, text) = plan(&ctx, "SELECT id FROM t WHERE k = 5 ORDER BY id").await;
    assert!(!text.contains("BalancedScanExec"), "{text}");
}

const LONG: i64 = 1_200_000;

/// Rows by day, as they arrive: `day` grows by one every 50 000 of them and
/// `at` within the day in no order, one day has neither. `n` is a number that
/// says nothing about the place of a row.
fn days() -> MemTable {
    let batch = |of: std::ops::Range<i64>| {
        let day = |i: i64| Some(i / 50_000).filter(|&day| day != 7);
        let mixed = |i: i64| i.wrapping_mul(7_919) % 50_000;
        let ids = Int64Array::from_iter_values(of.clone());
        let days: Int64Array = of.clone().map(day).collect();
        let at = of.clone().map(|i| Some(day(i)? * 50_000 + mixed(i)));
        let n = Int64Array::from_iter_values(of.clone().map(|i| mixed(i) % 1_000));
        let text = of.map(|i| Some(if i % 5 == 0 { "" } else { "some" }));
        RecordBatch::try_from_iter_with_nullable([
            ("id", Arc::new(ids) as ArrayRef, false),
            ("day", Arc::new(days) as ArrayRef, true),
            ("at", Arc::new(at.collect::<Int64Array>()) as ArrayRef, true),
            ("n", Arc::new(n) as ArrayRef, false),
            ("s", Arc::new(text.collect::<StringViewArray>()), true),
        ])
        .unwrap()
    };
    let parts = vec![
        vec![batch(0..300_000), batch(300_000..300_000)],
        vec![batch(300_000..310_000), batch(310_000..900_000)],
        vec![],
        vec![batch(900_000..LONG)],
    ];
    MemTable::try_new(parts[0][0].schema(), parts).unwrap()
}

/// The numbers that the scans of `plan` say after `name`.
fn counts(plan: &str, name: &str) -> Vec<i64> {
    let after = plan.split(name).skip(1);
    let number = |text: &str| {
        text.split(|c: char| !c.is_ascii_digit())
            .next()?
            .parse()
            .ok()
    };
    after.filter_map(number).collect()
}

/// The rows that the scans of `plan`, which ran, left out meanwhile.
fn skipped(plan: &Arc<dyn ExecutionPlan>) -> usize {
    let metrics = plan.metrics().and_then(|m| m.sum_by_name("skipped_rows"));
    let own = metrics.map_or(0, |m| m.as_usize());
    own + plan.children().into_iter().map(skipped).sum::<usize>()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn filters_leave_blocks_out() {
    let ctx = context(days());
    let plain = SessionContext::new();
    plain.register_table("t", Arc::new(days())).unwrap();
    // The most rows that are read, if any are left out.
    for (sql, read) in [
        (
            "SELECT count(*), sum(id) FROM t WHERE day = 3",
            Some(100_000),
        ),
        (
            "SELECT count(*), sum(id) FROM t WHERE day IS NULL",
            Some(100_000),
        ),
        (
            "SELECT count(*), sum(id) FROM t WHERE day IN (2, 20) AND n < 500",
            Some(200_000),
        ),
        (
            "SELECT count(*), sum(id) FROM t WHERE at >= 200000 AND 260000 > at",
            Some(150_000),
        ),
        (
            "SELECT count(*), sum(id) FROM t WHERE id < 7 OR day = 23",
            Some(120_000),
        ),
        ("SELECT count(*), sum(id) FROM t WHERE id = -1", Some(0)),
        ("SELECT count(*), sum(id) FROM t WHERE n = 5", None),
        ("SELECT count(*), sum(id) FROM t WHERE day <> 3", None),
        // Through what is between the filter and the scan.
        (
            "SELECT n, count(*) AS c FROM (SELECT n, day AS d FROM t) WHERE d = 3 GROUP BY n ORDER BY n",
            Some(100_000),
        ),
        // Both sides have filters of their own.
        (
            "SELECT count(*), sum(a.id) FROM t a JOIN t b ON a.id = b.id WHERE a.day = 3 AND b.n < 9",
            Some(100_000 + LONG),
        ),
        // A limit counts what the filter above it drops.
        (
            "SELECT count(*) FROM (SELECT * FROM t LIMIT 900000) WHERE day = 20",
            None,
        ),
        // Rows in the order of the table, and those of a declared one.
        (
            "SELECT id, n FROM t WHERE day = 6 AND n < 20",
            Some(100_000),
        ),
        (
            "SELECT id, n FROM t WHERE day = 6 AND n < 20 LIMIT 30",
            Some(100_000),
        ),
    ] {
        let (plan, text) = plan(&ctx, sql).await;
        let left_out: i64 = counts(&text, "left_out_rows=").iter().sum();
        let scans = text.matches("DataSourceExec").count() as i64;
        match read {
            Some(most) => assert!(scans * LONG - left_out <= most, "{sql}\n{text}"),
            None => assert_eq!(left_out, 0, "{sql}\n{text}"),
        }
        let expected = plain.sql(sql).await.unwrap().collect().await.unwrap();
        let expected = pretty_format_batches(&expected).unwrap().to_string();
        for _ in 0..2 {
            let again = reset_plan_states(plan.clone()).unwrap();
            // As a client gets them: one partition after the other.
            let got = collect(again, ctx.task_ctx()).await.unwrap();
            let got = pretty_format_batches(&got).unwrap().to_string();
            let sorted = |table: &str| {
                let mut lines: Vec<String> = table.lines().map(String::from).collect();
                lines.sort();
                lines
            };
            match sql.contains("LIMIT") {
                // Which ones is not said.
                true => assert_eq!(got.lines().count(), expected.lines().count(), "{sql}"),
                false => assert_eq!(sorted(&got), sorted(&expected), "{sql}\n{text}"),
            }
        }
    }
}

/// Aggregates that read their snapshot themselves leave the same blocks out.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_aggregates_leave_blocks_out() {
    let ctx = context_with(days(), 1);
    let plain = SessionContext::new();
    plain.register_table("t", Arc::new(days())).unwrap();
    for filter in [
        "day = 3",
        "day IS NULL",
        "day IN (2, 20) AND n < 500",
        "at >= 200000 AND 260000 > at",
        "id = -1",
        "id BETWEEN 299000 AND 311000",
        "n < 500",
    ] {
        let sql = format!(
            "SELECT s, count(*) AS c, sum(id + n) AS s2, max(at) AS m
             FROM t WHERE {filter} GROUP BY s ORDER BY s"
        );
        let (plan, text) = plan(&ctx, &sql).await;
        assert!(text.contains("FusedAggregateExec"), "{sql}\n{text}");
        let got = collect(plan, ctx.task_ctx()).await.unwrap();
        let expected = plain.sql(&sql).await.unwrap().collect().await.unwrap();
        let [got, expected] = [got, expected].map(|b| pretty_format_batches(&b).unwrap());
        assert_eq!(got.to_string(), expected.to_string(), "{sql}\n{text}");
    }
}

#[tokio::test]
async fn blocks_left_out_keep_the_order() {
    let sql = "SELECT id FROM t WHERE day BETWEEN 5 AND 9 AND n < 100";
    let sorted = days().with_sort_order(vec![vec![col("id").sort(true, false)]]);
    for (table, by) in [(days(), ""), (sorted, " ORDER BY id")] {
        let ctx = context(table);
        let (plan, text) = plan(&ctx, &format!("{sql}{by}")).await;
        assert!(counts(&text, "left_out_rows=")[0] > LONG / 2, "{text}");
        assert!(!text.contains("SortExec"), "{text}");
        let mut ids = vec![];
        for partition in 0..plan.output_partitioning().partition_count() {
            let mut stream = plan.execute(partition, ctx.task_ctx()).unwrap();
            while let Some(batch) = stream.next().await {
                ids.extend(
                    batch.unwrap()["id"]
                        .as_primitive::<Int64Type>()
                        .values()
                        .to_vec(),
                );
            }
        }
        assert!(ids.is_sorted(), "{text}");
        let wanted = (250_000..500_000).filter(|i| i / 50_000 != 7);
        let wanted = wanted.filter(|i| i * 7_919 % 50_000 % 1_000 < 100);
        assert!(ids.into_iter().eq(wanted));
    }
}

/// A table of one partition has nothing to balance, but rows to leave out.
#[tokio::test]
async fn one_partition_leaves_rows_out() {
    let rows = SessionContext::new().read_table(Arc::new(days())).unwrap();
    let rows = rows.collect().await.unwrap();
    let batch = concat_batches(&rows[0].schema(), &rows).unwrap();
    let ctx = context(MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap());
    for (sql, balanced) in [
        (
            "SELECT id, at FROM t WHERE s <> '' ORDER BY at LIMIT 10",
            true,
        ),
        ("SELECT count(*) FROM t WHERE day = 3", true),
        ("SELECT count(*) FROM t WHERE n = 3", false),
    ] {
        let (plan, text) = plan(&ctx, sql).await;
        assert_eq!(text.contains("BalancedScanExec"), balanced, "{sql}\n{text}");
        let got = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        assert_eq!(
            got.iter().map(|b| b.num_rows()).sum::<usize>(),
            if sql.contains("LIMIT") { 10 } else { 1 }
        );
        if sql.contains("LIMIT") {
            assert!(skipped(&plan) as i64 > LONG / 2, "{text}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn first_rows_leave_the_others_out() {
    let ctx = context(days());
    let plain = SessionContext::new();
    plain.register_table("t", Arc::new(days())).unwrap();
    // The share of the rows that is read at most; none: the scan has no filter.
    for (sql, most) in [
        ("SELECT id, at FROM t WHERE s <> '' ORDER BY at LIMIT 10", Some(0.4)),
        ("SELECT id, at FROM t WHERE s <> '' ORDER BY at DESC NULLS LAST LIMIT 10", Some(0.4)),
        // NULLs first: a day of them.
        ("SELECT id, at FROM t WHERE s <> '' ORDER BY at DESC, id LIMIT 10", Some(0.4)),
        ("SELECT id, at FROM t WHERE s <> '' ORDER BY at NULLS FIRST, id DESC LIMIT 10", Some(0.4)),
        // Ties of the first key.
        ("SELECT id, day, n FROM t WHERE s <> '' ORDER BY day, n DESC, id LIMIT 25", Some(0.4)),
        ("SELECT id, s FROM t WHERE n > 3 ORDER BY id DESC, s LIMIT 5 OFFSET 7", Some(0.4)),
        // Bounds tell nothing, the values of the key do.
        ("SELECT id, n FROM t WHERE s <> '' ORDER BY n, id LIMIT 10", Some(1.0)),
        // Few rows pass, which the sort has to see before the end.
        ("SELECT id, at FROM t WHERE n = 77 AND s <> '' ORDER BY at LIMIT 10", Some(0.7)),
        // Fewer rows than wanted.
        ("SELECT id, at FROM t WHERE id % 300000 = 1 ORDER BY at LIMIT 10", Some(1.0)),
        // Strings and what is computed are no such key.
        ("SELECT id, s FROM t WHERE n > 3 ORDER BY s, id LIMIT 10", None),
        ("SELECT id, at FROM t WHERE n > 3 ORDER BY abs(at), id LIMIT 10", None),
        // The aggregate and the inner limit need the other rows too.
        ("SELECT day, count(*) AS c FROM t GROUP BY day ORDER BY day LIMIT 3", None),
        (
            "WITH RECURSIVE r AS (
                SELECT 0 AS step, id FROM t WHERE id = 0
                UNION ALL
                SELECT step + 1, f.id FROM (SELECT id FROM t WHERE s <> '' ORDER BY id DESC LIMIT 1) f, r
                WHERE step < 3
             ) SELECT * FROM r ORDER BY step",
            Some(1.0),
        ),
    ] {
        let (plan, text) = plan(&ctx, sql).await;
        let filtered = text.contains("BalancedScanExec: filter=")
            || text.contains(", filter=DynamicFilter");
        assert_eq!(filtered, most.is_some(), "{sql}\n{text}");
        let expected = plain.sql(sql).await.unwrap().collect().await.unwrap();
        let expected = pretty_format_batches(&expected).unwrap().to_string();
        for _ in 0..3 {
            let again = reset_plan_states(plan.clone()).unwrap();
            let got = collect(again.clone(), ctx.task_ctx()).await.unwrap();
            let got = pretty_format_batches(&got).unwrap().to_string();
            assert_eq!(got, expected, "{sql}\n{text}");
            let read = 1.0 - skipped(&again) as f64 / LONG as f64;
            assert!(most.is_none_or(|most| read <= most), "{sql}: read {read}\n{text}");
        }
    }
    // One sort takes the rows of all partitions where a filter keeps few.
    for (sql, several) in [
        (
            "SELECT id, at FROM t WHERE n = 77 ORDER BY at LIMIT 200",
            false,
        ),
        (
            "SELECT id, at FROM t WHERE n = 77 AND s <> '' ORDER BY at DESC NULLS LAST LIMIT 200",
            false,
        ),
        (
            "SELECT id, at FROM t WHERE s = 'none' ORDER BY at LIMIT 10",
            false,
        ),
        (
            "SELECT id, at FROM t WHERE n = 77 ORDER BY at LIMIT 200 OFFSET 150",
            false,
        ),
        // The sort has its columns in another order, or fewer.
        (
            "SELECT at + 1 AS b, id, at FROM t WHERE n = 77 ORDER BY at LIMIT 200",
            false,
        ),
        (
            "SELECT id + 1 AS k FROM t WHERE n = 77 ORDER BY at LIMIT 200",
            false,
        ),
        // More rows, a filter that keeps most, and none.
        (
            "SELECT id, at FROM t WHERE n = 77 ORDER BY at, id LIMIT 2000",
            true,
        ),
        (
            "SELECT id, at FROM t WHERE s <> '' ORDER BY at, id LIMIT 200",
            true,
        ),
        ("SELECT id, at FROM t ORDER BY at, id LIMIT 10", true),
    ] {
        let (plan, text) = plan(&ctx, sql).await;
        let expected = plain.sql(sql).await.unwrap().collect().await.unwrap();
        let expected = pretty_format_batches(&expected).unwrap().to_string();
        let got = collect(plan, ctx.task_ctx()).await.unwrap();
        assert_eq!(
            pretty_format_batches(&got).unwrap().to_string(),
            expected,
            "{sql}"
        );
        let sorts = text.contains("SortPreservingMergeExec") || text.contains("RadixSortExec");
        assert_eq!(sorts, several, "{sql}\n{text}");
    }
}
