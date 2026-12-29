//! Recursive queries that run without a plan for each level, against
//! DataFusion's operator.
#![cfg(feature = "datafusion")]

use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::{
        array::{ArrayRef, Int32Array, Int64Array, RecordBatch, StringViewArray},
        util::display::{ArrayFormatter, FormatOptions},
    },
    datasource::MemTable,
    execution::{SessionStateBuilder, runtime_env::RuntimeEnvBuilder},
    physical_plan::{
        ExecutionPlan, collect, displayable, execute_stream, execution_plan::reset_plan_states,
    },
    prelude::{SessionConfig, SessionContext},
};
use futures::StreamExt;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

const NODES: i64 = 3000;
/// Enough for several tasks that read them into a table.
const MANY: i64 = 300_000;

/// A tree of [`NODES`] nodes below node 0, whose parents and keys can be NULL,
/// edges with circles between them, and [`MANY`] rows with 50021 keys.
fn tables() -> [(&'static str, RecordBatch); 3] {
    let id = |i: i64| (i % 97 != 5).then_some(i);
    let parent = |i: i64| (i > 0 && i % 31 != 7).then_some((i - 1) / 3);
    let ids = (0..NODES).map(id).collect::<Int64Array>();
    let parents = (0..NODES).map(parent).collect::<Int64Array>();
    let weights = (0..NODES).map(|i| (i % 11 != 3).then_some((i * 7919 % 101) as i32));
    let name = |i: i64| (i % 13 != 4).then(|| format!("the name of node {}", i % 700));
    let names = (0..NODES).map(name).collect::<StringViewArray>();
    let nodes = [
        ("id", Arc::new(ids) as ArrayRef),
        ("parent", Arc::new(parents)),
        ("w", Arc::new(weights.collect::<Int32Array>())),
        ("name", Arc::new(names)),
    ];
    let from = (0..NODES).map(|i| (i % 41 != 9).then_some(i * i % 211));
    let to = (0..NODES).map(|i| (i % 43 != 9).then_some(i * 17 % 211));
    let edges = [
        ("a", Arc::new(from.collect::<Int64Array>()) as ArrayRef),
        ("b", Arc::new(to.collect::<Int64Array>())),
    ];
    let batch = |columns: Vec<(&str, ArrayRef)>| {
        let columns = columns
            .into_iter()
            .map(|(name, column)| (name, column, true));
        RecordBatch::try_from_iter_with_nullable(columns).unwrap()
    };
    let keys = (0..MANY).map(|i| (i % 101 != 9).then_some(i % 50021));
    let many = [
        ("k", Arc::new(keys.collect::<Int64Array>()) as ArrayRef),
        ("v", Arc::new((0..MANY).collect::<Int64Array>())),
    ];
    [
        ("nodes", batch(nodes.into())),
        ("edges", batch(edges.into())),
        ("many", batch(many.into())),
    ]
}

/// `direct`: with the new operator or without, or DataFusion alone. `memory`:
/// the limit in bytes.
fn context(
    partitions: usize,
    batch: usize,
    direct: Option<bool>,
    memory: Option<usize>,
) -> SessionContext {
    let config = SessionConfig::new()
        .with_target_partitions(partitions)
        .with_batch_size(batch);
    let mut builder = SessionStateBuilder::new_with_default_features().with_config(config);
    if let Some(bytes) = memory {
        let env = RuntimeEnvBuilder::new().with_memory_limit(bytes, 1.0);
        builder = builder.with_runtime_env(env.build_arc().unwrap());
    }
    if let Some(direct) = direct {
        let options = AdapterOptions::throughput_cpu().with_direct_recursion(direct);
        builder = register(builder, options);
    }
    let ctx = SessionContext::new_with_state(builder.build());
    for (name, rows) in tables() {
        let batches = (0..rows.num_rows()).step_by(1000);
        let batches = batches.map(|start| rows.slice(start, 1000.min(rows.num_rows() - start)));
        let table = MemTable::try_new(rows.schema(), vec![batches.collect()]).unwrap();
        ctx.register_table(name, Arc::new(table)).unwrap();
    }
    ctx
}

async fn planned(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let frame = ctx.sql(sql).await.unwrap_or_else(|e| panic!("{sql}: {e}"));
    let plan = frame.create_physical_plan().await;
    plan.unwrap_or_else(|e| panic!("{sql}: {e}"))
}

fn direct(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let shown = displayable(plan.as_ref()).indent(false).to_string();
    shown.contains("RecursionExec") && !shown.contains("RecursiveQueryExec")
}

fn texts(batches: &[RecordBatch]) -> Vec<String> {
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = vec![];
    for batch in batches {
        let columns = batch.columns().iter();
        let columns = columns.map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap());
        let columns: Vec<_> = columns.collect();
        for row in 0..batch.num_rows() {
            let cells: Vec<_> = columns.iter().map(|c| c.value(row).to_string()).collect();
            rows.push(cells.join("|"));
        }
    }
    rows
}

/// The rows, as text and sorted, or the error.
async fn answer(ctx: &SessionContext, sql: &str) -> Result<Vec<String>, String> {
    let batches = collect(planned(ctx, sql).await, ctx.task_ctx()).await;
    let mut rows = texts(&batches.map_err(|e| e.strip_backtrace())?);
    rows.sort_unstable();
    Ok(rows)
}

/// Each with the number of its rows if that is known without running it.
const QUERIES: &[(&str, Option<usize>)] = &[
    (
        "WITH RECURSIVE t(n, s) AS (SELECT 1, CAST(0 AS BIGINT) UNION ALL \
         SELECT n + 1, s + n FROM t WHERE n < 700) SELECT * FROM t",
        Some(700),
    ),
    // Twice as many rows in each level.
    (
        "WITH RECURSIVE t(n, i) AS (SELECT 0, CAST(1 AS BIGINT) UNION ALL \
         SELECT n + 1, i * 2 + x FROM t, (VALUES (0), (1)) v(x) WHERE n < 15) SELECT * FROM t",
        Some((1 << 16) - 1),
    ),
    // The columns in another order, and one of them unused.
    (
        "WITH RECURSIVE t(a, b, c) AS (SELECT CAST(1 AS BIGINT), CAST(2 AS BIGINT), 'x' UNION ALL \
         SELECT b, a + b, 'y' FROM t WHERE b < 1000000) SELECT * FROM t",
        Some(29),
    ),
    (
        "WITH RECURSIVE t(id, d) AS (SELECT id, 0 FROM nodes WHERE id = 0 UNION ALL \
         SELECT n.id, t.d + 1 FROM t JOIN nodes n ON n.parent = t.id) SELECT * FROM t",
        None,
    ),
    (
        "WITH RECURSIVE t(id, d) AS (SELECT id, 0 FROM nodes WHERE id = 0 UNION ALL \
         SELECT n.id, t.d + 1 FROM nodes n JOIN t ON n.parent = t.id AND n.w > t.d * 5) \
         SELECT * FROM t",
        None,
    ),
    // Up from each node, with texts.
    (
        "WITH RECURSIVE t(id, up, path, d) AS (\
         SELECT id, parent, CAST(name AS VARCHAR), 0 FROM nodes UNION ALL \
         SELECT t.id, n.parent, t.path || '/' || n.name, t.d + 1 \
         FROM t JOIN nodes n ON n.id = t.up WHERE t.d < 6) SELECT * FROM t",
        None,
    ),
    // By a text, and by two keys.
    (
        "WITH RECURSIVE t(name, w, d) AS (SELECT name, w, 0 FROM nodes WHERE id = 8 UNION ALL \
         SELECT n.name, n.w, t.d + 1 FROM t JOIN nodes n ON n.name = t.name AND n.w <> t.w \
         WHERE t.d < 4) SELECT * FROM t",
        None,
    ),
    (
        "WITH RECURSIVE t(id, w, d) AS (SELECT id, w, 0 FROM nodes WHERE id < 50 UNION ALL \
         SELECT n.id, n.w, t.d + 1 FROM t JOIN nodes n ON n.id = t.id + 1 AND n.w % 7 = t.d % 7 \
         WHERE t.d < 9) SELECT * FROM t",
        None,
    ),
    // NULLs that are equal to each other.
    (
        "WITH RECURSIVE t(a, d) AS (SELECT CAST(NULL AS BIGINT), 0 UNION ALL \
         SELECT e.b, t.d + 1 FROM t JOIN edges e ON e.a IS NOT DISTINCT FROM t.a \
         WHERE t.d < 2) SELECT * FROM t",
        None,
    ),
    // Two tables, one of them joined itself.
    (
        "WITH RECURSIVE t(id, d) AS (SELECT CAST(3 AS BIGINT), 0 UNION ALL \
         SELECT n.id, t.d + 1 FROM t JOIN edges e ON e.a = t.id JOIN nodes n ON n.id = e.b * 3 \
         WHERE t.d < 2) SELECT * FROM t",
        None,
    ),
    (
        "WITH RECURSIVE t(id, d) AS (SELECT CAST(1 AS BIGINT), 0 UNION ALL \
         SELECT s.c, t.d + 1 FROM t JOIN (SELECT a, count(*) AS c FROM edges GROUP BY a) s \
         ON s.a = t.id WHERE t.d < 30) SELECT * FROM t",
        None,
    ),
    // All that can be reached. Circles end only since each row counts once.
    (
        "WITH RECURSIVE t(id) AS (SELECT CAST(1 AS BIGINT) UNION \
         SELECT e.b FROM t JOIN edges e ON e.a = t.id) SELECT * FROM t",
        None,
    ),
    (
        "WITH RECURSIVE t(a, b) AS (SELECT a, b FROM edges WHERE a < 9 UNION \
         SELECT t.a, e.b FROM t JOIN edges e ON e.a = t.b) SELECT * FROM t",
        None,
    ),
    // Without equal keys.
    (
        "WITH RECURSIVE t(id, d) AS (SELECT CAST(0 AS BIGINT) AS id, 0 AS d UNION ALL \
         SELECT n.id, t.d + 1 FROM t JOIN nodes n ON n.id > t.id AND n.id < t.id + 9 \
         AND n.w > 60 WHERE t.d < 8) SELECT * FROM t",
        None,
    ),
    (
        "WITH RECURSIVE t(id, d) AS (SELECT CAST(0 AS BIGINT) AS id, 0 AS d UNION ALL \
         SELECT n.id + t.id, t.d + 1 FROM nodes n CROSS JOIN t WHERE t.d < 1) SELECT * FROM t",
        Some(NODES as usize + 1),
    ),
    // No rows to start with, none in the table, and none that match.
    (
        "WITH RECURSIVE t(id) AS (SELECT id FROM nodes WHERE id < 0 UNION ALL \
         SELECT n.id FROM t JOIN nodes n ON n.parent = t.id) SELECT * FROM t",
        Some(0),
    ),
    (
        "WITH RECURSIVE t(id) AS (SELECT CAST(1 AS BIGINT) UNION ALL \
         SELECT n.id FROM t JOIN (SELECT * FROM nodes WHERE w > 1000) n ON n.parent = t.id) \
         SELECT * FROM t",
        Some(1),
    ),
    (
        "WITH RECURSIVE t(id) AS (SELECT CAST(1 AS BIGINT) UNION ALL \
         SELECT n.id FROM t, (SELECT * FROM nodes WHERE w > 1000) n) SELECT * FROM t",
        Some(1),
    ),
    // One recursion in the table of another, and one that starts another.
    (
        "WITH RECURSIVE s(k) AS (SELECT CAST(0 AS BIGINT) UNION ALL SELECT k + 1 FROM s \
         WHERE k < 40), t(id, d) AS (SELECT CAST(1 AS BIGINT), 0 UNION ALL \
         SELECT s.k + 1, t.d + 1 FROM t JOIN s ON s.k = t.id) SELECT * FROM t",
        Some(41),
    ),
    (
        "WITH RECURSIVE s(k) AS (SELECT CAST(0 AS BIGINT) UNION ALL SELECT k + 1 FROM s \
         WHERE k < 40), t(id, d) AS (SELECT k, 0 FROM s UNION ALL \
         SELECT id, d + 1 FROM t WHERE d < 3) SELECT * FROM t",
        Some(4 * 41),
    ),
    // Many rows: in the table, in the levels, and with the same key.
    (
        "WITH RECURSIVE t(v, d) AS (SELECT CAST(77 AS BIGINT), 0 UNION ALL \
         SELECT m.v % 50021, t.d + 1 FROM t JOIN many m ON m.k = t.v WHERE t.d < 5) \
         SELECT d, v, count(*) FROM t GROUP BY d, v",
        None,
    ),
    (
        "WITH RECURSIVE t(v, d) AS (SELECT v, 0 FROM many UNION ALL \
         SELECT m.v + 1, t.d + 1 FROM t JOIN many m ON m.k = t.v WHERE t.d < 3) \
         SELECT d, count(*), sum(v), min(v), max(v) FROM t GROUP BY d",
        Some(4),
    ),
    (
        "WITH RECURSIVE t(v, d) AS (SELECT CAST(5 AS BIGINT), 0 UNION ALL \
         SELECT m.v, t.d + 1 FROM t JOIN many m ON m.k % 3 = t.d AND m.v % 1000 = t.v \
         WHERE t.d < 3) SELECT * FROM t",
        None,
    ),
    (
        "WITH RECURSIVE t(v, d) AS (SELECT CAST(5 AS BIGINT), 0 UNION ALL \
         SELECT m.v % 1000, t.d + 1 FROM t JOIN many m ON m.v % 60000 < t.v \
         WHERE t.d < 3 AND t.v > 0) SELECT v, d, count(*) FROM t GROUP BY v, d",
        None,
    ),
    (
        "WITH RECURSIVE t(v) AS (SELECT CAST(5 AS BIGINT) UNION \
         SELECT (m.v * 7 + t.v) % 90001 FROM t JOIN many m ON m.k = t.v) SELECT * FROM t",
        None,
    ),
    // So many levels that the table is kept after some, and two such tables.
    (
        "WITH RECURSIVE t(v, d) AS (SELECT CAST(1 AS BIGINT) AS v, 0 AS d UNION ALL \
         SELECT m.v + 1, t.d + 1 FROM t JOIN many m ON m.v = t.v WHERE t.d < 60) \
         SELECT * FROM t",
        Some(61),
    ),
    (
        "WITH RECURSIVE t(v, d) AS (SELECT CAST(1 AS BIGINT) AS v, 0 AS d UNION ALL \
         SELECT n.v + 1, t.d + 1 FROM t JOIN many m ON m.v = t.v JOIN many n \
         ON n.v = m.v + 100 AND n.k <> t.d WHERE t.d < 40) SELECT * FROM t",
        None,
    ),
    // Few levels with a large table, by keys of other types, from below zero,
    // and with NULLs that are equal to each other.
    (
        "WITH RECURSIVE t(v, d) AS (SELECT DATE '1969-01-01' AS v, 0 AS d UNION ALL \
         SELECT m.b, t.d + 1 FROM t JOIN (SELECT arrow_cast(CAST(v - 150000 AS INT), 'Date32') \
         AS a, arrow_cast(CAST(v - 149990 AS INT), 'Date32') AS b FROM many) m ON m.a = t.v \
         WHERE t.d < 50) SELECT * FROM t",
        Some(51),
    ),
    (
        "WITH RECURSIVE t(v, d) AS (SELECT arrow_cast(-9, 'Timestamp(Millisecond, None)') AS v, \
         0 AS d UNION ALL SELECT m.b, t.d + 1 FROM t JOIN (\
         SELECT arrow_cast(v - 150000, 'Timestamp(Millisecond, None)') AS a, \
         arrow_cast(v - 149000, 'Timestamp(Millisecond, None)') AS b FROM many) m ON m.a = t.v \
         WHERE t.d < 9) SELECT * FROM t",
        Some(10),
    ),
    (
        "WITH RECURSIVE t(a, d) AS (SELECT CAST(NULL AS BIGINT) AS a, 0 AS d UNION ALL \
         SELECT m.v, t.d + 1 FROM t JOIN many m ON m.k IS NOT DISTINCT FROM t.a \
         WHERE t.d < 3) SELECT * FROM t",
        None,
    ),
    // A table that is read elsewhere too.
    (
        "WITH RECURSIVE s AS (SELECT k, max(v) AS v, count(*) AS c FROM many GROUP BY k), \
         t(v, d) AS (SELECT CAST(7 AS BIGINT) AS v, 0 AS d UNION ALL \
         SELECT s.v % 50000, t.d + 1 FROM t JOIN s ON s.k = t.v WHERE t.d < 20) \
         SELECT t.d, t.v, s.c FROM t JOIN s ON s.k = t.v",
        None,
    ),
    // Read twice.
    (
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 60) \
         SELECT a.n, b.n FROM t a JOIN t b ON a.n = b.n + 1",
        Some(59),
    ),
];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_rows() {
    for (partitions, batch) in [(1, 8192), (4, 100), (8, 8192)] {
        let plain = context(partitions, batch, None, None);
        let ours = context(partitions, batch, Some(true), None);
        let without = context(partitions, batch, Some(false), None);
        for (sql, count) in QUERIES {
            assert!(direct(&planned(&ours, sql).await), "{sql}");
            let rows = answer(&ours, sql).await.unwrap();
            assert_eq!(rows, answer(&plain, sql).await.unwrap(), "{sql}");
            assert_eq!(rows, answer(&without, sql).await.unwrap(), "{sql}");
            assert_eq!(count.unwrap_or(rows.len()), rows.len(), "{sql}");
            assert!(count == &Some(0) || !rows.is_empty(), "{sql}");
        }
    }
}

/// The rows of a level are not computed again for each task that joins them
/// with a part of a table.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn random_values() {
    let ctx = context(4, 8192, Some(true), None);
    let sql = "WITH RECURSIVE t(v, r, d) AS (\
               SELECT CAST(0 AS BIGINT) AS v, CAST(0 AS DOUBLE) AS r, 0 AS d UNION ALL \
               SELECT m.v, s.r, s.d + 1 FROM (SELECT v, random() AS r, d FROM t WHERE d < 1) s \
               JOIN many m ON m.v % 1000 >= s.v AND s.r >= 0) \
               SELECT d, count(*), count(DISTINCT r) FROM t GROUP BY d";
    assert!(direct(&planned(&ctx, sql).await));
    let rows = answer(&ctx, sql).await.unwrap();
    assert_eq!(rows, ["0|1|1".to_string(), format!("1|{MANY}|1")]);
}

/// What a level cannot be computed from alone stays with DataFusion.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn other_plans() {
    let terms = [
        // Another value for each level.
        "SELECT t.id + 1, t.d + 1 FROM t JOIN (SELECT id, random() AS r FROM nodes) n \
         ON n.id = t.id AND n.r >= 0 WHERE t.d < 5",
        // Not inner joins.
        "SELECT t.id + 1, t.d + 1 FROM t LEFT JOIN nodes n ON n.id = t.id WHERE t.d < 5",
        "SELECT t.id + 1, t.d + 1 FROM t WHERE t.id IN (SELECT parent FROM nodes) AND t.d < 5",
        "SELECT s.c, t.d + 1 FROM (SELECT * FROM t WHERE d < 5) t JOIN \
         (SELECT a, count(*) AS c FROM edges GROUP BY a) s ON s.a = t.id LEFT JOIN nodes n \
         ON n.id = t.id",
        // All rows of the level at once.
        "SELECT max(t.id) + 1, t.d + 1 FROM t WHERE t.d < 5 GROUP BY t.d",
        "SELECT * FROM (SELECT t.id + 1, t.d + 1 FROM t WHERE t.d < 5 ORDER BY t.id LIMIT 3)",
    ];
    let (plain, ours) = (
        context(4, 8192, None, None),
        context(4, 8192, Some(true), None),
    );
    for term in terms {
        let sql = format!(
            "WITH RECURSIVE t(id, d) AS (SELECT CAST(1 AS BIGINT), 0 UNION ALL {term}) \
             SELECT * FROM t"
        );
        assert!(!direct(&planned(&ours, &sql).await), "{sql}");
        let rows = answer(&ours, &sql).await.unwrap();
        assert_eq!(rows, answer(&plain, &sql).await.unwrap(), "{sql}");
        assert!(rows.len() > 1, "{sql}");
    }
}

/// A limit takes the rows it needs from a recursion without an end, also if a
/// later level fails.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn limits() {
    let ours = context(4, 8192, Some(true), None);
    let endless = "WITH RECURSIVE t(n) AS (SELECT CAST(1 AS BIGINT) UNION ALL \
                   SELECT n + 1 FROM t) SELECT n FROM t LIMIT 5000";
    assert!(direct(&planned(&ours, endless).await));
    assert_eq!(answer(&ours, endless).await.unwrap().len(), 5000);
    let fails = "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 100 / (8 - n) * 0 + 1 \
                 FROM t) SELECT n FROM t";
    let error = answer(&ours, fails).await.unwrap_err();
    assert!(error.contains("Divide by zero"), "{error}");
    let limited = answer(&ours, &format!("{fails} LIMIT 6")).await;
    assert_eq!(limited.unwrap(), ["1", "2", "3", "4", "5", "6"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_errors() {
    let (plain, ours) = (
        context(4, 8192, None, None),
        context(4, 8192, Some(true), None),
    );
    let queries = [
        // In a level, in the table, and in what a join compares.
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n / (n - 1) FROM t) SELECT * FROM t",
        "WITH RECURSIVE t(n) AS (SELECT CAST(1 AS BIGINT) UNION ALL SELECT s.q FROM t JOIN \
         (SELECT id, id / (id - 77) AS q FROM nodes) s ON s.id = t.n) SELECT * FROM t",
        "WITH RECURSIVE t(n) AS (SELECT CAST(1 AS BIGINT) UNION ALL SELECT id FROM t JOIN nodes \
         ON parent = n AND 10 / (id - 6) < n) SELECT * FROM t",
    ];
    for sql in queries {
        assert!(direct(&planned(&ours, sql).await), "{sql}");
        for ctx in [&plain, &ours] {
            let error = answer(ctx, sql).await.unwrap_err();
            assert!(error.contains("Divide by zero"), "{sql}: {error}");
        }
    }
    // The table is not read without a row that could need it.
    let unread = "WITH RECURSIVE t(n) AS (SELECT id FROM nodes WHERE id < 0 UNION ALL \
                  SELECT s.q FROM t JOIN (SELECT id, id / (id - 77) AS q FROM nodes) s \
                  ON s.id = t.n) SELECT * FROM t";
    for ctx in [&plain, &ours] {
        assert_eq!(answer(ctx, unread).await, Ok(vec![]));
    }
}

/// With too little memory for the table, it is read for each level instead,
/// which needs no more than DataFusion does.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn little_memory() {
    let sql = "WITH RECURSIVE t(id, d) AS (SELECT CAST(0 AS BIGINT) AS id, 0 AS d UNION ALL \
               SELECT n.id, t.d + 1 FROM t JOIN nodes n ON n.parent = t.id) SELECT * FROM t";
    let rows = answer(&context(4, 8192, None, None), sql).await.unwrap();
    let mut outcomes = [0, 0];
    for kilobytes in [1, 10, 30, 60, 100, 200, 400, 800, 4000] {
        let limit = Some(kilobytes << 10);
        let plain = answer(&context(4, 8192, None, limit), sql).await;
        let ours = answer(&context(4, 8192, Some(true), limit), sql).await;
        match &ours {
            Ok(found) => assert_eq!(found, &rows),
            Err(error) => {
                assert!(error.contains("Resources exhausted"), "{error}");
                assert!(plain.is_err(), "{kilobytes}: {error}");
            }
        }
        outcomes[usize::from(ours.is_ok())] += 1;
    }
    assert!(outcomes.iter().all(|&count| count > 0), "{outcomes:?}");
    // The table has 5 MB, and with its index twice that.
    let sql = "WITH RECURSIVE t(v, d) AS (SELECT CAST(1 AS BIGINT) AS v, 0 AS d UNION ALL \
               SELECT m.v + 1, t.d + 1 FROM t JOIN many m ON m.v = t.v WHERE t.d < 90) \
               SELECT * FROM t";
    for megabytes in [2, 6, 100] {
        let ours = context(4, 8192, Some(true), Some(megabytes << 20));
        assert_eq!(answer(&ours, sql).await.unwrap().len(), 91, "{megabytes}");
    }
}

/// The memory is given back at the end, and when the rows are dropped.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stops_when_dropped() {
    let ctx = context(4, 8192, Some(true), Some(1 << 30));
    let queries = [
        "WITH RECURSIVE t(n) AS (SELECT CAST(1 AS BIGINT) UNION ALL SELECT n + 1 FROM t) \
         SELECT max(n) FROM t",
        "WITH RECURSIVE t(n) AS (SELECT id FROM nodes UNION ALL SELECT n.id FROM t \
         JOIN nodes n ON n.id = t.n) SELECT max(n) FROM t",
        "WITH RECURSIVE t(n) AS (SELECT id AS n FROM nodes UNION ALL SELECT n.id FROM t \
         JOIN nodes n ON n.id > t.n + 2990 OR n.id = t.n) SELECT max(n) FROM t",
    ];
    for sql in queries {
        let plan = planned(&ctx, sql).await;
        assert!(direct(&plan), "{sql}");
        let mut rows = execute_stream(plan, ctx.task_ctx()).unwrap();
        let start = Instant::now();
        let stopped = tokio::time::timeout(Duration::from_millis(200), rows.next()).await;
        assert!(stopped.is_err(), "{sql}");
        assert!(start.elapsed() < Duration::from_secs(10), "{sql}");
        drop(rows);
        let pool = ctx.runtime_env().memory_pool.clone();
        while pool.reserved() > 0 {
            assert!(start.elapsed() < Duration::from_secs(20), "{sql}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}

/// A plan can run again, after a reset as for a level of another recursion.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn runs_again() {
    let ctx = context(4, 8192, Some(true), None);
    for (sql, _) in QUERIES {
        let plan = planned(&ctx, sql).await;
        let mut answers = vec![];
        for _ in 0..2 {
            let plan = reset_plan_states(plan.clone()).unwrap();
            let batches = collect(plan, ctx.task_ctx()).await.unwrap();
            let mut rows = texts(&batches);
            rows.sort_unstable();
            answers.push(rows);
        }
        assert_eq!(answers[0], answers[1], "{sql}");
    }
}
