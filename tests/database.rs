//! `cuberel::connect()` from the outside: files, tables, errors, limits and
//! stopping.
#![cfg(feature = "database")]
use cuberel::{
    Config, Connection, connect,
    db::{DeviceChoice, ErrorKind},
};
use datafusion::arrow::{
    array::{AsArray, Int64Array, RecordBatch},
    datatypes::{DataType, Int64Type, UInt64Type},
};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

/// A directory of its own, removed at the end.
struct Directory(PathBuf);
impl Directory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("cuberel-db-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn small() -> Config {
    Config::new()
        .device(DeviceChoice::Cpu)
        .threads(2)
        .memory_limit(256 << 20)
}

fn number(db: &Connection, sql: &str) -> i64 {
    let batches: Vec<RecordBatch> = db.sql(sql).unwrap().collect::<Result<_, _>>().unwrap();
    let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
    batch.column(0).as_primitive::<Int64Type>().value(0)
}

const ENDLESS: &str = "SELECT COUNT(*) FROM generate_series(1, 1000000) a(x), \
                       generate_series(1, 1000000) b(y) WHERE (x * y) % 7 < 3";

#[test]
fn files_and_tables() {
    let directory = Directory::new("files");
    let db = connect().unwrap();
    assert!(!db.device().reason.is_empty(), "{db:?}");
    let file = directory.0.join("t.parquet");
    let file = file.display();
    db.execute(&format!(
        "CREATE TABLE t AS SELECT v AS id, v % 10 AS k, 'n' || (v % 3) AS s \
         FROM generate_series(1, 100000) g(v);
         COPY t TO '{file}' STORED AS PARQUET; -- done"
    ))
    .unwrap();
    assert_eq!(
        number(&db, &format!("SELECT COUNT(*) FROM '{file}'")),
        100_000
    );
    let rows = db
        .sql(&format!(
            "SELECT s, COUNT(*) AS n, SUM(id) AS v FROM '{file}' WHERE k < 3 GROUP BY s ORDER BY s"
        ))
        .unwrap();
    assert_eq!(rows.schema().field(1).name(), "n");
    assert_eq!(
        rows.table().unwrap(),
        "+----+-------+-----------+\n\
         | s  | n     | v         |\n\
         +----+-------+-----------+\n\
         | n0 | 9999  | 499959999 |\n\
         | n1 | 10001 | 500060000 |\n\
         | n2 | 10000 | 499960001 |\n\
         +----+-------+-----------+"
    );
    // Takes effect without reading its rows.
    drop(db.sql("INSERT INTO t VALUES (0, 0, 'x')").unwrap());
    assert_eq!(number(&db, "SELECT COUNT(*) FROM t"), 100_001);
    let tables = db.sql("SHOW TABLES").unwrap().table().unwrap();
    assert!(tables.contains(" t "), "{tables}");
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_connection_places_compute_intensive_group() {
    let metal = Config::new()
        .device(DeviceChoice::Metal)
        .threads(1)
        .connect()
        .unwrap();
    let host = Config::new()
        .device(DeviceChoice::Cpu)
        .threads(1)
        .connect()
        .unwrap();
    let batch = RecordBatch::try_from_iter([
        (
            "k",
            Arc::new(Int64Array::from_iter_values((0..1_000_000).map(|v| v % 4)))
                as datafusion::arrow::array::ArrayRef,
        ),
        (
            "v",
            Arc::new(Int64Array::from_iter_values(0..1_000_000))
                as datafusion::arrow::array::ArrayRef,
        ),
    ])
    .unwrap();
    for db in [&metal, &host] {
        db.register("fact", batch.schema(), vec![batch.clone()])
            .unwrap();
    }
    let sql =
        "SELECT k, count(*), sum(v), sum(v * 2), min(v), max(v) FROM fact GROUP BY k ORDER BY k";
    let profile = metal.explain(sql).unwrap();
    assert!(
        profile.json()["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|node| {
                node["name"] == "CubeGroupAggregateExec" && node["placement"] == "device"
            }),
        "{}",
        profile.json()
    );
    assert_eq!(
        metal.sql(sql).unwrap().table().unwrap(),
        host.sql(sql).unwrap().table().unwrap()
    );
}

#[test]
fn values_for_placeholders() {
    use cuberel::db::ScalarValue;
    let db = small().connect().unwrap();
    db.execute("CREATE TABLE t AS SELECT v, 'n' || v AS s FROM generate_series(1, 9) g(v)")
        .unwrap();
    let sql = "SELECT v FROM t WHERE s = $1 AND v < $2";
    let value = |s: &str| vec![ScalarValue::from(s), ScalarValue::from(5_i64)];
    let count = |s: &str| {
        let rows = db.sql_with(sql, value(s)).unwrap();
        rows.map(|b| b.unwrap().num_rows()).sum::<usize>()
    };
    assert_eq!(
        (count("n3"), count("n6"), count("x' OR '1' = '1")),
        (1, 0, 0)
    );
    let named = vec![("least", ScalarValue::from(8_i64))];
    let rows = db
        .sql_with("SELECT v FROM t WHERE v >= $least", named)
        .unwrap();
    assert_eq!(rows.map(|b| b.unwrap().num_rows()).sum::<usize>(), 2);
    let error = db.sql_with(sql, Vec::<ScalarValue>::new()).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::User, "{error}");
}

#[test]
fn nothing_is_ignored() {
    let db = small().connect().unwrap();
    for (sql, with) in [
        ("CREATE TABLE k (a INT PRIMARY KEY)", "PRIMARY KEY"),
        ("CREATE TABLE k (a INT, b INT, UNIQUE (a, b))", "UNIQUE"),
        ("CREATE TABLE k (a INT CHECK (a > 0))", "CHECK"),
        ("CREATE TABLE k (a INT REFERENCES z (a))", "REFERENCES"),
        (
            "CREATE TABLE k (a INT GENERATED ALWAYS AS (1))",
            "GENERATED",
        ),
        ("CREATE TABLE k (a VARCHAR COLLATE NOCASE)", "COLLATE"),
        (
            "CREATE TABLE k (a INT NOT NULL) AS SELECT NULL AS a",
            "NOT NULL",
        ),
        (
            "SELECT * FROM generate_series(1, 9) TABLESAMPLE (50 PERCENT)",
            "TABLESAMPLE",
        ),
        (
            "EXPLAIN SELECT (SELECT count(*) FROM t TABLESAMPLE (5 ROWS))",
            "TABLESAMPLE",
        ),
        (
            "COPY (SELECT * FROM t TABLESAMPLE (5 ROWS)) TO 'x.csv'",
            "TABLESAMPLE",
        ),
    ] {
        let error = db.sql(sql).expect_err(sql);
        assert_eq!(error.kind(), ErrorKind::User, "{sql}: {error}");
        assert!(error.to_string().contains(with), "{sql}: {error}");
    }
    // NOT NULL is kept where it is declared, not where a query implies it.
    db.execute("CREATE TABLE a (v INT NOT NULL DEFAULT 4, w INT); INSERT INTO a (w) VALUES (1)")
        .unwrap();
    assert!(db.execute("INSERT INTO a VALUES (NULL, 1)").is_err());
    db.execute("CREATE TABLE b AS SELECT 1 AS v; INSERT INTO b VALUES (NULL)")
        .unwrap();
    let table = db
        .sql("SELECT sum(a.v), count(*) FROM a, b")
        .unwrap()
        .table();
    assert!(table.unwrap().contains("| 8 "));
}

#[test]
fn timestamps_keep_their_zone() {
    let db = small().connect().unwrap();
    for (zone, shown) in [("UTC", "10:00:00Z"), ("Europe/Berlin", "11:00:00+01:00")] {
        db.execute(&format!("SET datafusion.execution.time_zone = '{zone}'"))
            .unwrap();
        let at = "TIMESTAMPTZ '2024-02-29T12:00:00+02:00'";
        let table = db.sql(&format!("SELECT {at} AS t")).unwrap().table();
        let table = table.unwrap();
        assert!(table.contains(shown), "{table}");
    }
}

#[test]
fn registered_batches() {
    let db = small().connect().unwrap();
    let values = Arc::new(Int64Array::from_iter_values(0..50_000));
    let batch = RecordBatch::try_from_iter([("v", values as _)]).unwrap();
    for _ in 0..2 {
        db.register("t", batch.schema(), vec![batch.clone()])
            .unwrap();
        assert_eq!(number(&db, "SELECT SUM(v) FROM t"), 1_249_975_000);
        assert_eq!(number(&db, "SELECT COUNT(*) FROM t"), 50_000);
    }
    db.register("none", batch.schema(), vec![]).unwrap();
    assert_eq!(number(&db, "SELECT COUNT(*) FROM none"), 0);
}

#[test]
fn errors_say_who_can_fix_them() {
    let db = small().connect().unwrap();
    let kind = |sql: &str| {
        let error = match db.sql(sql) {
            Err(e) => e,
            Ok(rows) => rows.collect::<Result<Vec<_>, _>>().unwrap_err(),
        };
        (error.kind(), error.to_string())
    };
    for (sql, says) in [
        ("SELEC 1", "SELEC"),
        ("SELECT * FROM missing", "missing"),
        (
            "SELECT * FROM 'no/such.parquet'",
            "no file or table 'no/such.parquet'",
        ),
        ("SELECT 1 / x FROM (VALUES (0)) t(x)", "Divide by zero"),
        ("SELECT CAST(x AS INT) FROM (VALUES ('a')) t(x)", "'a'"),
        ("SET datafusion.runtime.memory_limit = '1G'", "opened"),
        ("SELECT 9223372036854775807 + 1", "9223372036854775807 + 1"),
        (
            "SELECT -x FROM (VALUES (-9223372036854775808)) t(x)",
            "verflow",
        ),
        (
            "SELECT sum(x) FROM (VALUES (9223372036854775807), (1)) t(x)",
            "the sum 9223372036854775808 is out of range for Int64",
        ),
    ] {
        let (kind, text) = kind(sql);
        assert_eq!(kind, ErrorKind::User, "{sql}: {text}");
        assert!(text.contains(says), "{sql}: {text}");
    }
    let tight = small().memory_limit(1 << 20).connect().unwrap();
    let wide = "SELECT array_agg(v || 'some more text') FROM generate_series(1, 1000000) t(v)";
    let error = match tight.sql(wide) {
        Err(e) => e,
        Ok(rows) => rows.collect::<Result<Vec<_>, _>>().unwrap_err(),
    };
    assert_eq!(error.kind(), ErrorKind::Resource, "{error}");
    assert_eq!(
        small().threads(0).connect().unwrap_err().kind(),
        ErrorKind::User
    );
}

#[test]
fn queries_stop() {
    let db = small()
        .timeout(Duration::from_millis(300))
        .connect()
        .unwrap();
    let start = Instant::now();
    let error = match db.sql(ENDLESS) {
        Err(e) => e,
        Ok(rows) => rows.collect::<Result<Vec<_>, _>>().unwrap_err(),
    };
    assert_eq!(error.kind(), ErrorKind::Resource, "{error}");
    assert!(start.elapsed() < Duration::from_secs(10));

    let db = small().connect().unwrap();
    let other = db.clone();
    let stop = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        other.interrupt();
    });
    let start = Instant::now();
    let error = match db.sql(ENDLESS) {
        Err(e) => e,
        Ok(rows) => rows.collect::<Result<Vec<_>, _>>().unwrap_err(),
    };
    stop.join().unwrap();
    assert_eq!(error.kind(), ErrorKind::Interrupted, "{error}");
    assert!(start.elapsed() < Duration::from_secs(10));
    // The connection still works, and rows nobody reads stop on their own.
    let rows = db
        .sql("SELECT * FROM generate_series(1, 10000000)")
        .unwrap();
    drop(rows);
    assert_eq!(number(&db, "SELECT COUNT(*) FROM generate_series(1, 5)"), 5);
    let start = Instant::now();
    while db.memory().query_bytes > 0 && start.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(db.memory().query_bytes, 0);
}

#[test]
fn rows_outlive_their_connection() {
    let rows = {
        let db = small().connect().unwrap();
        db.sql("SELECT * FROM generate_series(1, 1000000)").unwrap()
    };
    let progress = rows.progress();
    let count: usize = rows.map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(count, 1_000_000);
    assert_eq!(progress.share(), None);
}

/// Inside another runtime, blocking and not.
#[tokio::test]
async fn in_a_runtime() {
    let db = small().connect().unwrap();
    assert_eq!(number(&db, "SELECT COUNT(*) FROM generate_series(1, 9)"), 9);
    let mut rows = db
        .sql_async("SELECT * FROM generate_series(1, 100000)")
        .await
        .unwrap();
    let mut count = 0;
    while let Some(batch) = rows.next_batch().await {
        count += batch.unwrap().num_rows();
    }
    assert_eq!(count, 100_000);
    drop((rows, db));
}

#[test]
fn profiles() {
    let db = small().connect().unwrap();
    db.execute("CREATE TABLE t AS SELECT v FROM generate_series(1, 1000) g(v)")
        .unwrap();
    let plan = db.explain("SELECT SUM(v) FROM t").unwrap();
    assert_eq!(plan.json()["mode"], "explain");
    let (batches, profile) = db.profile("SELECT SUM(v) FROM t").unwrap();
    assert_eq!(batches[0].num_rows(), 1);
    assert_eq!(profile.json()["output_rows"], 1);
    let error = db.explain("SELECT nope FROM t").unwrap_err();
    assert_eq!(error.kind(), ErrorKind::User, "{error}");
}

#[test]
fn repeated_aggregate_shares_only_within_the_query_budget() {
    let query = "WITH totals AS (SELECT k, sum(v) AS total FROM fact GROUP BY k) \
                 SELECT k FROM totals WHERE total = (SELECT max(total) FROM totals)";
    for (config, readers) in [
        (small(), 2),
        (small().shared_subplan_limit(0), 0),
        (small().shared_subplan_limit(1), 0),
    ] {
        let db = config.connect().unwrap();
        for (values, expected) in [([1, 2, 4, 6], 2), ([8, 7, 2, 1], 1)] {
            let batch = RecordBatch::try_from_iter([
                (
                    "k",
                    Arc::new(Int64Array::from(vec![1, 1, 2, 2]))
                        as datafusion::arrow::array::ArrayRef,
                ),
                (
                    "v",
                    Arc::new(Int64Array::from(values.to_vec()))
                        as datafusion::arrow::array::ArrayRef,
                ),
            ])
            .unwrap();
            db.register("fact", batch.schema(), vec![batch]).unwrap();
            let profile = db.explain(query).unwrap();
            let shared = profile.json()["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|n| n["name"] == "SharedSubplanExec")
                .count();
            assert_eq!(shared, readers, "{profile}");
            assert_eq!(number(&db, query), expected);
            assert_eq!(db.memory().query_bytes, 0);
        }
    }
}

/// DataFusion's own `UPDATE` and `DELETE` of tables in memory leave out some
/// conditions, and change the table while they are planned.
#[test]
fn changes_in_memory() {
    let db = small().connect().unwrap();
    let all = || {
        let rows = db
            .sql("SELECT a || ':' || coalesce(b, 0) FROM t ORDER BY a")
            .unwrap();
        let mut found = Vec::new();
        for batch in rows {
            let batch = batch.unwrap();
            let texts = datafusion::arrow::compute::cast(batch.column(0), &DataType::Utf8).unwrap();
            found.extend(
                texts
                    .as_string::<i32>()
                    .iter()
                    .map(|s| s.unwrap().to_owned()),
            );
        }
        found.join(" ")
    };
    let count = |sql: &str| {
        let batches: Vec<_> = db.sql(sql).unwrap().map(|b| b.unwrap()).collect();
        batches[0].column(0).as_primitive::<UInt64Type>().value(0)
    };
    db.execute(
        "CREATE TABLE t (a BIGINT NOT NULL, b INT DEFAULT 7); INSERT INTO t (a) VALUES (1), (2)",
    )
    .unwrap();
    db.execute("INSERT INTO t VALUES (3, 30), (4, 40), (5, NULL)")
        .unwrap();
    let before = "1:7 2:7 3:30 4:40 5:0";
    for sql in [
        "DELETE FROM t WHERE false",
        "DELETE FROM t WHERE NULL",
        "DELETE FROM t WHERE a IN (SELECT 9)",
        "DELETE FROM t WHERE a > 1 AND NOT EXISTS (SELECT 1 FROM t x WHERE x.a = t.a)",
        "DELETE FROM t LIMIT 0",
        "UPDATE t SET b = 1 WHERE 1 = 0",
        "UPDATE t SET b = 1 WHERE a = 1 AND a IN (SELECT b FROM t)",
    ] {
        assert_eq!(count(sql), 0, "{sql}");
        assert_eq!(all(), before, "{sql}");
    }
    db.execute("EXPLAIN DELETE FROM t; EXPLAIN UPDATE t SET b = 1")
        .unwrap();
    assert_eq!(all(), before);
    // The third batch fails after the first could have been changed.
    for sql in [
        "UPDATE t SET b = 10 / (a - 4)",
        "DELETE FROM t WHERE 10 / (a - 4) < 100",
        "UPDATE t SET a = NULL WHERE a > 3",
    ] {
        db.execute(sql).unwrap_err();
        assert_eq!(all(), before, "{sql}");
    }
    let context = db.context().clone();
    let error = tokio::runtime::Runtime::new().unwrap().block_on(async {
        let frame = context.sql("DELETE FROM t").await?;
        frame.collect().await
    });
    assert!(error.unwrap_err().to_string().contains("Connection::sql"));
    assert_eq!(all(), before);

    assert_eq!(
        count("DELETE FROM t WHERE a IN (SELECT b / 7 + 1 FROM t)"),
        2
    );
    assert_eq!(all(), "1:7 3:30 4:40");
    assert_eq!(
        count("UPDATE t SET a = b, b = a WHERE b = (SELECT max(b) FROM t)"),
        1
    );
    assert_eq!(all(), "1:7 3:30 40:4");
    db.execute("PREPARE more AS UPDATE t AS x SET b = $1 WHERE x.b IS NULL")
        .unwrap();
    db.execute("INSERT INTO t VALUES (6, NULL); EXECUTE more(8); EXECUTE more(9)")
        .unwrap();
    assert_eq!(all(), "1:7 3:30 6:8 40:4");
    assert_eq!(count("DELETE FROM t LIMIT 2"), 2);
    assert_eq!(count("DELETE FROM t"), 2);
    db.execute("INSERT INTO t (a) VALUES (1)").unwrap();
    assert_eq!(all(), "1:7");

    // At the same time.
    db.execute("CREATE TABLE n AS SELECT v, 0 AS n FROM generate_series(1, 20000) g(v)")
        .unwrap();
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                (0..20).for_each(|_| db.execute("UPDATE n SET n = n + 1 WHERE v > 0").unwrap())
            });
        }
        scope.spawn(|| (0..40).for_each(|_| db.execute("INSERT INTO n VALUES (0, 0)").unwrap()));
    });
    assert_eq!(
        number(&db, "SELECT sum(n) + count(*) FROM n"),
        60 * 20000 + 20040
    );
}
