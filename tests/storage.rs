//! Databases on disk, through the public interface.
#![cfg(feature = "database")]
use arrow_array::{cast::AsArray, types::Int64Type};
use cuberel::{
    Config, Connection,
    db::{DeviceChoice, ErrorKind},
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::Duration,
};

/// A directory of one test.
struct Place(PathBuf);
impl Place {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = format!("cuberel-storage-{}-{next}-{name}", std::process::id());
        let path = std::env::temp_dir().join(path);
        let _ = fs::remove_dir_all(&path);
        Self(path)
    }
    fn open(&self) -> Connection {
        config().open(&self.0).unwrap()
    }
    fn files(&self) -> usize {
        fs::read_dir(self.0.join("data")).unwrap().count()
    }
}
impl Drop for Place {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn config() -> Config {
    Config::new()
        .device(DeviceChoice::Cpu)
        .threads(4)
        .memory_limit(512 << 20)
}

/// The rows of a query without the frame of a text table.
fn rows(db: &Connection, sql: &str) -> Vec<String> {
    let table = db.sql(sql).and_then(|rows| rows.table());
    let table = table.unwrap_or_else(|e| panic!("{sql}: {e}"));
    let lines = table.lines().skip(3).filter(|l| l.starts_with('|'));
    lines
        .map(|l| {
            let cells = l.trim_matches('|').split('|').map(str::trim);
            cells.collect::<Vec<_>>().join(" ")
        })
        .collect()
}

#[track_caller]
fn fails(db: &Connection, sql: &str, with: &str) {
    let error = db.execute(sql).expect_err(sql);
    assert_eq!(error.kind(), ErrorKind::User, "{sql}: {error}");
    assert!(error.to_string().contains(with), "{sql}: {error}");
}

#[test]
fn tables_and_views_are_there_again() {
    let place = Place::new("again");
    let db = place.open();
    db.execute(
        "CREATE TABLE t (a BIGINT NOT NULL, s VARCHAR);
         INSERT INTO t VALUES (1, 'x'), (2, NULL);
         INSERT INTO t (s, a) VALUES ('ü', 3);
         CREATE TABLE IF NOT EXISTS t AS SELECT 9 AS a;
         CREATE TABLE u AS SELECT a * 2 AS b, s FROM t;
         CREATE TABLE gone AS SELECT 1 AS a;
         CREATE TABLE empty (d DATE, n DECIMAL(9, 2));
         CREATE VIEW v AS SELECT b, upper(s) AS s FROM u WHERE b > 2;
         CREATE VIEW w AS SELECT count(*) AS n FROM v;
         DROP TABLE gone;
         CREATE OR REPLACE TABLE u AS SELECT a * 3 AS b, s FROM t;",
    )
    .unwrap();
    let check = |db: &Connection| {
        assert_eq!(rows(db, "SELECT * FROM t ORDER BY a"), ["1 x", "2 ", "3 ü"]);
        assert_eq!(rows(db, "SELECT * FROM u ORDER BY b"), ["3 x", "6 ", "9 ü"]);
        assert_eq!(rows(db, "SELECT * FROM v ORDER BY b"), ["3 X", "6 ", "9 Ü"]);
        assert_eq!(rows(db, "SELECT * FROM w"), ["3"]);
        assert_eq!(rows(db, "SELECT * FROM empty"), [""; 0]);
        let names = "SELECT table_name, table_type FROM information_schema.tables \
                     WHERE table_schema = 'public' ORDER BY 1";
        let all = [
            "empty BASE TABLE",
            "t BASE TABLE",
            "u BASE TABLE",
            "v VIEW",
            "w VIEW",
        ];
        assert_eq!(rows(db, names), all);
        fails(db, "INSERT INTO t VALUES (NULL, 'x')", "null");
        fails(db, "SELECT * FROM gone", "gone");
    };
    check(&db);
    drop(db);
    // Two files of t, one of u.
    assert_eq!(place.files(), 3);
    let db = place.open();
    check(&db);
    // And it goes on from there.
    db.execute("INSERT INTO empty VALUES (DATE '2024-02-29', 1.5); DROP VIEW w")
        .unwrap();
    db.execute("INSERT OVERWRITE t SELECT 7, 'only'").unwrap();
    drop(db);
    let db = place.open();
    assert_eq!(rows(&db, "SELECT * FROM empty"), ["2024-02-29 1.50"]);
    assert_eq!(rows(&db, "SELECT * FROM t"), ["7 only"]);
    fails(&db, "SELECT * FROM w", "w");
    fails(&db, "DROP TABLE w", "doesn't exist");
    fails(&db, "DROP TABLE v", "doesn't exist");
    db.execute("DROP TABLE IF EXISTS w; DROP VIEW IF EXISTS t")
        .unwrap();
    assert_eq!(rows(&db, "SELECT count(*) FROM t"), ["1"]);
}

#[test]
fn types_and_values_are_kept() {
    let place = Place::new("types");
    let sql = "SELECT v AS i, CAST(v AS TINYINT) AS i8, CAST(v AS INT UNSIGNED) AS u32,
            v / 4.0 AS f, CAST(v AS REAL) AS f32, v % 2 = 0 AS b,
            CASE WHEN v % 3 > 0 THEN 'text ' || v END AS s, encode('x' || v, 'hex') AS h,
            CAST(v AS DECIMAL(30, 4)) AS d, DATE '1960-01-01' + CAST(v AS INT) AS day,
            arrow_cast('1600-01-01T00:00:00', 'Timestamp(Microsecond, None)') AS old, to_timestamp_micros(v) AS at,
            arrow_cast(v, 'Timestamp(Second, Some(\"Europe/Berlin\"))') AS zoned,
            arrow_cast('k' || (v % 3), 'Dictionary(Int32, Utf8)') AS dict,
            [v, NULL] AS list, named_struct('a', v, 'b', [CAST(v AS VARCHAR)]) AS st,
            arrow_cast(NULL, 'Int16') AS none, CAST('NaN' AS DOUBLE) AS nan
         FROM generate_series(0, 9) g(v)";
    let types = |db: &Connection, from: &str| {
        let rows = db.sql(&format!("SELECT * FROM {from}")).unwrap();
        let fields = rows.schema().fields().clone();
        let types: Vec<_> = fields
            .iter()
            .map(|f| (f.name().clone(), f.data_type().clone()))
            .collect();
        types
    };
    let db = place.open();
    db.execute(&format!("CREATE TABLE t AS {sql}")).unwrap();
    drop(db);
    let db = place.open();
    let query = format!("({sql}) q");
    assert_eq!(types(&db, "t"), types(&db, &query));
    assert_eq!(
        rows(&db, "SELECT * FROM t ORDER BY i"),
        rows(&db, &format!("SELECT * FROM {query} ORDER BY i"))
    );
}

/// A copy of a database that an earlier version wrote.
fn written(name: &str) -> Place {
    let place = Place::new(name);
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/storage_{name}/db"));
    fs::create_dir_all(place.0.join("data")).unwrap();
    fs::copy(from.join("manifest.json"), place.0.join("manifest.json")).unwrap();
    for file in fs::read_dir(from.join("data")).unwrap() {
        let file = file.unwrap();
        fs::copy(file.path(), place.0.join("data").join(file.file_name())).unwrap();
    }
    place
}

/// `tests/storage_v1/db` was written by 0.1.0. Every later version opens it:
/// never write it anew. A new format gets its own directory and test.
#[test]
fn the_first_format_opens() {
    let place = written("v1");
    let db = place.open();
    let table = db.sql("SELECT * FROM every").unwrap().table().unwrap();
    for value in [
        "| true | -1 ",
        "| 12345.6789 | größe | 00ff | 2024-02-29 | 12:34:56 | 2024-02-29T12:34:56.789 |",
        "| 2024-02-29T10:34:56Z | [1, , 3] |",
    ] {
        assert!(table.contains(value), "{table}");
    }
    db.execute("INSERT INTO \"Two files\" VALUES (5); INSERT INTO empty VALUES (1)")
        .unwrap();
    let total = "SELECT s || ' ' || n || ' ' || (SELECT count(*) FROM empty) FROM total";
    assert_eq!(rows(&db, total), ["15 5 1"]);
    // Older versions can still open it.
    assert_eq!(format(&place), 1);
    db.execute("DELETE FROM \"Two files\" WHERE v = 5; UPDATE empty SET a = 2")
        .unwrap();
    assert_eq!(rows(&db, total), ["10 4 1"]);
}

/// `tests/storage_v2/db` has what the first format does not: rows that were
/// updated and deleted, columns that were renamed, dropped and added again,
/// and defaults. Never write it anew either.
#[test]
fn the_second_format_opens() {
    let place = written("v2");
    assert_eq!(format(&place), 2);
    let db = place.open();
    let all = "SELECT * FROM changed ORDER BY a";
    let found = ["1 1.50 1 ", "2  2 ", "3 6.50 5 ", "5  5 2024-02-29"];
    assert_eq!(rows(&db, all), found);
    assert_eq!(rows(&db, "SELECT * FROM total"), ["4 8.00 1"]);
    db.execute("INSERT INTO changed (a) VALUES (6); DELETE FROM changed WHERE a < 5")
        .unwrap();
    drop(db);
    let found = ["5  5 2024-02-29", "6  5 2024-02-29"];
    assert_eq!(rows(&place.open(), all), found);
}

#[test]
fn one_writer_or_many_readers() {
    let place = Place::new("lock");
    let refused = |config: Config, with: &str| {
        let error = config.open(&place.0).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::User);
        assert!(error.to_string().contains(with), "{error}");
    };
    refused(config().read_only(true), "no database");
    assert!(!place.0.exists());
    let db = place.open();
    refused(config(), "open elsewhere");
    refused(config().read_only(true), "open elsewhere");
    db.execute("CREATE TABLE t AS SELECT 1 AS a").unwrap();
    // The lock goes with the last result.
    let last = db.sql("SELECT * FROM t").unwrap();
    drop(db);
    refused(config(), "open elsewhere");
    drop(last);

    let first = config().read_only(true).open(&place.0).unwrap();
    let second = config().read_only(true).open(&place.0).unwrap();
    refused(config(), "open elsewhere");
    for db in [&first, &second] {
        assert_eq!(rows(db, "SELECT * FROM t"), ["1"]);
        for sql in [
            "INSERT INTO t VALUES (2)",
            "CREATE TABLE u AS SELECT 1 AS a",
            "CREATE VIEW u AS SELECT 1 AS a",
            "DROP TABLE t",
            "UPDATE t SET a = 2",
            "DELETE FROM t",
            "ALTER TABLE t ADD COLUMN b INT",
        ] {
            fails(db, sql, "read-only");
        }
        let copy = place.0.with_extension("copy.parquet");
        db.execute(&format!("COPY t TO '{}'", copy.display()))
            .unwrap();
        assert_eq!(
            rows(db, &format!("SELECT * FROM '{}'", copy.display())),
            ["1"]
        );
        fs::remove_file(copy).unwrap();
    }
    assert_eq!(place.files(), 1);
    assert!(config().read_only(true).connect().is_err());
}

#[test]
fn closed_means_free() {
    let place = Place::new("close");
    let endless = "SELECT sum(x * y) FROM generate_series(1, 1000000) a(x), \
                   generate_series(1, 1000000) b(y)";
    for round in 0..20 {
        let db = place.open();
        db.execute("CREATE TABLE IF NOT EXISTS t (a BIGINT)")
            .unwrap();
        let running = db.sql(endless).unwrap();
        db.execute(&format!("INSERT INTO t VALUES ({round})"))
            .unwrap();
        drop(db);
        drop(running);
    }
    let found = rows(&place.open(), "SELECT count(*), sum(a) FROM t");
    assert_eq!(found, ["20 190"]);

    // Also from asynchronous code.
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        for _ in 0..3 {
            let db = place.open();
            db.sql_async("INSERT INTO t VALUES (1)").await.unwrap();
        }
    });
}

#[test]
fn what_is_refused() {
    let place = Place::new("refused");
    let db = place.open();
    db.execute("CREATE TABLE t AS SELECT 1 AS a; CREATE VIEW v AS SELECT * FROM t")
        .unwrap();
    for (sql, with) in [
        ("CREATE TABLE k (a INT PRIMARY KEY)", "PRIMARY KEY"),
        ("CREATE TABLE k (a INT UNIQUE)", "UNIQUE"),
        ("CREATE TABLE k (a INT DEFAULT b)", "b"),
        ("CREATE TABLE k AS SELECT 1 AS a, 2 AS a", "a"),
        ("CREATE TABLE t AS SELECT 1 AS a", "already exists"),
        ("CREATE TABLE v AS SELECT 1 AS a", "already exists"),
        ("CREATE OR REPLACE TABLE v AS SELECT 1 AS a", "a view named"),
        ("CREATE VIEW v AS SELECT 1 AS a", "already exists"),
        ("CREATE OR REPLACE VIEW t AS SELECT 1 AS a", "a table named"),
        ("CREATE OR REPLACE VIEW v AS SELECT * FROM v", "read itself"),
        ("CREATE SCHEMA other", "one schema"),
        ("DROP SCHEMA public", "one schema"),
        ("CREATE TABLE other.k AS SELECT 1 AS a", "one schema"),
        ("INSERT INTO t VALUES ('x')", "x"),
        ("INSERT INTO v VALUES (1)", "not implemented"),
        ("DELETE FROM v", "DELETE"),
        ("DELETE FROM t LIMIT 1", "limit"),
        ("UPDATE v SET a = 2", "UPDATE"),
        ("UPDATE t SET b = 2", "b"),
        ("UPDATE t SET a = u.a FROM t AS u", "FROM"),
        ("ALTER TABLE v ADD COLUMN b INT", "not a table"),
        ("ALTER TABLE k ADD COLUMN b INT", "doesn't exist"),
        ("ALTER TABLE t ADD COLUMN a INT", "a column named 'a'"),
        ("ALTER TABLE t ADD COLUMN b INT UNIQUE", "UNIQUE"),
        ("ALTER TABLE t ADD COLUMN b INT NOT NULL", "needs a DEFAULT"),
        (
            "ALTER TABLE t ADD COLUMN b DOUBLE DEFAULT random()",
            "differs",
        ),
        ("ALTER TABLE t DROP COLUMN a", "only column"),
        ("ALTER TABLE t DROP COLUMN b", "no column named 'b'"),
        ("ALTER TABLE t RENAME COLUMN b TO c", "no column named 'b'"),
        ("ALTER TABLE t RENAME TO v", "a table or view named"),
        ("ALTER TABLE t ALTER COLUMN a SET DEFAULT b + 1", "b"),
        ("ALTER TABLE t ALTER COLUMN a SET NOT NULL", "SET NOT NULL"),
        ("ALTER TABLE t ALTER COLUMN a TYPE VARCHAR", "TYPE"),
    ] {
        let error = db.execute(sql).expect_err(sql);
        assert_eq!(error.kind(), ErrorKind::User, "{sql}: {error}");
        assert!(error.to_string().contains(with), "{sql}: {error}");
    }
    db.execute("CREATE VIEW w AS SELECT * FROM v").unwrap();
    fails(
        &db,
        "CREATE OR REPLACE VIEW v AS SELECT * FROM w",
        "read itself",
    );
    // A CTE of the same name is not the view.
    db.execute("CREATE OR REPLACE VIEW v AS WITH v AS (SELECT 5 AS a) SELECT * FROM v")
        .unwrap();
    assert_eq!(rows(&db, "SELECT * FROM w"), ["5"]);
    assert_eq!(rows(&db, "SELECT * FROM t"), ["1"]);
    assert_eq!(place.files(), 1);
    // A view whose table is gone says so, and can be dropped.
    db.execute("CREATE VIEW x AS SELECT * FROM t; DROP TABLE t")
        .unwrap();
    fails(&db, "SELECT * FROM x", "view 'x'");
    fails(&db, "CREATE VIEW x AS SELECT 2 AS a", "already exists");
    db.execute("CREATE OR REPLACE VIEW x AS SELECT 2 AS a")
        .unwrap();
    assert_eq!(rows(&db, "SELECT * FROM x"), ["2"]);
    db.execute("DROP VIEW x").unwrap();
    assert_eq!(place.files(), 0);
}

#[test]
fn data_of_the_connection_only() {
    let place = Place::new("session");
    let db = place.open();
    db.execute("CREATE TABLE t AS SELECT 1 AS a").unwrap();
    let batches = || {
        let rows = db.sql("SELECT 5 AS a").unwrap();
        let schema = rows.schema().clone();
        (schema, rows.collect::<Result<Vec<_>, _>>().unwrap())
    };
    let (schema, data) = batches();
    let error = db.register("t", schema.clone(), data.clone()).unwrap_err();
    assert!(error.to_string().contains("another name"), "{error}");
    db.register("mine", schema.clone(), data.clone()).unwrap();
    db.register("mine", schema.clone(), data.clone()).unwrap();
    fails(
        &db,
        "CREATE VIEW v AS SELECT * FROM mine",
        "only this connection has",
    );
    fails(&db, "CREATE TABLE mine AS SELECT 1 AS a", "already exists");
    db.execute("INSERT INTO t SELECT * FROM mine").unwrap();
    db.execute("CREATE OR REPLACE TABLE mine AS SELECT a + 1 AS a FROM mine")
        .unwrap();
    db.register("other", schema, data).unwrap();
    let file = place.0.with_extension("csv");
    fs::write(&file, "a\n4\n").unwrap();
    db.execute(&format!(
        "CREATE EXTERNAL TABLE csv STORED AS CSV LOCATION '{}' OPTIONS ('format.has_header' 'true')",
        file.display()
    ))
    .unwrap();
    assert_eq!(rows(&db, "SELECT * FROM csv, mine, other"), ["4 6 5"]);
    db.execute("DROP TABLE csv").unwrap();
    fs::remove_file(file).unwrap();
    drop(db);
    let db = place.open();
    assert_eq!(
        rows(&db, "SELECT * FROM t, mine ORDER BY 1"),
        ["1 6", "5 6"]
    );
    fails(&db, "SELECT * FROM other", "other");
}

#[test]
fn many_small_inserts_leave_few_files() {
    let place = Place::new("merge");
    let db = place.open();
    db.execute("CREATE TABLE t (a BIGINT, s VARCHAR)").unwrap();
    for i in 0..300 {
        db.execute(&format!("INSERT INTO t VALUES ({i}, 'row {i}')"))
            .unwrap();
        // One large row group among them is not written again.
        if i == 150 {
            db.execute("INSERT INTO t SELECT -v, NULL FROM generate_series(1, 1100000) g(v)")
                .unwrap();
        }
    }
    assert!(place.files() < 80, "{} files", place.files());
    let check = |db: &Connection| {
        assert_eq!(
            rows(
                db,
                "SELECT count(*), sum(a), count(DISTINCT s) FROM t WHERE a >= 0"
            ),
            ["300 44850 300"]
        );
        assert_eq!(
            rows(db, "SELECT count(*), min(a) FROM t"),
            ["1100300 -1100000"]
        );
        let wrong = "SELECT count(*) FROM t WHERE a >= 0 AND s <> 'row ' || a";
        assert_eq!(rows(db, wrong), ["0"]);
    };
    check(&db);
    drop(db);
    check(&place.open());
}

#[test]
fn rows_keep_their_order() {
    let place = Place::new("order");
    let db = place.open();
    db.execute(
        "CREATE TABLE t AS SELECT v, v % 1000 AS k FROM generate_series(1, 1200000) g(v);
         CREATE TABLE copy AS SELECT v + 1 AS v FROM t WHERE k < 900;
         CREATE TABLE few AS SELECT v FROM t WHERE k = 7;
         CREATE TABLE sorted AS SELECT k, v FROM t ORDER BY k, v DESC;",
    )
    .unwrap();
    // t from one partition, copy from four, a small result, and one order.
    assert_eq!(place.files(), 1 + 4 + 1 + 1);
    drop(db);
    let db = config().threads(1).open(&place.0).unwrap();
    for (table, count) in [("t", 1_200_000), ("copy", 1_080_000), ("few", 1200)] {
        let mut last = 0;
        let mut seen = 0;
        for batch in db.sql(&format!("SELECT v FROM {table}")).unwrap() {
            let batch = batch.unwrap();
            let values = batch.column(0).as_primitive::<Int64Type>().values();
            for &value in values {
                assert!(value > last, "{table}: {value} after {last}");
                last = value;
            }
            seen += values.len();
        }
        assert_eq!(seen, count, "{table}");
    }
    let mut last = (0, i64::MAX);
    for batch in db.sql("SELECT k, v FROM sorted").unwrap() {
        let batch = batch.unwrap();
        let column = |c: usize| batch.column(c).as_primitive::<Int64Type>().values().clone();
        for (&k, &v) in column(0).iter().zip(column(1).iter()) {
            assert!(
                k > last.0 || (k == last.0 && v < last.1),
                "{k} {v} after {last:?}"
            );
            last = (k, v);
        }
    }
}

#[test]
fn prepared_statements_see_new_rows() {
    let place = Place::new("prepared");
    let db = place.open();
    db.execute(
        "CREATE TABLE t AS SELECT 1 AS a;
         PREPARE total AS SELECT sum(a) FROM t WHERE a < $1;
         PREPARE more AS INSERT INTO t SELECT a + $1 FROM t;",
    )
    .unwrap();
    assert_eq!(rows(&db, "EXECUTE total(10)"), ["1"]);
    // Takes effect although nobody reads the count.
    drop(db.sql("EXECUTE more(1)").unwrap());
    // Without a parameter, rules that mark scans can apply when it is prepared.
    db.execute(
        "PREPARE every AS SELECT count(*), sum(a) FROM t;
         PREPARE top AS SELECT * FROM t ORDER BY a DESC LIMIT 1;",
    )
    .unwrap();
    assert_eq!(rows(&db, "EXECUTE every"), ["2 3"]);
    assert_eq!(rows(&db, "EXECUTE top"), ["2"]);
    db.execute("EXECUTE more(2)").unwrap();
    assert_eq!(rows(&db, "EXECUTE total(10)"), ["10"]);
    assert_eq!(rows(&db, "EXECUTE every"), ["4 10"]);
    assert_eq!(rows(&db, "EXECUTE top"), ["4"]);
    db.execute("CREATE OR REPLACE TABLE t AS SELECT 5 AS a")
        .unwrap();
    fails(&db, "EXECUTE total(10)", "since the statement was prepared");
}

#[test]
fn statements_that_fail_change_nothing() {
    let place = Place::new("failed");
    let db = place.open();
    db.execute("CREATE TABLE t AS SELECT 1 AS a").unwrap();
    let late = "SELECT 10 / (v - 400000) AS a FROM generate_series(1, 400000) g(v)";
    fails(&db, &format!("INSERT INTO t {late}"), "ivide by zero");
    fails(&db, &format!("CREATE TABLE u AS {late}"), "ivide by zero");
    fails(
        &db,
        &format!("CREATE OR REPLACE TABLE t AS {late}"),
        "ivide by zero",
    );
    let endless = "SELECT x * y AS a FROM generate_series(1, 1000000) a(x), \
                   generate_series(1, 1000000) b(y)";
    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(700));
            db.interrupt();
        });
        let error = db.execute(&format!("INSERT INTO t {endless}")).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Interrupted);
    });
    assert_eq!(rows(&db, "SELECT * FROM t"), ["1"]);
    drop(db);
    let db = place.open();
    assert_eq!(rows(&db, "SELECT * FROM t"), ["1"]);
    assert_eq!(place.files(), 1);
}

#[test]
fn explain_does_not_write() {
    let place = Place::new("explain");
    let db = place.open();
    db.execute("CREATE TABLE t AS SELECT 1 AS a").unwrap();
    let plan = rows(&db, "EXPLAIN INSERT INTO t VALUES (2)").join("\n");
    assert!(plan.contains("WriteExec: table=t"), "{plan}");
    assert_eq!(rows(&db, "SELECT * FROM t"), ["1"]);
    db.execute("EXPLAIN ANALYZE INSERT INTO t VALUES (2)")
        .unwrap();
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY a"), ["1", "2"]);
}

#[test]
fn a_query_keeps_the_files_it_reads() {
    let place = Place::new("files");
    // Too little memory to keep the columns, so that the files are read.
    let db = config().memory_limit(48 << 20).open(&place.0).unwrap();
    db.execute(
        "CREATE TABLE t AS SELECT v, 'some text ' || v AS s FROM generate_series(1, 3000000) g(v)",
    )
    .unwrap();
    let mut reader = db.sql("SELECT v, s FROM t").unwrap();
    let first = reader.next().unwrap().unwrap().num_rows();
    db.execute("CREATE OR REPLACE TABLE t AS SELECT 1 AS v")
        .unwrap();
    assert_eq!(place.files(), 2);
    assert_eq!(rows(&db, "SELECT * FROM t"), ["1"]);
    let rest: usize = reader.map(|batch| batch.unwrap().num_rows()).sum();
    assert_eq!(first + rest, 3_000_000);
    for _ in 0..100 {
        if place.files() == 1 {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("the old file is still there");
}

/// Aggregates with few groups keep a table's columns in fewer bytes, and joins
/// the decimals they take along.
#[test]
fn narrow_columns_see_new_rows() {
    let place = Place::new("narrow");
    let db = place.open();
    db.execute(
        "CREATE TABLE t AS SELECT v AS id, CAST(v % 5 AS INT) AS k,
         CAST(v % 1000 AS DECIMAL(12, 2)) AS price,
         CAST('flag ' || (v % 3) AS VARCHAR) AS flag
         FROM generate_series(1, 300000) g(v)",
    )
    .unwrap();
    let sum = "SELECT flag, k, count(*) AS n, sum(price) AS s, max(id) AS m FROM t
               WHERE id > 1000 GROUP BY flag, k ORDER BY flag, k";
    let join = "SELECT b.flag, count(*) AS n, sum(b.price) AS s FROM t a JOIN t b ON a.id = b.id
                WHERE a.k = 3 AND a.id % 7 = 0 GROUP BY b.flag ORDER BY b.flag";
    let plan = |db: &Connection| rows(db, &format!("EXPLAIN {sum}")).join("\n");
    // The same from other operators: the text of `price` is not fused.
    let slow =
        "SELECT flag, k, count(*) AS n, sum(CAST(CAST(price AS VARCHAR) AS DECIMAL(12, 2))) AS s,
                max(id) AS m FROM t WHERE id > 1000 GROUP BY flag, k ORDER BY flag, k";
    let same = |db: &Connection| {
        assert!(plan(db).contains("narrow"), "{}", plan(db));
        let expected = rows(db, slow);
        assert_eq!(expected.len(), 15);
        // The second time from the cache.
        for _ in 0..2 {
            assert_eq!(rows(db, sum), expected);
        }
        let plan = rows(db, &format!("EXPLAIN {join}")).join("\n");
        assert!(plan.contains("narrow"), "{plan}");
        // The price is compared, so that its column is not narrow.
        let compared = join.replace("WHERE", "WHERE b.price > -1 AND");
        let plan = rows(db, &format!("EXPLAIN {compared}")).join("\n");
        assert!(!plan.contains("narrow"), "{plan}");
        let expected = rows(db, &compared);
        assert_eq!(expected.len(), 3);
        for _ in 0..2 {
            assert_eq!(rows(db, join), expected);
        }
    };
    same(&db);
    // Values that need more bytes, and one more file.
    db.execute(
        "INSERT INTO t SELECT v * 100000, CAST(v % 5 AS INT), CAST(v AS DECIMAL(12, 2)) * 1000,
         'flag ' || (v % 3) FROM generate_series(1, 100000) g(v)",
    )
    .unwrap();
    same(&db);
    db.execute("INSERT INTO t VALUES (2000, 1, 0.01, 'flag 0'), (2001, 1, 0.02, 'flag 1')")
        .unwrap();
    same(&db);
    db.execute(
        "UPDATE t SET price = price + 7000000 WHERE id % 1000 = 3; DELETE FROM t WHERE id = 2001",
    )
    .unwrap();
    same(&db);
    drop(db);
    let db = place.open();
    same(&db);
    // The files keep the old names: here even that of another column.
    let renamed = |sql: &str| {
        sql.replace("id", "#")
            .replace("price", "id")
            .replace('#', "price")
    };
    let expected = [sum, join].map(|sql| rows(&db, sql));
    db.execute(
        "ALTER TABLE t RENAME COLUMN id TO other; ALTER TABLE t RENAME COLUMN price TO id;
         ALTER TABLE t RENAME COLUMN other TO price",
    )
    .unwrap();
    for _ in 0..2 {
        assert_eq!([sum, join].map(|sql| rows(&db, &renamed(sql))), expected);
    }
}

#[test]
fn queries_see_one_version() {
    let place = Place::new("versions");
    let db = place.open();
    db.execute("CREATE TABLE a (v BIGINT); CREATE TABLE b (v BIGINT)")
        .unwrap();
    db.execute(
        "CREATE VIEW both AS SELECT (SELECT count(*) FROM a) AS a, (SELECT count(*) FROM b) AS b",
    )
    .unwrap();
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let readers: Vec<_> = (0..3)
            .map(|reader| {
                let (db, done) = (&db, &done);
                scope.spawn(move || {
                    let mut seen = 0;
                    let mut last = 0;
                    while !done.load(Ordering::Relaxed) {
                        let sql = match reader {
                            0 => "SELECT a, b FROM both",
                            1 => "SELECT (SELECT count(*) FROM a) AS a, (SELECT count(*) FROM b) AS b",
                            _ => "SELECT (SELECT count(*) FROM b) AS b, (SELECT count(*) FROM a) AS a",
                        };
                        let found = rows(db, sql);
                        let mut counts = found[0].split(' ').map(|n| n.parse::<i64>().unwrap());
                        let (mut a, mut b) = (counts.next().unwrap(), counts.next().unwrap());
                        if reader == 2 {
                            (a, b) = (b, a);
                        }
                        // Ten rows go to a, then ten to b.
                        assert!(a - b == 0 || a - b == 10, "a {a}, b {b}");
                        assert!(a % 10 == 0 && a >= last, "a {a} after {last}");
                        last = a;
                        seen += 1;
                    }
                    seen
                })
            })
            .collect();
        for _ in 0..150 {
            db.execute("INSERT INTO a SELECT * FROM generate_series(1, 10)")
                .unwrap();
            db.execute("INSERT INTO b SELECT * FROM generate_series(1, 10)")
                .unwrap();
        }
        done.store(true, Ordering::Relaxed);
        for reader in readers {
            assert!(reader.join().unwrap() > 5);
        }
    });
    assert_eq!(rows(&db, "SELECT * FROM both"), ["1500 1500"]);
}

#[test]
fn inserts_at_the_same_time() {
    let place = Place::new("writers");
    let db = place.open();
    db.execute("CREATE TABLE t (w BIGINT, v BIGINT)").unwrap();
    std::thread::scope(|scope| {
        for writer in 0..4 {
            let db = &db;
            scope.spawn(move || {
                for i in 0..40 {
                    db.execute(&format!("INSERT INTO t VALUES ({writer}, {i})"))
                        .unwrap();
                }
            });
        }
    });
    let check = |db: &Connection| {
        let found = rows(
            db,
            "SELECT w, count(*), sum(v) FROM t GROUP BY w ORDER BY w",
        );
        assert_eq!(found, ["0 40 780", "1 40 780", "2 40 780", "3 40 780"]);
    };
    check(&db);
    drop(db);
    check(&place.open());
}

#[test]
fn places_that_are_not_databases() {
    let place = Place::new("other things");
    let refused = |with: &str| {
        let error = config().open(&place.0).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::User);
        assert!(error.to_string().contains(with), "{error}");
    };
    fs::write(&place.0, "x").unwrap();
    refused("is a file");
    fs::remove_file(&place.0).unwrap();
    fs::create_dir(&place.0).unwrap();
    fs::write(place.0.join("mine.txt"), "x").unwrap();
    refused("other files");
    assert_eq!(fs::read_dir(&place.0).unwrap().count(), 1);
    fs::remove_file(place.0.join("mine.txt")).unwrap();

    place
        .open()
        .execute("CREATE TABLE t AS SELECT 1 AS a")
        .unwrap();
    let manifest = place.0.join("manifest.json");
    let good = fs::read_to_string(&manifest).unwrap();
    fs::write(&manifest, &good[..good.len() / 2]).unwrap();
    refused("damaged");
    fs::write(&manifest, "{}").unwrap();
    refused("damaged");
    fs::write(&manifest, good.replace("\"format\": 1", "\"format\": 3")).unwrap();
    refused("newer version");
    fs::write(&manifest, &good).unwrap();
    // A refused database is left as it was.
    assert_eq!(rows(&place.open(), "SELECT * FROM t"), ["1"]);
    // A stranger's file stays.
    fs::write(place.0.join("data/notes.txt"), "x").unwrap();
    drop(place.open());
    assert_eq!(place.files(), 2);
    let data = place.0.join("data");
    let file = fs::read_dir(&data).unwrap().map(|e| e.unwrap().path());
    let file = file
        .into_iter()
        .find(|p| p.extension().unwrap() == "parquet")
        .unwrap();
    fs::write(&file, "x").unwrap();
    refused("another size");
    fs::remove_file(&file).unwrap();
    refused("damaged");
}

#[test]
fn names_of_every_kind() {
    let place = Place::new("a b%20*[x]?#ü");
    let db = place.open();
    db.execute("CREATE TABLE \"T/../ü \"\"x\" AS SELECT 1 AS \"A b\"")
        .unwrap();
    db.execute("INSERT INTO \"T/../ü \"\"x\" VALUES (2)")
        .unwrap();
    drop(db);
    let sql = "SELECT sum(\"A b\") FROM \"T/../ü \"\"x\"";
    assert_eq!(rows(&place.open(), sql), ["3"]);
    let up = Path::new(&place.0)
        .join("../")
        .join(place.0.file_name().unwrap());
    assert_eq!(rows(&config().open(up).unwrap(), sql), ["3"]);
}

/// The names of the data files.
fn data(place: &Place) -> Vec<String> {
    let files = fs::read_dir(place.0.join("data")).unwrap();
    let mut names: Vec<_> = files
        .map(|file| file.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// The number at the start of `manifest.json`.
fn format(place: &Place) -> u64 {
    let manifest = fs::read_to_string(place.0.join("manifest.json")).unwrap();
    let (_, rest) = manifest.split_once("\"format\": ").unwrap();
    rest.split(',').next().unwrap().parse().unwrap()
}

#[test]
fn only_files_with_changed_rows_are_written() {
    let place = Place::new("changes");
    let db = place.open();
    db.execute("CREATE TABLE t (a BIGINT, s VARCHAR)").unwrap();
    for i in 0..4 {
        db.execute(&format!(
            "INSERT INTO t SELECT v + {i} * 1000, 'row' FROM generate_series(1, 1000) g(v)"
        ))
        .unwrap();
    }
    let before = data(&place);
    assert_eq!(before.len(), 4);
    let kept = |after: &[String]| after.iter().filter(|f| before.contains(f)).count();
    let count = |sql: &str| rows(&db, sql);

    // Nothing to change writes nothing.
    assert_eq!(count("UPDATE t SET s = 'x' WHERE a < 0"), ["0"]);
    assert_eq!(count("DELETE FROM t WHERE a > 5000"), ["0"]);
    assert_eq!(data(&place), before);
    assert_eq!(format(&place), 1);

    assert_eq!(
        count("UPDATE t SET s = 'x' || a WHERE a BETWEEN 1500 AND 1509"),
        ["10"]
    );
    let after = data(&place);
    assert_eq!((after.len(), kept(&after)), (4, 3));
    assert_eq!(format(&place), 2);
    assert_eq!(
        count("DELETE FROM t WHERE a % 1000 = 1 AND a > 3000"),
        ["1"]
    );
    let after = data(&place);
    assert_eq!((after.len(), kept(&after)), (4, 2));
    // A file without rows goes.
    assert_eq!(count("DELETE FROM t WHERE a <= 1000"), ["1000"]);
    let after = data(&place);
    assert_eq!((after.len(), kept(&after)), (3, 1));

    let sql = "SELECT count(*), min(a), max(a), count(*) FILTER (WHERE s <> 'row') FROM t";
    let check = |db: &Connection| {
        assert_eq!(rows(db, sql), ["2999 1001 4000 10"]);
        assert_eq!(rows(db, "SELECT s FROM t WHERE a = 1503"), ["x1503"]);
    };
    check(&db);
    drop(db);
    let db = config().threads(1).open(&place.0).unwrap();
    check(&db);
    // The rows are where they were.
    let mut last = 0;
    for batch in db.sql("SELECT a FROM t").unwrap() {
        let batch = batch.unwrap();
        for &a in batch.column(0).as_primitive::<Int64Type>().values() {
            assert!(a > last, "{a} after {last}");
            last = a;
        }
    }
    drop(db);
    let db = place.open();
    assert_eq!(rows(&db, "DELETE FROM t"), ["2999"]);
    assert_eq!(place.files(), 0);
    // Nothing is left that the first format cannot say.
    assert_eq!(format(&place), 1);
    db.execute("INSERT INTO t VALUES (1, 'again')").unwrap();
    assert_eq!(rows(&db, "SELECT * FROM t"), ["1 again"]);
}

#[test]
fn changes_with_any_expression() {
    let place = Place::new("expressions");
    let db = place.open();
    db.execute(
        "CREATE TABLE t (a BIGINT NOT NULL, b INT, \"C d\" VARCHAR);
         INSERT INTO t VALUES (1, 10, 'x'), (2, 20, NULL), (3, NULL, 'z');
         CREATE TABLE u AS SELECT 2 AS a, 'two' AS s UNION ALL SELECT 3, 'three';",
    )
    .unwrap();
    let all = || rows(&db, "SELECT * FROM t ORDER BY a");
    // Every assignment sees the old values.
    db.execute("UPDATE t SET a = a + b, b = a WHERE b IS NOT NULL")
        .unwrap();
    assert_eq!(all(), ["3  z", "11 1 x", "22 2 "]);
    db.execute("UPDATE t SET a = b, b = b * 10 WHERE b > 0")
        .unwrap();
    assert_eq!(all(), ["1 10 x", "2 20 ", "3  z"]);
    // Subqueries, also over the table itself.
    db.execute(
        "UPDATE t SET \"C d\" = (SELECT max(s) FROM u WHERE u.a = t.a) WHERE a IN (SELECT a FROM u)",
    )
    .unwrap();
    assert_eq!(all(), ["1 10 x", "2 20 two", "3  three"]);
    db.execute("UPDATE t SET b = (SELECT max(b) FROM t) + 1 WHERE b IS NULL")
        .unwrap();
    assert_eq!(all(), ["1 10 x", "2 20 two", "3 21 three"]);
    // An alias, a value to cast, and a parameter.
    db.execute("UPDATE t AS x SET b = '7' WHERE x.a = 1")
        .unwrap();
    let values = vec![cuberel::db::ScalarValue::from(5_i64)];
    db.sql_with("UPDATE t SET b = $1 WHERE a = 2", values)
        .unwrap();
    assert_eq!(all(), ["1 7 x", "2 5 two", "3 21 three"]);
    // The same value, and NULL where none may be.
    assert_eq!(rows(&db, "UPDATE t SET a = a"), ["3"]);
    fails(&db, "UPDATE t SET a = NULL WHERE a = 1", "null");
    fails(&db, "UPDATE t SET a = 9223372036854775807 + a", "verflow");
    fails(&db, "DELETE FROM t WHERE 1 / (a - 3) = 0", "ivide by zero");
    assert_eq!(all(), ["1 7 x", "2 5 two", "3 21 three"]);
    db.execute("DELETE FROM t WHERE a = (SELECT min(a) FROM t)")
        .unwrap();
    db.execute("DELETE FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND s = 'two')")
        .unwrap();
    assert_eq!(all(), ["3 21 three"]);
    // What is never true changes nothing.
    assert_eq!(rows(&db, "DELETE FROM t WHERE false"), ["0"]);
    assert_eq!(rows(&db, "DELETE FROM t WHERE a IN (SELECT 99)"), ["0"]);
    assert_eq!(rows(&db, "UPDATE t SET b = 0 WHERE NULL"), ["0"]);
    // Prepared, they change the rows there are when they run.
    db.execute(
        "PREPARE more AS UPDATE t SET b = b + $1; PREPARE less AS DELETE FROM t WHERE a < $1",
    )
    .unwrap();
    db.execute("INSERT INTO t VALUES (4, 1, 'four')").unwrap();
    db.execute("EXECUTE more(100)").unwrap();
    assert_eq!(all(), ["3 121 three", "4 101 four"]);
    drop(db.sql("EXECUTE less(4)").unwrap());
    assert_eq!(all(), ["4 101 four"]);
    // EXPLAIN shows the plan and changes nothing.
    let plan = rows(&db, "EXPLAIN UPDATE t SET b = 0").join("\n");
    assert!(plan.contains("ChangeExec: update t, columns=[b]"), "{plan}");
    let plan = rows(&db, "EXPLAIN DELETE FROM t").join("\n");
    assert!(plan.contains("ChangeExec: delete from t"), "{plan}");
    assert_eq!(all(), ["4 101 four"]);
    db.execute("EXPLAIN ANALYZE DELETE FROM t").unwrap();
    assert_eq!(all(), [""; 0]);
}

#[test]
fn defaults_are_kept() {
    let place = Place::new("defaults");
    let db = place.open();
    db.execute(
        "CREATE TABLE t (a INT, b INT DEFAULT 2 + 3, \"S\" VARCHAR DEFAULT 'it''s', n BIGINT NOT NULL DEFAULT 7);
         INSERT INTO t (a) VALUES (1);",
    )
    .unwrap();
    assert_eq!(format(&place), 2);
    drop(db);
    let db = place.open();
    db.execute(
        "INSERT INTO t (a, b) VALUES (2, NULL);
         ALTER TABLE t ALTER COLUMN b DROP DEFAULT, ALTER COLUMN \"S\" SET DEFAULT upper('x');
         INSERT INTO t (a) VALUES (3);
         INSERT INTO t VALUES (4, 4, '4', 4);",
    )
    .unwrap();
    let all = ["1 5 it's 7", "2  it's 7", "3  X 7", "4 4 4 4"];
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY a"), all);
    fails(&db, "INSERT INTO t VALUES (5, 5, '5', NULL)", "null");
    // A new value for each row.
    db.execute("CREATE TABLE r (a INT, x DOUBLE DEFAULT random())")
        .unwrap();
    db.execute("INSERT INTO r (a) VALUES (1), (2), (3)")
        .unwrap();
    assert_eq!(rows(&db, "SELECT count(DISTINCT x) FROM r"), ["3"]);
}

#[test]
fn columns_come_and_go() {
    let place = Place::new("alter");
    {
        let mut db = place.open();
        db.execute(
            "CREATE TABLE t AS SELECT v AS a, v * 2 AS b, 'x' || v AS s FROM generate_series(1, 300000) g(v)",
        )
        .unwrap();
        let first = data(&place);
        let run = |db: &mut Connection, sql: &str| {
            db.execute(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
            // As good after it is opened again.
            drop(std::mem::replace(db, config().connect().unwrap()));
            *db = place.open();
        };
        run(&mut db, "ALTER TABLE t RENAME COLUMN b TO c");
        run(&mut db, "ALTER TABLE t ADD COLUMN b VARCHAR");
        // The old b is c, and the new b is not the old one.
        let some = "SELECT * FROM t WHERE a = 7";
        assert_eq!(rows(&db, some), ["7 14 x7 "]);
        assert_eq!(
            rows(&db, "SELECT count(*), sum(c), count(b) FROM t WHERE c > 10"),
            ["299995 90000299970 0"]
        );
        assert_eq!(
            rows(&db, "SELECT c FROM t WHERE c = 14 AND b IS NULL"),
            ["14"]
        );
        run(&mut db, "ALTER TABLE t DROP COLUMN s");
        run(&mut db, "ALTER TABLE t ADD COLUMN s BIGINT");
        assert_eq!(rows(&db, "SELECT count(s), count(*) FROM t"), ["0 300000"]);
        // None of it wrote a row.
        assert_eq!(data(&place), first);

        run(&mut db, "INSERT INTO t VALUES (0, 0, 'b', 5)");
        run(&mut db, "UPDATE t SET s = c, b = 'seven' WHERE a = 7");
        assert_eq!(
            rows(&db, "SELECT * FROM t WHERE b IS NOT NULL ORDER BY a"),
            ["0 0 b 5", "7 14 seven 14"]
        );
        assert_eq!(
            rows(&db, "SELECT count(*), sum(s), sum(c) FROM t"),
            ["300001 19 90000300000"]
        );
        // A default for the rows that are there writes them.
        run(
            &mut db,
            "ALTER TABLE t ADD COLUMN d DATE NOT NULL DEFAULT DATE '2024-02-29'",
        );
        assert!(data(&place).iter().all(|f| !first.contains(f)));
        assert_eq!(rows(&db, some), ["7 14 seven 14 2024-02-29"]);
        assert_eq!(
            rows(&db, "SELECT count(d), count(DISTINCT d), sum(c) FROM t"),
            ["300001 1 90000300000"]
        );
        run(&mut db, "ALTER TABLE t RENAME TO \"New\"");
        fails(&db, "SELECT * FROM t", "t");
        run(
            &mut db,
            "INSERT OVERWRITE \"New\" SELECT * FROM \"New\" WHERE a < 2",
        );
        assert_eq!(
            rows(&db, "SELECT * FROM \"New\" ORDER BY a"),
            ["0 0 b 5 2024-02-29", "1 2   2024-02-29"]
        );
        run(
            &mut db,
            "ALTER TABLE \"New\" ALTER COLUMN d DROP DEFAULT, ALTER COLUMN d DROP NOT NULL",
        );
        run(&mut db, "INSERT INTO \"New\" (a) VALUES (2)");
        assert_eq!(rows(&db, "SELECT count(*), count(d) FROM \"New\""), ["3 2"]);
        assert_eq!(format(&place), 1, "names and files are as at first");
        run(&mut db, "ALTER TABLE IF EXISTS gone ADD COLUMN a INT");
        run(
            &mut db,
            "ALTER TABLE \"New\" ADD COLUMN IF NOT EXISTS a INT, DROP COLUMN IF EXISTS gone",
        );
        assert_eq!(rows(&db, "SELECT count(*), sum(a) FROM \"New\""), ["3 3"]);
    }
}

#[test]
fn files_without_a_column() {
    // Columns with lists are not kept in memory: scans read the files.
    let place = Place::new("lists");
    let db = place.open();
    db.execute(
        "CREATE TABLE t AS SELECT v AS a, [v] AS l FROM generate_series(1, 9) g(v);
         ALTER TABLE t RENAME COLUMN a TO b, ADD COLUMN a VARCHAR;
         INSERT INTO t VALUES (10, [10], 'ten');",
    )
    .unwrap();
    let some = "SELECT * FROM t WHERE b >= 9 ORDER BY b";
    assert_eq!(rows(&db, some), ["9 [9] ", "10 [10] ten"]);
    assert_eq!(
        rows(&db, "SELECT l, a FROM t WHERE a = 'ten'"),
        ["[10] ten"]
    );
    assert_eq!(rows(&db, "SELECT count(l) FROM t WHERE a IS NULL"), ["9"]);
    db.execute("UPDATE t SET l = [a, 'x'] WHERE b = 10")
        .unwrap_err();
    db.execute("UPDATE t SET l = [b, 0] WHERE b > 8; DELETE FROM t WHERE l[1] = 10")
        .unwrap();
    assert_eq!(rows(&db, some), ["9 [9, 0] "]);
}

#[test]
fn statements_planned_for_other_columns_fail() {
    let place = Place::new("planned");
    let db = place.open();
    db.execute(
        "CREATE TABLE t AS SELECT 1 AS a, 2 AS b;
         PREPARE all AS SELECT * FROM t;
         PREPARE more AS INSERT INTO t VALUES (3, 4);
         PREPARE less AS DELETE FROM t;
         ALTER TABLE t DROP COLUMN b;",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for name in ["more", "less"] {
        fails(&db, &format!("EXECUTE {name}"), "altered");
    }
    assert_eq!(rows(&db, "SELECT * FROM t"), ["1"]);
}

#[test]
fn changes_at_the_same_time() {
    let place = Place::new("concurrent changes");
    let db = place.open();
    db.execute("CREATE TABLE t (w BIGINT, v BIGINT)").unwrap();
    db.execute("INSERT INTO t SELECT 9, 0 FROM generate_series(1, 5000)")
        .unwrap();
    std::thread::scope(|scope| {
        for writer in 0..2 {
            let db = &db;
            scope.spawn(move || {
                for i in 0..60 {
                    db.execute(&format!("INSERT INTO t VALUES ({writer}, {i})"))
                        .unwrap();
                }
            });
        }
        for _ in 0..2 {
            let db = &db;
            scope.spawn(move || {
                for _ in 0..25 {
                    // None of these is lost, although the inserts merge files.
                    db.execute("UPDATE t SET v = v + 1 WHERE w = 9").unwrap();
                }
            });
        }
    });
    let check = |db: &Connection| {
        let found = rows(
            db,
            "SELECT w, count(*), sum(v) FROM t GROUP BY w ORDER BY w",
        );
        assert_eq!(found, ["0 60 1770", "1 60 1770", "9 5000 250000"]);
    };
    check(&db);
    drop(db);
    check(&place.open());
}

/// Random statements, and the same on rows in memory.
#[test]
fn changes_match_a_model() {
    type Row = (i64, Option<i64>);
    let place = Place::new("model");
    let mut seed = 11u64;
    let mut random = move |n: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    for round in 0..6 {
        let _ = fs::remove_dir_all(&place.0);
        // Tables in memory have an implementation of their own.
        let memory = round >= 4;
        let mut db = match memory {
            true => config().connect().unwrap(),
            false => place.open(),
        };
        db.execute("CREATE TABLE t (a BIGINT, b BIGINT)").unwrap();
        let mut model: Vec<Row> = Vec::new();
        for step in 0..60 {
            let (m, r, x) = (random(9) as i64 + 1, random(4) as i64, random(100) as i64);
            let sql = match random(8) {
                0..=2 => {
                    let count = [1, 50, 9000][random(3) as usize];
                    model.extend((0..count).map(|v| (v + x, Some(v % 7).filter(|b| *b > 0))));
                    format!(
                        "INSERT INTO t SELECT v + {x}, nullif(v % 7, 0) FROM generate_series(0, {}) g(v)",
                        count - 1
                    )
                }
                3 => {
                    model.retain(|(a, _)| a % m != r);
                    format!("DELETE FROM t WHERE a % {m} = {r}")
                }
                4 => {
                    model.retain(|(a, b)| !(*a > x * 90 && b.is_none()));
                    format!("DELETE FROM t WHERE a > {} AND b IS NULL", x * 90)
                }
                5 => {
                    for row in model.iter_mut().filter(|(a, _)| a % m == r) {
                        *row = (row.0 + 1, Some(row.0));
                    }
                    format!("UPDATE t SET a = a + 1, b = a WHERE a % {m} = {r}")
                }
                6 => {
                    for row in model.iter_mut().filter(|(_, b)| b.is_some_and(|b| b < x)) {
                        row.1 = None;
                    }
                    format!("UPDATE t SET b = NULL WHERE b < {x}")
                }
                _ if memory => continue,
                _ => {
                    drop(db);
                    db = place.open();
                    continue;
                }
            };
            db.execute(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let mut found: Vec<Row> = Vec::new();
            for batch in db.sql("SELECT a, b FROM t").unwrap() {
                let batch = batch.unwrap();
                let b = batch.column(1).as_primitive::<Int64Type>().iter();
                let a = batch.column(0).as_primitive::<Int64Type>().iter();
                found.extend(a.flatten().zip(b));
            }
            found.sort_unstable();
            let mut expected = model.clone();
            expected.sort_unstable();
            assert!(found == expected, "round {round}, step {step}: {sql}");
        }
    }
}
