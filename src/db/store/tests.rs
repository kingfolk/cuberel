//! Kill the process at every step of writing, and look at what is left.
use crate::{Config, Connection, datafusion::AdmissionExec, db::DeviceChoice};
use ::datafusion::{arrow::util::pretty::pretty_format_batches, physical_plan::collect};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

/// In a child process: the place of the database.
const PLACE: &str = "CUBEREL_TEST_STORE";
/// In a child process: the step that kills it.
const KILL: &str = "CUBEREL_TEST_STORE_KILL";

pub(super) fn step() {
    static LAST: OnceLock<u64> = OnceLock::new();
    static STEPS: AtomicU64 = AtomicU64::new(0);
    let last = LAST.get_or_init(|| {
        let last = std::env::var(KILL).ok();
        last.map_or(u64::MAX, |last| last.parse().unwrap())
    });
    if *last != u64::MAX && STEPS.fetch_add(1, Ordering::SeqCst) + 1 == *last {
        // No destructor runs and no buffer is written.
        let pid = std::process::id().to_string();
        let _ = Command::new("kill").args(["-9", &pid]).status();
        loop {
            std::thread::park();
        }
    }
}

/// In a child process: which statements it runs.
const LIST: &str = "CUBEREL_TEST_STORE_LIST";

type List = fn() -> Vec<String>;
const LISTS: [List; 2] = [rows, changes];

/// Statements that change rows and columns.
fn changes() -> Vec<String> {
    [
        // Three files, of which one changes, one goes and one stays.
        "CREATE TABLE u (b BIGINT, c BIGINT DEFAULT 3)",
        "INSERT INTO u SELECT v, v + 1 FROM generate_series(1, 9) g(v)",
        "INSERT INTO u (b) VALUES (20), (21)",
        "INSERT INTO u VALUES (30, 1), (31, 2)",
        "UPDATE u SET c = c * 10 WHERE b % 4 = 0 AND b < 20",
        "DELETE FROM u WHERE b BETWEEN 5 AND 21",
        "ALTER TABLE u RENAME COLUMN c TO d",
        "ALTER TABLE u ADD COLUMN c VARCHAR DEFAULT 'new'",
        "ALTER TABLE u DROP COLUMN d, ADD COLUMN d BIGINT",
        "UPDATE u SET d = b, c = c || b",
        "ALTER TABLE u RENAME TO v",
        "DELETE FROM v",
        "DROP TABLE v",
    ]
    .map(str::to_owned)
    .into()
}

/// Statements that add and drop.
fn rows() -> Vec<String> {
    let mut all: Vec<String> = [
        "CREATE TABLE t (a BIGINT, s VARCHAR)",
        "INSERT INTO t SELECT v, 'x' || v FROM generate_series(1, 20000) g(v)",
        "CREATE TABLE u AS SELECT a FROM t WHERE a < 10",
        "INSERT OVERWRITE t SELECT a * 2, s FROM t WHERE a < 100",
        "CREATE OR REPLACE TABLE u AS SELECT a + 1 AS b FROM u",
        "CREATE VIEW v AS SELECT sum(b) AS b FROM u",
        "DROP TABLE u",
        "DROP VIEW v",
    ]
    .map(str::to_owned)
    .into();
    // The last but one merges them.
    all.extend((0..5).map(|i| format!("INSERT INTO t VALUES ({i}, 'small')")));
    all.push("DROP TABLE t".into());
    all
}

fn open(path: &Path) -> Connection {
    Config::new()
        .device(DeviceChoice::Cpu)
        .threads(2)
        .memory_limit(256 << 20)
        .open(path)
        .unwrap()
}

/// Everything that can be asked of the database.
fn dump(db: &Connection) -> String {
    let ask = |sql: &str| match db.sql(sql).and_then(|rows| rows.table()) {
        Ok(table) => table,
        Err(e) => format!("{e}\n"),
    };
    [
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY 1",
        "SELECT count(*), sum(a), min(s), max(s), count(s) FROM t",
        "SELECT * FROM u ORDER BY 1",
        "SELECT * FROM v ORDER BY 1",
    ]
    .map(ask)
    .concat()
}

/// The child: run the statements and say after each that it is done.
#[test]
fn child() {
    let Some(path) = std::env::var_os(PLACE) else {
        return;
    };
    let list: usize = std::env::var(LIST).unwrap().parse().unwrap();
    let db = open(Path::new(&path));
    for statement in LISTS[list]() {
        db.execute(&statement).unwrap();
        println!("done");
        std::io::stdout().flush().unwrap();
    }
    println!("finished");
}

fn place(name: &str) -> PathBuf {
    let path = format!("cuberel-store-{}-{name}", std::process::id());
    std::env::temp_dir().join(path)
}

/// Run the child; returns how many statements it finished, and whether it
/// came to its end.
fn run(path: &Path, list: usize, kill: u64) -> (usize, bool) {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "db::store::tests::child", "--nocapture"])
        .env(PLACE, path)
        .env(LIST, list.to_string())
        .env(KILL, kill.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let lines: Vec<String> = lines.map_while(Result::ok).collect();
    let status = child.wait().unwrap();
    let finished = lines.iter().any(|line| line.ends_with("finished"));
    assert_eq!(status.success(), finished, "killed at {kill}: {lines:#?}");
    (
        lines.iter().filter(|line| line.ends_with("done")).count(),
        finished,
    )
}

#[test]
#[cfg(unix)]
fn a_crash_leaves_a_whole_version() {
    crash_everywhere(0);
}

#[test]
#[cfg(unix)]
fn a_crash_leaves_a_whole_version_of_changes() {
    crash_everywhere(1);
}

#[cfg(unix)]
fn crash_everywhere(list: usize) {
    let statements = LISTS[list]();
    let path = place(&format!("crash-{list}"));
    let _ = fs::remove_dir_all(&path);
    let db = open(&path);
    let mut versions = vec![dump(&db)];
    for statement in &statements {
        db.execute(statement).unwrap();
        versions.push(dump(&db));
    }
    drop(db);
    let _ = fs::remove_dir_all(&path);

    let next = AtomicU64::new(1);
    let last = AtomicU64::new(u64::MAX);
    let before_and_after = [AtomicU64::new(0), AtomicU64::new(0)];
    std::thread::scope(|scope| {
        for worker in 0..4 {
            let (next, last, versions) = (&next, &last, &versions);
            let (statements, before_and_after) = (&statements, &before_and_after);
            scope.spawn(move || {
                let path = place(&format!("crash-{list}-{worker}"));
                loop {
                    let kill = next.fetch_add(1, Ordering::SeqCst);
                    if kill > last.load(Ordering::SeqCst) {
                        break;
                    }
                    let _ = fs::remove_dir_all(&path);
                    let (done, finished) = run(&path, list, kill);
                    let db = open(&path);
                    let found = dump(&db);
                    if finished {
                        assert_eq!(found, versions[statements.len()]);
                        last.fetch_min(kill, Ordering::SeqCst);
                        continue;
                    }
                    let later = found != versions[done];
                    assert!(
                        !later || found == versions[done + 1],
                        "killed at {kill} after {done} statements: {found}"
                    );
                    before_and_after[usize::from(later)].fetch_add(1, Ordering::SeqCst);
                    // Nothing is left over, and it can go on.
                    let version = db
                        .inner
                        .store
                        .as_ref()
                        .unwrap()
                        .current
                        .lock()
                        .unwrap()
                        .clone();
                    let files = fs::read_dir(path.join("data")).unwrap().count();
                    assert_eq!(files, version.files().count(), "killed at {kill}");
                    drop(version);
                    for statement in &statements[done + usize::from(later)..] {
                        db.execute(statement).unwrap();
                    }
                    assert_eq!(dump(&db), versions[statements.len()], "killed at {kill}");
                }
                let _ = fs::remove_dir_all(&path);
            });
        }
    });
    let [before, after] = before_and_after.map(AtomicU64::into_inner);
    // Some statements had the same result as the one before them, such as
    // none; most crashes must be told apart.
    println!("{before} crashes before a commit, {after} after it");
    assert!(before > 50 && after > 20, "{before} {after}");
}

/// A query that reads only the rows it shows from the files needs them when it
/// runs, although it holds no scan of them.
#[test]
fn rows_read_from_files_outlive_their_table() {
    let path = place("top-rows");
    let db = open(&path);
    db.execute(
        "CREATE TABLE big AS SELECT value AS id, 'the longer text of row ' || value AS s, \
         'some more of it, for row ' || value AS more FROM generate_series(1, 400000)",
    )
    .unwrap();
    let top = "SELECT * FROM big ORDER BY id DESC LIMIT 2";
    let plan = db.sql(&format!("EXPLAIN {top}")).unwrap().table().unwrap();
    assert!(plan.contains("TopRowsExec"), "{plan}");
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let context = db.context();
    let plan = async { context.sql(top).await?.create_physical_plan().await };
    let query = runtime.block_on(plan).unwrap();
    // The node that may start the query over keeps the table, too.
    let plan = query.downcast_ref::<AdmissionExec>().unwrap().plan();
    drop(query);
    db.execute("DROP TABLE big").unwrap();
    let rows = runtime.block_on(collect(plan, context.task_ctx())).unwrap();
    let rows = pretty_format_batches(&rows).unwrap().to_string();
    assert!(rows.contains("the longer text of row 400000"), "{rows}");
    drop(db);
    fs::remove_dir_all(path).unwrap();
}
