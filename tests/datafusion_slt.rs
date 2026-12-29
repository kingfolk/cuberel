//! DataFusion's own SQL tests with the adapter registered
//! (`docs/design/differential-tests.md`).
//!
//! Every statement of a file runs with and without the adapter, and the two
//! have to agree: on the rows, or on failing. Comparing with DataFusion rather
//! than with the expected text covers the files whose functions or formats this
//! build leaves out, and lets `EXPLAIN` differ.
//!
//! `CUBEREL_SLT_DIR` names the `datafusion/sqllogictest` directory of a
//! DataFusion checkout at the pinned version; without it there is nothing to
//! run. `CUBEREL_SLT_FILES` selects files by parts of their path and
//! `CUBEREL_SLT_SETTINGS` settings by name, both separated by commas.
//! `CUBEREL_SLT_VERBOSE` prints the statements DataFusion itself rejects.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
#[path = "support/settings.rs"]
#[allow(dead_code)]
mod settings;

use cuberel::datafusion::{AdapterOptions, SharedResources, register};
use datafusion::{
    arrow::{
        error::ArrowError,
        util::display::{ArrayFormatter, FormatOptions},
    },
    execution::session_state::SessionStateBuilder,
    physical_plan::collect,
    prelude::{SessionConfig, SessionContext},
};
use futures::{StreamExt, stream};
use settings::{SETTINGS, assert_distinct, executors, limited, sound};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

const PARTITIONS: usize = 4;
const TIMEOUT: Duration = Duration::from_secs(60);
const TIMED_OUT: &str = "timed out";

/// One statement of a file.
struct Record {
    /// File and line, for reports.
    place: String,
    sql: String,
    /// The file compares its rows in any order.
    sorted: bool,
}

#[derive(Clone, Debug, PartialEq)]
enum Outcome {
    Rows(Vec<String>, Vec<String>),
    Error(String),
}

/// How an adapter's outcome relates to DataFusion's.
#[derive(Debug, PartialEq)]
enum Match {
    Same,
    /// The same rows in another order.
    Order,
    Different,
}

fn list(path: &Path, found: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(path)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for entry in entries {
        if entry.file_name().unwrap() == "scratch" {
            continue;
        }
        if entry.is_dir() {
            list(&entry, found);
        } else if entry.extension().is_some_and(|e| e == "slt") {
            found.push(entry);
        }
    }
}

/// The files `pattern` names in `directory`: at most one `*`, in the name.
fn included(directory: &Path, pattern: &str) -> Vec<PathBuf> {
    let path = directory.join(pattern);
    let name = path.file_name().unwrap().to_str().unwrap().to_string();
    let Some((start, end)) = name.split_once('*') else {
        return vec![path];
    };
    let mut found: Vec<_> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            let name = p.file_name().unwrap().to_str().unwrap();
            name.len() >= start.len() + end.len() && name.starts_with(start) && name.ends_with(end)
        })
        .collect();
    found.sort();
    found
}

/// The statements of a sqllogictest file this engine runs, in order.
fn parse(path: &Path, records: &mut Vec<Record>) {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines().enumerate().peekable();
    let mut skip = false;
    while let Some((number, line)) = lines.next() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.first() {
            Some(&"include") => {
                for file in included(path.parent().unwrap(), words[1]) {
                    parse(&file, records);
                }
            }
            Some(&"onlyif") => skip |= words[1] != "datafusion",
            Some(&"skipif") => skip |= words[1] == "datafusion",
            Some(&("statement" | "query")) => {
                let mut sql = Vec::new();
                let mut results = false;
                while let Some((_, line)) = lines.next_if(|(_, l)| !l.trim().is_empty()) {
                    results |= line.trim_end() == "----";
                    if !results {
                        sql.push(line);
                    }
                }
                if !std::mem::take(&mut skip) {
                    records.push(Record {
                        place: format!("{}:{}", path.display(), number + 1),
                        sql: sql.join("\n"),
                        sorted: words.iter().any(|w| *w == "rowsort" || *w == "valuesort"),
                    });
                }
            }
            _ => {}
        }
    }
}

fn context(
    file: &Path,
    partitions: usize,
    options: Option<(&str, AdapterOptions)>,
) -> SessionContext {
    let builder = SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_target_partitions(partitions))
        .with_default_features();
    #[cfg(feature = "parquet")]
    let adapted = options.is_some();
    let builder = match options {
        Some((name, options)) => register(limited(name, 32, builder), options),
        None => sound(builder),
    };
    let ctx = SessionContext::new_with_state(builder.build());
    let urls = file.ends_with("dynamic_file.slt");
    // External tables and files named in queries read through a column cache.
    #[cfg(feature = "parquet")]
    if adapted {
        let cache = cuberel::datafusion::ColumnCache::new(64 << 20);
        return cuberel::datafusion::enable_parquet(ctx, &cache);
    }
    if urls || cfg!(feature = "parquet") {
        ctx.enable_url_table()
    } else {
        ctx
    }
}

async fn run(ctx: &SessionContext, sql: &str) -> Outcome {
    let (ctx, sql) = (ctx.clone(), sql.to_string());
    let work = tokio::spawn(async move {
        let frame = ctx.sql(&sql).await.map_err(|e| e.to_string())?;
        let task = Arc::new(frame.task_ctx());
        let plan = frame
            .create_physical_plan()
            .await
            .map_err(|e| e.to_string())?;
        assert_distinct(&plan);
        let schema = plan.schema();
        let batches = collect(plan, task).await.map_err(|e| e.to_string())?;
        let options = FormatOptions::default().with_null("NULL");
        let mut rows = Vec::new();
        for batch in &batches {
            let columns = batch
                .columns()
                .iter()
                .map(|c| ArrayFormatter::try_new(c.as_ref(), &options))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            for row in 0..batch.num_rows() {
                let cells: Vec<_> = columns
                    .iter()
                    .zip(batch.schema_ref().fields())
                    .map(|(c, field)| {
                        let cell = c.value(row).try_to_string()?;
                        // The last digits depend on the order of a sum.
                        Ok(match cell.parse::<f64>() {
                            Ok(v) if field.data_type().is_floating() && v.is_finite() => {
                                format!("{v:.11e}")
                            }
                            _ => cell,
                        })
                    })
                    .collect::<Result<_, ArrowError>>()
                    .map_err(|e| e.to_string())?;
                rows.push(cells.join("|"));
            }
        }
        let names = schema
            .fields()
            .iter()
            .map(|f| format!("{}:{}", f.name(), f.data_type()))
            .collect();
        Ok::<_, String>(Outcome::Rows(names, rows))
    });
    match tokio::time::timeout(TIMEOUT, work).await {
        Ok(Ok(Ok(outcome))) => outcome,
        Ok(Ok(Err(error))) => Outcome::Error(error),
        Ok(Err(join)) => Outcome::Error(format!("panicked: {join}")),
        Err(_) => Outcome::Error(TIMED_OUT.into()),
    }
}

/// Every record of `file` in a new session and an empty scratch directory.
async fn run_file(
    file: &Path,
    records: &[Record],
    partitions: usize,
    options: Option<(&str, AdapterOptions)>,
) -> Vec<Outcome> {
    let name = file.strip_prefix("test_files").unwrap().with_extension("");
    let scratch = Path::new("test_files/scratch").join(name);
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let setting = options.as_ref().map(|(name, _)| name.to_string());
    let ctx = context(file, partitions, options);
    let mut outcomes = Vec::with_capacity(records.len());
    for record in records {
        let outcome = run(&ctx, &record.sql).await;
        if matches!(&outcome, Outcome::Error(e) if e == TIMED_OUT) {
            eprintln!("{} timed out with setting {setting:?}", record.place);
        }
        outcomes.push(outcome);
    }
    outcomes
}

fn compare(expected: &Outcome, actual: &Outcome) -> Match {
    match (expected, actual) {
        (Outcome::Error(a), Outcome::Error(b)) if (a == TIMED_OUT) != (b == TIMED_OUT) => {
            Match::Different
        }
        (Outcome::Error(_), Outcome::Error(b)) if !b.starts_with("panicked") => Match::Same,
        (Outcome::Error(a), Outcome::Error(_)) if a.starts_with("panicked") => Match::Same,
        (Outcome::Rows(a, x), Outcome::Rows(b, y)) if a == b => {
            if x == y {
                return Match::Same;
            }
            let sorted = |rows: &[String]| {
                let mut rows = rows.to_vec();
                rows.sort_unstable();
                rows
            };
            if sorted(x) == sorted(y) {
                Match::Order
            } else {
                Match::Different
            }
        }
        _ => Match::Different,
    }
}

/// Whether a query did not fit the memory limit its setting has. DataFusion
/// counts the text that many small batches share once for each, so even a few
/// rows may not. A failed write would change what later statements see.
fn out_of_memory(sql: &str, outcome: &Outcome) -> bool {
    matches!(outcome, Outcome::Error(e) if e.contains("Resources exhausted"))
        && sql.trim_start().to_ascii_lowercase().starts_with("select")
}

/// How often a file runs again when a query in it ran out of memory or time.
const RERUNS: usize = 3;

/// Whether the outcome may depend on timing. The partitions of a query share
/// one memory limit, and the small limits of `aggregate_memory_spill.slt` make
/// DataFusion alone fail or hang now and then.
fn may_depend_on_timing(sql: &str, outcome: &Outcome) -> bool {
    out_of_memory(sql, outcome) || matches!(outcome, Outcome::Error(e) if e == TIMED_OUT)
}

/// Statements that Cuberel means to answer differently: the end of the file's
/// path, the start of the statement and a part of Cuberel's answer. Everything
/// else that differs is a mismatch, overflows included.
const INTENDED: &[(&str, &str, &str)] = &[
    // 255 + 10 of 8 bits, which DataFusion wraps to 9.
    (
        "order.slt",
        "SELECT (a + b) AS result FROM ordered_u8 ORDER BY result ASC;",
        "Arithmetic overflow: Overflow happened on: 255 + 10",
    ),
    // Other integers that DataFusion wraps, on the CPU or on a device.
    ("order.slt", "SELECT i, -i AS n", "rithmetic overflow"),
    (
        "order.slt",
        "SELECT i FROM negative_values WHERE -i =",
        "rithmetic overflow",
    ),
    (
        "filter_without_sort_exec.slt",
        "SELECT a, a * 2::INT FROM wrap_test",
        "rithmetic overflow",
    ),
    (
        "filter_without_sort_exec.slt",
        "SELECT a FROM wrap_test WHERE a * 2::INT = 2::INT",
        "rithmetic overflow",
    ),
    (
        "filter_without_sort_exec.slt",
        "SELECT a - 2::INT AS x FROM wrap_test",
        "rithmetic overflow",
    ),
    (
        "filter_without_sort_exec.slt",
        "SELECT MIN(a), MAX(a) FROM wrap_test WHERE a * 2::INT",
        "rithmetic overflow",
    ),
    (
        "parquet_statistics.slt",
        "SELECT a, b, a * b AS x FROM mul_wrap",
        "rithmetic overflow",
    ),
    // The checked sum slides over more types than DataFusion's.
    (
        "window.slt",
        "SELECT SUM(DISTINCT arrow_cast(ts, 'UInt64')) OVER (\n  ORDER BY ts ROWS BETWEEN 1",
        r#":UInt64"]: ["1", "3", "5"]"#,
    ),
    // Two rows are equal by all three. The radix sort leaves them in the order
    // of its input, where DataFusion's comes to the other one.
    (
        "information_schema.slt",
        "select * from information_schema.parameters where specific_name = 'date_trunc' OR",
        r#": ["datafusion|public|date_trunc|2|IN|expression|Date|NULL|false|0", "datafusion|public|date_trunc|1|OUT|NULL|Date|"#,
    ),
    // The same where a limit keeps some of the rows that are equal: seven have
    // the last `c2`, and six are first by `b` and `d`.
    (
        "window.slt",
        "SELECT LAG(c1, 2) IGNORE NULLS OVER(),\n       LEAD(c1, 2) IGNORE NULLS OVER()\nFROM",
        r#": ["63|38", "78|50", "NULL|19", "24|31", "3|53"]"#,
    ),
    (
        "limit.slt",
        "select t1.b, c, c2 FROM (\n  select b, c FROM ordered_table ORDER BY b desc, c desc OFF",
        r#": ["3|98|96", "3|98|89", "3|98|87", "3|98|82", "3|97|96", "3|97|89", "3|97|87", "3|97|82"]"#,
    ),
    (
        "limit.slt",
        "select t1.b, c, c2 FROM (\n  select b, c FROM ordered_table ORDER BY b desc, c desc OFF",
        r#": ["3|98|82", "3|97|96"]"#,
    ),
];

fn intended(record: &Record, actual: &Outcome) -> bool {
    let file = record.place.rsplit_once(':').unwrap().0;
    INTENDED.iter().any(|(path, sql, answer)| {
        file.ends_with(path) && record.sql.starts_with(sql) && shown(actual).contains(answer)
    })
}

/// Plans and settings are the adapter's to change.
fn internal(sql: &str) -> bool {
    sql.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("--"))
        .map(str::to_ascii_lowercase)
        .is_some_and(|l| l.starts_with("explain") || l.starts_with("show all"))
}

#[derive(Default)]
struct Report {
    compared: u64,
    failed: u64,
    reordered: u64,
    ambiguous: u64,
    too_large: u64,
    rerun: u64,
    intended: u64,
    mismatches: Vec<String>,
}

async fn check(file: PathBuf, settings: Arc<Vec<(String, AdapterFactory)>>) -> Report {
    let mut records = Vec::new();
    parse(&file, &mut records);
    let mut report = Report::default();
    let expected = run_file(&file, &records, PARTITIONS, None).await;
    if std::env::var_os("CUBEREL_SLT_VERBOSE").is_some() {
        for (record, outcome) in records.iter().zip(&expected) {
            if let Outcome::Error(error) = outcome {
                let error: String = error.lines().next().unwrap_or_default().into();
                eprintln!("{} fails without the adapter: {error}", record.place);
            }
        }
    }
    // DataFusion's own answers under other partitionings, when needed.
    let mut others: Option<[Vec<Outcome>; 3]> = None;
    for (name, options) in settings.iter() {
        let actual = run_file(&file, &records, PARTITIONS, Some(options())).await;
        // The file again with the same setting, when needed.
        let mut reruns: Vec<Vec<Outcome>> = Vec::new();
        for (i, record) in records.iter().enumerate() {
            if internal(&record.sql) {
                continue;
            }
            report.compared += 1;
            report.failed += u64::from(matches!(expected[i], Outcome::Error(_)));
            let ordered = !record.sorted && record.sql.to_ascii_lowercase().contains("order by");
            let matches = |outcome: &Outcome| match compare(&expected[i], outcome) {
                Match::Same => true,
                Match::Order => !ordered,
                Match::Different => false,
            };
            if matches(&actual[i]) {
                let same = compare(&expected[i], &actual[i]) == Match::Same;
                report.reordered += u64::from(!same);
                continue;
            }
            if intended(record, &actual[i]) {
                report.intended += 1;
                continue;
            }
            if name.starts_with("tight") && out_of_memory(&record.sql, &actual[i]) {
                eprintln!("{} with {name} does not fit its memory", record.place);
                report.too_large += 1;
                continue;
            }
            if may_depend_on_timing(&record.sql, &actual[i]) {
                let mut matched = reruns.iter().any(|run| matches(&run[i]));
                while !matched && reruns.len() < RERUNS {
                    let run = run_file(&file, &records, PARTITIONS, Some(options())).await;
                    matched = matches(&run[i]);
                    reruns.push(run);
                }
                if matched {
                    eprintln!("{} with {name} matches when it runs again", record.place);
                    report.rerun += 1;
                    continue;
                }
            }
            if others.is_none() {
                others = Some([
                    run_file(&file, &records, PARTITIONS, None).await,
                    run_file(&file, &records, 1, None).await,
                    run_file(&file, &records, 7, None).await,
                ]);
            }
            let stable = others
                .as_ref()
                .unwrap()
                .iter()
                .all(|o| compare(&expected[i], &o[i]) == Match::Same);
            if !stable {
                report.ambiguous += 1;
                continue;
            }
            report.mismatches.push(format!(
                "{} with {name}\n{}\nexpected {}\nactual   {}",
                record.place,
                record.sql,
                shown(&expected[i]),
                shown(&actual[i])
            ));
        }
    }
    report
}

fn shown(outcome: &Outcome) -> String {
    let text = match outcome {
        Outcome::Error(e) => format!("error: {e}"),
        Outcome::Rows(schema, rows) => {
            format!("{} rows of {schema:?}: {:?}", rows.len(), {
                &rows[..rows.len().min(8)]
            })
        }
    };
    text.chars().take(900).collect()
}

type AdapterFactory = Box<dyn Fn() -> (&'static str, AdapterOptions) + Send + Sync>;

#[tokio::test(flavor = "multi_thread")]
async fn datafusion_sql_tests_match_datafusion() {
    let Some(directory) = std::env::var_os("CUBEREL_SLT_DIR") else {
        eprintln!("CUBEREL_SLT_DIR is not set: nothing to run");
        return;
    };
    std::env::set_current_dir(&directory).unwrap();
    let picked = |variable: &str| -> Option<Vec<String>> {
        let value = std::env::var(variable).ok()?;
        Some(value.split(',').map(Into::into).collect())
    };
    let mut files = Vec::new();
    list(Path::new("test_files"), &mut files);
    if let Some(parts) = picked("CUBEREL_SLT_FILES") {
        files.retain(|f| {
            parts
                .iter()
                .any(|p| f.to_str().unwrap().contains(p.as_str()))
        });
    }
    assert!(!files.is_empty(), "no test files");
    let names = picked("CUBEREL_SLT_SETTINGS");
    let mut settings: Vec<(String, AdapterFactory)> = Vec::new();
    for (backend, executor) in executors() {
        for (name, set) in SETTINGS {
            if names.as_ref().is_some_and(|n| !n.iter().any(|n| n == name)) {
                continue;
            }
            let executor = executor.clone();
            settings.push((
                format!("{name} on {backend}"),
                Box::new(move || {
                    let options = AdapterOptions::throughput_with_resources(
                        executor.clone(),
                        SharedResources::default(),
                    );
                    (*name, set(options))
                }),
            ));
        }
    }
    let settings = Arc::new(settings);
    let count = files.len();
    let reports: Vec<Report> = stream::iter(files)
        .map(|file| check(file, settings.clone()))
        .buffered(4)
        .collect()
        .await;
    let sum = |f: fn(&Report) -> u64| reports.iter().map(f).sum::<u64>();
    let mismatches: Vec<&String> = reports.iter().flat_map(|r| &r.mismatches).collect();
    for mismatch in &mismatches {
        eprintln!("{mismatch}\n");
    }
    let (compared, failed) = (sum(|r| r.compared), sum(|r| r.failed));
    eprintln!(
        "{count} files: {compared} statements compared, {failed} of them errors, {} in another \
         order, {} that DataFusion answers in several ways, {} too large for the \
         tight setting, {} that match when they run again, {} answered differently on purpose, \
         {} mismatches",
        sum(|r| r.reordered),
        sum(|r| r.ambiguous),
        sum(|r| r.too_large),
        sum(|r| r.rerun),
        sum(|r| r.intended),
        mismatches.len()
    );
    assert!(mismatches.is_empty(), "{} mismatches", mismatches.len());
}
