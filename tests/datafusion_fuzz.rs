//! Random queries over random tables against DataFusion without the adapter
//! (`docs/design/differential-tests.md`).
//!
//! Plan rewrites that go wrong return wrong rows rather than errors, and the
//! other tests only cover the shapes they were written for. Every query runs
//! under several adapter settings whose thresholds are low enough for small
//! tables to reach every rewrite. A mismatch is run again with one setting
//! turned off at a time, to name the one at fault.
//!
//! `CUBEREL_FUZZ_SEED` (first seed), `CUBEREL_FUZZ_SETS` (table sets, one seed
//! each) and `CUBEREL_FUZZ_QUERIES` (queries per set) select longer runs.
//! The seeds are dealt to several tests, which run at the same time.
//! `CUBEREL_FUZZ_SETTINGS` picks settings by name, separated by commas, and
//! `CUBEREL_FUZZ_SQL` runs its queries, separated by semicolons, over the
//! tables of each seed instead of random ones.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
#[path = "support/query_gen.rs"]
mod query_gen;
#[path = "support/settings.rs"]
mod settings;

use cuberel::{
    Executor,
    datafusion::{AdapterOptions, SharedResources, register},
};
use datafusion::{
    arrow::{
        record_batch::RecordBatch,
        util::display::{ArrayFormatter, FormatOptions},
    },
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use query_gen::{Generator, Query, Table};
use settings::{OFF, SETTINGS, assert_distinct, executors, limited, sound};
use std::{collections::BTreeMap, time::Duration};

const PARTITIONS: usize = 4;
const TIMEOUT: Duration = Duration::from_secs(120);

/// Column names and types, then the rows (sorted unless the query orders them).
type Answer = (Vec<String>, Vec<String>);

fn context(
    tables: &[Table],
    partitions: usize,
    options: Option<(&str, AdapterOptions)>,
) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(partitions);
    let ctx = match options {
        Some((name, options)) => SessionContext::new_with_state(
            register(
                limited(
                    name,
                    3,
                    SessionStateBuilder::new_with_default_features().with_config(config),
                ),
                options,
            )
            .build(),
        ),
        None => SessionContext::new_with_state(
            sound(SessionStateBuilder::new_with_default_features().with_config(config)).build(),
        ),
    };
    for table in tables {
        ctx.register_table(table.name, table.provider()).unwrap();
    }
    ctx
}

fn answer(batches: &[RecordBatch], ordered: bool) -> Result<Vec<String>, String> {
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in batches {
        let columns = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        for row in 0..batch.num_rows() {
            let cells: Vec<_> = columns
                .iter()
                .map(|c| match c.value(row).to_string() {
                    // MIN and MAX may keep either zero.
                    zero if zero == "-0.0" => "0.0".into(),
                    cell => cell,
                })
                .collect();
            rows.push(cells.join("|"));
        }
    }
    if !ordered {
        rows.sort_unstable();
    }
    Ok(rows)
}

/// Run `sql` in a task of its own: a panic is an error like any other.
async fn run(ctx: &SessionContext, sql: &str, ordered: bool) -> Result<Answer, String> {
    let (ctx, sql) = (ctx.clone(), sql.to_string());
    let work = tokio::spawn(async move {
        let plan = ctx
            .sql(&sql)
            .await
            .map_err(|e| e.to_string())?
            .create_physical_plan()
            .await
            .map_err(|e| e.to_string())?;
        assert_distinct(&plan);
        let schema = plan
            .schema()
            .fields()
            .iter()
            .map(|f| format!("{}:{}", f.name(), f.data_type()))
            .collect();
        let batches = collect(plan, ctx.task_ctx())
            .await
            .map_err(|e| e.to_string())?;
        Ok((schema, answer(&batches, ordered)?))
    });
    match tokio::time::timeout(TIMEOUT, work).await {
        Ok(Ok(result)) => result,
        Ok(Err(join)) => Err(format!("panicked: {join}")),
        Err(_) => Err("timed out".into()),
    }
}

async fn plan(ctx: &SessionContext, sql: &str) -> String {
    match ctx.sql(sql).await {
        Ok(frame) => match frame.create_physical_plan().await {
            Ok(plan) => displayable(plan.as_ref()).indent(false).to_string(),
            Err(e) => e.to_string(),
        },
        Err(e) => e.to_string(),
    }
}

fn difference(expected: &Answer, actual: &Result<Answer, String>) -> String {
    let actual = match actual {
        Ok(actual) => actual,
        Err(e) => return format!("failed: {e}"),
    };
    if expected.0 != actual.0 {
        return format!("schema {:?}, expected {:?}", actual.0, expected.0);
    }
    let count = |rows: &[String]| {
        let mut counts = BTreeMap::<String, i64>::new();
        rows.iter()
            .for_each(|r| *counts.entry(r.clone()).or_default() += 1);
        counts
    };
    let (want, got) = (count(&expected.1), count(&actual.1));
    let only = |a: &BTreeMap<String, i64>, b: &BTreeMap<String, i64>| {
        a.iter()
            .filter(|(row, n)| **n > b.get(*row).copied().unwrap_or(0))
            .map(|(row, _)| row.clone())
            .take(5)
            .collect::<Vec<_>>()
    };
    format!(
        "{} rows, expected {}; missing {:?}, unexpected {:?}",
        actual.1.len(),
        expected.1.len(),
        only(&want, &got),
        only(&got, &want)
    )
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |v| v.parse().expect(name))
}

/// Tests the seeds are dealt to, so that they run at the same time.
const PARTS: u64 = 6;

macro_rules! random_queries {
    ($($name:ident: $part:literal),*) => {$(
        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn $name() {
            random_queries_match_datafusion($part).await;
        }
    )*};
}
random_queries!(
    random_queries_0: 0, random_queries_1: 1, random_queries_2: 2,
    random_queries_3: 3, random_queries_4: 4, random_queries_5: 5
);

async fn random_queries_match_datafusion(part: u64) {
    let first = number("CUBEREL_FUZZ_SEED", 1);
    let sets = number("CUBEREL_FUZZ_SETS", 6);
    let queries = number("CUBEREL_FUZZ_QUERIES", 25);
    let given = std::env::var("CUBEREL_FUZZ_SQL").ok();
    let picked = std::env::var("CUBEREL_FUZZ_SETTINGS").ok();
    let picked = |name: &str| {
        picked
            .as_deref()
            .is_none_or(|p| p.split(',').any(|p| p == name))
    };
    let executors = executors();
    let (mut checked, mut rejected, mut ambiguous, mut nonempty) = (0u64, 0u64, 0u64, 0u64);
    let mut failures = Vec::new();
    let seeds: Vec<u64> = (0..sets)
        .filter(|set| set % PARTS == part)
        .map(|set| first + set)
        .collect();
    for &seed in &seeds {
        let mut generator = Generator::new(seed);
        let tables = generator.tables(PARTITIONS);
        let oracle = context(&tables, PARTITIONS, None);
        let options = |executor: &Executor| {
            AdapterOptions::throughput_with_resources(executor.clone(), SharedResources::default())
        };
        let mut subjects = Vec::new();
        for (backend, executor) in &executors {
            for (name, set) in SETTINGS.iter().filter(|(name, _)| picked(name)) {
                let ctx = context(&tables, PARTITIONS, Some((name, set(options(executor)))));
                subjects.push((*backend, executor, *name, *set, ctx));
            }
        }
        let queries: Vec<_> = match &given {
            Some(sql) => sql
                .split(';')
                .map(|sql| Query {
                    sql: sql.into(),
                    ordered: false,
                })
                .collect(),
            None => (0..queries).map(|_| generator.query()).collect(),
        };
        for (index, query) in queries.iter().enumerate() {
            let expected = match run(&oracle, &query.sql, query.ordered).await {
                Ok(expected) => expected,
                Err(e) => {
                    rejected += 1;
                    if std::env::var_os("CUBEREL_FUZZ_VERBOSE").is_some() {
                        eprintln!("rejected: {e}\n  {}", query.sql);
                    }
                    continue;
                }
            };
            nonempty += u64::from(!expected.1.is_empty());
            for (backend, executor, name, set, ctx) in &subjects {
                // A second run reads what the first one cached.
                for _ in 0..if matches!(*name, "cached" | "tight") {
                    2
                } else {
                    1
                } {
                    checked += 1;
                    let actual = run(ctx, &query.sql, query.ordered).await;
                    if actual.as_ref() == Ok(&expected) {
                        continue;
                    }
                    // DataFusion's own answer may depend on the partitioning.
                    let single = context(&tables, 1, None);
                    if run(&single, &query.sql, query.ordered).await.as_ref() != Ok(&expected) {
                        ambiguous += 1;
                        eprintln!("DataFusion disagrees with itself: {}", query.sql);
                        break;
                    }
                    let mut fixes = Vec::new();
                    for (off, unset) in OFF {
                        let ctx = context(
                            &tables,
                            PARTITIONS,
                            Some((name, unset(set(options(executor))))),
                        );
                        if run(&ctx, &query.sql, query.ordered).await.as_ref() == Ok(&expected) {
                            fixes.push(*off);
                        }
                    }
                    failures.push(format!(
                        "seed {seed} query {index} on {backend}, setting {name}: {}\n\
                         correct without any one of: {fixes:?}\n{}\n{}",
                        difference(&expected, &actual),
                        query.sql,
                        plan(ctx, &query.sql).await
                    ));
                    eprintln!("{}\n", failures.last().unwrap());
                    break;
                }
            }
        }
    }
    eprintln!(
        "checked {checked} runs over seeds {seeds:?}: {rejected} queries rejected by \
         DataFusion, {ambiguous} ambiguous, {nonempty} with rows, {} mismatches",
        failures.len()
    );
    assert!(failures.is_empty(), "{} mismatches", failures.len());
}

/// Over the seeds of the random queries, DataFusion runs most of the queries,
/// and half of them return rows. A single seed may have fewer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_generator_makes_useful_queries() {
    let first = number("CUBEREL_FUZZ_SEED", 1);
    let sets = number("CUBEREL_FUZZ_SETS", 6);
    let queries = number("CUBEREL_FUZZ_QUERIES", 25);
    let (mut rejected, mut nonempty) = (0u64, 0u64);
    for seed in first..first + sets {
        let mut generator = Generator::new(seed);
        let tables = generator.tables(PARTITIONS);
        let oracle = context(&tables, PARTITIONS, None);
        for _ in 0..queries {
            let query = generator.query();
            match run(&oracle, &query.sql, query.ordered).await {
                Ok(answer) => nonempty += u64::from(!answer.1.is_empty()),
                Err(_) => rejected += 1,
            }
        }
    }
    let total = sets * queries;
    assert!(
        rejected * 5 <= total && nonempty * 2 >= total,
        "the generator no longer produces useful queries: {rejected} of {total} rejected, \
         {nonempty} with rows"
    );
}

/// Queries that once gave another answer, over tables they create.
const FOUND: &[(&str, &[&str], &str)] = &[
    (
        "a device GROUP BY did not say that two of its keys are equal, which \
         the sort above relied on",
        &[
            "CREATE TABLE a AS SELECT v % 40 AS j, v FROM generate_series(1, 400) t(v)",
            "CREATE TABLE b AS SELECT v % 30 AS j, v % 7 AS v FROM generate_series(1, 900) t(v)",
        ],
        "SELECT r1.j AS c0, r3.j AS c1, r3.v AS c2 FROM (SELECT j FROM a GROUP BY j) r1 \
         JOIN b r3 ON r1.j = r3.j GROUP BY r1.j, r3.j, r3.v HAVING COUNT(r3.v) > 3 \
         ORDER BY 1, 2 DESC, 3 DESC LIMIT 31",
    ),
    (
        "a filter on r2.k was moved to r1.k below a join swapped twice",
        &[
            "CREATE TABLE a AS SELECT v AS id, v % 1000 AS v, arrow_cast(v % 70, 'Int32') AS k, \
             v % 900 AS j FROM generate_series(1, 4000) t(v)",
            "CREATE TABLE b AS SELECT v AS id, arrow_cast(v % 500, 'Int32') AS k \
             FROM generate_series(1, 1000) t(v)",
        ],
        "SELECT COUNT(*) AS n FROM a r1 LEFT JOIN b r2 ON r1.j = r2.k \
         WHERE r1.v < 300 AND (r2.k <= r1.k OR r1.id < 4)",
    ),
    (
        "a second sort key was dropped after a join with a grouped table",
        &[
            "CREATE TABLE a AS SELECT v % 5 AS g, v FROM generate_series(1, 20) t(v)",
            "CREATE TABLE b AS SELECT v % 5 AS k, v % 11 AS m, v FROM generate_series(1, 400) t(v)",
        ],
        "SELECT r1.g, SUM(b.v) AS s FROM (SELECT g, SUM(v) AS v FROM a GROUP BY g) r1 \
         JOIN b ON r1.g = b.k GROUP BY r1.g, b.m ORDER BY r1.g, s",
    ),
    (
        "MIN and MAX of Float32 failed on a device with floats",
        &[
            "CREATE TABLE t (f FLOAT)",
            "INSERT INTO t VALUES (2.5), (NULL), (-1.0)",
        ],
        "SELECT MIN(f), MAX(f), COUNT(f) FROM t",
    ),
    (
        "a device join put unmatched rows last although its input was sorted for it",
        &[
            "CREATE TABLE l (lid INT, ls VARCHAR) AS VALUES \
             (11, 'a'), (22, 'b'), (33, 'c'), (44, 'd'), (77, 'e')",
            "CREATE TABLE r (rid INT, rs VARCHAR) AS VALUES \
             (11, 'z'), (22, 'y'), (44, 'x'), (55, 'w')",
        ],
        "SELECT lid, ls, rs FROM l LEFT JOIN r ON lid = rid ORDER BY lid",
    ),
    (
        "a cached request of one batch encoded its strings twice",
        &["CREATE TABLE t (v BIGINT, s VARCHAR) AS VALUES (7, 'a'), (NULL, 'b'), (9, 'c')"],
        "SELECT SUM(v), COUNT(*) FROM t WHERE s <> 'b'",
    ),
];

const QUOTES: &[&str] = &[
    "CREATE TABLE trades AS SELECT v AS id, v % 7 AS k, to_timestamp(v * 60) AS at, \
     v % 90 AS n FROM generate_series(1, 2000) t(v)",
    "CREATE TABLE quotes AS SELECT v % 9 AS k, to_timestamp(v * 97) AS at, v % 31 AS price \
     FROM generate_series(1, 1200) t(v)",
];
const PAIRS: &[&str] = &[
    // Only this dialect has MATERIALIZED.
    "SET datafusion.sql_parser.dialect = 'postgres'",
    "CREATE TABLE a AS SELECT v AS id, v % 50 AS k, nullif(v % 9, 4) AS v \
     FROM generate_series(1, 3000) t(v)",
    "CREATE TABLE b AS SELECT v % 40 AS k, v % 7 AS v FROM generate_series(1, 100) t(v)",
    "CREATE TABLE c AS SELECT v % 40 AS k, nullif(v % 7, 3) AS v FROM generate_series(1, 100) t(v)",
];

/// Queries of kinds that the generator does not make.
const OTHERS: &[(&str, &[&str], &str)] = &[
    (
        "ASOF JOIN",
        QUOTES,
        "SELECT id, t.k, price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.at >= q.at) \
         ON t.k = q.k WHERE n < 40 ORDER BY id",
    ),
    (
        "ASOF JOIN below an aggregate",
        QUOTES,
        "SELECT t.k, count(*) AS c, sum(n * price) AS s, count(price) AS p FROM trades t \
         ASOF JOIN (SELECT * FROM quotes WHERE price > 3) q MATCH_CONDITION (t.at < q.at) \
         ON t.k = q.k GROUP BY t.k ORDER BY t.k",
    ),
    (
        "ASOF JOIN below another join",
        QUOTES,
        "SELECT o.k, sum(price) AS s FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.at >= q.at) ON t.k = q.k \
         JOIN (SELECT k, count(*) AS c FROM quotes GROUP BY k) o ON o.k = t.n \
         GROUP BY o.k ORDER BY o.k",
    ),
    (
        "a materialized CTE read twice",
        PAIRS,
        "WITH x AS MATERIALIZED (SELECT k, sum(v) AS s, count(*) AS c FROM a GROUP BY k) \
         SELECT p.k, p.s, q.c FROM x p JOIN x q ON p.k = q.c WHERE p.s > 10 ORDER BY 1, 2, 3",
    ),
    (
        "a materialized CTE read with a limit and a filter",
        PAIRS,
        "WITH x AS MATERIALIZED (SELECT * FROM a WHERE v < 6) \
         SELECT count(*) AS n, sum(p.v) AS s, (SELECT max(id) FROM x WHERE k = 3) AS m \
         FROM (SELECT * FROM x ORDER BY id DESC LIMIT 100) p JOIN b ON p.k = b.k",
    ),
    (
        "NOT IN of two columns",
        PAIRS,
        "SELECT id, v FROM a WHERE (k, v) NOT IN (SELECT k, v FROM b) ORDER BY id",
    ),
    (
        "NOT IN of two columns with NULLs on both sides",
        PAIRS,
        "SELECT count(*) AS n, sum(id) AS s FROM a WHERE (k, v) NOT IN (SELECT k, v FROM c)",
    ),
    (
        "correlated NOT IN of two columns",
        PAIRS,
        "SELECT id FROM a WHERE (k, v) NOT IN (SELECT k, v FROM c WHERE c.k < a.id % 10) \
         ORDER BY id",
    ),
];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn found_and_other_queries_match_datafusion() {
    let cases = FOUND
        .iter()
        .chain(OTHERS)
        .flat_map(|case| [(case, 1), (case, PARTITIONS)]);
    for ((what, statements, sql), partitions) in cases {
        let oracle = context(&[], partitions, None);
        let mut subjects = vec![("DataFusion".to_string(), oracle)];
        for (backend, executor) in executors() {
            for (name, set) in SETTINGS {
                let options = set(AdapterOptions::throughput_with_resources(
                    executor.clone(),
                    SharedResources::default(),
                ));
                let ctx = context(&[], partitions, Some((name, options)));
                subjects.push((format!("{name} on {backend}"), ctx));
            }
        }
        let mut expected = None;
        for (name, ctx) in subjects {
            for statement in *statements {
                ctx.sql(statement).await.unwrap().collect().await.unwrap();
            }
            for _ in 0..2 {
                let answer = run(&ctx, sql, true).await.unwrap_or_else(|e| {
                    panic!("{what}: {name} failed: {e}");
                });
                let expected = expected.get_or_insert_with(|| answer.clone());
                assert_eq!(&answer, expected, "{what}: {name}");
            }
        }
    }
}
