//! Every query of TPC-H and ClickBench from Parquet files with the adapter:
//! the rows must be DataFusion's own. Columns come once from the column cache
//! and once from the files, as when they do not fit it.
#![cfg(all(feature = "parquet", any(feature = "cpu", feature = "metal")))]
#[path = "support/settings.rs"]
#[allow(dead_code)]
mod settings;
#[path = "../examples/support/tpch.rs"]
mod tpch;

use cuberel::datafusion::{
    AdapterOptions, ColumnCache, QueryPool, SharedResources, enable_parquet, register,
    register_parquet,
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    dataframe::DataFrameWriteOptions,
    execution::{memory_pool::MemoryConsumer, session_state::SessionStateBuilder},
    physical_plan::{collect, displayable},
    prelude::{ParquetReadOptions, SessionConfig, SessionContext},
};
use settings::{SETTINGS, assert_distinct, executors, limited, sound};
use std::{path::PathBuf, time::Duration};

const PARTITIONS: usize = 4;

struct Directory(PathBuf);

impl Directory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("cuberel-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn file(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().into()
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn config() -> SessionConfig {
    SessionConfig::new().with_target_partitions(PARTITIONS)
}

/// DataFusion's own scan of `files`, without the adapter.
async fn oracle(files: &[(String, String)]) -> SessionContext {
    let ctx = SessionContext::new_with_state(
        sound(SessionStateBuilder::new_with_default_features().with_config(config())).build(),
    );
    for (name, url) in files {
        ctx.register_parquet(name, url, ParquetReadOptions::default())
            .await
            .unwrap();
    }
    ctx
}

/// Sorted rows of `sql`. Averages of large integers differ in the last digits
/// with the order of their sum.
async fn rows(ctx: &SessionContext, sql: &str) -> Result<Vec<String>, String> {
    let plan = ctx.sql(sql).await.map_err(|e| e.to_string())?;
    let plan = plan
        .create_physical_plan()
        .await
        .map_err(|e| e.to_string())?;
    assert_distinct(&plan);
    let batches = collect(plan, ctx.task_ctx())
        .await
        .map_err(|e| e.to_string())?;
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in &batches {
        let columns: Vec<_> = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap())
            .collect();
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = columns
                .iter()
                .zip(batch.schema_ref().fields())
                .map(|(c, field)| {
                    let cell = c.value(row).to_string();
                    match cell.parse::<f64>() {
                        Ok(v) if field.data_type().is_floating() => format!("{v:.10e}"),
                        _ => cell,
                    }
                })
                .collect();
            rows.push(cells.join("|"));
        }
    }
    rows.sort_unstable();
    Ok(rows)
}

async fn compare(files: &[(String, String)], setup: &[&str], queries: &[String]) {
    let oracle = oracle(files).await;
    for statement in setup {
        rows(&oracle, statement).await.unwrap();
    }
    let mut expected = Vec::new();
    for sql in queries {
        let rows = rows(&oracle, sql).await;
        expected.push(rows.unwrap_or_else(|e| panic!("DataFusion: {e}\n{sql}")));
    }
    let empty = expected.iter().filter(|rows| rows.is_empty()).count();
    assert!(
        empty * 10 <= queries.len(),
        "{empty} queries return no rows"
    );
    let mut wrong = Vec::new();
    for (backend, executor) in executors() {
        for (name, set) in SETTINGS {
            for capacity in [1 << 30, 0] {
                let options = set(AdapterOptions::throughput_with_resources(
                    executor.clone(),
                    SharedResources::default(),
                ));
                let cache = ColumnCache::new(capacity);
                let state = register(
                    limited(
                        name,
                        8,
                        SessionStateBuilder::new_with_default_features().with_config(config()),
                    ),
                    options,
                );
                let ctx = enable_parquet(SessionContext::new_with_state(state.build()), &cache);
                for (name, url) in files {
                    register_parquet(&ctx, name, url, &cache).await.unwrap();
                }
                for statement in setup {
                    rows(&ctx, statement).await.unwrap();
                }
                for (i, sql) in queries.iter().enumerate() {
                    let actual = rows(&ctx, sql).await;
                    if actual.as_ref() != Ok(&expected[i]) {
                        let plan = ctx.sql(sql).await.unwrap().create_physical_plan().await;
                        let plan = displayable(plan.unwrap().as_ref())
                            .indent(false)
                            .to_string();
                        eprintln!(
                            "query {i}, setting {name} on {backend}, {capacity} bytes of columns: \
                             {:?} rows, expected {}\n{sql}\n{plan}",
                            actual.map(|rows| rows.len()),
                            expected[i].len()
                        );
                        wrong.push((i, *name, backend, capacity));
                    }
                }
                let stats = cache.stats();
                assert!(capacity > 0 || stats.entries == 0, "{stats:?}");
                assert!(
                    stats.entries > 0 || capacity == 0 || *name == "tight",
                    "{stats:?}"
                );
                if *name == "tight" {
                    let env = ctx.runtime_env();
                    eprintln!("{:?}", env.memory_pool.downcast_ref::<QueryPool>());
                }
            }
        }
    }
    assert!(wrong.is_empty(), "wrong answers: {wrong:?}");
}

/// TPC-H's tables as files in `directory`.
async fn tpch_files(directory: &Directory) -> Vec<(String, String)> {
    let memory = SessionContext::new_with_config(config());
    tpch::register_tables(&memory, &tpch::generate(0.01, 2, 8192)).unwrap();
    let mut files = Vec::new();
    for name in memory.catalog_names().first().into_iter().flat_map(|c| {
        let schema = memory.catalog(c).unwrap().schema("public").unwrap();
        schema.table_names()
    }) {
        let url = directory.file(&format!("{name}/"));
        let table = memory.table(name.as_str()).await.unwrap();
        table
            .write_parquet(&url, DataFrameWriteOptions::new(), None)
            .await
            .unwrap();
        files.push((name, url));
    }
    assert_eq!(files.len(), 8);
    files
}

#[tokio::test(flavor = "multi_thread")]
async fn tpch_from_parquet_matches_datafusion() {
    let directory = Directory::new("tpch");
    let files = tpch_files(&directory).await;
    let queries: Vec<String> = tpch::QUERIES.iter().map(|sql| sql.to_string()).collect();
    compare(&files, &[], &queries).await;
}

/// Whether a query runs out of memory at first depends on the timing. Here all
/// do that need any: something else has most of the limit until they start over.
#[tokio::test(flavor = "multi_thread")]
async fn tpch_queries_that_run_again_match_datafusion() {
    let directory = Directory::new("tpch-again");
    let files = tpch_files(&directory).await;
    let oracle = oracle(&files).await;
    let (_, executor) = executors().pop().unwrap();
    let (name, set) = SETTINGS.last().unwrap();
    assert_eq!(*name, "tight");
    let cache = ColumnCache::new(1 << 30);
    let resources = SharedResources::default();
    let options = set(AdapterOptions::throughput_with_resources(
        executor, resources,
    ));
    let builder = SessionStateBuilder::new_with_default_features().with_config(config());
    let state = register(limited(name, 8, builder), options);
    let ctx = enable_parquet(SessionContext::new_with_state(state.build()), &cache);
    for (name, url) in &files {
        register_parquet(&ctx, name, url, &cache).await.unwrap();
    }
    let env = ctx.runtime_env();
    let pool = env.memory_pool.downcast_ref::<QueryPool>().unwrap().clone();
    for (i, sql) in tpch::QUERIES.iter().enumerate() {
        let before = pool.stats();
        let rest = MemoryConsumer::new("rest").register(&env.memory_pool);
        rest.grow(before.limit_bytes as usize - (1 << 20));
        let watched = pool.clone();
        let release = tokio::spawn(async move {
            while watched.stats().retried_queries == before.retried_queries {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            drop(rest);
        });
        let found = tokio::time::timeout(Duration::from_secs(120), rows(&ctx, sql)).await;
        release.abort();
        let _ = release.await;
        let found = found.unwrap_or_else(|_| panic!("Q{} stands still: {pool:?}", i + 1));
        let expected = rows(&oracle, sql).await;
        assert_eq!(found, expected, "Q{}: {pool:?}", i + 1);
    }
    let stats = pool.stats();
    assert!(stats.retried_queries >= 15, "{stats:?}");
}

/// The columns ClickBench's queries read, with its types. Values repeat often
/// enough for every query to find rows.
const HITS: &str = r#"
SELECT v AS "WatchID",
  arrow_cast(v % 3, 'Int16') AS "IsLink",
  arrow_cast(v % 11 / 10, 'Int16') AS "IsRefresh",
  arrow_cast(v % 13 / 12, 'Int16') AS "IsDownload",
  arrow_cast(v % 17 / 16, 'Int16') AS "DontCountHits",
  arrow_cast(CASE WHEN v % 23 = 0 THEN v % 5 ELSE 0 END, 'Int16') AS "AdvEngineID",
  arrow_cast(v % 7 * v % 4, 'Int16') AS "SearchEngineID",
  arrow_cast(v % 9 - 1, 'Int16') AS "TraficSourceID",
  arrow_cast(v * 7919 % 1900, 'Int16') AS "ResolutionWidth",
  arrow_cast(v * 31 % 1900, 'Int16') AS "WindowClientWidth",
  arrow_cast(v * 17 % 1000, 'Int16') AS "WindowClientHeight",
  arrow_cast(v % 6, 'Int16') AS "MobilePhone",
  CASE WHEN v % 4 = 0 THEN 'model ' || arrow_cast(v % 40, 'Utf8') ELSE '' END AS "MobilePhoneModel",
  arrow_cast(CASE WHEN v % 2 = 0 THEN 62 ELSE v % 50 END, 'Int32') AS "CounterID",
  arrow_cast(v * 104729 % 4000 - 2000, 'Int32') AS "ClientIP",
  arrow_cast(v * v % 300, 'Int32') AS "RegionID",
  CASE WHEN v % 97 = 0 THEN 435090932899640449 ELSE v * 7907 % 3000 * 1000000007 END AS "UserID",
  1372636800 + v * 211 % 2678400 AS "EventTime",
  arrow_cast(15887 + v * 211 % 2678400 / 86400, 'UInt16') AS "EventDate",
  CASE WHEN v % 5 < 3 THEN '' ELSE 'phrase number ' || arrow_cast(v * 13 % 700, 'Utf8') END AS "SearchPhrase",
  CASE WHEN v % 19 = 0 THEN '' WHEN v % 8 = 0 THEN 'http://google.com/search?q=' || arrow_cast(v % 900, 'Utf8')
    ELSE 'http://www.example' || arrow_cast(v % 30, 'Utf8') || '.ru/path/' || arrow_cast(v % 1500, 'Utf8') END AS "URL",
  CASE WHEN v % 3 = 0 THEN '' ELSE 'https://www.site' || arrow_cast(v % 70, 'Utf8') || '.com/a/' || arrow_cast(v % 900, 'Utf8') END AS "Referer",
  CASE WHEN v % 10 = 0 THEN 'Google ' || arrow_cast(v % 200, 'Utf8') ELSE 'A title ' || arrow_cast(v % 600, 'Utf8') END AS "Title",
  CASE WHEN v % 3 = 1 THEN 3594120000172545465 ELSE v * 1000003 END AS "RefererHash",
  CASE WHEN v % 5 = 1 THEN 2868770270353813622 ELSE v % 2000 * 1000000000039 END AS "URLHash"
FROM generate_series(1, 20000) t(v)"#;

#[tokio::test(flavor = "multi_thread")]
async fn clickbench_from_parquet_matches_datafusion() {
    let directory = Directory::new("clickbench");
    let url = directory.file("hits/");
    SessionContext::new_with_config(config())
        .sql(HITS)
        .await
        .unwrap()
        .write_parquet(&url, DataFrameWriteOptions::new(), None)
        .await
        .unwrap();
    // Without LIMIT, whose rows depend on ties, and with a HAVING for this
    // table's size.
    let queries: Vec<String> = include_str!("../benchmarks/clickbench/queries.sql")
        .lines()
        .filter(|line| !line.starts_with("--"))
        .map(|line| {
            let line = line.split(" LIMIT ").next().unwrap();
            line.trim_end_matches(';').replace("> 100000", "> 100")
        })
        .collect();
    assert_eq!(queries.len(), 43);
    let view = r#"CREATE VIEW hits AS SELECT * EXCEPT ("EventDate"),
        CAST(CAST("EventDate" AS INTEGER) AS DATE) AS "EventDate" FROM files"#;
    compare(&[("files".into(), url)], &[view], &queries).await;
}
