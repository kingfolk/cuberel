//! Parquet tables through the column cache: the same rows as DataFusion's own
//! scan, reuse across queries, eviction, and files that change.
#![cfg(feature = "parquet")]
use cuberel::datafusion::{ColumnCache, enable_parquet, register_parquet};
use datafusion::{
    arrow::{
        array::{
            ArrayRef, BinaryArray, Date32Array, Int32Array, Int64Array, RecordBatch, StringArray,
        },
        util::pretty::pretty_format_batches,
    },
    parquet::{arrow::ArrowWriter, file::properties::WriterProperties},
    physical_plan::displayable,
    prelude::{ParquetReadOptions, SessionConfig, SessionContext},
};
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
};

/// A directory of its own, removed at the end.
struct Directory(PathBuf);

impl Directory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("cuberel-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn batch(start: i64, rows: i64) -> RecordBatch {
    let range = || start..start + rows;
    RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from_iter_values(range())) as ArrayRef,
        ),
        (
            "k",
            Arc::new(
                range()
                    .map(|i| (i % 7 != 0).then_some((i % 50) as i32))
                    .collect::<Int32Array>(),
            ),
        ),
        (
            "d",
            Arc::new(Date32Array::from_iter_values(
                range().map(|i| 9_000 + (i % 400) as i32),
            )),
        ),
        (
            "s",
            Arc::new(
                range()
                    .map(|i| (i % 11 != 0).then(|| format!("a longer value {}", i % 90)))
                    .collect::<StringArray>(),
            ),
        ),
    ])
    .unwrap()
}

fn write(path: &Path, batch: &RecordBatch, group_rows: usize) {
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(group_rows))
        .build();
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(properties)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
}

fn context() -> SessionContext {
    SessionContext::new_with_config(SessionConfig::new().with_target_partitions(4))
}

async fn query(ctx: &SessionContext, sql: &str) -> String {
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    pretty_format_batches(&batches).unwrap().to_string()
}

async fn plan(ctx: &SessionContext, sql: &str) -> String {
    let frame = ctx.sql(sql).await.unwrap();
    let plan = frame.create_physical_plan().await.unwrap();
    displayable(plan.as_ref()).indent(false).to_string()
}

const QUERIES: &[&str] = &[
    "SELECT COUNT(*) FROM t",
    "SELECT COUNT(*), COUNT(k), SUM(id), MIN(d), MAX(s) FROM t",
    "SELECT k, COUNT(*), SUM(id) FROM t GROUP BY k ORDER BY k",
    "SELECT * FROM t WHERE id BETWEEN 69990 AND 70010 ORDER BY id",
    "SELECT s, MIN(id) FROM t WHERE d > DATE '1994-12-01' GROUP BY s ORDER BY s LIMIT 5",
    "SELECT a.id, b.s FROM t a JOIN t b ON a.id = b.id WHERE a.k = 3 ORDER BY a.id LIMIT 7",
    "SELECT id FROM t ORDER BY id DESC LIMIT 3",
];

#[tokio::test]
async fn cached_and_direct_scans_match_datafusion() {
    let directory = Directory::new("scans");
    // Row groups above and below the decoded batch size, and an empty file.
    write(&directory.file("a.parquet"), &batch(0, 150_000), 100_000);
    write(&directory.file("b.parquet"), &batch(150_000, 5_000), 1_000);
    write(&directory.file("c.parquet"), &batch(0, 0), 1_000);
    let url = directory.0.to_str().unwrap();
    let oracle = context();
    oracle
        .register_parquet("t", url, ParquetReadOptions::default())
        .await
        .unwrap();
    for capacity in [1 << 30, 0] {
        let cache = ColumnCache::new(capacity);
        let ctx = context();
        register_parquet(&ctx, "t", url, &cache).await.unwrap();
        for sql in QUERIES {
            for _ in 0..2 {
                assert_eq!(query(&ctx, sql).await, query(&oracle, sql).await, "{sql}");
            }
        }
        let stats = cache.stats();
        assert!(stats.bytes <= capacity, "{stats:?}");
        if capacity == 0 {
            assert_eq!((stats.entries, stats.hits), (0, 0));
        } else {
            // Four columns of three files, decoded once.
            assert_eq!(stats.entries, 12, "{stats:?}");
            assert!(stats.hits > 0);
            let shown = plan(&ctx, "SELECT SUM(id) FROM t").await;
            assert!(shown.contains("DataSourceExec: partitions=4"), "{shown}");
            assert!(!shown.contains("file_type=parquet"), "{shown}");
        }
    }
}

#[tokio::test]
async fn columns_beyond_the_capacity_are_scanned_and_old_ones_evicted() {
    let directory = Directory::new("capacity");
    let path = directory.file("t.parquet");
    write(&path, &batch(0, 100_000), 50_000);
    let ctx = context();
    // Room for one 8-byte column of 100,000 rows, not for that and a date.
    let cache = ColumnCache::new(1_100_000);
    register_parquet(&ctx, "t", path.to_str().unwrap(), &cache)
        .await
        .unwrap();
    query(&ctx, "SELECT SUM(id) FROM t").await;
    assert_eq!(cache.stats().entries, 1);
    let both = plan(&ctx, "SELECT SUM(id), MIN(d) FROM t").await;
    assert!(both.contains("file_type=parquet"), "{both}");
    query(&ctx, "SELECT MIN(d) FROM t").await;
    let stats = cache.stats();
    assert_eq!((stats.entries, stats.evictions), (1, 1), "{stats:?}");
    assert!(stats.bytes <= stats.capacity_bytes);
    cache.clear();
    assert_eq!((cache.stats().entries, cache.stats().bytes), (0, 0));
}

#[tokio::test]
async fn columns_of_small_row_groups_take_no_more_than_their_rows() {
    let directory = Directory::new("small-groups");
    let path = directory.file("t.parquet");
    write(&path, &batch(0, 20_000), 100);
    let ctx = context();
    let cache = ColumnCache::new(100 << 20);
    register_parquet(&ctx, "t", path.to_str().unwrap(), &cache)
        .await
        .unwrap();
    query(&ctx, "SELECT SUM(id) FROM t").await;
    let stats = cache.stats();
    assert_eq!(stats.entries, 1);
    assert!((160_000..320_000).contains(&stats.bytes), "{stats:?}");
}

#[tokio::test]
async fn small_row_groups_can_be_joined_into_larger_batches() {
    let dir = Directory::new("joined-groups");
    write(&dir.file("a.parquet"), &batch(0, 10_500), 1_000);
    write(&dir.file("b.parquet"), &batch(10_500, 700), 1_000);
    let cache = ColumnCache::new(1 << 30).with_array_rows(4_000);
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(1 << 20);
    let ctx = SessionContext::new_with_config(config);
    let url = dir.0.to_str().unwrap();
    register_parquet(&ctx, "t", url, &cache).await.unwrap();
    // The second query adds a column to those that are cached.
    for sql in ["SELECT id, s FROM t", "SELECT id, k, d, s FROM t"] {
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let rows: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
        assert_eq!(rows, [4_000, 4_000, 2_500, 700]);
        let ids = batches.iter().flat_map(|b| {
            let ids = b.column(0).as_any().downcast_ref::<Int64Array>();
            ids.unwrap().values().to_vec()
        });
        assert!(ids.eq(0..11_200));
    }
    let direct = SessionContext::new();
    let files = ParquetReadOptions::default();
    direct.register_parquet("t", url, files).await.unwrap();
    let sql = "SELECT s, count(*), count(k), min(d), sum(id) FROM t GROUP BY s ORDER BY s";
    assert_eq!(query(&ctx, sql).await, query(&direct, sql).await);
}

#[tokio::test]
async fn new_and_replaced_files_are_seen() {
    for capacity in [1 << 30, 0] {
        let directory = Directory::new(&format!("replace-{capacity}"));
        write(&directory.file("a.parquet"), &batch(0, 1_000), 500);
        let cache = ColumnCache::new(capacity);
        let ctx = context();
        register_parquet(&ctx, "t", directory.0.to_str().unwrap(), &cache)
            .await
            .unwrap();
        let sum = "SELECT COUNT(id) AS n, SUM(id) AS s FROM t";
        let held = ctx.sql(sum).await.unwrap().create_physical_plan().await;
        let first = query(&ctx, sum).await;
        assert!(first.contains("| 1000 | 499500 |"), "{first}");

        write(&directory.file("b.parquet"), &batch(1_000, 10), 500);
        let added = query(&ctx, sum).await;
        assert!(added.contains("| 1010 |"), "{added}");

        write(&directory.file("a.parquet"), &batch(5_000, 400), 500);
        let replaced = query(&ctx, sum).await;
        assert!(replaced.contains("| 410 |"), "{replaced}");

        std::fs::remove_file(directory.file("b.parquet")).unwrap();
        let removed = query(&ctx, sum).await;
        assert!(removed.contains("| 400 | 2079800 |"), "{removed}");
        if capacity > 0 {
            // A plan keeps the version it was built with.
            let batches = datafusion::physical_plan::collect(held.unwrap(), ctx.task_ctx())
                .await
                .unwrap();
            assert_eq!(pretty_format_batches(&batches).unwrap().to_string(), first);
        }
    }
}

#[tokio::test]
async fn files_with_other_columns_and_types_follow_the_table() {
    let directory = Directory::new("schemas");
    let full = batch(0, 2_000);
    write(&directory.file("a.parquet"), &full, 700);
    // Neither `k` nor `s`.
    let narrow = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from_iter_values(0..300)) as ArrayRef,
        ),
        ("d", full.column(2).slice(0, 300)),
    ])
    .unwrap();
    write(&directory.file("b.parquet"), &narrow, 700);
    let url = directory.0.to_str().unwrap();
    let (oracle, ctx) = (context(), context());
    oracle
        .register_parquet("t", url, ParquetReadOptions::default())
        .await
        .unwrap();
    let cache = ColumnCache::new(1 << 30);
    register_parquet(&ctx, "t", url, &cache).await.unwrap();
    for sql in [
        "SELECT COUNT(*), COUNT(k), COUNT(s), SUM(id) FROM t",
        "SELECT s, k, COUNT(*) FROM t GROUP BY s, k ORDER BY s, k",
    ] {
        assert_eq!(query(&ctx, sql).await, query(&oracle, sql).await, "{sql}");
    }
    assert!(cache.stats().entries > 0);
}

#[tokio::test]
async fn sql_reads_files_through_the_cache() {
    let directory = Directory::new("sql");
    write(&directory.file("a.parquet"), &batch(0, 3_000), 1_000);
    write(&directory.file("b.parquet"), &batch(3_000, 1_000), 1_000);
    let url = directory.0.to_str().unwrap();
    let cache = ColumnCache::new(1 << 30);
    let ctx = enable_parquet(context(), &cache);
    let sum = |from: &str| format!("SELECT COUNT(id) AS n, SUM(id) AS s FROM {from}");
    let expected = query(&ctx, &sum(&format!("'{url}/a.parquet'"))).await;
    assert!(expected.contains("| 3000 | 4498500 |"), "{expected}");
    assert_eq!(cache.stats().entries, 1);
    let both = query(&ctx, &sum(&format!("'{url}/*.parquet'"))).await;
    assert!(both.contains("| 4000 | 7998000 |"), "{both}");
    assert_eq!(cache.stats().entries, 2);

    query(
        &ctx,
        &format!("CREATE EXTERNAL TABLE t STORED AS PARQUET LOCATION '{url}'"),
    )
    .await;
    let hits = cache.stats().hits;
    assert_eq!(query(&ctx, &sum("t")).await, both);
    assert!(cache.stats().hits >= hits + 2);
    query(
        &ctx,
        &format!("CREATE TABLE m AS SELECT * FROM '{url}/a.parquet'"),
    )
    .await;
    assert_eq!(query(&ctx, &sum("m")).await, expected);

    // Where a row comes from is only known to a scan of the files.
    let source = query(
        &ctx,
        "SELECT MAX(file_row_index()) AS i, MAX(id) AS m FROM t",
    )
    .await;
    assert!(source.contains("| 2999 | 3999 |"), "{source}");

    query(
        &ctx,
        &format!(
            "CREATE EXTERNAL TABLE d (a INT, b INT DEFAULT 7) STORED AS PARQUET LOCATION '{url}/d/'"
        ),
    )
    .await;
    query(&ctx, "INSERT INTO d (a) VALUES (1), (2)").await;
    let defaults = query(&ctx, "SELECT SUM(b) AS s FROM d").await;
    assert!(defaults.contains("| 14 |"), "{defaults}");

    // A declared order keeps DataFusion's own ordered scan.
    query(
        &ctx,
        &format!(
            "CREATE EXTERNAL TABLE o STORED AS PARQUET WITH ORDER (id) LOCATION '{url}/a.parquet'"
        ),
    )
    .await;
    let ordered = plan(&ctx, "SELECT id FROM o ORDER BY id").await;
    assert!(ordered.contains("file_type=parquet"), "{ordered}");
    assert!(!ordered.contains("SortExec"), "{ordered}");
    assert!(
        ctx.sql(&format!("SELECT * FROM '{url}/missing.parquet'"))
            .await
            .is_err()
    );
}

/// Bytes that a file does not call text, read as text.
#[tokio::test]
async fn bytes_read_as_text_are_checked() {
    let directory = Directory::new("not-text");
    let path = directory.file("t.parquet");
    let rows = 1_000;
    let text = |bad: bool| {
        let id = Arc::new(Int64Array::from_iter_values(0..rows)) as ArrayRef;
        let s: BinaryArray = (0..rows)
            .map(|i| match i {
                777 if bad => Some(b"a text that is not \xff\xfe UTF-8".to_vec()),
                i if i % 11 == 0 => None,
                i => Some(format!("ещё одно значение {i}").into_bytes()),
            })
            .collect();
        RecordBatch::try_from_iter([("id", id), ("s", Arc::new(s) as ArrayRef)]).unwrap()
    };
    let sql = [
        "SELECT MAX(s), COUNT(s), COUNT(DISTINCT s) FROM t",
        "SELECT id, s FROM t WHERE s LIKE '%77%' ORDER BY id",
        "SELECT id, s FROM t WHERE id > 990 ORDER BY id",
        "SELECT s FROM t LIMIT 1000",
    ];
    for capacity in [1 << 30, 0] {
        let cache = ColumnCache::new(capacity);
        let ctx = enable_parquet(context(), &cache);
        let set = "SET datafusion.execution.parquet.binary_as_string = true";
        ctx.sql(set).await.unwrap().collect().await.unwrap();
        let create = format!(
            "CREATE EXTERNAL TABLE t STORED AS PARQUET LOCATION '{}'",
            path.display()
        );
        write(&path, &text(false), 300);
        ctx.sql(&create).await.unwrap().collect().await.unwrap();
        for (sql, lines) in sql.into_iter().zip([5, 21, 13, 1004]) {
            assert_eq!(query(&ctx, sql).await.lines().count(), lines, "{sql}");
        }
        if capacity == 0 {
            // The other column still tells which row groups to read.
            let frame = ctx.sql(sql[2]).await.unwrap();
            let shown = frame.explain(true, true).unwrap().collect().await.unwrap();
            let shown = pretty_format_batches(&shown).unwrap().to_string();
            assert!(shown.contains("pruning_predicate=id_null_count"), "{shown}");
        }
        write(&path, &text(true), 300);
        for sql in [sql[0], sql[1], sql[3]] {
            let result = ctx.sql(sql).await.unwrap().collect().await;
            let error = result.expect_err(sql).to_string();
            assert!(error.contains("UTF-8"), "{sql}: {error}");
        }
    }
}
