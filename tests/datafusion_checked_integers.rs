//! Integer arithmetic and `sum` fail instead of wrapping. The expected values
//! come from 128-bit arithmetic here, not from DataFusion.
#![cfg(feature = "datafusion")]
#[path = "support/settings.rs"]
#[allow(dead_code)]
mod settings;

use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::{
        array::{Array, ArrayRef, AsArray, Int32Array, Int64Array, RecordBatch, UInt64Array},
        datatypes::{DataType, Field, Int64Type, Schema},
    },
    common::Result,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

fn with(options: AdapterOptions, partitions: usize) -> SessionContext {
    let builder = SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_target_partitions(partitions))
        .with_default_features();
    SessionContext::new_with_state(register(builder, options).build())
}

/// Every placement of the operators: DataFusion's own, the radix aggregate,
/// and the devices this build has.
fn sessions() -> Vec<(String, SessionContext)> {
    // Without a device there is nothing to add.
    #[allow(unused_mut)]
    let mut out = vec![
        ("one".into(), with(AdapterOptions::planning_only(), 1)),
        ("plain".into(), with(AdapterOptions::planning_only(), 4)),
        (
            "radix".into(),
            with(AdapterOptions::throughput_cpu().with_radix_aggregates(1), 4),
        ),
    ];
    #[cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple")))]
    for (name, executor) in settings::executors() {
        for &(setting, set) in settings::SETTINGS {
            if setting != "tight" {
                let options = set(AdapterOptions::throughput(executor.clone()));
                out.push((format!("{name} {setting}"), with(options, 4)));
            }
        }
    }
    out
}

fn table(ctx: &SessionContext, name: &str, columns: Vec<(&str, ArrayRef)>) {
    let fields: Vec<_> = columns
        .iter()
        .map(|(name, c)| Field::new(*name, c.data_type().clone(), true))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(
        schema.clone(),
        columns.into_iter().map(|(_, column)| column).collect(),
    )
    .unwrap();
    let rows = batch.num_rows();
    let half = rows / 2;
    let parts = vec![
        vec![batch.slice(0, half)],
        vec![batch.slice(half, rows - half)],
    ];
    let table = MemTable::try_new(schema, parts).unwrap();
    ctx.register_table(name, Arc::new(table)).unwrap();
}

async fn rows(ctx: &SessionContext, sql: &str) -> Result<Vec<RecordBatch>> {
    ctx.sql(sql).await?.collect().await
}

async fn fails(name: &str, ctx: &SessionContext, sql: &str) {
    let error = match rows(ctx, sql).await {
        Ok(rows) => panic!("{name}: {sql} returned {rows:?}"),
        Err(error) => error.to_string().to_lowercase(),
    };
    assert!(error.contains("overflow"), "{name}: {sql}: {error}");
}

async fn number(name: &str, ctx: &SessionContext, sql: &str) -> Option<i64> {
    let batches = rows(ctx, sql)
        .await
        .unwrap_or_else(|e| panic!("{name}: {sql}: {e}"));
    let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
    let column = batch.column(0).as_primitive::<Int64Type>();
    column.is_valid(0).then(|| column.value(0))
}

#[tokio::test(flavor = "multi_thread")]
async fn constants_that_overflow_fail() {
    for (name, ctx) in sessions() {
        for sql in [
            "SELECT 9223372036854775807 + 1",
            "SELECT -9223372036854775807 - 2",
            "SELECT 9223372036854775807 * 2",
            "SELECT -(-9223372036854775807 - 1)",
            "SELECT arrow_cast(200, 'UInt8') + arrow_cast(100, 'UInt8')",
            "SELECT arrow_cast(1, 'UInt64') - arrow_cast(2, 'UInt64')",
            "SELECT arrow_cast(2147483647, 'Int32') + arrow_cast(1, 'Int32')",
            // The constant only appears once projections are merged.
            "SELECT a + 1 FROM (SELECT 9223372036854775807 AS a)",
            // Or while the expression is simplified.
            "SELECT coalesce(9223372036854775807, column1) + 1 FROM (VALUES (1))",
            "SELECT (CASE WHEN true THEN 9223372036854775807 ELSE column1 END) + 1 \
             FROM (VALUES (1))",
            "SELECT * FROM (VALUES (9223372036854775807 + 1))",
            "SELECT 1 WHERE 9223372036854775807 + 1 > 0",
            "SELECT (SELECT max(column1) + 1 FROM (VALUES (9223372036854775807)))",
        ] {
            fails(&name, &ctx, sql).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn what_is_never_evaluated_does_not_fail() {
    for (name, ctx) in sessions() {
        for (sql, expected) in [
            (
                "SELECT CASE WHEN false THEN 9223372036854775807 + 1 ELSE 7 END",
                7,
            ),
            (
                "SELECT CASE WHEN column1 > 5 THEN column1 * 2 ELSE 0 END \
                 FROM (VALUES (6)) t(column1)",
                12,
            ),
            ("SELECT 9223372036854775806 + 1", i64::MAX),
            ("SELECT -9223372036854775807 - 1", i64::MIN),
            ("SELECT -(9223372036854775807)", -i64::MAX),
            ("SELECT (column1 + 0) * 1 - 0 FROM (VALUES (5))", 5),
        ] {
            assert_eq!(
                number(&name, &ctx, sql).await,
                Some(expected),
                "{name}: {sql}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn columns_that_overflow_fail() {
    for (name, ctx) in sessions() {
        table(
            &ctx,
            "t",
            vec![
                ("k", Arc::new(Int64Array::from(vec![1, 2, 3, 4]))),
                (
                    "a",
                    Arc::new(Int64Array::from(vec![1, i64::MAX, 3, i64::MIN])),
                ),
                (
                    "i",
                    Arc::new(Int32Array::from(vec![1, i32::MAX, 3, i32::MIN])),
                ),
                ("u", Arc::new(UInt64Array::from(vec![1, u64::MAX, 3, 0]))),
            ],
        );
        let one = "arrow_cast(1, 'Int32')";
        for expr in [
            "a + 1".to_string(),
            "1 + a".into(),
            "a - 1".into(),
            "a * 2".into(),
            "a + a".into(),
            "-a".into(),
            "a * a".into(),
            format!("i + {one}"),
            format!("i - {one}"),
            "i * i".into(),
            "i + i".into(),
            "-i".into(),
            "u * u".into(),
            "u - u - arrow_cast(1, 'UInt64')".into(),
        ] {
            fails(&name, &ctx, &format!("SELECT {expr} FROM t")).await;
            fails(&name, &ctx, &format!("SELECT k FROM t WHERE {expr} = 7")).await;
            fails(&name, &ctx, &format!("SELECT max({expr}) FROM t")).await;
            fails(
                &name,
                &ctx,
                &format!("SELECT k, max({expr}) FROM t GROUP BY k"),
            )
            .await;
            fails(&name, &ctx, &format!("SELECT k FROM t ORDER BY {expr}, k")).await;
            let window = format!("SELECT max({expr}) OVER (ORDER BY k) FROM t");
            fails(&name, &ctx, &window).await;
        }
        // Only the rows that a filter keeps are computed.
        for (sql, expected) in [
            ("SELECT max(a + 1) FROM t WHERE k = 3", 4),
            ("SELECT min(-a) FROM t WHERE k <> 4", -i64::MAX),
            ("SELECT max(a) - 1 FROM t", i64::MAX - 1),
        ] {
            assert_eq!(
                number(&name, &ctx, sql).await,
                Some(expected),
                "{name}: {sql}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn null_rows_do_not_overflow() {
    // The value below a NULL is not part of the data.
    let hidden = |values: Vec<i64>, valid: Vec<bool>| -> ArrayRef {
        Arc::new(Int64Array::new(values.into(), Some(valid.into())))
    };
    for (name, ctx) in sessions() {
        table(
            &ctx,
            "t",
            vec![
                (
                    "a",
                    hidden(vec![i64::MAX, 2, i64::MIN], vec![false, true, false]),
                ),
                (
                    "b",
                    hidden(vec![i64::MAX, 3, i64::MAX], vec![true, true, true]),
                ),
            ],
        );
        for (sql, expected) in [
            ("SELECT max(a + b) FROM t", 5),
            ("SELECT max(a * b) FROM t", 6),
            ("SELECT max(a - b) FROM t", -1),
            ("SELECT max(-a) FROM t", -2),
            ("SELECT sum(a) FROM t", 2),
        ] {
            assert_eq!(
                number(&name, &ctx, sql).await,
                Some(expected),
                "{name}: {sql}"
            );
        }
    }
}

/// Sums of values near the limits, checked against 128-bit sums.
#[tokio::test(flavor = "multi_thread")]
async fn sums_are_exact_or_fail() {
    let mut seed = 7u64;
    let mut random = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed >> 16
    };
    let n = 20_000;
    let keys: Vec<i64> = (0..n).map(|_| (random() % 97) as i64).collect();
    // Group 0 ends far outside, group 1 leaves the range on the way and
    // returns, the others stay small.
    let values: Vec<Option<i64>> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| match k {
            0 => Some(i64::MAX - (i as i64)),
            1 if i % 2 == 0 => Some(i64::MAX - 5),
            1 => Some(-i64::MAX),
            _ if random() % 5 == 0 => None,
            _ => Some((random() % 2_000_001) as i64 - 1_000_000),
        })
        .collect();
    let exact = |keep: &dyn Fn(i64) -> bool| -> Option<i128> {
        let mut rows = (keys.iter().zip(&values))
            .filter(|(k, _)| keep(**k))
            .filter_map(|(_, v)| *v)
            .peekable();
        rows.peek()?;
        Some(rows.map(i128::from).sum())
    };
    let expected: Vec<Option<i128>> = (0..97).map(|g| exact(&|k| k == g)).collect();
    assert!(i64::try_from(expected[0].unwrap()).is_err());
    let fits = |g: usize| expected[g].is_none_or(|v| i64::try_from(v).is_ok());
    for (name, ctx) in sessions() {
        table(
            &ctx,
            "t",
            vec![
                ("k", Arc::new(Int64Array::from(keys.clone()))),
                ("v", Arc::new(Int64Array::from(values.clone()))),
            ],
        );
        fails(&name, &ctx, "SELECT sum(v) FROM t WHERE k = 0").await;
        fails(&name, &ctx, "SELECT k, sum(v) FROM t GROUP BY k").await;
        fails(&name, &ctx, "SELECT sum(v) OVER () FROM t WHERE k = 0").await;
        fails(&name, &ctx, "SELECT sum(DISTINCT v) FROM t WHERE k = 0").await;
        for g in 1..97 {
            if !fits(g) {
                fails(&name, &ctx, &format!("SELECT sum(v) FROM t WHERE k = {g}")).await;
            }
        }
        let good: Vec<String> = (1..97)
            .filter(|&g| fits(g))
            .map(|g| g.to_string())
            .collect();
        assert!(good.len() >= 95);
        let sql = format!(
            "SELECT k, sum(v), sum(v) FILTER (WHERE v > 0 AND k > 1) FROM t \
             WHERE k IN ({}) GROUP BY k ORDER BY k",
            good.join(", ")
        );
        let batches = rows(&ctx, &sql)
            .await
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut seen = 0;
        for batch in &batches {
            let k = batch.column(0).as_primitive::<Int64Type>();
            let sums = batch.column(1).as_primitive::<Int64Type>();
            for row in 0..batch.num_rows() {
                let sum = sums.is_valid(row).then(|| i128::from(sums.value(row)));
                assert_eq!(
                    sum,
                    expected[k.value(row) as usize],
                    "{name}: {}",
                    k.value(row)
                );
                seen += 1;
            }
        }
        assert_eq!(seen, good.len(), "{name}");
        // A window that leaves the range and returns.
        let sql = "SELECT max(s) FROM (SELECT sum(v) OVER (ORDER BY v ROWS BETWEEN 1 PRECEDING \
                   AND CURRENT ROW) AS s FROM t WHERE k > 1)";
        assert!(number(&name, &ctx, sql).await.is_some());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_sum_does_not_depend_on_the_order() {
    for (name, ctx) in sessions() {
        table(
            &ctx,
            "t",
            vec![
                ("k", Arc::new(Int64Array::from(vec![1; 6]))),
                (
                    "v",
                    Arc::new(Int64Array::from(vec![
                        i64::MAX,
                        1,
                        i64::MAX,
                        5,
                        -i64::MAX,
                        -i64::MAX,
                    ])),
                ),
                (
                    "u",
                    Arc::new(UInt64Array::from(vec![u64::MAX, 0, 0, 0, 0, 0])),
                ),
            ],
        );
        for sql in [
            "SELECT sum(v) FROM t",
            "SELECT sum(v) FROM t GROUP BY k",
            "SELECT sum(v) OVER () FROM t",
        ] {
            assert_eq!(number(&name, &ctx, sql).await, Some(6), "{name}: {sql}");
        }
        assert!(
            rows(&ctx, "SELECT sum(u), sum(u) OVER () FROM t GROUP BY u")
                .await
                .is_ok()
        );
        fails(
            &name,
            &ctx,
            "SELECT sum(u + arrow_cast(1, 'UInt64')) FROM t",
        )
        .await;
        fails(
            &name,
            &ctx,
            "SELECT sum(w) FROM (SELECT u AS w FROM t UNION ALL SELECT u FROM t)",
        )
        .await;
    }
}

#[tokio::test]
async fn columns_keep_their_names_and_plans_their_types() {
    let ctx = with(AdapterOptions::planning_only(), 4);
    let plain = SessionContext::new();
    for ctx in [&ctx, &plain] {
        table(
            ctx,
            "t",
            vec![("a", Arc::new(Int64Array::from(vec![1, 2])))],
        );
    }
    for sql in [
        "SELECT a + 1, -a, a * 2 - 1, sum(a), sum(a + 1), 1 + 2 FROM t GROUP BY a",
        "SELECT sum(a) OVER (ORDER BY a + 1), sum(a * 2) + 1 FROM t GROUP BY a",
        "SELECT sum(DISTINCT a), count(a + 1) FROM t",
        "SELECT array_agg(a ORDER BY a + 1), first_value(a ORDER BY -a) FROM t",
        "SELECT max(a) FILTER (WHERE a * 2 > 1) FROM t GROUP BY ROLLUP (a, a + 1)",
        "SELECT rank() OVER (PARTITION BY a * 2 ORDER BY -a) FROM t",
    ] {
        let mut names = vec![];
        for ctx in [&ctx, &plain] {
            let batches = rows(ctx, sql).await.unwrap();
            let schema = batches[0].schema();
            let fields: Vec<(String, DataType, bool)> = (schema.fields().iter())
                .map(|f| (f.name().clone(), f.data_type().clone(), f.is_nullable()))
                .collect();
            names.push(fields);
        }
        assert_eq!(names[0], names[1], "{sql}");
    }
}

#[tokio::test]
async fn datafusions_own_arithmetic_can_be_kept() {
    let ctx = with(
        AdapterOptions::planning_only().with_checked_integers(false),
        2,
    );
    let sql = "SELECT 9223372036854775807 + 1";
    assert_eq!(number("off", &ctx, sql).await, Some(i64::MIN));
}
