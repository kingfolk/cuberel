//! The radix CPU aggregate: same rows as DataFusion's two-phase aggregate it
//! replaces, over key and argument types, NULLs, few and many groups, wide
//! values, joins on its hash partitioning, errors, memory limits and repeated
//! executions.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{
    ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int8Array, Int16Array,
    Int32Array, Int64Array, LargeStringArray, RecordBatch, StringArray, StringViewArray,
    TimestampMicrosecondArray,
};
use arrow_schema::{Field, Schema};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, SharedResources, register},
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    datasource::MemTable,
    execution::{runtime_env::RuntimeEnvBuilder, session_state::SessionStateBuilder},
    physical_plan::{ExecutionPlan, collect, displayable, execute_stream},
    prelude::{SessionConfig, SessionContext},
};
use futures::StreamExt;
use std::sync::Arc;

const ROWS: i64 = 200_000;

/// `g`: keys with few (`a`), many random (`b`), clustered (`c`, Int32), NULL
/// holding (`n`) and date (`t`) values; arguments with and without NULLs.
fn table(partitions: usize) -> MemTable {
    let random =
        |i: i64| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64) >> 20).rem_euclid(1 << 40);
    let decimals = |values: Vec<Option<i128>>, precision| -> ArrayRef {
        Arc::new(
            Decimal128Array::from(values)
                .with_precision_and_scale(precision, 2)
                .unwrap(),
        )
    };
    let all = 0..ROWS;
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "a",
            Arc::new(Int64Array::from_iter_values(all.clone().map(|i| i % 7 - 3))),
        ),
        (
            "b",
            Arc::new(Int64Array::from_iter_values(
                all.clone().map(|i| random(i) % 60_000),
            )),
        ),
        (
            "c",
            Arc::new(Int32Array::from_iter_values(
                all.clone().map(|i| (i / 4) as i32 - 99),
            )),
        ),
        (
            "n",
            Arc::new(Int64Array::from_iter(
                all.clone()
                    .map(|i| (i % 5 != 0).then_some(random(i) % 30_000)),
            )),
        ),
        (
            "t",
            Arc::new(Date32Array::from_iter_values(
                all.clone().map(|i| (random(i) % 9000) as i32),
            )),
        ),
        (
            "v",
            Arc::new(Int64Array::from_iter_values(
                all.clone().map(|i| random(i) - (1 << 39)),
            )),
        ),
        // i64::MAX wraps.
        (
            "w",
            Arc::new(Int64Array::from_iter_values(
                all.clone().map(|i| i64::MAX - i),
            )),
        ),
        (
            "p",
            decimals(
                all.clone()
                    .map(|i| Some(i128::from(random(i) % 5000)))
                    .collect(),
                15,
            ),
        ),
        // Near the largest 18 digits: partial sums run out of i64 at once.
        (
            "q",
            decimals(
                all.clone()
                    .map(|i| Some(999_999_999_999_999_999 - i128::from(i)))
                    .collect(),
                18,
            ),
        ),
        // Values under its NULLs that fit neither the precision nor a word.
        (
            "u",
            Arc::new(
                Decimal128Array::new(
                    all.clone()
                        .map(|i| if i % 3 == 0 { i128::MAX } else { i128::from(i) })
                        .collect::<Vec<_>>()
                        .into(),
                    Some(all.clone().map(|i| i % 3 != 0).collect::<Vec<_>>().into()),
                )
                .with_data_type(arrow_schema::DataType::Decimal128(15, 2)),
            ),
        ),
        (
            "m",
            decimals(
                all.clone()
                    .map(|i| (random(i) % 3 == 0).then_some(i128::from(i) - 77))
                    .collect(),
                12,
            ),
        ),
        (
            "s",
            Arc::new(StringArray::from_iter_values(
                all.clone().map(|i| format!("s{}", i % 11)),
            )),
        ),
        // Long strings that share their length and first bytes, short ones,
        // empty ones and NULLs.
        (
            "l",
            Arc::new(StringViewArray::from_iter(all.clone().map(|i| {
                let k = random(i) % 20_000;
                match k % 7 {
                    0 => None,
                    1 => Some(format!("{}", k % 900)),
                    2 if k % 5 == 0 => Some(String::new()),
                    _ => Some(format!("a long common prefix {k:08}")),
                }
            }))),
        ),
        (
            "o",
            Arc::new(StringArray::from_iter(all.clone().map(|i| {
                (i % 13 != 0).then(|| format!("{}é", "x".repeat((i % 40) as usize)))
            }))),
        ),
        (
            "k",
            Arc::new(LargeStringArray::from_iter_values(
                all.clone().map(|i| format!("{:013}", i / 3)),
            )),
        ),
        (
            "i",
            Arc::new(Int16Array::from_iter(
                all.clone()
                    .map(|i| (i % 17 != 0).then_some((random(i) % 60) as i16 - 30)),
            )),
        ),
        (
            "y",
            Arc::new(Int8Array::from_iter_values(
                all.clone().map(|i| (i % 5 - 2) as i8),
            )),
        ),
        (
            "e",
            Arc::new(BooleanArray::from_iter(
                all.clone().map(|i| (i % 3 != 0).then_some(i % 2 == 0)),
            )),
        ),
        (
            "h",
            Arc::new(TimestampMicrosecondArray::from_iter(
                all.clone().map(|i| (i % 19 != 0).then_some(random(i) % 99)),
            )),
        ),
        (
            "f",
            Arc::new(Float64Array::from_iter_values(
                all.clone().map(|i| (i % 9) as f64),
            )),
        ),
        // Far from zero but close together, and some that are not finite.
        (
            "d",
            Arc::new(Float64Array::from_iter(all.clone().map(|i| {
                let value = 1e6 + (random(i) % 1000) as f64 / 7.0;
                (random(i) % 3 != 0).then_some(match i % 30_011 {
                    1 => f64::NAN,
                    2 => f64::INFINITY,
                    3 => f64::NEG_INFINITY,
                    _ => value,
                })
            }))),
        ),
    ];
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, a)| Field::new(*n, a.data_type().clone(), a.null_count() > 0))
            .collect::<Vec<_>>(),
    ));
    let batch = RecordBatch::try_new(
        schema.clone(),
        columns.into_iter().map(|(_, a)| a).collect(),
    )
    .unwrap();
    let mut parts = vec![vec![]; partitions];
    for (i, at) in (0..batch.num_rows()).step_by(7000).enumerate() {
        parts[i % partitions].push(batch.slice(at, 7000.min(batch.num_rows() - at)));
    }
    MemTable::try_new(schema, parts).unwrap()
}

fn context(radix: Option<&Executor>, partitions: usize, memory: Option<usize>) -> SessionContext {
    context_with(radix, partitions, memory, |options| options)
}

fn context_with(
    radix: Option<&Executor>,
    partitions: usize,
    memory: Option<usize>,
    change: fn(AdapterOptions) -> AdapterOptions,
) -> SessionContext {
    let mut config = SessionConfig::new().with_target_partitions(partitions);
    // Both join sides repartitioned: the aggregate's partitioning is used.
    let optimizer = &mut config.options_mut().optimizer;
    optimizer.hash_join_single_partition_threshold = 0;
    optimizer.hash_join_single_partition_threshold_rows = 0;
    let mut runtime = RuntimeEnvBuilder::new();
    if let Some(bytes) = memory {
        runtime = runtime.with_memory_limit(bytes, 1.0);
    }
    let mut builder = SessionStateBuilder::new_with_default_features()
        .with_config(config)
        .with_runtime_env(runtime.build_arc().unwrap());
    if let Some(executor) = radix {
        let options =
            AdapterOptions::throughput_with_resources(executor.clone(), SharedResources::default())
                .with_group_aggregate_placement(Placement::Cpu)
                .with_join_placement(Placement::Cpu)
                .with_min_device_rows(u64::MAX)
                .with_cost_model(None)
                .with_collected_builds(0)
                // It would take the ones with few groups.
                .with_fused_aggregates(0)
                .with_radix_aggregates(1);
        builder = register(builder, change(options));
    }
    let ctx = SessionContext::new_with_state(builder.build());
    ctx.register_table("g", Arc::new(table(partitions)))
        .unwrap();
    ctx
}

async fn plan(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let frame = ctx.sql(sql).await.unwrap();
    frame.create_physical_plan().await.unwrap()
}

fn sorted(batches: &[RecordBatch]) -> Vec<String> {
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = vec![];
    for batch in batches {
        let columns: Vec<_> = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap())
            .collect();
        for row in 0..batch.num_rows() {
            let values: Vec<_> = columns.iter().map(|c| c.value(row).to_string()).collect();
            rows.push(values.join("|"));
        }
    }
    rows.sort();
    rows
}

fn radix(plan: &Arc<dyn ExecutionPlan>) -> usize {
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    shown.matches("RadixAggregateExec").count()
}

fn executor() -> Executor {
    #[cfg(feature = "cpu")]
    let device = cubecl::Device::cpu().unwrap();
    #[cfg(not(feature = "cpu"))]
    let device = cubecl::Device::metal(Default::default()).unwrap();
    Executor::new(device.client()).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_rows_as_datafusion() {
    let executor = executor();
    for partitions in [2, 3, 8] {
        let cpu = context(None, partitions, None);
        let checked = context(Some(&executor), partitions, None);
        // As DataFusion, whose sums of `w` wrap.
        let ctx = context_with(Some(&executor), partitions, None, |options| {
            options.with_checked_integers(false)
        });
        for (sql, replaced) in [
            ("SELECT b, sum(p), count(*) FROM g GROUP BY b", 1),
            (
                "SELECT a, sum(v), sum(p), min(v), max(q), count(m) FROM g GROUP BY a",
                1,
            ),
            ("SELECT c, sum(p), min(t), max(c) FROM g GROUP BY c", 1),
            ("SELECT c, sum(p) FROM g GROUP BY c HAVING sum(p) > 120", 1),
            (
                "SELECT n, sum(m), min(m), max(m), count(m), count(*) FROM g GROUP BY n",
                1,
            ),
            ("SELECT t, count(*), sum(w) FROM g GROUP BY t", 1),
            ("SELECT a, sum(q), sum(m) FROM g GROUP BY a", 1),
            ("SELECT b, sum(q) FROM g GROUP BY b", 1),
            ("SELECT b, sum(u), max(u) FROM g GROUP BY b", 1),
            ("SELECT b % 100 AS k, max(p * 2) FROM g GROUP BY b % 100", 0),
            ("SELECT b % 100 AS k, sum(v + 1) FROM g GROUP BY b % 100", 1),
            ("SELECT b, sum(p) FROM g WHERE a > 100 GROUP BY b", 1),
            (
                "SELECT x.b, x.s, y.r FROM (SELECT b, sum(p) AS s FROM g GROUP BY b) x \
                 JOIN (SELECT n, count(*) AS r FROM g GROUP BY n) y ON x.b = y.n",
                2,
            ),
            // More than one column, strings, and no aggregate at all.
            ("SELECT s, sum(p) FROM g GROUP BY s", 1),
            ("SELECT a, b, sum(p) FROM g GROUP BY a, b", 1),
            ("SELECT n, m, c, count(*) FROM g GROUP BY n, m, c", 1),
            ("SELECT n, e, i, min(i), max(y) FROM g GROUP BY n, e, i", 1),
            ("SELECT DISTINCT n, i, y, t FROM g", 1),
            ("SELECT o, count(*) FROM g GROUP BY o", 1),
            ("SELECT l, count(*), sum(v) FROM g GROUP BY l", 1),
            ("SELECT k, count(*) FROM g GROUP BY k", 1),
            ("SELECT DISTINCT l, o, k FROM g", 1),
            (
                "SELECT l, n, i, e, o, count(m) FROM g GROUP BY l, n, i, e, o",
                1,
            ),
            ("SELECT h, b, count(*) FROM g GROUP BY h, b", 1),
            (
                "SELECT a, count(DISTINCT l), count(DISTINCT n) FROM g GROUP BY a",
                0,
            ),
            ("SELECT e, count(DISTINCT l) FROM g GROUP BY e", 2),
            // Keys that follow from others.
            (
                "SELECT c - 1, c, c * 2, sum(p) FROM g GROUP BY c - 1, c, c * 2",
                1,
            ),
            (
                "SELECT n + a, n, 7 - n, a, count(*) FROM g GROUP BY n + a, n, 7 - n, a",
                1,
            ),
            ("SELECT n + 1, i, count(*) FROM g GROUP BY n + 1, i", 1),
            (
                "SELECT n, n + 1, l, count(*) FROM g GROUP BY n, n + 1, l",
                1,
            ),
            ("SELECT count(DISTINCT o) FROM g", 1),
            (
                "SELECT l, avg(i), avg(c), sum(i), count(i) FROM g GROUP BY l",
                1,
            ),
            (
                "SELECT x.l, x.r, y.r FROM (SELECT l, count(*) AS r FROM g GROUP BY l) x \
                 JOIN (SELECT l, count(i) AS r FROM g GROUP BY l) y ON x.l = y.l",
                2,
            ),
            // Means that are exact: of integers, decimals and whole doubles.
            ("SELECT b, avg(v), avg(f), sum(f) FROM g GROUP BY b", 1),
            (
                "SELECT n, avg(p), avg(m), avg(q), sum(m), count(m), count(*) FROM g GROUP BY n",
                1,
            ),
            ("SELECT a, avg(q), avg(u), avg(u * 2) FROM g GROUP BY a", 0),
            ("SELECT a, avg(q), avg(u), avg(-m) FROM g GROUP BY a", 1),
            // The least and greatest strings.
            ("SELECT b, min(s), max(s) FROM g GROUP BY b", 1),
            (
                "SELECT b, min(l), max(l), count(l), min(o), max(o), min(k), max(k) \
                 FROM g GROUP BY b",
                1,
            ),
            ("SELECT a, max(l), min(o), sum(v) FROM g GROUP BY a", 1),
            (
                "SELECT l, o, max(o), min(l), max(k) FROM g GROUP BY l, o",
                1,
            ),
            (
                "SELECT n, max(l || 'é'), min(k) FROM g WHERE m IS NULL GROUP BY n",
                1,
            ),
            (
                "SELECT x.b, x.s, y.r FROM (SELECT b, max(l) AS s FROM g GROUP BY b) x \
                 JOIN (SELECT n, min(o) AS r FROM g GROUP BY n) y ON x.b = y.n",
                2,
            ),
            // Not supported: kept.
            ("SELECT f, sum(p) FROM g GROUP BY f", 0),
            ("SELECT l, o, k, s, count(*) FROM g GROUP BY l, o, k, s", 0),
            ("SELECT b, avg(DISTINCT p) FROM g GROUP BY b", 2),
            ("SELECT b, avg(DISTINCT f) FROM g GROUP BY b", 1),
            ("SELECT b, sum(p) FILTER (WHERE a > 0) FROM g GROUP BY b", 0),
            ("SELECT b, min(e) FROM g GROUP BY b", 0),
            ("SELECT b, max(l) FILTER (WHERE a > 0) FROM g GROUP BY b", 0),
        ] {
            let expected = sorted(
                &collect(plan(&cpu, sql).await, cpu.task_ctx())
                    .await
                    .unwrap(),
            );
            let sum = plan(&checked, sql).await;
            assert_eq!(radix(&sum), replaced, "{partitions} {sql}");
            match collect(sum, checked.task_ctx()).await {
                Ok(got) => assert_eq!(sorted(&got), expected, "{partitions} {sql}"),
                Err(error) => {
                    assert!(sql.contains("sum(w)"), "{partitions} {sql}: {error}");
                    let error = error.to_string();
                    assert!(error.contains("out of range for Int64"), "{error}");
                }
            }
            let plan = plan(&ctx, sql).await;
            assert_eq!(radix(&plan), replaced, "{partitions} {sql}");
            // A plan runs again, for the same task and for a new one, as far
            // as DataFusion's own operators allow it.
            let shown = displayable(plan.as_ref()).indent(true).to_string();
            let runs = if shown.contains("RepartitionExec") {
                1
            } else {
                3
            };
            let task = ctx.task_ctx();
            for task in [task.clone(), task, ctx.task_ctx()].into_iter().take(runs) {
                let got = collect(plan.clone(), task).await.unwrap();
                assert_eq!(sorted(&got), expected, "{partitions} {sql}");
            }
        }
    }
}

/// Sums of doubles depend on their order, so the last digits may differ.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn doubles_as_datafusion() {
    let executor = executor();
    for partitions in [2, 8] {
        let cpu = context(None, partitions, None);
        let ctx = context(Some(&executor), partitions, None);
        // Groups with few rows and with many, and with only NULLs.
        for keys in ["b", "a", "n", "c", "b, i", "l"] {
            for of in ["d", "CAST(m AS DOUBLE)", "f"] {
                let sql = format!(
                    "SELECT {keys}, count(*), count({of}), sum({of}), avg({of}), stddev({of}), \
                     stddev_pop({of}), var_samp({of}), var_pop({of}), sum(p) FROM g GROUP BY {keys}"
                );
                let expected = collect(plan(&cpu, &sql).await, cpu.task_ctx()).await;
                let expected = sorted(&expected.unwrap());
                let plan = plan(&ctx, &sql).await;
                assert_eq!(radix(&plan), 1, "{sql}");
                let got = sorted(&collect(plan, ctx.task_ctx()).await.unwrap());
                assert_eq!(got.len(), expected.len(), "{sql}");
                for (got, expected) in got.iter().zip(&expected) {
                    let cells = got.split('|').zip(expected.split('|'));
                    let same = |(got, expected): (&str, &str)| {
                        got == expected
                            || matches!(
                                (got.parse::<f64>(), expected.parse::<f64>()),
                                (Ok(a), Ok(b)) if (a - b).abs() <= 1e-6 * b.abs().max(1.0)
                            )
                    };
                    assert!(
                        cells.into_iter().all(same),
                        "{partitions} {sql}\n{got}\n{expected}"
                    );
                }
            }
        }
    }
}

/// Two equal aggregates run once, also when only an estimate, and no bound, of
/// their groups says that they fit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn equal_aggregates_are_shared() {
    let executor = executor();
    let cpu = context(None, 4, None);
    // About 14,000 groups of 25 bytes fit, and one for each row of the table
    // would not.
    let ctx = context_with(Some(&executor), 4, None, |options| {
        options.with_shared_subplans(8 * ROWS as u64)
    });
    let sql = "WITH t AS (SELECT b, avg(p) AS x, stddev(p) AS y FROM g WHERE a = 2 AND v > 40 \
               GROUP BY b) \
               SELECT s.b, s.x + t.x, round(s.y + t.y, 6) FROM t s JOIN t ON s.b = t.b + 1";
    let expected = collect(plan(&cpu, sql).await, cpu.task_ctx()).await;
    let plan = plan(&ctx, sql).await;
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    let shared = shown.matches("SharedSubplanExec").count();
    assert_eq!((radix(&plan), shared), (2, 2), "{shown}");
    let got = collect(plan, ctx.task_ctx()).await;
    assert_eq!(sorted(&got.unwrap()), sorted(&expected.unwrap()));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn partitions_follow_datafusions_hash() {
    let executor = executor();
    for sql in [
        "SELECT n, count(*) FROM g GROUP BY n",
        "SELECT n, i, e, count(*) FROM g GROUP BY n, i, e",
        "SELECT l, n, count(*) FROM g GROUP BY l, n",
        "SELECT o, count(*) FROM g GROUP BY o",
    ] {
        same_partitions(&executor, sql).await;
    }
}

async fn same_partitions(executor: &Executor, sql: &str) {
    let cpu = context(None, 3, None);
    let ctx = context(Some(executor), 3, None);
    let (expected, got) = (plan(&cpu, sql).await, plan(&ctx, sql).await);
    assert_eq!(radix(&got), 1);
    let (a, b) = (cpu.task_ctx(), ctx.task_ctx());
    let run = async |plan: &Arc<dyn ExecutionPlan>, task: &Arc<_>| {
        let mut partitions = vec![];
        for stream in
            datafusion::physical_plan::execute_stream_partitioned(plan.clone(), Arc::clone(task))
                .unwrap()
        {
            let batches: Vec<_> = stream.map(Result::unwrap).collect().await;
            partitions.push(sorted(&batches));
        }
        partitions
    };
    assert_eq!(run(&got, &b).await, run(&expected, &a).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_memory_limit_runs_the_datafusion_aggregate() {
    let executor = executor();
    let sql = "SELECT b, sum(p) FROM g GROUP BY b";
    let cpu = context(None, 4, None);
    let expected = sorted(
        &collect(plan(&cpu, sql).await, cpu.task_ctx())
            .await
            .unwrap(),
    );
    for (bytes, used) in [(64 << 20, true), (6 << 20, false)] {
        let ctx = context(Some(&executor), 4, Some(bytes));
        let plan = plan(&ctx, sql).await;
        assert_eq!(radix(&plan), 1);
        let task = ctx.task_ctx();
        if let Ok(got) = collect(plan.clone(), task.clone()).await {
            assert_eq!(sorted(&got), expected);
        } else {
            assert!(!used);
        }
        // Its counter appears only when it ran.
        let mut aggregate = plan;
        while aggregate.name() != "RadixAggregateExec" {
            let child = aggregate.children()[0].clone();
            aggregate = child;
        }
        let groups = aggregate.metrics().unwrap().sum_by_name("partial_groups");
        assert_eq!(groups.is_some(), used);
        assert_eq!(task.memory_pool().reserved(), 0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn errors_and_dropped_streams() {
    let executor = executor();
    let ctx = context(Some(&executor), 4, Some(1 << 30));
    // Division by zero below the aggregate reaches the consumer.
    let failing = plan(&ctx, "SELECT b, sum(v / (c - 100)) FROM g GROUP BY b").await;
    assert_eq!(radix(&failing), 1);
    let error = collect(failing, ctx.task_ctx()).await.unwrap_err();
    assert!(error.to_string().contains("Divide by zero"), "{error}");
    let sql = "SELECT b, sum(p) FROM g GROUP BY b";
    let task = ctx.task_ctx();
    let mut stream = execute_stream(plan(&ctx, sql).await, task.clone()).unwrap();
    assert!(stream.next().await.unwrap().is_ok());
    drop(stream);
    for _ in 0..200 {
        if task.memory_pool().reserved() == 0 {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("{} bytes still reserved", task.memory_pool().reserved());
}

/// Random keys that miss the recent ones but repeat: a task merges what it
/// holds, unless the merged sums might not fit a word.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn repeated_keys_are_merged_early() {
    const MANY: i64 = 5_000_000;
    let executor = executor();
    let random =
        |i: i64| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64) >> 20).rem_euclid(1 << 40);
    let decimal = |f: &dyn Fn(i64) -> Option<i128>, precision| {
        Decimal128Array::from_iter((0..MANY).map(f))
            .with_precision_and_scale(precision, 2)
            .unwrap()
    };
    let some = StringViewArray::from_iter((0..10_000).map(|i| match i % 7 {
        0 => None,
        1 => Some(format!("{i}")),
        _ => Some(format!("the same beginning {i:06}")),
    }));
    let at = Int64Array::from_iter_values((0..MANY).map(|i| random(i + 7) % 10_000));
    let strings = datafusion::arrow::compute::take(&some, &at, None).unwrap();
    let batch = RecordBatch::try_from_iter_with_nullable([
        (
            "k",
            Arc::new(Int64Array::from_iter(
                (0..MANY).map(|i| (random(i) % 9 != 0).then_some(random(i) % 30_000)),
            )) as ArrayRef,
            true,
        ),
        // No value at all for some keys.
        (
            "v",
            Arc::new(decimal(
                &|i| (random(i) % 30_000 > 400).then_some(i128::from(i % 1000) - 300),
                15,
            )),
            true,
        ),
        (
            "big",
            Arc::new(decimal(&|_| Some(999_999_999_999_999_999), 18)),
            false,
        ),
        ("text", strings, true),
    ])
    .unwrap();
    let parts: Vec<Vec<_>> = (0..2)
        .map(|p| {
            (0..batch.num_rows())
                .step_by(8192)
                .skip(p)
                .step_by(2)
                .map(|at| batch.slice(at, 8192.min(batch.num_rows() - at)))
                .collect()
        })
        .collect();
    for (sql, merged) in [
        (
            "SELECT k, sum(v), min(v), max(v), count(v), count(*) FROM h GROUP BY k",
            true,
        ),
        ("SELECT k, sum(big) FROM h GROUP BY k", false),
        (
            "SELECT k, min(text), max(text), count(text) FROM h GROUP BY k",
            true,
        ),
    ] {
        let mut results = vec![];
        for radix_on in [false, true] {
            let ctx = context(radix_on.then_some(&executor), 2, None);
            let table = MemTable::try_new(batch.schema(), parts.clone()).unwrap();
            ctx.register_table("h", Arc::new(table)).unwrap();
            let plan = plan(&ctx, sql).await;
            assert_eq!(radix(&plan), usize::from(radix_on));
            let out = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
            results.push(sorted(&out));
            if radix_on {
                let mut node = plan;
                while node.name() != "RadixAggregateExec" {
                    let child = node.children()[0].clone();
                    node = child;
                }
                let held = node
                    .metrics()
                    .unwrap()
                    .sum_by_name("partial_groups")
                    .unwrap();
                assert_eq!(
                    held.as_usize() < MANY as usize / 2,
                    merged,
                    "{sql} {held:?}"
                );
            }
        }
        assert_eq!(results[0], results[1], "{sql}");
    }
}
