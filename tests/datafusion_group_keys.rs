//! GROUP BY Int64, Date32 and decimal keys, and string keys whose dictionary
//! comes from a snapshot column through joins and filters (TPC-H G2).
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{
    Array, ArrayRef, Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch,
    StringArray, StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor, ResourceBudget,
    datafusion::{AdapterOptions, CubeGroupAggregateExec, Placement, placement_report, register},
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, aggregates::AggregateExec, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const ROWS: i64 = 3000;

/// `w`: Int64 keys with a narrow (`n`) and a wide (`v`, up to the I64
/// extremes) range, Date32, decimal and string keys, all with NULLs; `x` is
/// a join key into `dim`. `b` is a decimal within (-1e9, 1e9): its exact
/// sums run on offsets near 2^31, so they carry into the high word.
fn fact() -> (Arc<Schema>, Vec<RecordBatch>) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
        Field::new("d", DataType::Date32, true),
        Field::new("p", DataType::Decimal128(15, 2), true),
        Field::new("s", DataType::Utf8View, true),
        Field::new("x", DataType::Int32, false),
        Field::new("q", DataType::Int32, true),
        Field::new("b", DataType::Decimal128(18, 2), true),
    ]));
    let column = |i: i64| -> Vec<ArrayRef> {
        let rows = i * 500..(i + 1) * 500;
        vec![
            Arc::new(Int64Array::from_iter(rows.clone().map(|r| {
                (r % 23 != 0).then_some(5_000_000_000 + (r * 7919) % 41)
            }))),
            Arc::new(Int64Array::from_iter(rows.clone().map(|r| match r % 31 {
                0 => None,
                1 => Some(i64::MAX),
                2 => Some(i64::MIN),
                3 => Some(-1),
                4 => Some(0),
                k => Some((k - 15) * (1 << 40) + r % 3),
            }))),
            Arc::new(Date32Array::from_iter(
                rows.clone()
                    .map(|r| (r % 17 != 0).then_some(8000 + (r % 29) as i32)),
            )),
            Arc::new(
                Decimal128Array::from_iter(
                    rows.clone()
                        .map(|r| (r % 13 != 0).then_some(i128::from((r % 37) * 125 - 2000))),
                )
                .with_precision_and_scale(15, 2)
                .unwrap(),
            ),
            Arc::new(StringViewArray::from_iter(rows.clone().map(|r| {
                (r % 11 != 0).then(|| format!("a string key longer than twelve {}", r % 9))
            }))),
            Arc::new(Int32Array::from_iter_values(
                rows.clone().map(|r| (r % 53) as i32),
            )),
            Arc::new(Int32Array::from_iter(
                rows.clone()
                    .map(|r| (r % 7 != 0).then_some((r % 1000) as i32 - 500)),
            )),
            Arc::new(
                Decimal128Array::from_iter(rows.map(|r| {
                    let near = 999_999_999 - i128::from(r % 97);
                    (r % 19 != 0).then_some(if r % 3 == 0 { -near } else { near })
                }))
                .with_precision_and_scale(18, 2)
                .unwrap(),
            ),
        ]
    };
    let batches = (0..ROWS / 500)
        .map(|i| RecordBatch::try_new(schema.clone(), column(i)).unwrap())
        .collect();
    (schema, batches)
}

/// `dim`: unique `id` (0..40, so some fact rows have no match) and a string
/// `name` with NULLs and repeats.
fn dim() -> (Arc<Schema>, Vec<RecordBatch>) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..40)),
            Arc::new(StringArray::from_iter(
                (0..40).map(|i| (i % 6 != 5).then(|| format!("name {}", i % 8))),
            )),
        ],
    )
    .unwrap();
    (schema, vec![batch])
}

fn options(executor: &Executor) -> AdapterOptions {
    AdapterOptions::with_executor(executor.clone())
        .with_group_aggregate_placement(Placement::Device)
        .with_join_placement(Placement::Device)
}

fn context(executor: Option<&Executor>) -> SessionContext {
    context_with(executor.map(options))
}

fn context_with(options: Option<AdapterOptions>) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(1);
    let ctx = match options {
        Some(options) => SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                options,
            )
            .build(),
        ),
        None => SessionContext::new_with_config(config),
    };
    for (name, (schema, batches)) in [("w", fact()), ("dim", dim())] {
        ctx.register_table(
            name,
            Arc::new(MemTable::try_new(schema, vec![batches]).unwrap()),
        )
        .unwrap();
    }
    ctx
}

fn count<T: ExecutionPlan + 'static>(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<T>()) + plan.children().into_iter().map(count::<T>).sum::<usize>()
}

async fn run(ctx: &SessionContext, sql: &str) -> (Arc<dyn ExecutionPlan>, String) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let batches = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
    (plan, pretty_format_batches(&batches).unwrap().to_string())
}

async fn run_string_case_rows(
    ctx: &SessionContext,
    sql: &str,
) -> (
    Arc<dyn ExecutionPlan>,
    Vec<(Option<String>, Option<String>, i64)>,
) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let batches = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
    let mut rows = Vec::new();
    for batch in batches {
        let label = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let key = batch
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let sum = batch
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for i in 0..batch.num_rows() {
            rows.push((
                (!label.is_null(i)).then(|| label.value(i).to_owned()),
                (!key.is_null(i)).then(|| key.value(i).to_owned()),
                sum.value(i),
            ));
        }
    }
    (plan, rows)
}

/// Same sorted rows as DataFusion, with `device` GROUP BY regions on the
/// device and no CPU aggregate left.
async fn check(executor: &Executor, sql: &str, device: usize) -> Arc<dyn ExecutionPlan> {
    check_with(options(executor), sql, device).await
}

async fn check_with(options: AdapterOptions, sql: &str, device: usize) -> Arc<dyn ExecutionPlan> {
    let (_, expected) = run(&context(None), sql).await;
    let (plan, actual) = run(&context_with(Some(options)), sql).await;
    let text = displayable(plan.as_ref()).indent(true).to_string();
    assert_eq!(
        count::<CubeGroupAggregateExec>(&plan),
        device,
        "{sql}\n{text}"
    );
    assert_eq!(count::<AggregateExec>(&plan), 0, "{sql}\n{text}");
    assert_eq!(actual, expected, "{sql}");
    plan
}

async fn typed_keys(executor: Executor) {
    let agg = "count(*) AS c, count(q) AS cq, sum(q) AS sq, min(q) AS lo, max(q) AS hi";
    for keys in [
        // One narrow word: [5e9, 5e9 + 40] spans less than 2^32.
        "n",
        // Two words: the range spans the I64 extremes.
        "v",
        "d",
        "p",
        // Mixed widths with strings, Int32 and NULLs in every key.
        "n, d, p, s, q",
        "v, s",
        "d, v, n, p",
    ] {
        let sql = format!("SELECT {keys}, {agg} FROM w GROUP BY {keys} ORDER BY {keys}");
        let plan = check(&executor, &sql, 1).await;
        let text = displayable(plan.as_ref()).indent(true).to_string();
        let words = keys
            .split(", ")
            .map(|k| if k == "v" { 2 } else { 1 })
            .sum::<usize>();
        assert!(text.contains(&format!("keys={words},")), "{sql}\n{text}");
    }
    // Proven small domains share one word (digit 0 is NULL), those of a narrow
    // Int64 too; a wide key keeps its own words.
    for (keys, packed) in [
        ("d, s", 2),
        ("s, d, q", 3),
        ("q, x", 2),
        ("n, s", 2),
        ("v, s", 0),
    ] {
        let sql = format!("SELECT {keys}, {agg} FROM w GROUP BY {keys} ORDER BY {keys}");
        let plan = check(&executor, &sql, 1).await;
        let text = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            text.contains(&format!("packed_keys={packed},")),
            "{sql}\n{text}"
        );
    }
    // A cast Int32 key is an Int64 key with a proven range.
    check(
        &executor,
        "SELECT CAST(q AS BIGINT) AS k, count(*) FROM w GROUP BY CAST(q AS BIGINT) ORDER BY k",
        1,
    )
    .await;
    // MIN / MAX of Int64 and decimal arguments (narrow ranges) next to a
    // Date32 key.
    check(
        &executor,
        "SELECT d, min(n) AS a, max(n) AS b, min(p) AS c FROM w GROUP BY d ORDER BY d",
        1,
    )
    .await;
}

/// Exact sums of proven-narrow arguments: shared SUM/AVG state, offset sums
/// that carry, decimal inputs uploaded as I32 and widened on the device,
/// next to a wide I64 sum, with NULL arguments throughout.
async fn exact_sums(executor: Executor) {
    for sql in [
        "SELECT s, sum(p) AS a, avg(p) AS b, sum(b) AS c, avg(b) AS d, count(b) AS e, \
         min(b) AS f, max(b) AS g, sum(b) AS h FROM w GROUP BY s ORDER BY s",
        "SELECT d, sum(p * q) AS a, avg(p * q) AS b, sum(n) AS c, avg(n) AS d2, sum(v) AS e, \
         sum(p * (100 - q)) AS f FROM w WHERE p > 0 GROUP BY d ORDER BY d",
        // One group: every carry lands in the same slot.
        "SELECT x % 1 AS k, sum(b) AS a, avg(b) AS b2, sum(p) AS c FROM w GROUP BY x % 1 ORDER BY k",
        // A narrowed column as key, filter and argument at once.
        "SELECT p, sum(b) AS a, max(p) AS m FROM w WHERE p < 1000 GROUP BY p ORDER BY p",
    ] {
        // Some sums leave the range of Int64. DataFusion wraps them, which
        // also shows that the device's are exact; checked ones fail.
        let wrapping = options(&executor).with_checked_integers(false);
        check_with(wrapping, sql, 1).await;
        let fits = !sql.contains("sum(v)");
        if fits {
            check(&executor, sql, 1).await;
        } else {
            let frame = context(Some(&executor)).sql(sql).await.unwrap();
            let error = frame.collect().await.unwrap_err().to_string();
            assert!(error.contains("out of range for Int64"), "{sql}: {error}");
        }
    }
}

async fn spilled_keys(executor: Executor) {
    // A 1024-group table: about 3000 groups spill to the host and merge
    // exactly, with packed (at most three words) and wide keys.
    let small = executor.with_budget(ResourceBudget {
        max_output_rows: 1024,
        ..ResourceBudget::UNLIMITED
    });
    for keys in ["d, q", "v, q", "n, d, p, s, q"] {
        let sql = format!(
            "SELECT {keys}, count(*) AS c, sum(q) AS sq, min(q) AS lo FROM w \
             GROUP BY {keys} ORDER BY {keys}"
        );
        let plan = check(&small, &sql, 1).await;
        let text = displayable(plan.as_ref()).indent(true).to_string();
        assert!(text.contains("max_groups=1024,"), "{sql}\n{text}");
        let (_, rows) = run(&context(None), &sql).await;
        assert!(
            rows.lines().count() > 2000,
            "{sql}: too few groups to spill"
        );
    }
}

async fn cardinality(executor: Executor) {
    // Groups bounds from the key domains (values plus NULL), not the 3000
    // input rows: d has 29 days, s 9 strings, n 41 values (narrow Int64).
    // A one-word key's table is sized for its bound, and so is a packed
    // one (d and s share one word, n and s as well); a multi-word key's for
    // the rows (its probe may split a group, which materialization merges).
    for (keys, bound, max_groups) in [
        ("d", 30, 30),
        ("s", 10, 10),
        ("n", 42, 42),
        ("d, s", 300, 300),
        ("n, s", 420, 420),
        // A wide key has no useful domain: the input rows bound it.
        ("v, d", 3000, 3000),
    ] {
        let sql = format!(
            "SELECT {keys}, count(*) AS c, sum(q) AS t FROM w GROUP BY {keys} ORDER BY {keys}"
        );
        let plan = check(&executor, &sql, 1).await;
        let text = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            text.contains(&format!(
                "groups_upper_bound={bound}, max_groups={max_groups},"
            )),
            "{sql}\n{text}"
        );
    }
    // The policy keeps GROUP BYs whose bound exceeds the limit on CPU, with
    // the same results; the report says why.
    let limited = options(&executor).with_max_device_groups(300);
    for (keys, device) in [("d, s", true), ("n, s", false), ("v", false)] {
        let sql = format!("SELECT {keys}, count(*) AS c FROM w GROUP BY {keys} ORDER BY {keys}");
        let (cpu_plan, expected) = run(&context(None), &sql).await;
        let (plan, actual) = run(&context_with(Some(limited.clone())), &sql).await;
        assert_eq!(actual, expected, "{sql}");
        assert_eq!(
            count::<CubeGroupAggregateExec>(&plan),
            usize::from(device),
            "{sql}"
        );
        let report = placement_report(cpu_plan, &limited).unwrap();
        assert_eq!(report.max_device_groups, Some(300));
        let decision = report
            .decisions
            .iter()
            .find(|d| d.node == "AggregateExec")
            .unwrap();
        if device {
            assert_eq!(decision.placement, Placement::Device, "{sql}");
        } else {
            assert_eq!(decision.placement, Placement::Cpu, "{sql}");
            assert_eq!(decision.reason.code, "placement_policy", "{sql}");
            assert!(
                decision.reason.detail.contains("max device groups"),
                "{sql}"
            );
        }
    }
}

async fn joined_strings(executor: Executor) {
    for sql in [
        // The string key comes from the build side of a device join.
        "SELECT name, count(*) AS c, sum(q) AS s FROM w JOIN dim ON w.x = dim.id \
         GROUP BY name ORDER BY name",
        // From the probe side, under a filter, with an Int64 key next to it.
        "SELECT s, n, count(*) AS c FROM w JOIN dim ON w.x = dim.id \
         WHERE dim.id > 3 GROUP BY s, n ORDER BY s, n",
        // A LEFT JOIN adds NULL names for fact rows without a match.
        "SELECT name, count(*) AS c FROM w LEFT JOIN dim ON w.x = dim.id \
         GROUP BY name ORDER BY name",
    ] {
        check(&executor, sql, 1).await;
    }
    // Two levels, both on the device: the outer key is the inner COUNT
    // (Int64, bounded through the inner device aggregate: the Q13 shape),
    // or the inner string key (its dictionary found through it).
    check(
        &executor,
        "SELECT c, count(*) AS k FROM (SELECT name, count(*) AS c FROM w \
         JOIN dim ON w.x = dim.id GROUP BY name) g GROUP BY c ORDER BY c",
        2,
    )
    .await;
    check(
        &executor,
        "SELECT name, sum(c) AS t, count(*) AS k FROM (SELECT name, n, count(*) AS c \
         FROM w JOIN dim ON w.x = dim.id GROUP BY name, n) g GROUP BY name ORDER BY name",
        2,
    )
    .await;
}

async fn compact_group_replay(executor: Executor) {
    use cuberel::datafusion::JoinResultCache;
    fn requests(p: &Arc<dyn ExecutionPlan>) -> usize {
        p.metrics()
            .and_then(|m| m.sum_by_name("result_cache_group_requests"))
            .map_or(0, |m| m.as_usize())
            + p.children().into_iter().map(requests).sum::<usize>()
    }
    let cache = JoinResultCache::new_compact(4 << 20, 8);
    let ctx = context_with(Some(
        options(&executor).with_join_result_cache(cache.clone()),
    ));
    let oracle = context(None);
    let sum = "SELECT name, sum(p) FROM w JOIN dim ON x=id GROUP BY name ORDER BY name";
    let max = "SELECT name, max(p) FROM w JOIN dim ON x=id GROUP BY name ORDER BY name";
    let raw = "SELECT name,p FROM w JOIN dim ON x=id ORDER BY name,p";
    // Dropping an unopened consumer must not publish a partial entry.
    let p = ctx
        .sql(sum)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    drop(p.execute(0, ctx.task_ctx()).unwrap());
    assert_eq!(cache.stats().entries, 0);
    for (sql, hit) in [
        (sum, false),
        (sum, true),
        (max, true),
        (raw, false),
        (sum, true),
    ] {
        let (_, expected) = run(&oracle, sql).await;
        let (p, got) = run(&ctx, sql).await;
        assert_eq!(got, expected, "{sql}");
        assert_eq!(
            requests(&p) > 0,
            hit,
            "{sql} {:?}\n{}",
            cache.stats(),
            displayable(p.as_ref()).indent(true)
        );
    }
    // A fresh engine has different dictionary identities even when the
    // source arrays, cache, SQL and physical layout are all shared.
    let other = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features()
                .with_config(SessionConfig::new().with_target_partitions(1)),
            options(&executor).with_join_result_cache(cache.clone()),
        )
        .build(),
    );
    for name in ["w", "dim"] {
        other
            .register_table(name, ctx.table_provider(name).await.unwrap())
            .unwrap();
    }
    let (_, expected) = run(&oracle, sum).await;
    for hit in [false, true] {
        let (p, got) = run(&other, sum).await;
        assert_eq!(got, expected);
        assert_eq!(requests(&p) > 0, hit);
    }
    cache.clear();
    let (p, got) = run(&ctx, sum).await;
    assert_eq!(got, expected);
    assert_eq!(requests(&p), 0);
    let tiny = JoinResultCache::new_compact(1, 1);
    let small = context_with(Some(
        options(&executor).with_join_result_cache(tiny.clone()),
    ));
    let (_, got) = run(&small, sum).await;
    assert_eq!(got, expected);
    assert_eq!(tiny.stats().entries, 0);
    assert!(tiny.stats().refused > 0);
}

async fn compact_group_case_sum(executor: Executor) {
    use cuberel::datafusion::JoinResultCache;
    fn case_config() -> SessionConfig {
        let mut c = SessionConfig::new().with_target_partitions(1);
        c.options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = false;
        c
    }
    fn requests(p: &Arc<dyn ExecutionPlan>) -> usize {
        p.metrics()
            .and_then(|m| m.sum_by_name("result_cache_group_requests"))
            .map_or(0, |m| m.as_usize())
            + p.children().into_iter().map(requests).sum::<usize>()
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("s", DataType::Utf8, true),
        Field::new("q", DataType::Int32, true),
    ]));
    let fact = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 2, 3, 3, 4])),
            Arc::new(StringArray::from(vec![
                Some("a"),
                Some("a"),
                Some("b"),
                None,
                Some("b"),
                Some("z"),
            ])),
            Arc::new(Int32Array::from(vec![
                Some(-2),
                None,
                Some(4),
                Some(-1),
                Some(0),
                Some(5),
            ])),
        ],
    )
    .unwrap();
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::Utf8, true),
    ]));
    let dimension = RecordBatch::try_new(
        dim_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec![Some("left"), None, Some("left")])),
        ],
    )
    .unwrap();
    let cache = JoinResultCache::new_compact(4 << 20, 8);
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(case_config()),
            options(&executor).with_join_result_cache(cache.clone()),
        )
        .build(),
    );
    ctx.register_table(
        "w",
        Arc::new(MemTable::try_new(schema.clone(), vec![vec![fact.clone()]]).unwrap()),
    )
    .unwrap();
    ctx.register_table(
        "dim",
        Arc::new(MemTable::try_new(dim_schema.clone(), vec![vec![dimension.clone()]]).unwrap()),
    )
    .unwrap();
    let sql = "SELECT label, s, sum(CASE WHEN q IS NULL THEN 7 WHEN q < 0 THEN 3 ELSE 1 END) AS n \
               FROM w JOIN dim ON w.id = dim.id GROUP BY label, s \
               ORDER BY label NULLS FIRST, s NULLS FIRST";
    let expected = vec![
        (None, Some("b".into()), 1),
        (Some("left".into()), None, 3),
        (Some("left".into()), Some("a".into()), 10),
        (Some("left".into()), Some("b".into()), 1),
    ];
    // Run the same SQL through ordinary DataFusion as the baseline.
    let oracle = SessionContext::new_with_config(case_config());
    let oracle_fact = fact;
    let oracle_dimension = dimension;
    oracle
        .register_table(
            "w",
            Arc::new(MemTable::try_new(schema.clone(), vec![vec![oracle_fact]]).unwrap()),
        )
        .unwrap();
    oracle
        .register_table(
            "dim",
            Arc::new(MemTable::try_new(dim_schema.clone(), vec![vec![oracle_dimension]]).unwrap()),
        )
        .unwrap();
    let (_, oracle_rows) = run_string_case_rows(&oracle, sql).await;
    assert_eq!(oracle_rows, expected);

    for (hit, requests_expected) in [(false, false), (true, true), (true, true)] {
        let (plan, rows) = run_string_case_rows(&ctx, sql).await;
        assert_eq!(rows, expected);
        assert_eq!(count::<CubeGroupAggregateExec>(&plan), 1);
        assert_eq!(count::<AggregateExec>(&plan), 0);
        assert_eq!(
            requests(&plan) > 0,
            requests_expected,
            "{hit:?} {:?}",
            cache.stats()
        );
    }
    // Share the same providers but build new dictionaries in another engine:
    // its first request must miss and its repeat must hit its own entry.
    let other = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(case_config()),
            options(&executor).with_join_result_cache(cache.clone()),
        )
        .build(),
    );
    for name in ["w", "dim"] {
        other
            .register_table(name, ctx.table_provider(name).await.unwrap())
            .unwrap();
    }
    for requests_expected in [false, true] {
        let (plan, rows) = run_string_case_rows(&other, sql).await;
        assert_eq!(rows, expected);
        assert_eq!(count::<CubeGroupAggregateExec>(&plan), 1);
        assert_eq!(count::<AggregateExec>(&plan), 0);
        assert_eq!(
            requests(&plan) > 0,
            requests_expected,
            "{:?}",
            cache.stats()
        );
    }
    cache.clear();
    let (plan, rows) = run_string_case_rows(&ctx, sql).await;
    assert_eq!(rows, expected);
    assert_eq!(requests(&plan), 0, "{:?}", cache.stats());
    let (plan, rows) = run_string_case_rows(&ctx, sql).await;
    assert_eq!(rows, expected);
    assert!(requests(&plan) > 0, "{:?}", cache.stats());
}

macro_rules! backends {
    ($($name:ident),*) => {
        #[cfg(feature = "cpu")]
        mod cpu {
            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    super::$name(cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
                }
            )*
        }
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        mod metal {
            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    super::$name(cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()).await;
                }
            )*
        }
    };
}
backends!(
    typed_keys,
    exact_sums,
    spilled_keys,
    cardinality,
    joined_strings,
    compact_group_replay,
    compact_group_case_sum
);
