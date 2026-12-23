#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use cubecl::prelude::Client;
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, CubeExec, inspect_fragment, register},
};
use datafusion::{
    common::ScalarValue,
    execution::session_state::SessionStateBuilder,
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, Column, IsNullExpr, Literal},
    },
    physical_plan::{
        ExecutionPlan, collect, displayable,
        filter::{FilterExec, FilterExecBuilder},
        projection::ProjectionExec,
    },
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

fn col(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Column::new(name, index))
}
fn lit(value: i32) -> Arc<dyn PhysicalExpr> {
    Arc::new(Literal::new(ScalarValue::Int32(Some(value))))
}
fn bin(a: Arc<dyn PhysicalExpr>, op: Operator, b: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
    Arc::new(BinaryExpr::new(a, op, b))
}
fn project(
    input: Arc<dyn ExecutionPlan>,
    exprs: Vec<(Arc<dyn PhysicalExpr>, &str)>,
) -> Arc<dyn ExecutionPlan> {
    Arc::new(
        ProjectionExec::try_new(
            exprs
                .into_iter()
                .map(|(e, n)| (e, n.to_string()))
                .collect::<Vec<_>>(),
            input,
        )
        .unwrap(),
    )
}
fn filter(
    input: Arc<dyn ExecutionPlan>,
    predicate: Arc<dyn PhysicalExpr>,
) -> Arc<dyn ExecutionPlan> {
    Arc::new(FilterExec::try_new(predicate, input).unwrap())
}
fn count(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<CubeExec>()) + plan.children().into_iter().map(count).sum::<usize>()
}
fn rewrite(plan: Arc<dyn ExecutionPlan>, executor: &Executor) -> Arc<dyn ExecutionPlan> {
    let state = register(
        SessionStateBuilder::new_with_default_features(),
        AdapterOptions::with_executor(executor.clone()),
    )
    .build();
    let rule = state
        .physical_optimizers()
        .iter()
        .find(|r| r.name() == "cuberel")
        .unwrap();
    let rewritten = rule.optimize(plan, state.config_options()).unwrap();
    let again = rule
        .optimize(rewritten.clone(), state.config_options())
        .unwrap();
    assert_eq!(
        displayable(again.as_ref()).indent(true).to_string(),
        displayable(rewritten.as_ref()).indent(true).to_string(),
        "rewrite must be idempotent"
    );
    state
        .physical_optimizers()
        .last()
        .unwrap()
        .optimize(rewritten, state.config_options())
        .unwrap()
}
fn rows(batches: &[RecordBatch]) -> Vec<Vec<String>> {
    batches
        .iter()
        .flat_map(|b| {
            (0..b.num_rows())
                .map(|i| {
                    b.columns()
                        .iter()
                        .map(|a| {
                            datafusion::arrow::util::display::array_value_to_string(a.as_ref(), i)
                                .unwrap()
                        })
                        .collect()
                })
                .collect::<Vec<_>>()
        })
        .collect()
}
async fn source(values: Vec<Option<i32>>, extra: bool) -> Arc<dyn ExecutionPlan> {
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    let mut fields = vec![Field::new("x", DataType::Int32, true)];
    let mut arrays: Vec<arrow_array::ArrayRef> = vec![Arc::new(Int32Array::from(values.clone()))];
    if extra {
        fields.push(Field::new("y", DataType::Int32, false));
        fields.push(Field::new("unused", DataType::Utf8, false));
        arrays.push(Arc::new(Int32Array::from(
            (1..=values.len() as i32).collect::<Vec<_>>(),
        )));
        arrays.push(Arc::new(StringArray::from(vec!["host only"; values.len()])));
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap();
    let split = batch.num_rows() / 2;
    let parts = vec![vec![
        batch.slice(0, 0),
        batch.slice(0, split),
        batch.slice(split, batch.num_rows() - split),
    ]];
    ctx.register_table(
        "t",
        Arc::new(datafusion::datasource::MemTable::try_new(batch.schema(), parts).unwrap()),
    )
    .unwrap();
    ctx.sql("SELECT * FROM t")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap()
}
async fn compare(
    original: Arc<dyn ExecutionPlan>,
    optimized: Arc<dyn ExecutionPlan>,
) -> Vec<Vec<String>> {
    let ctx = SessionContext::new();
    let expected = collect(original, ctx.task_ctx()).await.unwrap();
    let actual = collect(optimized, ctx.task_ctx()).await.unwrap();
    assert_eq!(rows(&actual), rows(&expected));
    if let (Some(a), Some(e)) = (actual.first(), expected.first()) {
        assert_eq!(a.schema(), e.schema());
    }
    rows(&actual)
}

async fn chains(executor: &Executor) {
    let base = source(vec![Some(10), None, Some(30), Some(40), Some(100)], true).await;
    let lower = filter(base, bin(col("x", 0), Operator::GtEq, lit(30)));
    let rename = project(lower, vec![(col("y", 1), "k"), (col("x", 0), "renamed")]);
    let upper = filter(rename, bin(col("renamed", 1), Operator::Lt, lit(50)));
    let plan = project(
        upper,
        vec![
            (col("renamed", 1), "value"),
            (Arc::new(IsNullExpr::new(col("renamed", 1))), "missing"),
            (col("k", 0), "key"),
        ],
    );
    let before = executor.stats();
    let inspection = inspect_fragment(plan.clone()).unwrap();
    assert_eq!(inspection.physical_nodes, 4);
    assert_eq!(inspection.filter_count, 2);
    assert_eq!(inspection.input_columns, vec![0, 1]);
    assert_eq!(inspection.programs.len(), 5);
    assert!(inspection.normalized_expressions[1].contains("x@0"));
    let device = rewrite(plan.clone(), executor);
    assert_eq!(
        executor.stats(),
        before,
        "discovery is device-side-effect free"
    );
    assert_eq!(count(&device), 1);
    let text = displayable(device.as_ref()).indent(true).to_string();
    assert!(
        text.contains("filters=2") && text.contains("nodes=4"),
        "{text}"
    );
    assert_eq!(
        compare(plan, device).await,
        vec![vec!["30", "false", "3"], vec!["40", "false", "4"]]
    );
    assert_eq!(
        executor.stats().upload_bytes - before.upload_bytes,
        5 * 8 * 2,
        "referenced columns upload once, text stays on host"
    );

    // FilterExec's own output projection changes the next predicate's positions.
    let base = source(vec![Some(10), None, Some(30), Some(40), Some(100)], true).await;
    let projected: Arc<dyn ExecutionPlan> = Arc::new(
        FilterExecBuilder::new(bin(col("x", 0), Operator::GtEq, lit(30)), base)
            .apply_projection(Some(vec![1, 0]))
            .unwrap()
            .build()
            .unwrap(),
    );
    let plan = project(
        filter(projected, bin(col("x", 1), Operator::Lt, lit(50))),
        vec![(col("x", 1), "value"), (col("y", 0), "key")],
    );
    let device = rewrite(plan.clone(), executor);
    assert_eq!(count(&device), 1);
    assert_eq!(
        compare(plan, device).await,
        vec![vec!["30", "3"], vec!["40", "4"]]
    );
}

async fn cpu_boundaries(executor: &Executor) {
    let base = source(
        vec![Some(10), None, Some(30), Some(40), Some(i32::MAX)],
        false,
    )
    .await;
    let lower = filter(base, bin(col("x", 0), Operator::GtEq, lit(30)));
    // Default wrapping arithmetic is not supported by Cuberel. Device execution
    // must resume below and above this CPU computation without changing overflow.
    let cpu = project(lower, vec![(bin(col("x", 0), Operator::Plus, lit(1)), "y")]);
    let upper = project(
        filter(cpu, bin(col("y", 0), Operator::Lt, lit(50))),
        vec![(col("y", 0), "result")],
    );
    let device = rewrite(upper.clone(), executor);
    assert_eq!(
        count(&device),
        2,
        "{}",
        displayable(device.as_ref()).indent(true)
    );
    let actual = compare(upper, device).await;
    assert_eq!(actual, vec![vec!["31"], vec!["41"], vec!["-2147483648"]]);

    // CPU output alone can consume a lower device region.
    let base = source(vec![Some(30), Some(i32::MAX)], false).await;
    let cpu = project(
        filter(base, bin(col("x", 0), Operator::GtEq, lit(30))),
        vec![(bin(col("x", 0), Operator::Plus, lit(1)), "y")],
    );
    let device = rewrite(cpu.clone(), executor);
    assert_eq!(count(&device), 1);
    compare(cpu, device).await;
}

async fn errors_and_limits(executor: &Executor) {
    let checked: Arc<dyn PhysicalExpr> =
        Arc::new(BinaryExpr::new(col("x", 0), Operator::Plus, lit(1)).with_fail_on_overflow(true));
    let base = source(vec![Some(i32::MAX), Some(1)], false).await;
    let plan = filter(
        filter(base.clone(), bin(col("x", 0), Operator::Lt, lit(10))),
        bin(checked.clone(), Operator::Gt, lit(0)),
    );
    let device = rewrite(plan.clone(), executor);
    assert_eq!(count(&device), 1);
    assert_eq!(compare(plan, device).await, vec![vec!["1"]]);
    let plan = filter(
        filter(base.clone(), bin(checked.clone(), Operator::Gt, lit(0))),
        bin(col("x", 0), Operator::Lt, lit(10)),
    );
    let device = rewrite(plan.clone(), executor);
    let ctx = SessionContext::new();
    assert!(collect(plan, ctx.task_ctx()).await.is_err());
    assert!(
        collect(device, ctx.task_ctx()).await.is_err(),
        "later filter cannot hide an earlier overflow"
    );
    let intermediate = project(base, vec![(col("x", 0), "x"), (checked, "unused_checked")]);
    let plan = project(
        filter(intermediate, bin(col("x", 0), Operator::Lt, lit(10))),
        vec![(col("x", 0), "x")],
    );
    let device = rewrite(plan.clone(), executor);
    assert!(collect(plan, ctx.task_ctx()).await.is_err());
    assert!(
        collect(device, ctx.task_ctx()).await.is_err(),
        "cannot drop or delay an unused checked projection"
    );

    let mut plan = source(vec![Some(1), None, Some(3)], false).await;
    for i in 0..17 {
        plan = filter(plan, bin(col("x", 0), Operator::GtEq, lit(-i)));
    }
    let device = rewrite(plan.clone(), executor);
    assert_eq!(count(&device), 2);
    assert!(
        displayable(device.as_ref())
            .indent(true)
            .to_string()
            .contains("fragment_limit")
    );
    compare(plan, device).await;
}

async fn sql(executor: &Executor) {
    let options = AdapterOptions::with_executor(executor.clone());
    let gpu = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features()
                .with_config(SessionConfig::new().with_target_partitions(1)),
            options,
        )
        .build(),
    );
    let cpu = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)])),
        vec![Arc::new(Int32Array::from(vec![
            Some(10),
            None,
            Some(30),
            Some(40),
        ]))],
    )
    .unwrap();
    gpu.register_batch("t", batch.clone()).unwrap();
    cpu.register_batch("t", batch).unwrap();
    for query in [
        "SELECT v AS result FROM (SELECT x AS v FROM t WHERE x >= CAST(30 AS INT)) q WHERE v < CAST(50 AS INT)",
        "SELECT x + CAST(1 AS INT) AS result FROM t WHERE x >= CAST(30 AS INT)",
        "SELECT x FROM t WHERE x > CAST(10 AS INT) ORDER BY x DESC LIMIT 1",
    ] {
        let plan = gpu
            .sql(query)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        assert!(count(&plan) > 0);
        let actual = collect(plan, gpu.task_ctx()).await.unwrap();
        let expected = cpu.sql(query).await.unwrap().collect().await.unwrap();
        assert_eq!(rows(&actual), rows(&expected));
    }
}
/// Int64, Date32, Decimal, Utf8 and Utf8View columns with NULLs, over three
/// batches (one empty), registered on a device and a CPU context.
async fn typed(
    executor: &Executor,
    policy: Option<cuberel::datafusion::BatchPolicy>,
) -> (SessionContext, SessionContext) {
    use arrow_array::{Date32Array, Decimal128Array, Int64Array, StringViewArray};
    let n = 40;
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("k", DataType::Int64, false),
        Field::new("d", DataType::Date32, true),
        Field::new("p", DataType::Decimal128(15, 2), true),
        Field::new("s", DataType::Utf8, true),
        Field::new("v", DataType::Utf8View, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter(
                (0..n).map(|i| (i % 7 != 3).then_some(i * 3)),
            )),
            Arc::new(Int64Array::from_iter_values(
                (0..n as i64).map(|i| i * 10_000_000_000 - 7),
            )),
            Arc::new(Date32Array::from_iter(
                (0..n).map(|i| (i % 5 != 0).then_some(9000 + i)),
            )),
            Arc::new(
                Decimal128Array::from_iter(
                    (0..n as i128).map(|i| (i % 4 != 1).then_some(i * 1234)),
                )
                .with_precision_and_scale(15, 2)
                .unwrap(),
            ),
            Arc::new(StringArray::from_iter(
                (0..n).map(|i| (i % 6 != 2).then(|| format!("s{i}"))),
            )),
            Arc::new(StringViewArray::from_iter((0..n).map(|i| {
                (i % 9 != 4).then(|| format!("a view value longer than twelve bytes {i}"))
            }))),
        ],
    )
    .unwrap();
    // With a policy: eight 5-row batches, so pass-through requests gather
    // batches up to the policy's ceiling.
    let parts = vec![match policy {
        Some(_) => (0..8).map(|i| batch.slice(i * 5, 5)).collect(),
        None => vec![
            batch.slice(0, 25),
            batch.slice(25, 0),
            batch.slice(25, n as usize - 25),
        ],
    }];
    let config = || SessionConfig::new().with_target_partitions(1);
    let mut options = AdapterOptions::with_executor(executor.clone());
    if let Some(policy) = policy {
        options = options.with_batch_policy(policy);
    }
    let gpu = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config()),
            options,
        )
        .build(),
    );
    let cpu = SessionContext::new_with_config(config());
    for ctx in [&gpu, &cpu] {
        ctx.register_table(
            "t",
            Arc::new(
                datafusion::datasource::MemTable::try_new(schema.clone(), parts.clone()).unwrap(),
            ),
        )
        .unwrap();
    }
    (gpu, cpu)
}

/// Outputs the device cannot export are taken on the host at the rows the
/// device filters selected (G1 in docs/experiments/tpch-status.md).
async fn passthrough(executor: &Executor) {
    let (gpu, cpu) = typed(executor, None).await;
    let policy = cuberel::datafusion::BatchPolicy::new(4, 12).unwrap();
    let (small_gpu, small_cpu) = typed(executor, Some(policy)).await;
    for (query, device, segmented) in [
        // Sliced non-null payloads, empty middle batch, repeated columns,
        // and a nullable predicate with an interleaved device expression.
        (
            "SELECT k, x + CAST(1 AS INT) AS y, k AS k2 FROM t WHERE x >= CAST(30 AS INT)",
            true,
            true,
        ),
        ("SELECT k FROM t WHERE x > CAST(1000 AS INT)", true, true),
        // Filter only: no device outputs at all.
        (
            "SELECT k, s, p, v, d FROM t WHERE x >= CAST(30 AS INT)",
            true,
            false,
        ),
        ("SELECT * FROM t WHERE x IS NULL", true, false),
        (
            "SELECT k, v FROM t WHERE x > CAST(1000 AS INT)",
            true,
            false,
        ),
        (
            "SELECT k, v FROM t WHERE x IS NULL OR x >= CAST(0 AS INT)",
            true,
            false,
        ),
        // Device and host outputs interleaved; Date32 and Int64 predicates.
        (
            "SELECT k, x + CAST(1 AS INT) AS y, v, x FROM t \
             WHERE d < DATE '1994-09-01' AND k > CAST(50000000000 AS BIGINT)",
            true,
            false,
        ),
        // No device filter: nothing to select on the device.
        ("SELECT k, s FROM t", false, false),
        // A computed Int64 output is not a pass-through: its projection stays
        // on CPU above the device filter.
        (
            "SELECT k + CAST(1 AS BIGINT) AS k1 FROM t WHERE x > CAST(3 AS INT)",
            true,
            false,
        ),
    ] {
        let plan = gpu
            .sql(query)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let text = displayable(plan.as_ref()).indent(true).to_string();
        let fragment = text
            .lines()
            .any(|l| l.trim_start().starts_with("CubeExec:") && !l.contains("filters=0"));
        assert_eq!(fragment, device, "{query}\n{text}");
        let actual = collect(plan.clone(), gpu.task_ctx()).await.unwrap();
        if segmented {
            assert_eq!(
                metric(&plan, "segmented_gather_rows"),
                40,
                "{query}\n{text}"
            );
        }
        let expected = cpu.sql(query).await.unwrap().collect().await.unwrap();
        assert_eq!(rows(&actual), rows(&expected), "{query}");
        if let (Some(a), Some(e)) = (actual.first(), expected.first()) {
            assert_eq!(a.schema(), e.schema(), "{query}");
        }
        // Gathered requests stay within the policy's request ceiling (an
        // oversized request would fail) and keep row order.
        let actual = small_gpu.sql(query).await.unwrap().collect().await.unwrap();
        let expected = small_cpu.sql(query).await.unwrap().collect().await.unwrap();
        assert_eq!(rows(&actual), rows(&expected), "{query} (policy)");
        assert!(actual.iter().all(|b| b.num_rows() <= 12), "{query}");
    }

    // Two chained filters: the selection holds source rows, not rows of
    // the first filter's output.
    let base = gpu
        .sql("SELECT * FROM t")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let plan = project(
        filter(
            filter(base, bin(col("x", 0), Operator::GtEq, lit(20))),
            bin(col("x", 0), Operator::Lt, lit(90)),
        ),
        vec![(col("v", 5), "v"), (col("k", 1), "k"), (col("x", 0), "x")],
    );
    let device = rewrite(plan.clone(), executor);
    assert_eq!(count(&device), 1);
    let result = compare(plan, device).await;
    // x = 3i for i in 7..=29, minus the NULLs at i = 10, 17, 24.
    assert_eq!(result.len(), 20);
    assert!(result.iter().all(|r| {
        let x: i32 = r[2].parse().unwrap();
        (20..90).contains(&x) && (r[0].is_empty() || r[0].ends_with(&format!(" {}", x / 3)))
    }));
}

fn metric(plan: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
    let own = plan.metrics().map_or(0, |metrics| {
        metrics
            .iter()
            .filter(|metric| metric.value().name() == name)
            .map(|metric| metric.value().as_usize())
            .sum()
    });
    own + plan
        .children()
        .into_iter()
        .map(|c| metric(c, name))
        .sum::<usize>()
}

/// String predicates in row fragments read snapshot dictionary codes (G3).
async fn string_predicates(executor: &Executor) {
    use arrow_array::{Int64Array, StringViewArray};
    let n = 500;
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("k", DataType::Int64, false),
        Field::new("g", DataType::Utf8, true),
        Field::new("h", DataType::Utf8View, true),
        Field::new("u", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter(
                (0..n).map(|i| (i % 11 != 3).then_some(i % 97)),
            )),
            Arc::new(Int64Array::from_iter_values(
                (0..n as i64).map(|i| i * 3_000_000_000),
            )),
            Arc::new(StringArray::from_iter(
                (0..n).map(|i| (i % 13 != 5).then(|| format!("g{}", i % 6))),
            )),
            Arc::new(StringViewArray::from_iter((0..n).map(|i| {
                (i % 17 != 2).then(|| format!("a long view prefix {} and more", i % 9))
            }))),
            // Nearly unique: no dictionary is built for it.
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| format!("u{i}")),
            )),
        ],
    )
    .unwrap();
    // Twenty 25-row snapshot slices; pass-through requests gather them.
    let parts = vec![(0..20).map(|i| batch.slice(i * 25, 25)).collect::<Vec<_>>()];
    let config = || SessionConfig::new().with_target_partitions(1);
    let gpu = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config()),
            AdapterOptions::with_executor(executor.clone()),
        )
        .build(),
    );
    let cpu = SessionContext::new_with_config(config());
    for ctx in [&gpu, &cpu] {
        ctx.register_table(
            "t",
            Arc::new(
                datafusion::datasource::MemTable::try_new(schema.clone(), parts.clone()).unwrap(),
            ),
        )
        .unwrap();
    }
    for (query, device) in [
        ("SELECT k, g FROM t WHERE g = 'g3'", true),
        (
            "SELECT k, g, x FROM t WHERE g IN ('g1', 'g4') AND x > CAST(10 AS INT)",
            true,
        ),
        (
            "SELECT k, h FROM t WHERE h LIKE 'a long view prefix 2%'",
            true,
        ),
        ("SELECT k FROM t WHERE g IS NULL OR g <> 'g2'", true),
        (
            "SELECT k, h FROM t WHERE NOT (h = 'a long view prefix 4 and more')",
            true,
        ),
        // A value outside the dictionary matches nothing.
        ("SELECT k FROM t WHERE g = 'zzz'", true),
        // A Boolean output of a string predicate, next to a device filter.
        (
            "SELECT g = 'g3' AS flag, k FROM t WHERE x > CAST(5 AS INT)",
            true,
        ),
        // A nearly unique column builds no dictionary: CPU.
        ("SELECT k FROM t WHERE u = 'u17'", false),
    ] {
        let plan = gpu
            .sql(query)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let text = displayable(plan.as_ref()).indent(true).to_string();
        assert_eq!(count(&plan) > 0, device, "{query}\n{text}");
        let actual = collect(plan.clone(), gpu.task_ctx()).await.unwrap();
        let expected = cpu.sql(query).await.unwrap().collect().await.unwrap();
        assert_eq!(rows(&actual), rows(&expected), "{query}");
        // Codes come from each source slice, before requests are gathered.
        assert_eq!(metric(&plan, "dictionary_misses"), 0, "{query}");
    }
}

async fn sparse_snapshot(executor: &Executor) {
    use arrow_array::{Array, Int64Array};
    use cuberel::datafusion::{BatchPolicy, SharedResources};
    use datafusion::datasource::MemTable;
    let n = (2 << 20) + 17;
    for (mode, capped, wide) in [
        (0, false, true),
        (1, false, true),
        (2, false, false),
        (0, true, false),
    ] {
        let resources = SharedResources::default();
        let mut options = AdapterOptions::with_resources(executor.clone(), resources.clone());
        if capped {
            options = options.with_batch_policy(BatchPolicy::new(8192, 1 << 18).unwrap());
        }
        let ctx = SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features()
                    .with_config(SessionConfig::new().with_target_partitions(1)),
                options,
            )
            .build(),
        );
        let matches = |i: usize| match mode {
            0 => i % 1000 == 1,
            1 => (1 << 18..5 << 18).contains(&i),
            _ => true,
        };
        let keys: Int64Array = (0..n)
            .map(|i| (i % 17 != 0).then_some(i as i64 - 13))
            .collect();
        let flags: Int32Array = (0..n).map(|i| Some(i32::from(matches(i)))).collect();
        let batch = RecordBatch::try_from_iter([
            ("k", Arc::new(keys) as arrow_array::ArrayRef),
            ("x", Arc::new(flags)),
        ])
        .unwrap();
        // Nonzero array offset and an empty middle source batch.
        let sliced = batch.slice(3, n - 3);
        let mut batches: Vec<_> = (0..sliced.num_rows())
            .step_by(8192)
            .map(|i| sliced.slice(i, 8192.min(sliced.num_rows() - i)))
            .collect();
        batches.insert(31, sliced.slice(0, 0));
        ctx.register_table(
            "s",
            Arc::new(MemTable::try_new(batch.schema(), vec![batches]).unwrap()),
        )
        .unwrap();
        let plan = ctx
            .sql("SELECT k FROM s WHERE x > CAST(0 AS INT)")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let actual = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        let values: Vec<Option<i64>> = actual
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .iter()
            })
            .collect();
        let expected: Vec<_> = (3..n)
            .filter(|&i| matches(i))
            .map(|i| (i % 17 != 0).then_some(i as i64 - 13))
            .collect();
        assert_eq!(values, expected);
        assert_eq!(metric(&plan, "sparse_filter_requests") > 0, wide);
        if mode == 1 {
            // The dense second request permanently disables growth.
            assert_eq!(metric(&plan, "sparse_filter_requests"), 1);
        }
        drop(actual);
        let snap = resources.snapshot();
        assert_eq!(
            (
                snap.host_bytes,
                snap.device_bytes,
                snap.active_requests,
                snap.active_streams
            ),
            (0, 0, 0, 0)
        );
    }
}

/// What a fragment leaves on the device is what its stream returns.
async fn on_device(client: &Client, executor: &Executor) {
    let words = |handle: &cubecl::server::Handle| -> Vec<i32> {
        let bytes = client.read_one(handle.clone()).unwrap();
        let words = bytes.chunks_exact(4);
        words
            .map(|w| i32::from_ne_bytes(w.try_into().unwrap()))
            .collect()
    };
    let context = SessionContext::new().task_ctx();
    let base = source((0..999).map(|i| (i % 7 != 0).then_some(i)).collect(), true).await;
    let sum = bin(col("x", 0), Operator::Plus, col("y", 1));
    let all = project(base.clone(), vec![(col("y", 1), "y"), (sum.clone(), "sum")]);
    let none = filter(base.clone(), bin(col("x", 0), Operator::Gt, lit(5000)));
    let some = filter(base.clone(), bin(col("x", 0), Operator::Gt, lit(900)));
    let outputs = vec![(col("y", 1), "y"), (sum, "sum")];
    for plan in [all, project(none, outputs.clone()), project(some, outputs)] {
        let expected = rows(&collect(plan.clone(), context.clone()).await.unwrap());
        let plan = rewrite(plan, executor);
        let exec = plan.downcast_ref::<CubeExec>().unwrap();
        let kept = exec.collect_on_device(context.clone()).await.unwrap();
        let mut actual = Vec::new();
        for batch in kept.expect("only device projections") {
            let columns: Vec<_> = (batch.columns.iter())
                .map(|c| (words(&c.values), c.validity.as_ref().map(words)))
                .collect();
            for row in 0..batch.row_count as usize {
                let cell = |(values, valid): &(Vec<i32>, Option<Vec<i32>>)| match valid {
                    Some(valid) if valid[row] == 0 => String::new(),
                    _ => values[row].to_string(),
                };
                actual.push(columns.iter().map(cell).collect::<Vec<_>>());
            }
        }
        assert_eq!(actual, expected);
    }
    // The host takes strings from the input.
    let strings = filter(base, bin(col("x", 0), Operator::Gt, lit(900)));
    let plan = rewrite(strings, executor);
    let exec = plan.downcast_ref::<CubeExec>().unwrap();
    assert!(exec.collect_on_device(context).await.unwrap().is_none());
}

async fn exercise(client: Client, executor: Executor) {
    on_device(&client, &executor).await;
    sparse_snapshot(&executor).await;
    string_predicates(&executor).await;
    passthrough(&executor).await;
    chains(&executor).await;
    cpu_boundaries(&executor).await;
    errors_and_limits(&executor).await;
    sql(&executor).await;
    barriers_and_empty(&executor).await;
}

async fn barriers_and_empty(executor: &Executor) {
    use datafusion::physical_plan::{Partitioning, repartition::RepartitionExec};
    let base = source(vec![Some(10), None, Some(30), Some(40)], false).await;
    let lower = filter(base, bin(col("x", 0), Operator::GtEq, lit(30)));
    let exchange: Arc<dyn ExecutionPlan> =
        Arc::new(RepartitionExec::try_new(lower, Partitioning::RoundRobinBatch(2)).unwrap());
    let plan = project(exchange, vec![(col("x", 0), "result")]);
    let device = rewrite(plan.clone(), executor);
    assert_eq!(count(&device), 2);
    let text = displayable(device.as_ref()).indent(true).to_string();
    assert!(text.contains("partition_boundary") && text.contains("RepartitionExec"));
    let ctx = SessionContext::new();
    let mut expected = rows(&collect(plan, ctx.task_ctx()).await.unwrap());
    let mut actual = rows(&collect(device, ctx.task_ctx()).await.unwrap());
    expected.sort();
    actual.sort();
    assert_eq!(actual, expected);

    let base = source(vec![Some(10), None, Some(30)], false).await;
    let fetch: Arc<dyn ExecutionPlan> = Arc::new(
        FilterExecBuilder::new(bin(col("x", 0), Operator::GtEq, lit(10)), base)
            .with_fetch(Some(1))
            .build()
            .unwrap(),
    );
    assert_eq!(
        inspect_fragment(fetch.clone()).unwrap_err().code,
        "fetch_boundary"
    );
    let device = rewrite(fetch.clone(), executor);
    assert_eq!(count(&device), 0);
    compare(fetch, device).await;

    let base = source(vec![Some(10), None, Some(30)], false).await;
    let wide = project(
        base,
        (0..33)
            .map(|i| (col("x", 0), format!("out{i}")))
            .collect::<Vec<_>>()
            .iter()
            .map(|(e, n)| (e.clone(), n.as_str()))
            .collect(),
    );
    assert_eq!(
        inspect_fragment(wide.clone()).unwrap_err().code,
        "fragment_limit"
    );
    let device = rewrite(wide.clone(), executor);
    assert_eq!(count(&device), 0);
    compare(wide, device).await;

    for values in [vec![], vec![None, None], vec![Some(1)], vec![Some(30)]] {
        let base = source(values, false).await;
        let plan = filter(
            filter(base, bin(col("x", 0), Operator::GtEq, lit(30))),
            bin(col("x", 0), Operator::Lt, lit(50)),
        );
        let device = rewrite(plan.clone(), executor);
        assert_eq!(count(&device), 1);
        compare(plan, device).await;
    }
}
#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_contiguous_fragments() {
    let client = cubecl::Device::cpu().unwrap().client();
    exercise(client.clone(), Executor::new(client).unwrap()).await;
}
#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread")]
async fn metal_contiguous_fragments() {
    let client = cubecl::Device::metal(Default::default()).unwrap().client();
    exercise(
        client.clone(),
        Executor::with_cube_size(client, 64).unwrap(),
    )
    .await;
}
