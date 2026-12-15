//! Native grouped COUNT(DISTINCT) eligibility and ordinary optimizer controls.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, register},
};
use datafusion::{
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, aggregates::AggregateExec, collect},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

fn input() -> Vec<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Utf8, true),
        Field::new("v", DataType::Int64, true),
        Field::new("w", DataType::Int32, true),
    ]));
    let make = |ks: Vec<Option<&str>>, vs: Vec<Option<i64>>, ws: Vec<Option<i32>>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ks)),
                Arc::new(Int64Array::from(vs)),
                Arc::new(Int32Array::from(ws)),
            ],
        )
        .unwrap()
    };
    vec![
        make(
            vec![Some("α"), Some("α"), Some("α"), None, None],
            vec![Some(1), Some(1), None, Some(i64::MIN), Some(i64::MAX)],
            vec![Some(4), Some(5), Some(6), Some(7), Some(8)],
        ),
        make(
            vec![
                Some("α"),
                Some("β"),
                Some("β"),
                Some("β"),
                None,
                Some("empty"),
            ],
            vec![Some(2), Some(2), Some(2), None, Some(i64::MIN), None],
            vec![Some(1), Some(2), Some(3), Some(4), Some(5), None],
        ),
    ]
}

fn aggregate_shape(p: &Arc<dyn ExecutionPlan>) -> (usize, usize) {
    let mut nodes = 0;
    let mut distinct = 0;
    if let Some(a) = p.downcast_ref::<AggregateExec>() {
        nodes += 1;
        distinct += a.aggr_expr().iter().filter(|e| e.is_distinct()).count();
    }
    for c in p.children() {
        let (n, d) = aggregate_shape(&c);
        nodes += n;
        distinct += d;
    }
    (nodes, distinct)
}
async fn session(options: Option<AdapterOptions>, parts: usize) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(parts);
    let mut b = SessionStateBuilder::new_with_default_features().with_config(config);
    if let Some(o) = options {
        b = register(b, o);
    }
    context(b)
}
fn context(b: SessionStateBuilder) -> SessionContext {
    let ctx = SessionContext::new_with_state(b.build());
    let batches = input();
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(batches[0].schema(), vec![batches]).unwrap()),
    )
    .unwrap();
    ctx
}
async fn run(ctx: &SessionContext, sql: &str) -> (Arc<dyn ExecutionPlan>, Vec<String>) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let batches = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
    use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
    let mut rows = Vec::new();
    let opts = FormatOptions::default().with_null("NULL");
    for b in batches {
        let cols = b
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &opts).unwrap())
            .collect::<Vec<_>>();
        for row in 0..b.num_rows() {
            rows.push(
                cols.iter()
                    .map(|c| c.value(row).to_string())
                    .collect::<Vec<_>>()
                    .join("|"),
            );
        }
    }
    rows.sort();
    (plan, rows)
}

#[cfg(feature = "cpu")]
fn executors() -> Vec<Executor> {
    vec![Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()]
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
fn metal_executor() -> Executor {
    Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()
}

async fn logical_shape(ctx: &SessionContext, sql: &str) -> (usize, usize) {
    use datafusion::{
        common::tree_node::TreeNodeRecursion,
        logical_expr::{Expr, LogicalPlan},
    };
    let plan = ctx.sql(sql).await.unwrap().into_optimized_plan().unwrap();
    let (mut nodes, mut distinct) = (0, 0);
    plan.apply_with_subqueries(|p| {
        if let LogicalPlan::Aggregate(a) = p {
            nodes += 1;
            for mut e in &a.aggr_expr {
                while let Expr::Alias(x) = e {
                    e = &x.expr;
                }
                if let Expr::AggregateFunction(f) = e {
                    distinct += usize::from(f.params.distinct);
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    (nodes, distinct)
}

async fn check(executor: Executor) {
    let sql = "SELECT k, count(DISTINCT v) AS n FROM t GROUP BY k ORDER BY k";
    for partitions in [1, 3] {
        let default = session(None, partitions).await;
        let (_, expected) = run(&default, sql).await;
        assert_eq!(expected.len(), 4);
        let options =
            AdapterOptions::with_executor(executor.clone()).with_native_grouped_distinct(true);
        let ctx = session(Some(options), partitions).await;
        let (plan, got) = run(&ctx, sql).await;
        assert_eq!(got, expected);
        let (nodes, distinct) = aggregate_shape(&plan);
        assert!(distinct > 0, "{plan:?}");
        assert_eq!(nodes, distinct, "no intermediate wide-key dedup: {plan:?}");
        assert_eq!(got, vec!["NULL|2", "empty|0", "α|2", "β|1"]);
        let int32_sql = "SELECT k,count(DISTINCT w) FROM t GROUP BY k";
        let (p32, rows32) = run(&ctx, int32_sql).await;
        let (nodes, distinct) = aggregate_shape(&p32);
        assert!(distinct > 0);
        assert_eq!(nodes, distinct);
        assert_eq!(rows32, vec!["NULL|3", "empty|0", "α|4", "β|3"]);

        // Presets/basic options must leave default planning policy unchanged.
        for option in [
            AdapterOptions::default(),
            AdapterOptions::planning_only(),
            AdapterOptions::with_executor(executor.clone()),
        ] {
            let baseline = session(None, partitions).await;
            let (_, baseline_rows) = run(&baseline, sql).await;
            let candidate = session(Some(option), partitions).await;
            let (p, rows) = run(&candidate, sql).await;
            assert_eq!(rows, baseline_rows);
            assert_eq!(
                logical_shape(&candidate, sql).await,
                logical_shape(&baseline, sql).await,
                "unexpected policy change: {p:?}"
            );
        }

        // Ineligible forms retain exactly DataFusion's ordinary rewrite behavior.
        for ineligible in [
            "SELECT k, count(DISTINCT CAST(k AS VARCHAR)) FROM t GROUP BY k",
            "SELECT w, count(DISTINCT v) FROM t GROUP BY w",
            "SELECT k, count(v) FROM t GROUP BY k",
            "SELECT k, count(DISTINCT v), sum(w) FROM t GROUP BY k",
            "SELECT k, count(DISTINCT v) FROM t GROUP BY GROUPING SETS ((k), ())",
        ] {
            let baseline = session(None, partitions).await;
            let (bp, br) = run(&baseline, ineligible).await;
            let candidate = session(
                Some(
                    AdapterOptions::with_executor(executor.clone())
                        .with_native_grouped_distinct(true),
                ),
                partitions,
            )
            .await;
            let (cp, cr) = run(&candidate, ineligible).await;
            assert_eq!(cr, br, "{ineligible}");
            assert_eq!(
                logical_shape(&candidate, ineligible).await,
                logical_shape(&baseline, ineligible).await,
                "{ineligible}: {cp:?} vs {bp:?}"
            );
        }

        // A caller's optimizer list without the default distinct rule stays intact.
        let custom_builder = SessionStateBuilder::new_with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(partitions))
            .with_optimizer_rules(vec![]);
        let custom = context(custom_builder);
        let (custom_plan, custom_rows) = run(&custom, sql).await;
        let registered = SessionStateBuilder::new_with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(partitions))
            .with_optimizer_rules(vec![]);
        let registered = context(register(
            registered,
            AdapterOptions::with_executor(executor.clone()).with_native_grouped_distinct(true),
        ));
        let (registered_plan, registered_rows) = run(&registered, sql).await;
        assert_eq!(registered_rows, custom_rows);
        assert_eq!(
            aggregate_shape(&registered_plan),
            aggregate_shape(&custom_plan)
        );
    }
}

#[cfg(feature = "cpu")]
#[tokio::test]
async fn grouped_distinct_cpu() {
    for e in executors() {
        check(e).await;
    }
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test]
async fn grouped_distinct_metal() {
    check(metal_executor()).await;
}
