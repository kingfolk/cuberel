//! Leave out the unused columns of a wide plan before its types are resolved.
//!
//! DataFusion does so in the middle of its optimizer. Until then, every rule
//! works on all of them: over a view with the 105 columns of ClickBench,
//! planning `SELECT count(*)` takes twice as long as over a table of ten. The
//! rule that does it is DataFusion's own, once more at the start. A narrow plan
//! is not worth the pass.
use ::datafusion::{
    common::{Result, config::ConfigOptions, tree_node::TreeNode},
    execution::SessionStateBuilder,
    logical_expr::LogicalPlan,
    optimizer::{
        AnalyzerRule, OptimizerContext, OptimizerRule, optimize_projections::OptimizeProjections,
    },
};
use std::sync::{Arc, LazyLock};

/// Columns up to which a projection is not wide.
const WIDE: usize = 32;

/// Runs before the other rules of the session's analyzer.
pub(super) fn install(mut builder: SessionStateBuilder) -> SessionStateBuilder {
    let rules = &mut builder.analyzer().get_or_insert_default().rules;
    if rules.iter().all(|rule| rule.name() != UsedColumns.name()) {
        rules.insert(0, Arc::new(UsedColumns));
    }
    builder
}

#[derive(Debug)]
struct UsedColumns;

impl AnalyzerRule for UsedColumns {
    fn name(&self) -> &str {
        "cuberel_used_columns"
    }

    fn analyze(&self, plan: LogicalPlan, _: &ConfigOptions) -> Result<LogicalPlan> {
        // The rule below reads nothing of it.
        static CONTEXT: LazyLock<OptimizerContext> = LazyLock::new(OptimizerContext::new);
        let columns = |plan: &LogicalPlan| plan.schema().fields().len();
        // `SELECT *` returns them all.
        let few = WIDE.max(columns(&plan));
        let wide = |plan: &LogicalPlan| {
            Ok(matches!(plan, LogicalPlan::Projection(_)) && columns(plan) > few)
        };
        if !plan.exists(wide)? {
            return Ok(plan);
        }
        let less = OptimizeProjections::new()
            .rewrite(plan.clone(), &*CONTEXT)?
            .data;
        Ok(match less.schema() == plan.schema() {
            true => less,
            false => plan,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::{
        arrow::util::pretty::pretty_format_batches, common::tree_node::TreeNodeRecursion,
        prelude::SessionContext,
    };

    #[tokio::test]
    async fn unused_columns_are_left_out_first() {
        let state = SessionStateBuilder::new().with_default_features();
        // Twice, as for a session made from another.
        let ctx = SessionContext::new_with_state(install(install(state)).build());
        let rules = ctx.state().analyzer().rules.len();
        let plain = SessionContext::new();
        assert_eq!(rules, plain.state().analyzer().rules.len() + 1);
        let columns: Vec<_> = (0..60)
            .map(|c| format!("CAST(a + {c} AS INT) AS c{c}"))
            .collect();
        for ctx in [&ctx, &plain] {
            for sql in [
                "CREATE TABLE t AS SELECT value AS a FROM generate_series(1, 50)".to_string(),
                format!("CREATE VIEW v AS SELECT a, {} FROM t", columns.join(", ")),
            ] {
                ctx.sql(&sql).await.unwrap().collect().await.unwrap();
            }
        }
        for (sql, most) in [
            ("SELECT count(*) AS n FROM v", 1),
            (
                "SELECT c3 AS x, sum(c7) AS s FROM v WHERE c9 > 20 GROUP BY c3 ORDER BY x",
                4,
            ),
            (
                "SELECT x.c1 FROM v x JOIN v y ON x.c1 = y.c2 WHERE y.c5 < 30 ORDER BY 1",
                4,
            ),
            (
                "SELECT c1 FROM v WHERE EXISTS (SELECT 1 FROM t WHERE t.a = v.c8) ORDER BY 1",
                60,
            ),
            (
                "SELECT c1, (SELECT max(w.c2) FROM v w WHERE w.c3 = v.c4) AS m FROM v ORDER BY 1",
                60,
            ),
            (
                "SELECT c1 FROM v WHERE c2 IN (SELECT c30 FROM v) ORDER BY 1",
                60,
            ),
            (
                "SELECT c1, c2, grouping(c1) AS g, count(*) AS n FROM v GROUP BY ROLLUP (c1, c2) ORDER BY 1, 2, 3",
                4,
            ),
            (
                "SELECT c1, row_number() OVER (ORDER BY c2 DESC) AS r FROM v ORDER BY 1",
                4,
            ),
            ("SELECT c1 FROM v UNION ALL SELECT c2 FROM v ORDER BY 1", 4),
            ("SELECT DISTINCT c1 % 7 AS m FROM v ORDER BY 1", 2),
            ("SELECT * FROM v ORDER BY a LIMIT 2", 61),
        ] {
            let analyzed = |ctx: &SessionContext, plan: &LogicalPlan| {
                let state = ctx.state();
                let options = state.config_options();
                let plan = state
                    .analyzer()
                    .execute_and_check(plan.clone(), options, |_, _| {});
                plan.unwrap()
            };
            let frame = ctx.sql(sql).await.unwrap();
            let plan = analyzed(&ctx, frame.logical_plan());
            let whole = analyzed(&plain, plain.sql(sql).await.unwrap().logical_plan());
            assert_eq!(plan.schema(), whole.schema(), "{sql}");
            let mut widest = 0;
            plan.apply(|step| {
                if let LogicalPlan::Projection(_) = step {
                    widest = widest.max(step.schema().fields().len());
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
            assert!(widest <= most, "{sql}: {widest}\n{}", plan.display_indent());
            let got = frame.collect().await.unwrap();
            let expected = plain.sql(sql).await.unwrap().collect().await.unwrap();
            let [got, expected] = [got, expected].map(|b| pretty_format_batches(&b).unwrap());
            assert_eq!(got.to_string(), expected.to_string(), "{sql}");
        }
    }
}
