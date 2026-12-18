//! Execute the reviewed SQL capability contract on each enabled CubeCL backend.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]

use arrow_array::{
    ArrayRef, Date32Array, Decimal128Array, Float32Array, Int32Array, RecordBatch, StringArray,
};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, ProfiledQuery, QueryProfile, register},
};
use datafusion::{
    common::{DataFusionError, ScalarValue, SchemaError},
    execution::session_state::SessionStateBuilder,
    physical_plan::collect,
    prelude::{SessionConfig, SessionContext},
};
use std::{collections::HashMap, sync::Arc};

const CASES: &str = include_str!("sql_matrix/v1.tsv");

fn fixture() -> RecordBatch {
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "x",
            Arc::new(Int32Array::from(vec![
                Some(-2),
                None,
                Some(1),
                Some(1),
                Some(3),
                Some(0),
            ])),
        ),
        (
            "f",
            Arc::new(Float32Array::from(vec![
                Some(1.5),
                Some(-0.5),
                None,
                Some(0.),
                Some(-2.),
                Some(4.),
            ])),
        ),
        (
            "s",
            Arc::new(StringArray::from(vec![
                Some("A"),
                None,
                Some("B"),
                Some("A"),
                Some("ABC"),
                Some("é"),
            ])),
        ),
        (
            "d",
            Arc::new(Date32Array::from(vec![
                Some(10956),
                Some(10957),
                None,
                Some(11016),
                Some(0),
                Some(-1),
            ])),
        ),
        (
            "wide",
            Arc::new(Date32Array::from(vec![-36525, 0, 10956, 10957, 36525, 1])),
        ),
        (
            "amount",
            Arc::new(
                Decimal128Array::from(vec![
                    Some(-123),
                    None,
                    Some(200),
                    Some(105),
                    Some(0),
                    Some(123),
                ])
                .with_precision_and_scale(15, 2)
                .unwrap(),
            ),
        ),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

fn context(batch: &RecordBatch, executor: Option<Executor>) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(1);
    let ctx = match executor {
        None => SessionContext::new_with_config(config),
        Some(executor) => SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                AdapterOptions::with_executor(executor)
                    .with_group_aggregate_placement(Placement::Device)
                    .with_join_placement(Placement::Device),
            )
            .build(),
        ),
    };
    ctx.register_batch("t", batch.clone()).unwrap();
    ctx
}

// Preserve types, NULLs and duplicates while ignoring batch boundaries.
fn rows(batches: &[RecordBatch]) -> Vec<Vec<ScalarValue>> {
    batches
        .iter()
        .flat_map(|batch| {
            (0..batch.num_rows()).map(|i| {
                batch
                    .columns()
                    .iter()
                    .map(|col| ScalarValue::try_from_array(col, i).unwrap())
                    .collect()
            })
        })
        .collect()
}
fn bag(rows: &[Vec<ScalarValue>]) -> HashMap<&[ScalarValue], usize> {
    let mut result = HashMap::new();
    for row in rows {
        *result.entry(row.as_slice()).or_default() += 1;
    }
    result
}

fn signature(profile: &QueryProfile) -> String {
    let doc = profile.json();
    assert_eq!(doc["format"], "cuberel-query-v1");
    assert_eq!(doc["mode"], "analyze");
    let mut ops = Vec::new();
    for node in doc["nodes"].as_array().unwrap() {
        let name = node["name"].as_str().unwrap();
        let reason = node["reason"].as_str().unwrap();
        if node["placement"] == "device" {
            assert_eq!(reason, "accepted", "{profile}");
            assert!(
                node["metrics"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|m| m["name"] == "observed_launches" && m["value"].as_u64().unwrap() > 0),
                "no observed launch for {name}: {profile}"
            );
            ops.push(name.to_owned());
        } else {
            assert_eq!(node["placement"], "cpu");
            if name != "DataSourceExec" {
                ops.push(format!("{name}:{reason}"));
            }
        }
    }
    ops.join(" ")
}

async fn check(executor: Executor) {
    let batch = fixture();
    let cpu = context(&batch, None);
    let adapter = context(&batch, Some(executor));
    let mut changes = Vec::new();
    assert!(CASES.lines().count() > 1, "empty SQL contract");
    for line in CASES.lines().skip(1) {
        let [area, label, expected, sql]: [&str; 4] =
            line.split('\t').collect::<Vec<_>>().try_into().unwrap();
        let state = cpu.state();
        let statement = state.sql_to_statement(sql, &state.config_options().sql_parser.dialect);
        if expected == "parse_error" {
            assert!(statement.is_err(), "unexpected parse success: {sql}");
            continue;
        }
        let logical = state
            .statement_to_plan(statement.unwrap_or_else(|e| panic!("{sql}: {e}")))
            .await;
        if expected == "bind_error" {
            let error = logical.expect_err("unknown column should fail during binding");
            assert!(
                matches!(error.find_root(), DataFusionError::SchemaError(e, _)
                if matches!(e.as_ref(), SchemaError::FieldNotFound { field, .. } if field.name == "missing_column")),
                "{sql}: {error}"
            );
            continue;
        }
        let plan = state
            .create_physical_plan(&logical.unwrap_or_else(|e| panic!("{sql}: {e}")))
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        let reference = collect(plan.clone(), cpu.task_ctx())
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        let actual = ProfiledQuery::plan(&adapter, sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e}"))
            .analyze()
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(actual.plan.schema(), plan.schema(), "{sql}");
        let (a, b) = (rows(&actual.batches), rows(&reference));
        if area == "Ordering" {
            assert_eq!(a, b, "{sql}");
        } else {
            assert_eq!(bag(&a), bag(&b), "{sql}");
        }
        let observed = signature(&actual.profile);
        if observed != expected {
            changes.push(format!(
                "{label}: {sql}\n  expected {expected}\n  observed {observed}"
            ));
        }
    }
    assert!(
        changes.is_empty(),
        "SQL capability changes:\n{}",
        changes.join("\n")
    );
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cubecl_cpu() {
    check(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal() {
    check(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await;
}
