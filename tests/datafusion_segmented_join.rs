//! Segmented join payloads across source batches, compared with DataFusion.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]

use arrow_array::{Int32Array, ListArray, RecordBatch, StringViewArray, types::Int32Type};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, CubeHashJoinExec, Placement, SharedResources, register},
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable, joins::HashJoinExec},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

fn schema(prefix: &str) -> Arc<Schema> {
    let item = Arc::new(Field::new("item", DataType::Int32, true));
    Arc::new(Schema::new(vec![
        Field::new(format!("{prefix}_id"), DataType::Int32, false),
        Field::new(format!("{prefix}_key"), DataType::Int32, true),
        Field::new(format!("{prefix}_label"), DataType::Utf8View, true),
        Field::new(format!("{prefix}_x"), DataType::Int32, true),
        Field::new(format!("{prefix}_payload"), DataType::List(item), true),
    ]))
}

fn batch(
    prefix: &str,
    ids: Vec<i32>,
    keys: Vec<Option<i32>>,
    labels: Vec<Option<&str>>,
    values: Vec<Option<i32>>,
    payload: Vec<Option<Vec<Option<i32>>>>,
) -> RecordBatch {
    let lists = ListArray::from_iter_primitive::<Int32Type, _, _>(payload);
    RecordBatch::try_new(
        schema(prefix),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(Int32Array::from(keys)),
            Arc::new(StringViewArray::from(labels)),
            Arc::new(Int32Array::from(values)),
            Arc::new(lists),
        ],
    )
    .unwrap()
}

fn build_parts() -> Vec<Vec<RecordBatch>> {
    let full = batch(
        "b",
        vec![10, 11, 12, 13, 14, 15],
        vec![Some(1), Some(1), None, Some(2), Some(4), Some(4)],
        vec![
            Some("b-short"),
            Some("build label with a long UTF-8 view payload"),
            Some("b-null-key"),
            None,
            Some("b-four-a"),
            Some("b-four-b"),
        ],
        vec![Some(2), None, Some(9), Some(7), Some(1), Some(10)],
        vec![
            Some(vec![Some(1), None]),
            None,
            Some(vec![Some(9)]),
            Some(vec![]),
            Some(vec![Some(4)]),
            Some(vec![Some(5), Some(6)]),
        ],
    );
    let empty = RecordBatch::new_empty(schema("b"));
    vec![vec![
        full.slice(0, 2),
        full.slice(2, 1),
        empty,
        full.slice(3, 2),
        full.slice(5, 1),
    ]]
}

fn probe_parts() -> Vec<Vec<RecordBatch>> {
    let full = batch(
        "p",
        vec![20, 21, 22, 23, 24],
        vec![Some(1), Some(3), None, Some(4), Some(2)],
        vec![
            Some("p-one"),
            Some("p-unmatched"),
            Some("p-null-key"),
            Some("probe label with a long UTF-8 view payload"),
            None,
        ],
        vec![Some(3), Some(4), Some(5), Some(0), None],
        vec![
            Some(vec![Some(20)]),
            Some(vec![Some(21)]),
            None,
            Some(vec![Some(23)]),
            Some(vec![Some(24)]),
        ],
    );
    let empty = RecordBatch::new_empty(schema("p"));
    vec![vec![
        full.slice(0, 1),
        empty,
        full.slice(1, 2),
        full.slice(3, 1),
        full.slice(4, 1),
    ]]
}

fn context(executor: Option<Executor>, resources: Option<&SharedResources>) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(1);
    let ctx = match executor {
        Some(executor) => {
            let opts = AdapterOptions::with_resources(executor, resources.unwrap().clone())
                .with_join_placement(Placement::Device)
                .with_row_fragment_placement(Placement::Cpu);
            SessionContext::new_with_state(
                register(
                    SessionStateBuilder::new_with_default_features().with_config(config),
                    opts,
                )
                .build(),
            )
        }
        None => SessionContext::new_with_config(config),
    };
    ctx.register_table(
        "b",
        Arc::new(MemTable::try_new(schema("b"), build_parts()).unwrap()),
    )
    .unwrap();
    ctx.register_table(
        "p",
        Arc::new(MemTable::try_new(schema("p"), probe_parts()).unwrap()),
    )
    .unwrap();
    ctx
}

fn find<T: ExecutionPlan + 'static>(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<T>()) + plan.children().into_iter().map(find::<T>).sum::<usize>()
}

async fn run(
    ctx: &SessionContext,
    sql: &str,
) -> (Arc<dyn ExecutionPlan>, Vec<RecordBatch>, Vec<String>) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let batches = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in &batches {
        let columns = batch
            .columns()
            .iter()
            .map(|array| ArrayFormatter::try_new(array.as_ref(), &options).unwrap())
            .collect::<Vec<_>>();
        for row in 0..batch.num_rows() {
            rows.push(
                columns
                    .iter()
                    .map(|column| column.value(row).to_string())
                    .collect::<Vec<_>>()
                    .join("|"),
            );
        }
    }
    rows.sort_unstable();
    (plan, batches, rows)
}

async fn exercise(executor: Executor) {
    let resources = SharedResources::default();
    let cpu = context(None, None);
    let device = context(Some(executor), Some(&resources));
    let queries = [
        "SELECT p.p_id, b.b_id, p.p_label, b.b_label, b.b_payload FROM p JOIN b ON p.p_key = b.b_key ORDER BY p.p_id, b.b_id, p.p_label, b.b_label",
        "SELECT p.p_id, b.b_id, p.p_label, b.b_label, b.b_payload FROM p LEFT JOIN b ON p.p_key = b.b_key ORDER BY p.p_id, b.b_id, p.p_label, b.b_label",
        "SELECT p.p_id, b.b_id, p.p_label, b.b_label, b.b_payload FROM p FULL JOIN b ON p.p_key = b.b_key ORDER BY p.p_id, b.b_id, p.p_label, b.b_label",
        "SELECT p.p_id, p.p_label FROM p WHERE EXISTS (SELECT 1 FROM b WHERE b.b_key = p.p_key) ORDER BY p.p_id, p.p_label",
        "SELECT p.p_id, p.p_label FROM p WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.b_key = p.p_key) ORDER BY p.p_id, p.p_label",
        "SELECT p.p_id, b.b_id, p.p_label, b.b_label, b.b_payload FROM p LEFT JOIN b ON p.p_key = b.b_key AND b.b_x < p.p_x ORDER BY p.p_id, b.b_id, p.p_label, b.b_label",
    ];
    let mut retained = None;
    for (index, sql) in queries.iter().enumerate() {
        let (_, _, expected) = run(&cpu, sql).await;
        let (plan, output, actual) = run(&device, sql).await;
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        assert!(find::<CubeHashJoinExec>(&plan) > 0, "{sql}\n{shown}");
        assert_eq!(find::<HashJoinExec>(&plan), 0, "{sql}\n{shown}");
        assert_eq!(actual, expected, "{sql}\n{shown}");
        assert_eq!(resources.snapshot().active_requests, 0);
        assert_eq!(resources.snapshot().active_streams, 0);
        assert_eq!(resources.snapshot().device_bytes, 0);
        if index == 0 {
            retained = Some(output);
            assert!(
                resources.snapshot().host_bytes > 0,
                "output reservation retained"
            );
        }
    }
    drop(retained);
    // SortExec may copy nested buffers into DataFusion-owned storage. Observe
    // the adapter's direct output when testing its reservation ownership.
    let (_, output, _) = run(
        &device,
        "SELECT b.b_label, b.b_payload FROM p JOIN b ON p.p_key = b.b_key",
    )
    .await;
    let mut chosen = None;
    for (batch_index, batch) in output.iter().enumerate() {
        let lists = batch
            .column(1)
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        for row in 0..batch.num_rows() {
            let items = lists.value(row);
            let values = items.as_any().downcast_ref::<Int32Array>().unwrap();
            if values.iter().collect::<Vec<_>>() == vec![Some(1), None] {
                chosen = Some((batch_index, row));
            }
        }
    }
    let (batch, row) = chosen.expect("the literal payload is present");
    let payload = output[batch].column(1).clone();
    let payload_slice = payload.slice(row, 1);
    drop(output);
    assert!(resources.snapshot().host_bytes > 0);
    assert_eq!(payload_slice.len(), 1);
    assert_eq!(
        payload_slice.data_type(),
        &DataType::List(Arc::new(Field::new("item", DataType::Int32, true)))
    );
    let list = payload_slice.as_any().downcast_ref::<ListArray>().unwrap();
    let items = list.value(0);
    let values = items.as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(values.iter().collect::<Vec<_>>(), vec![Some(1), None]);
    drop(items);
    drop(payload);
    drop(payload_slice);
    assert_eq!(resources.snapshot().host_bytes, 0);
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_segmented_join_payloads() {
    exercise(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_segmented_join_payloads() {
    exercise(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await;
}
