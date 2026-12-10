use super::SegmentedBatch;
use arrow_array::{
    Array, Int32Array, ListArray, RecordBatch, StringViewArray, UInt32Array, types::Int32Type,
};
use arrow_schema::{DataType, Field, Schema};
use std::sync::Arc;

fn schema() -> Arc<Schema> {
    let item = Arc::new(Field::new("item", DataType::Int32, true));
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8View, true),
        Field::new("value", DataType::Int32, true),
        Field::new("items", DataType::List(item), true),
    ]))
}

fn batch(
    ids: Vec<i32>,
    texts: Vec<Option<&str>>,
    values: Vec<Option<i32>>,
    lists: Vec<Option<Vec<Option<i32>>>>,
) -> RecordBatch {
    let lists = ListArray::from_iter_primitive::<Int32Type, _, _>(lists);
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringViewArray::from(texts)),
            Arc::new(Int32Array::from(values)),
            Arc::new(lists),
        ],
    )
    .unwrap()
}

fn sources() -> (Arc<Schema>, Vec<RecordBatch>) {
    let schema = schema();
    let empty = RecordBatch::new_empty(schema.clone());
    let left = batch(
        vec![10, 11, 12, 13],
        vec![
            Some("short"),
            Some("a UTF-8 view string longer than the inline buffer"),
            None,
            Some(""),
        ],
        vec![Some(1), None, Some(-2), Some(9)],
        vec![
            Some(vec![Some(1), None]),
            None,
            Some(vec![]),
            Some(vec![Some(7), Some(8)]),
        ],
    )
    .slice(1, 2);
    let right = batch(
        vec![20, 21, 22],
        vec![
            Some("tiny"),
            None,
            Some("another long UTF-8 view payload beyond inline storage"),
        ],
        vec![Some(0), Some(-4), None],
        vec![
            Some(vec![Some(4)]),
            Some(vec![None, Some(6)]),
            Some(vec![Some(10), Some(11)]),
        ],
    )
    .slice(1, 2);
    (schema, vec![empty, left, right])
}

#[test]
fn gathers_rows_across_empty_and_sliced_batches() {
    let (schema, batches) = sources();
    let segmented = SegmentedBatch::new(schema.clone(), batches).unwrap();
    assert_eq!(segmented.schema(), schema);
    assert_eq!(segmented.num_rows(), 4);

    // Deliberately crosses a segment boundary, repeats rows, and visits rows
    // out of order. Values below are independent literal oracles.
    let rows = UInt32Array::from(vec![2, 0, 2, 3, 1]);
    assert_eq!(
        segmented.take(0, &rows).unwrap().as_ref(),
        &Int32Array::from(vec![21, 11, 21, 22, 12])
    );
    assert_eq!(
        segmented.take(1, &rows).unwrap().as_ref(),
        &StringViewArray::from(vec![
            None,
            Some("a UTF-8 view string longer than the inline buffer"),
            None,
            Some("another long UTF-8 view payload beyond inline storage"),
            None,
        ])
    );
    assert_eq!(
        segmented.take(2, &rows).unwrap().as_ref(),
        &Int32Array::from(vec![Some(-4), None, Some(-4), None, Some(-2)])
    );
    let expected_lists = ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
        Some(vec![None, Some(6)]),
        None,
        Some(vec![None, Some(6)]),
        Some(vec![Some(10), Some(11)]),
        Some(vec![]),
    ]);
    assert_eq!(segmented.take(3, &rows).unwrap().as_ref(), &expected_lists);

    let nullable_rows = UInt32Array::from(vec![Some(2), None, Some(0)]);
    assert_eq!(
        segmented.take(0, &nullable_rows).unwrap().as_ref(),
        &Int32Array::from(vec![Some(21), None, Some(11)])
    );
    let empty_rows = UInt32Array::from(Vec::<u32>::new());
    assert_eq!(segmented.take(1, &empty_rows).unwrap().len(), 0);
}

#[test]
fn preserves_schema_for_empty_input_and_rejects_invalid_requests() {
    let schema = schema();
    let empty = RecordBatch::new_empty(schema.clone());
    let segmented = SegmentedBatch::new(schema.clone(), vec![empty.clone(), empty]).unwrap();
    assert_eq!(segmented.num_rows(), 0);
    assert_eq!(segmented.schema(), schema);
    assert_eq!(
        segmented.column(1).unwrap().data_type(),
        &DataType::Utf8View
    );
    assert!(segmented.take(0, &UInt32Array::from(vec![0])).is_err());
    assert!(segmented.column(4).is_err());

    let mismatched = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("text", DataType::Utf8View, true),
            Field::new("value", DataType::Int32, true),
            Field::new(
                "items",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            ),
        ])),
        vec![
            Arc::new(arrow_array::Int64Array::from(vec![1])),
            Arc::new(StringViewArray::from(vec![Some("mismatch")])),
            Arc::new(Int32Array::from(vec![Some(1)])),
            Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
                Some(vec![Some(1)]),
            ])),
        ],
    )
    .unwrap();
    assert!(SegmentedBatch::new(schema, vec![mismatched]).is_err());
}

#[test]
fn materializes_only_key_dependencies_and_preserves_row_coordinates() {
    use datafusion::physical_expr::{PhysicalExpr, expressions::Column};
    let (schema, batches) = sources();
    let source = SegmentedBatch::new(schema, batches).unwrap();
    let exprs = vec![
        Arc::new(Column::new("value", 2)) as Arc<dyn PhysicalExpr>,
        Arc::new(Column::new("id", 0)) as Arc<dyn PhysicalExpr>,
    ];
    let (batch, rebound) = source.key_input(&exprs).unwrap();
    assert_eq!(
        batch.num_columns(),
        2,
        "string and List payloads stay segmented"
    );
    assert_eq!(batch.num_rows(), 4);
    assert_eq!(batch.schema().field(0).name(), "id");
    assert_eq!(batch.schema().field(1).name(), "value");
    let values = rebound[0].evaluate(&batch).unwrap().into_array(4).unwrap();
    assert_eq!(
        values.as_ref(),
        &Int32Array::from(vec![None, Some(-2), Some(-4), None])
    );
    let ids = rebound[1].evaluate(&batch).unwrap().into_array(4).unwrap();
    assert_eq!(ids.as_ref(), &Int32Array::from(vec![11, 12, 21, 22]));
}

#[test]
fn page_index_covers_nonuniform_segment_and_page_boundaries() {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
    let left = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from((0..4100).collect::<Vec<i32>>()))],
    )
    .unwrap();
    let right = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(
            (4100..8210).collect::<Vec<i32>>(),
        ))],
    )
    .unwrap();
    let source = SegmentedBatch::new(schema, vec![left, right]).unwrap();
    let indices = vec![4095, 4096, 4099, 4100, 8191, 8192, 8209, 0];
    let rows = UInt32Array::from(indices.clone());
    assert_eq!(
        source.take(0, &rows).unwrap().as_ref(),
        &Int32Array::from(indices.iter().map(|&i| i as i32).collect::<Vec<_>>())
    );
    assert!(source.take(0, &UInt32Array::from(vec![8210])).is_err());
}
