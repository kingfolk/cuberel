//! Draft integration tests for grouped table merge and preaggregation APIs.
#![cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple")))]

use cuberel::{
    Aggregate, AggregateValue, Batch, ColumnData, DataType, Executor, Field, GroupPreaggregation,
    Parameters, Schema, col, prepare,
};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stats {
    rows: u64,
    valid: u64,
    sum: i64,
    min: Option<i32>,
    max: Option<i32>,
}

fn oracle(rows: &[(Option<i32>, Option<i32>)]) -> Vec<(Option<i32>, Stats)> {
    let mut groups = BTreeMap::<(bool, Option<i32>), Stats>::new();
    for &(key, value) in rows {
        let state = groups.entry((key.is_none(), key)).or_default();
        state.rows += 1;
        if let Some(value) = value {
            state.valid += 1;
            state.sum += i64::from(value);
            state.min = Some(state.min.map_or(value, |min| min.min(value)));
            state.max = Some(state.max.map_or(value, |max| max.max(value)));
        }
    }
    groups
        .into_iter()
        .map(|((_, key), state)| (key, state))
        .collect()
}

fn assert_single_key_result(actual: &cuberel::GroupedResult, expected: &[(Option<i32>, Stats)]) {
    assert_eq!(
        actual.keys,
        expected.iter().map(|(key, _)| *key).collect::<Vec<_>>()
    );
    let column = |name: &str, value: &dyn Fn(&Stats) -> AggregateValue| {
        (
            name.to_string(),
            expected.iter().map(|(_, state)| value(state)).collect(),
        )
    };
    assert_eq!(
        actual.columns,
        [
            column("rows", &|s| AggregateValue::Count(s.rows)),
            column("valid", &|s| AggregateValue::Count(s.valid)),
            column("sum", &|s| AggregateValue::I64(
                (s.valid != 0).then_some(s.sum)
            )),
            column("min", &|s| AggregateValue::I32(s.min)),
            column("max", &|s| AggregateValue::I32(s.max)),
        ]
    );
}

struct Rows {
    keys: Vec<i32>,
    key_valid: Vec<u32>,
    values: Vec<i32>,
    value_valid: Vec<u32>,
}

impl Rows {
    fn from(rows: &[(Option<i32>, Option<i32>)]) -> Self {
        Self {
            keys: rows.iter().map(|(key, _)| key.unwrap_or(-1)).collect(),
            key_valid: rows
                .iter()
                .map(|(key, _)| u32::from(key.is_some()))
                .collect(),
            values: rows
                .iter()
                .map(|(_, value)| value.unwrap_or(i32::MIN))
                .collect(),
            value_valid: rows
                .iter()
                .map(|(_, value)| u32::from(value.is_some()))
                .collect(),
        }
    }

    fn upload(&self, executor: &Executor) -> cuberel::DeviceBatch {
        let host = Batch::new(self.keys.len())
            .with_column(
                "k",
                ColumnData::NullableI32 {
                    values: &self.keys,
                    validity: &self.key_valid,
                },
            )
            .unwrap()
            .with_column(
                "x",
                ColumnData::NullableI32 {
                    values: &self.values,
                    validity: &self.value_valid,
                },
            )
            .unwrap();
        executor.upload(&host).unwrap()
    }
}

fn base_schema() -> Schema {
    Schema::from_fields(
        &[
            Field::new("k", DataType::I32).with_nullable(true),
            Field::new("x", DataType::I32).with_nullable(true),
        ],
        &[],
    )
    .unwrap()
}

fn full_aggregates(schema: &Schema) -> Vec<(&'static str, Aggregate)> {
    let x = prepare(&col("x"), schema).unwrap();
    vec![
        ("rows", Aggregate::CountStar),
        ("valid", Aggregate::Count(x.clone())),
        ("sum", Aggregate::Sum(x.clone())),
        ("min", Aggregate::Min(x.clone())),
        ("max", Aggregate::Max(x)),
    ]
}

fn fragment_merge(device: cubecl::Device) {
    let executor = Executor::new(device.client()).unwrap();
    let schema = base_schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let aggregates = full_aggregates(&schema);
    let dest_rows = [
        (None, None),
        (Some(-1), Some(i32::MAX)),
        (Some(7), Some(i32::MIN)),
        (Some(1), None),
    ];
    let source_rows = [
        (None, Some(i32::MIN)),
        (Some(-1), Some(i32::MIN)),
        (Some(7), Some(i32::MAX)),
        (Some(i32::MIN), Some(0)),
    ];
    let mut dest = executor.group_table(&key, &aggregates, 16).unwrap(); // capacity 32
    let mut source = executor.group_table(&key, &aggregates, 8).unwrap(); // capacity 16
    dest.accumulate(
        &Rows::from(&dest_rows).upload(&executor),
        &Parameters::new(),
    )
    .unwrap();
    source
        .accumulate(
            &Rows::from(&source_rows).upload(&executor),
            &Parameters::new(),
        )
        .unwrap();
    dest.complete().unwrap();
    source.complete().unwrap();

    let expected_source = oracle(&source_rows);
    assert_single_key_result(&source.materialize().unwrap().sorted(), &expected_source);
    let mut combined_rows = dest_rows.to_vec();
    combined_rows.extend_from_slice(&source_rows);
    let expected_combined = oracle(&combined_rows);

    let before = executor.stats();
    dest.merge_from(&mut source).unwrap();
    let after = executor.stats();
    assert_eq!(after.allocation_bytes, before.allocation_bytes);
    assert_eq!(after.upload_bytes, before.upload_bytes);
    assert_eq!(after.kernel_launches - before.kernel_launches, 1);
    assert_single_key_result(&dest.materialize().unwrap().sorted(), &expected_combined);
    assert_single_key_result(&source.materialize().unwrap().sorted(), &expected_source);

    // A merged source remains reusable and cannot mutate the destination.
    source.reset().unwrap();
    let later = [(Some(99), Some(-123)), (Some(99), None)];
    source
        .accumulate(&Rows::from(&later).upload(&executor), &Parameters::new())
        .unwrap();
    assert_single_key_result(&dest.materialize().unwrap().sorted(), &expected_combined);
    assert_single_key_result(&source.materialize().unwrap().sorted(), &oracle(&later));
}

fn rejection_before_launch(device: cubecl::Device) {
    let executor = Executor::new(device.client()).unwrap();
    let schema = base_schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let other_key = prepare(&(col("k") + col("k")), &schema).unwrap();
    let matching = full_aggregates(&schema);
    let renamed = [("renamed", Aggregate::CountStar)];
    let mut dest = executor.group_table(&key, &matching, 16).unwrap();
    let mut wrong_aggregate = executor.group_table(&key, &renamed, 8).unwrap();
    let before = executor.stats();
    assert!(dest.merge_from(&mut wrong_aggregate).is_err());
    assert_eq!(
        executor.stats(),
        before,
        "aggregate mismatch must reject before launch"
    );

    let mut wrong_program = executor.group_table(&other_key, &matching, 8).unwrap();
    let before = executor.stats();
    assert!(dest.merge_from(&mut wrong_program).is_err());
    assert_eq!(
        executor.stats(),
        before,
        "key mismatch must reject before launch"
    );
}

fn multi_key_merge(device: cubecl::Device) {
    let executor = Executor::new(device.client()).unwrap();
    let schema = Schema::from_fields(
        &[
            Field::new("a", DataType::I32).with_nullable(true),
            Field::new("b", DataType::I32).with_nullable(true),
            Field::new("x", DataType::I32).with_nullable(true),
        ],
        &[],
    )
    .unwrap();
    let keys = [
        prepare(&col("a"), &schema).unwrap(),
        prepare(&col("b"), &schema).unwrap(),
    ];
    let x = prepare(&col("x"), &schema).unwrap();
    let aggregates = [("rows", Aggregate::CountStar), ("sum", Aggregate::Sum(x))];
    let left_a = [1, 1, -1];
    let left_av = [1, 1, 0];
    let left_b = [2, -1, -1];
    let left_bv = [1, 0, 1];
    let left_x = [10, i32::MIN, 5];
    let left_xv = [1, 0, 1];
    let right_a = [1, -1, 2];
    let right_av = [1, 0, 1];
    let right_b = [-1, -1, 2];
    let right_bv = [0, 1, 1];
    let right_x = [i32::MIN, 0, i32::MAX];
    let right_xv = [1, 0, 1];
    let make_batch = |a: &[i32], av: &[u32], b: &[i32], bv: &[u32], x: &[i32], xv: &[u32]| {
        let host = Batch::new(a.len())
            .with_column(
                "a",
                ColumnData::NullableI32 {
                    values: a,
                    validity: av,
                },
            )
            .unwrap()
            .with_column(
                "b",
                ColumnData::NullableI32 {
                    values: b,
                    validity: bv,
                },
            )
            .unwrap()
            .with_column(
                "x",
                ColumnData::NullableI32 {
                    values: x,
                    validity: xv,
                },
            )
            .unwrap();
        executor.upload(&host).unwrap()
    };
    let left = make_batch(&left_a, &left_av, &left_b, &left_bv, &left_x, &left_xv);
    let right = make_batch(
        &right_a, &right_av, &right_b, &right_bv, &right_x, &right_xv,
    );
    let mut dest = executor.group_table_keys(&keys, &aggregates, 16).unwrap();
    let mut source = executor.group_table_keys(&keys, &aggregates, 8).unwrap();
    dest.accumulate(&left, &Parameters::new()).unwrap();
    source.accumulate(&right, &Parameters::new()).unwrap();
    dest.complete().unwrap();
    source.complete().unwrap();
    dest.merge_from(&mut source).unwrap();
    let actual = dest.materialize().unwrap().sorted();
    assert_eq!(actual.keys, [Some(1), Some(1), Some(2), None]);
    assert_eq!(actual.extra_keys, [vec![Some(2), None, Some(2), Some(-1)]]);
    assert_eq!(
        actual.columns,
        [
            (
                "rows".to_string(),
                vec![
                    AggregateValue::Count(1),
                    AggregateValue::Count(2),
                    AggregateValue::Count(1),
                    AggregateValue::Count(2)
                ]
            ),
            (
                "sum".to_string(),
                vec![
                    AggregateValue::I64(Some(10)),
                    AggregateValue::I64(Some(i64::from(i32::MIN))),
                    AggregateValue::I64(Some(i64::from(i32::MAX))),
                    AggregateValue::I64(Some(5))
                ]
            ),
        ]
    );
}

fn preaggregation(device: cubecl::Device) {
    let executor = Executor::new(device.client()).unwrap();
    let schema = base_schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let aggregates = full_aggregates(&schema);
    let rows: Vec<_> = (0..257)
        .map(|i| {
            let key = (i % 53 != 0).then_some((i % 47) - 23);
            let value = (i % 7 != 0).then_some(if i % 2 == 0 { i32::MAX } else { i32::MIN });
            (key, value)
        })
        .collect();
    let batch = Rows::from(&rows).upload(&executor);
    let expected = oracle(&rows);

    let mut disabled = executor.group_table(&key, &aggregates, 64).unwrap();
    disabled
        .set_preaggregation(GroupPreaggregation::Disabled)
        .unwrap();
    disabled.accumulate(&batch, &Parameters::new()).unwrap();

    // Start below the final cardinality, then exercise policy persistence over grow/adapt.
    let mut bounded = executor.group_table(&key, &aggregates, 16).unwrap();
    bounded
        .set_preaggregation(GroupPreaggregation::Bounded {
            slots: 32,
            tiles: 2,
        })
        .unwrap();
    bounded
        .accumulate(
            &Rows::from(&rows[..10]).upload(&executor),
            &Parameters::new(),
        )
        .unwrap();
    bounded.grow(64).unwrap();
    assert_eq!(bounded.stats().local_slots, 32);
    bounded.adapt_local_plan();
    assert_eq!(bounded.stats().local_slots, 32);
    bounded
        .accumulate(
            &Rows::from(&rows[10..]).upload(&executor),
            &Parameters::new(),
        )
        .unwrap();

    assert_single_key_result(&disabled.materialize().unwrap().sorted(), &expected);
    assert_single_key_result(&bounded.materialize().unwrap().sorted(), &expected);
}

fn invalid_preaggregation(device: cubecl::Device) {
    let executor = Executor::new(device.client()).unwrap();
    let schema = base_schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let aggregates = full_aggregates(&schema);
    let mut table = executor.group_table(&key, &aggregates, 64).unwrap();
    for invalid in [
        GroupPreaggregation::Bounded { slots: 3, tiles: 2 },
        GroupPreaggregation::Bounded {
            slots: 32,
            tiles: 0,
        },
        GroupPreaggregation::Bounded {
            slots: 1 << 20,
            tiles: 16,
        },
    ] {
        let before = executor.stats();
        assert!(table.set_preaggregation(invalid).is_err());
        assert_eq!(
            executor.stats(),
            before,
            "invalid policy must not allocate or launch"
        );
    }
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_fragment_merge_and_source_reuse() {
    fragment_merge(cubecl::Device::cpu().expect("CPU runtime required"));
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_merge_rejections_are_preflighted() {
    rejection_before_launch(cubecl::Device::cpu().expect("CPU runtime required"));
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_multi_key_fragment_merge() {
    multi_key_merge(cubecl::Device::cpu().expect("CPU runtime required"));
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_bounded_preaggregation_matches_disabled() {
    preaggregation(cubecl::Device::cpu().expect("CPU runtime required"));
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_invalid_preaggregation_is_side_effect_free() {
    invalid_preaggregation(cubecl::Device::cpu().expect("CPU runtime required"));
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_fragment_merge_and_source_reuse() {
    fragment_merge(cubecl::Device::metal(Default::default()).expect("native Metal required"));
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_merge_rejections_are_preflighted() {
    rejection_before_launch(
        cubecl::Device::metal(Default::default()).expect("native Metal required"),
    );
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_multi_key_fragment_merge() {
    multi_key_merge(cubecl::Device::metal(Default::default()).expect("native Metal required"));
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_bounded_preaggregation_matches_disabled() {
    preaggregation(cubecl::Device::metal(Default::default()).expect("native Metal required"));
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_invalid_preaggregation_is_side_effect_free() {
    invalid_preaggregation(
        cubecl::Device::metal(Default::default()).expect("native Metal required"),
    );
}

fn merge_failures(device: cubecl::Device) {
    let executor = Executor::new(device.client()).unwrap();
    let schema = base_schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let aggregates = full_aggregates(&schema);
    let probe = executor.group_table(&key, &aggregates, 16).unwrap();
    let dest_bytes = probe.stats().table_bytes;
    drop(probe);
    let mut source = executor.group_table(&key, &aggregates, 8).unwrap();
    let required = dest_bytes + source.stats().table_bytes;
    let limited = executor.clone().with_budget(cuberel::ResourceBudget {
        max_device_bytes: required - 1,
        ..cuberel::ResourceBudget::UNLIMITED
    });
    let mut dest = limited.group_table(&key, &aggregates, 16).unwrap();
    let before = executor.stats();
    assert!(matches!(
        dest.merge_from(&mut source),
        Err(cuberel::ExecutionError::Budget(_))
    ));
    assert_eq!(executor.stats(), before);
    let exact = executor.clone().with_budget(cuberel::ResourceBudget {
        max_device_bytes: required,
        ..cuberel::ResourceBudget::UNLIMITED
    });
    let mut dest = exact.group_table(&key, &aggregates, 16).unwrap();
    dest.merge_from(&mut source).unwrap();
    assert_eq!(dest.stats().merged_tables, 1);

    // A checked source expression must fail before any merge kernel and
    // preserve the already completed destination's valid state.
    let checked = prepare(&(col("x") + col("x")), &schema).unwrap();
    let aggregates = [("sum", Aggregate::Sum(checked))];
    let mut dest = executor.group_table(&key, &aggregates, 16).unwrap();
    let mut source = executor.group_table(&key, &aggregates, 8).unwrap();
    dest.accumulate(
        &Rows::from(&[(Some(7), Some(7))]).upload(&executor),
        &Parameters::new(),
    )
    .unwrap();
    source
        .accumulate(
            &Rows::from(&[
                (Some(1), Some(1)),
                (Some(2), None),
                (Some(3), Some(i32::MAX)),
            ])
            .upload(&executor),
            &Parameters::new(),
        )
        .unwrap();
    let launches = executor.stats().kernel_launches;
    assert!(matches!(
        dest.merge_from(&mut source),
        Err(cuberel::ExecutionError::IntegerOverflow { row: 2 })
    ));
    assert_eq!(executor.stats().kernel_launches, launches);
    assert_eq!(dest.stats().merged_tables, 0);
    let actual = dest.materialize().unwrap().sorted();
    assert_eq!(actual.keys, [Some(7)]);
    assert_eq!(
        actual.columns,
        [("sum".to_string(), vec![AggregateValue::I64(Some(14))])]
    );
    assert!(source.complete().is_err());

    let aggregates = [("rows", Aggregate::CountStar)];
    let mut dest = executor.group_table(&key, &aggregates, 1).unwrap();
    let mut source = executor.group_table(&key, &aggregates, 1).unwrap();
    dest.accumulate(
        &Rows::from(&[(Some(1), None)]).upload(&executor),
        &Parameters::new(),
    )
    .unwrap();
    source
        .accumulate(
            &Rows::from(&[(Some(2), None)]).upload(&executor),
            &Parameters::new(),
        )
        .unwrap();
    assert!(matches!(
        dest.merge_from(&mut source),
        Err(cuberel::ExecutionError::GroupLimitExceeded { max_groups: 1 })
    ));
    assert!(dest.complete().is_err());
    assert!(dest.reset().is_err());
    assert_eq!(source.materialize().unwrap().sorted().keys, [Some(2)]);

    // Oversized source is rejected without a launch; grow is explicit.
    let mut small = executor.group_table(&key, &aggregates, 1).unwrap();
    let mut large = executor.group_table(&key, &aggregates, 8).unwrap();
    let before = executor.stats();
    assert!(small.merge_from(&mut large).is_err());
    assert_eq!(executor.stats(), before);
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_merge_budget_error_and_poison_boundaries() {
    merge_failures(cubecl::Device::cpu().unwrap());
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_merge_budget_error_and_poison_boundaries() {
    merge_failures(cubecl::Device::metal(Default::default()).unwrap());
}
#[cfg(all(feature = "cpu", feature = "metal", target_vendor = "apple"))]
#[test]
fn group_merge_rejects_foreign_client() {
    let cpu = Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap();
    let metal = Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap();
    let key = prepare(&col("k"), &base_schema()).unwrap();
    let aggregates = [("rows", Aggregate::CountStar)];
    let mut dest = cpu.group_table(&key, &aggregates, 8).unwrap();
    let mut source = metal.group_table(&key, &aggregates, 8).unwrap();
    let a = cpu.stats();
    let b = metal.stats();
    assert!(matches!(
        dest.merge_from(&mut source),
        Err(cuberel::ExecutionError::ForeignDeviceBatch)
    ));
    assert_eq!(cpu.stats(), a);
    assert_eq!(metal.stats(), b);
}
