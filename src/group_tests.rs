use crate::{
    Aggregate, AggregateValue, Batch, ColumnData, DataType, ExecutionError, Executor, Field,
    Parameters, Schema, col, param, prepare,
};
use cubecl::Device;
use std::collections::BTreeMap;

/// Independent host oracle: (key, Option<value>) rows to the five aggregates,
/// ordered like the device result (key ascending, NULL last).
#[derive(Default, Clone, Debug)]
struct Oracle {
    rows: u64,
    valid: u64,
    sum: i64,
    min: Option<i32>,
    max: Option<i32>,
}
fn oracle(rows: &[(Option<i32>, Option<i32>)]) -> Vec<(Option<i32>, Oracle)> {
    let mut groups: BTreeMap<(bool, Option<i32>), Oracle> = BTreeMap::new();
    for &(key, value) in rows {
        let g = groups.entry((key.is_none(), key)).or_default();
        g.rows += 1;
        if let Some(v) = value {
            g.valid += 1;
            g.sum += i64::from(v);
            g.min = Some(g.min.map_or(v, |m| m.min(v)));
            g.max = Some(g.max.map_or(v, |m| m.max(v)));
        }
    }
    groups.into_iter().map(|((_, k), g)| (k, g)).collect()
}

fn schema() -> Schema {
    Schema::from_fields(
        &[
            Field::new("k", DataType::I32).with_nullable(true),
            Field::new("x", DataType::I32).with_nullable(true),
        ],
        &[Field::new("limit", DataType::I32)],
    )
    .unwrap()
}

fn aggregates(schema: &Schema) -> Vec<(&'static str, Aggregate)> {
    let x = prepare(&col("x"), schema).unwrap();
    vec![
        ("n", Aggregate::CountStar),
        ("valid", Aggregate::Count(x.clone())),
        ("sum", Aggregate::Sum(x.clone())),
        ("min", Aggregate::Min(x.clone())),
        ("max", Aggregate::Max(x)),
    ]
}

fn expected_columns(expected: &[(Option<i32>, Oracle)]) -> Vec<(String, Vec<AggregateValue>)> {
    let column = |name: &str, f: &dyn Fn(&Oracle) -> AggregateValue| {
        (
            name.to_string(),
            expected.iter().map(|(_, g)| f(g)).collect(),
        )
    };
    vec![
        column("n", &|g| AggregateValue::Count(g.rows)),
        column("valid", &|g| AggregateValue::Count(g.valid)),
        column("sum", &|g| {
            AggregateValue::I64((g.valid != 0).then_some(g.sum))
        }),
        column("min", &|g| AggregateValue::I32(g.min)),
        column("max", &|g| AggregateValue::I32(g.max)),
    ]
}

struct Columns {
    keys: Vec<i32>,
    key_valid: Vec<u32>,
    values: Vec<i32>,
    value_valid: Vec<u32>,
}
impl Columns {
    fn new(rows: &[(Option<i32>, Option<i32>)]) -> Self {
        Self {
            // NULL slots carry arbitrary value bits, including the empty-key word.
            keys: rows.iter().map(|r| r.0.unwrap_or(-1)).collect(),
            key_valid: rows.iter().map(|r| u32::from(r.0.is_some())).collect(),
            values: rows.iter().map(|r| r.1.unwrap_or(i32::MIN)).collect(),
            value_valid: rows.iter().map(|r| u32::from(r.1.is_some())).collect(),
        }
    }
    fn batch(&self) -> Batch<'_> {
        Batch::new(self.keys.len())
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
            .unwrap()
    }
}

/// xorshift64*: deterministic, dependency-free test data.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn random_rows(rng: &mut Rng, len: usize, distinct: u64) -> Vec<(Option<i32>, Option<i32>)> {
    let special = [-1, i32::MIN, i32::MAX, 0];
    (0..len)
        .map(|_| {
            let key = match rng.below(20) {
                0 => None,
                1 => Some(special[rng.below(4) as usize]),
                _ => Some(rng.below(distinct) as i32 * 7919 - 1000),
            };
            let value = match rng.below(10) {
                0 => None,
                1 => Some(if rng.below(2) == 0 {
                    i32::MAX
                } else {
                    i32::MIN
                }),
                _ => Some(rng.next() as i32),
            };
            (key, value)
        })
        .collect()
}

/// How a test table accumulates: the size heuristic, always global, or a
/// forced local table (tiny ones spill most rows to the global path).
#[derive(Clone, Copy, Debug)]
enum Plan {
    Auto,
    Global,
    Local(u32, u32),
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
const PLANS: [Plan; 4] = [
    Plan::Auto,
    Plan::Global,
    Plan::Local(4, 3),
    Plan::Local(256, 16),
];

thread_local! {
    /// Whether tables built by [`group`] fuse their inputs (E3); the backend
    /// tests run every case both ways.
    static FUSION: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

fn group(
    e: &Executor,
    plan: Plan,
    key: &crate::KernelProgram,
    aggregates: &[(&str, Aggregate)],
    max_groups: u32,
) -> Result<crate::DeviceGroupTable, ExecutionError> {
    let mut table = e.group_table(key, aggregates, max_groups)?;
    table.set_fusion(FUSION.get());
    match plan {
        Plan::Auto => {}
        Plan::Global => table.set_local_plan(0, 0),
        Plan::Local(slots, tiles) => table.set_local_plan(slots, tiles),
    }
    Ok(table)
}

fn random_batches(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let parameters = Parameters::new().with("limit", 0).unwrap();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    // Sizes cross tile boundaries; the empty batch accumulates nothing.
    let batches: Vec<_> = [1000, 0, 4097, 1, 257]
        .iter()
        .map(|&len| random_rows(&mut rng, len, 300))
        .collect();
    let all: Vec<_> = batches.iter().flatten().copied().collect();
    let expected = oracle(&all);
    let mut table = group(&e, plan, &key, &aggregates(&schema), 400).unwrap();
    for rows in &batches {
        let columns = Columns::new(rows);
        let batch = e.upload(&columns.batch()).unwrap();
        table.accumulate(&batch, &parameters).unwrap();
    }
    let result = table.materialize().unwrap().sorted();
    assert_eq!(
        result.keys,
        expected.iter().map(|(k, _)| *k).collect::<Vec<_>>()
    );
    assert_eq!(result.columns, expected_columns(&expected));
    assert_eq!(table.stats().batches, 5);
    assert_eq!(table.stats().input_rows, all.len() as u64);
    // Materialize is repeatable and later batches keep accumulating.
    assert_eq!(table.materialize().unwrap().sorted(), result);
}

fn selected(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let predicate = prepare(&col("x").ge(param("limit")), &schema).unwrap();
    let parameters = Parameters::new().with("limit", 1000).unwrap();
    let mut rng = Rng(42);
    let rows = random_rows(&mut rng, 3000, 50);
    let kept: Vec<_> = rows
        .iter()
        .copied()
        .filter(|r| r.1.is_some_and(|v| v >= 1000))
        .collect();
    let expected = oracle(&kept);
    let columns = Columns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    let selection = e.select_resident(&predicate, &batch, &parameters).unwrap();
    let mut table = group(&e, plan, &key, &aggregates(&schema), 64).unwrap();
    table
        .accumulate_selected(&batch, &selection, &parameters)
        .unwrap();
    let result = table.materialize().unwrap().sorted();
    assert_eq!(
        result.keys,
        expected.iter().map(|(k, _)| *k).collect::<Vec<_>>()
    );
    assert_eq!(result.columns, expected_columns(&expected));
}

fn one_hot_group(device: Device, plan: Plan) {
    // Every row updates the same slot: maximal contention, and SUM carries
    // across the low word many times in both directions.
    let e = Executor::new(device.client()).unwrap();
    let schema = schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let parameters = Parameters::new().with("limit", 0).unwrap();
    let rows: Vec<_> = (0..100_000)
        .map(|i| (Some(7), Some(if i % 3 == 0 { i32::MIN } else { i32::MAX })))
        .collect();
    let expected = oracle(&rows);
    let columns = Columns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    let mut table = group(&e, plan, &key, &aggregates(&schema), 1).unwrap();
    if matches!(plan, Plan::Auto) {
        // One group fits the smallest local table on a GPU.
        let local = if e.client.name() == "cpu" { 0 } else { 16 };
        assert_eq!(table.stats().local_slots, local);
    }
    table.accumulate(&batch, &parameters).unwrap();
    let result = table.materialize().unwrap().sorted();
    assert_eq!(result.keys, [Some(7)]);
    assert_eq!(result.columns, expected_columns(&expected));
}

fn many_groups(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = Schema::from_fields(
        &[
            Field::new("k", DataType::I32),
            Field::new("x", DataType::I32),
        ],
        &[],
    )
    .unwrap();
    let key = prepare(&col("k"), &schema).unwrap();
    let x = prepare(&col("x"), &schema).unwrap();
    let n = 60_000;
    // Two rows per key, keys spread over the whole I32 range.
    let keys: Vec<i32> = (0..2 * n)
        .map(|i| ((i % n) as i32).wrapping_mul(-1_640_531_527))
        .collect();
    let values: Vec<i32> = (0..2 * n).map(|i| i as i32 - n as i32).collect();
    let host = Batch::new(keys.len())
        .with_column("k", ColumnData::I32(&keys))
        .unwrap()
        .with_column("x", ColumnData::I32(&values))
        .unwrap();
    let rows: Vec<_> = keys
        .iter()
        .zip(&values)
        .map(|(&k, &v)| (Some(k), Some(v)))
        .collect();
    let expected = oracle(&rows);
    let batch = e.upload(&host).unwrap();
    let mut table = group(
        &e,
        plan,
        &key,
        &[
            ("n", Aggregate::CountStar),
            ("valid", Aggregate::Count(x.clone())),
            ("sum", Aggregate::Sum(x.clone())),
            ("min", Aggregate::Min(x.clone())),
            ("max", Aggregate::Max(x)),
        ],
        n as u32,
    )
    .unwrap();
    // Non-nullable arguments share the rows plane: only SUM and MIN/MAX own planes.
    assert_eq!(table.stats().capacity, (2 * n as u32).next_power_of_two());
    table.accumulate(&batch, &Parameters::new()).unwrap();
    let result = table.materialize().unwrap().sorted();
    assert_eq!(result.keys.len(), n);
    assert_eq!(
        result.keys,
        expected.iter().map(|(k, _)| *k).collect::<Vec<_>>()
    );
    assert_eq!(result.columns, expected_columns(&expected));
}

fn limits_and_errors(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let parameters = Parameters::new().with("limit", 0).unwrap();
    // 10 hashed keys into a table for 4: reported, then poisoned.
    let rows: Vec<_> = (0..10).map(|i| (Some(i), Some(i))).collect();
    let columns = Columns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    let mut table = group(&e, plan, &key, &aggregates(&schema), 4).unwrap();
    table.accumulate(&batch, &parameters).unwrap();
    assert!(matches!(
        table.materialize(),
        Err(ExecutionError::GroupLimitExceeded { max_groups: 4 })
    ));
    assert!(matches!(
        table.accumulate(&batch, &parameters),
        Err(ExecutionError::InvalidAggregation { .. })
    ));
    // The fixed -1 and NULL slots count toward the limit as well.
    let rows = [(Some(1), None), (Some(-1), Some(3)), (None, Some(4))];
    let columns = Columns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    let mut table = group(&e, plan, &key, &aggregates(&schema), 2).unwrap();
    table.accumulate(&batch, &parameters).unwrap();
    assert!(matches!(
        table.materialize(),
        Err(ExecutionError::GroupLimitExceeded { max_groups: 2 })
    ));
    let mut table = group(&e, plan, &key, &aggregates(&schema), 3).unwrap();
    table.accumulate(&batch, &parameters).unwrap();
    let result = table.materialize().unwrap().sorted();
    assert_eq!(result.keys, [Some(-1), Some(1), None]);
    assert_eq!(result.columns, expected_columns(&oracle(&rows)));

    // Checked I32 argument overflow is reported before the group limit.
    let doubled = prepare(&(col("x") + col("x")), &schema).unwrap();
    let rows = [
        (Some(1), Some(1)),
        (Some(2), Some(i32::MAX)),
        (Some(3), Some(5)),
    ];
    let columns = Columns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    let mut table = group(&e, plan, &key, &[("s", Aggregate::Sum(doubled))], 1).unwrap();
    table.accumulate(&batch, &parameters).unwrap();
    assert!(matches!(
        table.complete(),
        Err(ExecutionError::IntegerOverflow { row: 1 })
    ));

    // Request validation happens before any allocation.
    let float_schema = Schema::new(&[("f", DataType::F32)], &[]).unwrap();
    let f = prepare(&col("f"), &float_schema).unwrap();
    for (key, aggregates, max_groups) in [
        (&f, vec![("n", Aggregate::CountStar)], 4),
        (&key, vec![("s", Aggregate::Sum(f.clone()))], 4),
        (&key, vec![("n", Aggregate::CountStar)], 0),
        (
            &key,
            vec![("n", Aggregate::CountStar)],
            crate::MAX_GROUPS + 1,
        ),
        (&key, vec![], 4),
        (
            &key,
            vec![("n", Aggregate::CountStar), ("n", Aggregate::CountStar)],
            4,
        ),
    ] {
        assert!(matches!(
            group(&e, plan, key, &aggregates, max_groups),
            Err(ExecutionError::InvalidAggregation { .. })
        ));
    }
}

fn grow_on_device(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let parameters = Parameters::new().with("limit", 0).unwrap();
    let mut rng = Rng(0x5eed);
    // Starts at 8 groups (local-sized on a GPU) and grows to ~2000 as the
    // SQL path does: before a batch that could overflow the table.
    let batches: Vec<_> = (0..12)
        .map(|i| random_rows(&mut rng, 200 + 50 * i, 2000))
        .collect();
    let mut table = group(&e, plan, &key, &aggregates(&schema), 8).unwrap();
    let mut seen = Vec::new();
    for rows in &batches {
        let bound = table.groups_upper_bound().unwrap() + rows.len() as u64;
        if bound > u64::from(table.stats().max_groups) {
            table.grow(bound.next_power_of_two() as u32).unwrap();
            let stats = table.stats();
            assert_eq!(stats.capacity, stats.max_groups * 2);
            assert_eq!(
                stats.local_slots != 0,
                stats.max_groups <= 64 && e.client.name() != "cpu"
            );
        }
        let columns = Columns::new(rows);
        let batch = e.upload(&columns.batch()).unwrap();
        table.accumulate(&batch, &parameters).unwrap();
        seen.extend_from_slice(rows);
        if seen.len() < 1500 {
            // Intermediate materializations see every group so far.
            let expected = oracle(&seen);
            let result = table.materialize().unwrap().sorted();
            assert_eq!(result.columns, expected_columns(&expected));
        }
    }
    let expected = oracle(&seen);
    let result = table.materialize().unwrap().sorted();
    assert_eq!(
        result.keys,
        expected.iter().map(|(k, _)| *k).collect::<Vec<_>>()
    );
    assert_eq!(result.columns, expected_columns(&expected));
    assert!(table.stats().grows >= 3, "{:?}", table.stats());
    assert_eq!(table.stats().input_rows, seen.len() as u64);
    // Shrinking is rejected and leaves the table usable.
    assert!(matches!(
        table.grow(8),
        Err(ExecutionError::InvalidAggregation { .. })
    ));
    assert_eq!(table.materialize().unwrap().sorted(), result);
    // Same capacity (5 and 8 groups both take 16 slots): only the limit moves.
    let mut small = group(&e, plan, &key, &aggregates(&schema), 5).unwrap();
    small.grow(8).unwrap();
    assert_eq!((small.stats().capacity, small.stats().max_groups), (16, 8));
    assert_eq!(small.stats().grows, 0);
    // An overflowed table cannot be rescued by growing.
    let rows: Vec<_> = (0..10).map(|i| (Some(i), Some(i))).collect();
    let columns = Columns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    let mut table = group(&e, plan, &key, &aggregates(&schema), 4).unwrap();
    table.accumulate(&batch, &parameters).unwrap();
    assert!(matches!(
        table.grow(64),
        Err(ExecutionError::GroupLimitExceeded { max_groups: 4 })
    ));
}

/// Fused predicates, key and argument expressions against the oracle, with
/// NULL predicate results and NULL keys, over batches of different sizes.
fn filtered(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = schema();
    let key = prepare(&(col("k") + col("k")), &schema).unwrap();
    let x = prepare(&(col("x") * param("limit")), &schema).unwrap();
    let aggregates = vec![
        ("n", Aggregate::CountStar),
        ("valid", Aggregate::Count(x.clone())),
        ("sum", Aggregate::Sum(x.clone())),
        ("min", Aggregate::Min(x.clone())),
        ("max", Aggregate::Max(x)),
    ];
    // x >= -limit (NULL x rejects the row), then k < 5000 (NULL k rejects).
    let predicates = [
        prepare(&col("x").ge(param("limit") * param("limit")), &schema).unwrap(),
        prepare(
            &col("k").lt(param("limit") * param("limit") * param("limit")),
            &schema,
        )
        .unwrap(),
    ];
    let parameters = Parameters::new().with("limit", -3).unwrap();
    let mut rng = Rng(7);
    let batches: Vec<_> = [2000, 0, 513]
        .iter()
        .map(|&len| {
            random_rows(&mut rng, len, 100)
                .into_iter()
                .map(|(k, v)| (k.map(|k| k / 4), v.map(|v| v / 4)))
                .collect::<Vec<_>>()
        })
        .collect();
    let kept: Vec<_> = batches
        .iter()
        .flatten()
        .filter(|(k, v)| v.is_some_and(|v| v >= 9) && k.is_some_and(|k| k < -27))
        .map(|&(k, v)| (k.map(|k| k * 2), v.map(|v| v * -3)))
        .collect();
    let expected = oracle(&kept);
    let mut table = group(&e, plan, &key, &aggregates, 400).unwrap();
    let before = e.stats().kernel_launches;
    for rows in &batches {
        let columns = Columns::new(rows);
        let batch = e.upload(&columns.batch()).unwrap();
        table
            .accumulate_filtered(&batch, &predicates, &parameters)
            .unwrap();
    }
    let launches = e.stats().kernel_launches - before;
    if FUSION.get() {
        // One fused kernel per nonempty batch.
        assert_eq!(launches, 2);
        assert_eq!(table.stats().fused_batches, 2);
    } else {
        assert!(launches > 2);
        assert_eq!(table.stats().fused_batches, 0);
    }
    let result = table.materialize().unwrap().sorted();
    assert_eq!(
        result.keys,
        expected.iter().map(|(k, _)| *k).collect::<Vec<_>>()
    );
    assert_eq!(result.columns, expected_columns(&expected));
    assert_eq!(table.stats().batches, 3);
}

/// Checked overflow order: per batch, each predicate (only on rows the
/// earlier ones accept), then the key and arguments of accepted rows.
fn filtered_errors(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = schema();
    let parameters = Parameters::new().with("limit", 0).unwrap();
    let key = prepare(&(col("k") + col("k")), &schema).unwrap();
    let doubled = prepare(&(col("x") + col("x")), &schema).unwrap();
    let aggregates = [("s", Aggregate::Sum(doubled))];
    // k + k > limit overflows on row 3; x + x > limit overflows on row 2.
    let by_key = prepare(&(col("k") + col("k")).gt(param("limit")), &schema).unwrap();
    let by_x = prepare(&(col("x") + col("x")).gt(param("limit")), &schema).unwrap();
    let rows = [
        (Some(1), Some(1)),
        (Some(-1), Some(5)),
        (Some(2), Some(i32::MAX)),
        (Some(i32::MAX), Some(3)),
    ];
    let columns = Columns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    let run = |predicates: &[crate::KernelProgram]| {
        let mut table = group(&e, plan, &key, &aggregates, 8).unwrap();
        table
            .accumulate_filtered(&batch, predicates, &parameters)
            .unwrap();
        table.complete()
    };
    // The first predicate's overflow wins over the second's and the
    // argument's, even at a later row.
    assert!(matches!(
        run(&[by_key.clone(), by_x.clone()]),
        Err(ExecutionError::IntegerOverflow { row: 3 })
    ));
    assert!(matches!(
        run(&[by_x.clone(), by_key.clone()]),
        Err(ExecutionError::IntegerOverflow { row: 2 })
    ));
    // Row 1 is rejected by the first predicate, so the second one's
    // overflow there is not evaluated.
    let rows = [(Some(1), Some(1)), (Some(i32::MAX), Some(-5))];
    let columns = Columns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    let positive_x = prepare(&col("x").gt(param("limit")), &schema).unwrap();
    let mut table = group(&e, plan, &key, &aggregates, 8).unwrap();
    table
        .accumulate_filtered(&batch, &[positive_x.clone(), by_key.clone()], &parameters)
        .unwrap();
    let result = table.materialize().unwrap();
    assert_eq!(result.keys, [Some(2)]);
    assert_eq!(result.columns[0].1, [AggregateValue::I64(Some(2))]);
    // Key overflow of an accepted row is an argument-side error.
    let mut table = group(&e, plan, &key, &aggregates, 8).unwrap();
    table.accumulate_filtered(&batch, &[], &parameters).unwrap();
    assert!(matches!(
        table.complete(),
        Err(ExecutionError::IntegerOverflow { row: 1 })
    ));
    // Non-Bool predicates are rejected before any launch.
    let mut table = group(&e, plan, &key, &aggregates, 8).unwrap();
    assert!(matches!(
        table.accumulate_filtered(&batch, std::slice::from_ref(&key), &parameters),
        Err(ExecutionError::OutputType { .. })
    ));
    // Errors of an earlier batch are reported before a later batch's.
    let mut table = group(&e, plan, &key, &aggregates, 8).unwrap();
    let clean = [(Some(1), Some(1)), (Some(i32::MAX), Some(1))];
    let columns = Columns::new(&clean);
    let late = e.upload(&columns.batch()).unwrap();
    table
        .accumulate_filtered(&batch, std::slice::from_ref(&positive_x), &parameters)
        .unwrap();
    table
        .accumulate_filtered(&late, std::slice::from_ref(&positive_x), &parameters)
        .unwrap();
    assert!(matches!(
        table.complete(),
        Err(ExecutionError::IntegerOverflow { row: 1 })
    ));
    // Released inputs (their work waited for and checked by the caller)
    // keep their errors pending: still the earlier batch's, in row order.
    let mut table = group(&e, plan, &key, &aggregates, 8).unwrap();
    table
        .accumulate_filtered(&batch, std::slice::from_ref(&positive_x), &parameters)
        .unwrap();
    let first = table.stats().fused_batches;
    cubecl::future::block_on(e.client.sync_buffers(batch.handles().iter())).unwrap();
    table.release_inputs(first);
    table
        .accumulate_filtered(&late, std::slice::from_ref(&positive_x), &parameters)
        .unwrap();
    if first > 0 {
        assert_eq!(table.fused_inputs.len(), 1);
    }
    assert!(matches!(
        table.complete(),
        Err(ExecutionError::IntegerOverflow { row: 1 })
    ));
    // Without errors, the groups of every batch, released or not.
    let rows = [(Some(1), Some(1)), (Some(2), Some(3))];
    let columns = Columns::new(&rows);
    let small = e.upload(&columns.batch()).unwrap();
    let mut table = group(&e, plan, &key, &aggregates, 8).unwrap();
    for i in 0..3 {
        table
            .accumulate_filtered(&small, std::slice::from_ref(&positive_x), &parameters)
            .unwrap();
        if i < 2 {
            let through = table.stats().fused_batches;
            cubecl::future::block_on(e.client.sync_buffers(small.handles().iter())).unwrap();
            table.release_inputs(through);
        }
    }
    let result = table.materialize().unwrap().sorted();
    assert_eq!(result.keys, [Some(2), Some(4)]);
    assert_eq!(
        result.columns[0].1,
        [AggregateValue::I64(Some(6)), AggregateValue::I64(Some(18))]
    );
}

/// A program past the fused size limit takes the planes path, exactly.
fn large_program(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = schema();
    let key = prepare(&col("k"), &schema).unwrap();
    // 400 distinct additions: v_{j+1} = v_j + x (or + k), over 402 nodes.
    let mut chain = col("x");
    for j in 0..400 {
        chain = chain + if j % 2 == 0 { col("x") } else { col("k") };
    }
    let limits = crate::PrepareLimits {
        max_nodes: 4096,
        max_depth: 1024,
    };
    let v = crate::prepare_with_limits(&chain, &schema, limits).unwrap();
    let rows: Vec<_> = (0..1000)
        .map(|i| (Some(i % 7), (i % 5 != 0).then_some(i % 11)))
        .collect();
    let expected = oracle(
        &rows
            .iter()
            .map(|&(k, x)| (k, x.map(|x| 201 * x + 200 * k.unwrap())))
            .collect::<Vec<_>>(),
    );
    let columns = Columns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    let aggregates = [
        ("n", Aggregate::CountStar),
        ("valid", Aggregate::Count(v.clone())),
        ("sum", Aggregate::Sum(v.clone())),
        ("min", Aggregate::Min(v.clone())),
        ("max", Aggregate::Max(v)),
    ];
    let mut table = group(&e, plan, &key, &aggregates, 16).unwrap();
    table.accumulate(&batch, &Parameters::new()).unwrap();
    assert_eq!(table.stats().fused_batches, 0);
    let result = table.materialize().unwrap().sorted();
    assert_eq!(
        result.keys,
        expected.iter().map(|(k, _)| *k).collect::<Vec<_>>()
    );
    assert_eq!(result.columns, expected_columns(&expected));
}

/// Aggregates over separately prepared but equal arguments (as SQL planning
/// yields): they share one argument and its valid count, so the table is as
/// small as with one shared program, and the results are unchanged.
fn separately_prepared(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = schema();
    let key = prepare(&col("k"), &schema).unwrap();
    let x = || prepare(&col("x"), &schema).unwrap();
    let separate = vec![
        ("n", Aggregate::CountStar),
        ("valid", Aggregate::Count(x())),
        ("sum", Aggregate::Sum(x())),
        ("min", Aggregate::Min(x())),
        ("max", Aggregate::Max(x())),
    ];
    let shared =
        crate::group::group_table_bytes(std::slice::from_ref(&key), &aggregates(&schema), 400)
            .unwrap();
    assert_eq!(
        crate::group::group_table_bytes(std::slice::from_ref(&key), &separate, 400).unwrap(),
        shared
    );
    // A different argument (or root) still gets its own words.
    let other = vec![
        ("sum", Aggregate::Sum(x())),
        ("max", Aggregate::Max(prepare(&col("k"), &schema).unwrap())),
    ];
    let one = vec![("sum", Aggregate::Sum(x())), ("max", Aggregate::Max(x()))];
    assert!(
        crate::group::group_table_bytes(std::slice::from_ref(&key), &other, 400).unwrap()
            > crate::group::group_table_bytes(std::slice::from_ref(&key), &one, 400).unwrap()
    );
    let parameters = Parameters::new().with("limit", 0).unwrap();
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let rows = random_rows(&mut rng, 5000, 300);
    let expected = oracle(&rows);
    let mut table = group(&e, plan, &key, &separate, 400).unwrap();
    let columns = Columns::new(&rows);
    table
        .accumulate(&e.upload(&columns.batch()).unwrap(), &parameters)
        .unwrap();
    let result = table.materialize().unwrap().sorted();
    assert_eq!(
        result.keys,
        expected.iter().map(|(k, _)| *k).collect::<Vec<_>>()
    );
    assert_eq!(result.columns, expected_columns(&expected));
}

/// One row of the multi-column key tests: keys a (nullable), b, c
/// (nullable) and argument x (nullable).
type WideRow = ([Option<i32>; 3], Option<i32>);

fn wide_schema() -> Schema {
    Schema::from_fields(
        &[
            Field::new("a", DataType::I32).with_nullable(true),
            Field::new("b", DataType::I32),
            Field::new("c", DataType::I32).with_nullable(true),
            Field::new("x", DataType::I32).with_nullable(true),
        ],
        &[Field::new("limit", DataType::I32)],
    )
    .unwrap()
}

/// `distinct` values per key column, with -1 (the empty-key bits), the I32
/// extremes and NULL (for a and c) mixed in.
fn wide_rows(rng: &mut Rng, len: usize, distinct: u64) -> Vec<WideRow> {
    let key = |rng: &mut Rng, nullable: bool| match rng.below(16) {
        0 if nullable => None,
        1 => Some(-1),
        2 => Some(if rng.below(2) == 0 {
            i32::MIN
        } else {
            i32::MAX
        }),
        _ => Some(rng.below(distinct) as i32 * 31 - 7),
    };
    (0..len)
        .map(|_| {
            let keys = [key(rng, true), key(rng, false), key(rng, true)];
            let x = (rng.below(8) != 0).then(|| (rng.next() as i32) >> 4);
            (keys, x)
        })
        .collect()
}

/// Tuple oracle over the key columns `used` (indices into a, b, c), ordered
/// like `GroupedResult::sorted`.
fn wide_oracle(rows: &[WideRow], used: &[usize]) -> Vec<(Vec<Option<i32>>, Oracle)> {
    let mut groups: BTreeMap<Vec<(bool, Option<i32>)>, Oracle> = BTreeMap::new();
    for (keys, value) in rows {
        let key = used.iter().map(|&i| (keys[i].is_none(), keys[i])).collect();
        let g = groups.entry(key).or_default();
        g.rows += 1;
        if let Some(v) = *value {
            g.valid += 1;
            g.sum += i64::from(v);
            g.min = Some(g.min.map_or(v, |m| m.min(v)));
            g.max = Some(g.max.map_or(v, |m| m.max(v)));
        }
    }
    groups
        .into_iter()
        .map(|(k, g)| (k.into_iter().map(|(_, v)| v).collect(), g))
        .collect()
}

struct WideColumns {
    keys: [Vec<i32>; 3],
    valid: [Vec<u32>; 3],
    x: Vec<i32>,
    x_valid: Vec<u32>,
}
impl WideColumns {
    fn new(rows: &[WideRow]) -> Self {
        let column = |i: usize| rows.iter().map(|r| r.0[i].unwrap_or(-1)).collect();
        let valid = |i: usize| rows.iter().map(|r| u32::from(r.0[i].is_some())).collect();
        Self {
            keys: [column(0), column(1), column(2)],
            valid: [valid(0), valid(1), valid(2)],
            x: rows.iter().map(|r| r.1.unwrap_or(0)).collect(),
            x_valid: rows.iter().map(|r| u32::from(r.1.is_some())).collect(),
        }
    }
    fn batch(&self) -> Batch<'_> {
        let nullable = |i: usize| ColumnData::NullableI32 {
            values: &self.keys[i],
            validity: &self.valid[i],
        };
        Batch::new(self.x.len())
            .with_column("a", nullable(0))
            .unwrap()
            .with_column("b", ColumnData::I32(&self.keys[1]))
            .unwrap()
            .with_column("c", nullable(2))
            .unwrap()
            .with_column(
                "x",
                ColumnData::NullableI32 {
                    values: &self.x,
                    validity: &self.x_valid,
                },
            )
            .unwrap()
    }
}

fn wide_group(
    e: &Executor,
    plan: Plan,
    keys: &[crate::KernelProgram],
    max_groups: u32,
) -> crate::DeviceGroupTable {
    let mut table = e
        .group_table_keys(keys, &aggregates(&wide_schema()), max_groups)
        .unwrap();
    table.set_fusion(FUSION.get());
    match plan {
        Plan::Auto => {}
        Plan::Global => table.set_local_plan(0, 0),
        Plan::Local(slots, tiles) => table.set_local_plan(slots, tiles),
    }
    table
}

fn assert_wide(result: crate::GroupedResult, expected: &[(Vec<Option<i32>>, Oracle)]) {
    let result = result.sorted();
    let keys: Vec<_> = (0..result.keys.len()).map(|row| result.key(row)).collect();
    assert_eq!(
        keys,
        expected.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>()
    );
    let expected: Vec<_> = expected
        .iter()
        .map(|(k, g)| (k.first().copied().flatten(), g.clone()))
        .collect();
    assert_eq!(result.columns, expected_columns(&expected));
}

/// Multi-column keys (C2): two and three columns, nullable or not, over
/// batches of different sizes, with -1 and NULL in each column.
fn multi_keys(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = wide_schema();
    let parameters = Parameters::new().with("limit", 0).unwrap();
    let names = ["a", "b", "c"];
    let mut rng = Rng(0xc2c2);
    let batches: Vec<_> = [1000, 0, 4097, 1, 257]
        .iter()
        .map(|&len| wide_rows(&mut rng, len, 6))
        .collect();
    let all: Vec<_> = batches.iter().flatten().copied().collect();
    for used in [&[0, 1][..], &[1, 2], &[2, 0, 1], &[1, 1]] {
        let keys: Vec<_> = used
            .iter()
            .map(|&i| prepare(&col(names[i]), &schema).unwrap())
            .collect();
        let mut table = wide_group(&e, plan, &keys, 2000);
        for rows in &batches {
            let columns = WideColumns::new(rows);
            let batch = e.upload(&columns.batch()).unwrap();
            table.accumulate(&batch, &parameters).unwrap();
        }
        let expected = wide_oracle(&all, used);
        assert_wide(table.materialize().unwrap(), &expected);
        assert_eq!(table.stats().input_rows, all.len() as u64);

        // Filtered (x >= limit) and selected accumulation agree.
        let predicate = prepare(&col("x").ge(param("limit")), &schema).unwrap();
        let kept: Vec<_> = all
            .iter()
            .copied()
            .filter(|r| r.1.is_some_and(|x| x >= 0))
            .collect();
        let expected = wide_oracle(&kept, used);
        let columns = WideColumns::new(&all);
        let batch = e.upload(&columns.batch()).unwrap();
        let mut table = wide_group(&e, plan, &keys, 2000);
        table
            .accumulate_filtered(&batch, std::slice::from_ref(&predicate), &parameters)
            .unwrap();
        assert_wide(table.materialize().unwrap(), &expected);
        let selection = e.select_resident(&predicate, &batch, &parameters).unwrap();
        let mut table = wide_group(&e, plan, &keys, 2000);
        table
            .accumulate_selected(&batch, &selection, &parameters)
            .unwrap();
        assert_wide(table.materialize().unwrap(), &expected);
    }
}

/// Rows grouped by the numbers two maps give their keys: NULL and any key the
/// maps have no row for drop out, also one a whole turn of the words away.
fn star(device: Device, plan: Plan) {
    use crate::group::{Numbers, StarMap};
    let e = Executor::new(device.client()).unwrap();
    let schema = wide_schema();
    let mut rng = Rng(0x57a2);
    let key = |name| prepare(&col(name), &schema).unwrap();
    let parameters = Parameters::new().with("limit", -5).unwrap();
    let predicate = prepare(&col("x").ge(param("limit")), &schema).unwrap();
    let special = [None, Some(i32::MIN), Some(i32::MAX), Some(-41), Some(1000)];
    let mut key_of = |low: i32, places: u64| match rng.below(8) {
        0 => special[rng.below(5) as usize],
        _ => Some(low + rng.below(places) as i32),
    };
    let rows: Vec<WideRow> = (0..5000)
        .map(|i| {
            let x = (i % 11 != 0).then_some(i % 40 - 20);
            ([key_of(-40, 60), Some(0), key_of(100, 900)], x)
        })
        .collect();
    // 7 numbers from -40, and 500 from 100, some keys without a row.
    let small: Vec<u8> = (0..50).map(|i| (i * 3 % 8) as u8).chain([0]).collect();
    let large: Vec<u16> = (0..900_u32)
        .map(|i| (i * 7 % 501) as u16)
        .chain([0])
        .collect();
    let number = |key: Option<i32>, low: i32, numbers: &[u16]| {
        let place = i64::from(key?) - i64::from(low);
        let number = *numbers.get(usize::try_from(place).ok()?)?;
        (number != 0).then(|| i32::from(number) - 1)
    };
    let bytes: Vec<u16> = small.iter().map(|&n| u16::from(n)).collect();
    let mut expected = vec![];
    for &([a, _, c], x) in rows.iter().filter(|r| r.1.is_some_and(|x| x >= -5)) {
        if let (Some(a), Some(c)) = (number(a, -40, &bytes), number(c, 100, &large)) {
            expected.push((Some(a + 7 * c), x));
        }
    }
    let map = |name, numbers, low, weight| StarMap {
        key: key(name),
        numbers,
        low,
        weight,
    };
    // Either may be looked up first.
    for swap in [false, true] {
        let mut maps = vec![
            map("a", Numbers::Bytes(small.clone()), -40, 1),
            map("c", Numbers::Words(large.clone()), 100, 7),
        ];
        if swap {
            maps.reverse();
        }
        let mut table = e.star_table(maps, &aggregates(&schema), 16).unwrap();
        match plan {
            Plan::Auto => {}
            Plan::Global => table.set_local_plan(0, 0),
            Plan::Local(slots, tiles) => table.set_local_plan(slots, tiles),
        }
        for rows in rows.chunks(700) {
            let bound = table.groups_upper_bound().unwrap() + rows.len() as u64;
            if bound > u64::from(table.stats().max_groups) {
                table.grow(bound.next_power_of_two() as u32).unwrap();
            }
            let columns = WideColumns::new(rows);
            let batch = e.upload(&columns.batch()).unwrap();
            table
                .accumulate_filtered(&batch, std::slice::from_ref(&predicate), &parameters)
                .unwrap();
        }
        let expected = oracle(&expected);
        let result = table.materialize().unwrap().sorted();
        let words: Vec<_> = expected.iter().map(|(k, _)| *k).collect();
        assert_eq!(result.keys, words);
        assert_eq!(result.columns, expected_columns(&expected));
    }
}

/// Wide tables grow on the device, keep their groups, and report a full
/// table as a group limit error.
fn multi_key_grow(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = wide_schema();
    let parameters = Parameters::new().with("limit", 0).unwrap();
    let keys = [
        prepare(&col("a"), &schema).unwrap(),
        prepare(&col("c"), &schema).unwrap(),
    ];
    let mut rng = Rng(0x9e0);
    let batches: Vec<_> = (0..10)
        .map(|i| wide_rows(&mut rng, 300 + 40 * i, 40))
        .collect();
    let mut table = wide_group(&e, plan, &keys, 8);
    let mut seen = Vec::new();
    for rows in &batches {
        let bound = table.groups_upper_bound().unwrap() + rows.len() as u64;
        if bound > u64::from(table.stats().max_groups) {
            table.grow(bound.next_power_of_two() as u32).unwrap();
        }
        let columns = WideColumns::new(rows);
        let batch = e.upload(&columns.batch()).unwrap();
        table.accumulate(&batch, &parameters).unwrap();
        seen.extend_from_slice(rows);
        table.adapt_local_plan();
    }
    assert!(table.stats().grows >= 2, "{:?}", table.stats());
    assert_wide(table.materialize().unwrap(), &wide_oracle(&seen, &[0, 2]));
    // 10 distinct pairs into a table for 4.
    let rows: Vec<WideRow> = (0..10).map(|i| ([Some(i), Some(0), None], None)).collect();
    let columns = WideColumns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    let mut table = wide_group(&e, plan, &keys, 4);
    table.accumulate(&batch, &parameters).unwrap();
    assert!(matches!(
        table.materialize(),
        Err(ExecutionError::GroupLimitExceeded { max_groups: 4 })
    ));
    // Key validation.
    let f = prepare(
        &col("f"),
        &Schema::new(&[("f", DataType::F32)], &[]).unwrap(),
    )
    .unwrap();
    for keys in [vec![], vec![keys[0].clone(), f], vec![keys[0].clone(); 17]] {
        assert!(matches!(
            e.group_table_keys(&keys, &[("n", Aggregate::CountStar)], 4),
            Err(ExecutionError::InvalidAggregation { .. })
        ));
    }
}

/// A wide-key claimant that stalls between its claim and publishing its
/// words (as a preempted CPU thread does) makes rows of the same key wait,
/// not report the table full.
fn stalled_claims(device: Device, plan: Plan) {
    let e = Executor::new(device.client()).unwrap();
    let schema = wide_schema();
    let parameters = Parameters::new().with("limit", 0).unwrap();
    let names = ["a", "b", "c"];
    let rows = wide_rows(&mut Rng(0x57a1), 4097, 6);
    let used = [0, 1];
    let keys: Vec<_> = used
        .iter()
        .map(|&i| prepare(&col(names[i]), &schema).unwrap())
        .collect();
    let mut table = wide_group(&e, plan, &keys, 2000);
    table.set_claim_delay(200_000);
    let columns = WideColumns::new(&rows);
    let batch = e.upload(&columns.batch()).unwrap();
    table.accumulate(&batch, &parameters).unwrap();
    assert_wide(table.materialize().unwrap(), &wide_oracle(&rows, &used));
}

macro_rules! backends {
    ($($name:ident),* $(,)?) => {
        mod cpu {
            $(
                #[cfg(feature = "cpu")]
                #[test]
                fn $name() {
                    // The CPU backend's shared atomics are very slow: the
                    // forced local plans run in `cpu_local_paths` on small
                    // inputs only.
                    for fusion in [true, false] {
                        super::FUSION.set(fusion);
                        for plan in [super::Plan::Auto, super::Plan::Global] {
                            super::$name(cubecl::Device::cpu().unwrap(), plan);
                        }
                    }
                }
            )*
        }
        mod metal {
            $(
                #[cfg(all(feature = "metal", target_vendor = "apple"))]
                #[test]
                fn $name() {
                    for fusion in [true, false] {
                        super::FUSION.set(fusion);
                        for plan in super::PLANS {
                            super::$name(
                                cubecl::Device::metal(Default::default()).unwrap(),
                                plan,
                            );
                        }
                    }
                }
            )*
        }
    };
}
backends!(
    random_batches,
    selected,
    one_hot_group,
    many_groups,
    limits_and_errors,
    grow_on_device,
    filtered,
    filtered_errors,
    large_program,
    separately_prepared,
    multi_keys,
    multi_key_grow,
    star,
    stalled_claims
);

/// The local path, including spills to the global table, on the CPU backend.
#[cfg(feature = "cpu")]
#[test]
fn cpu_local_paths() {
    for fusion in [true, false] {
        FUSION.set(fusion);
        for plan in [Plan::Local(4, 3), Plan::Local(256, 16)] {
            random_batches(Device::cpu().unwrap(), plan);
            limits_and_errors(Device::cpu().unwrap(), plan);
            filtered(Device::cpu().unwrap(), plan);
            multi_keys(Device::cpu().unwrap(), plan);
        }
    }
}
