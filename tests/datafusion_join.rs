//! SQL inner (D1), semi and anti (D3), outer and filtered (D4) equi-joins on
//! the device against DataFusion's own join.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{
    Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch, StringArray, StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, CubeAggregateExec, CubeGroupAggregateExec, CubeHashJoinExec, Placement,
        register,
    },
};
use datafusion::{
    arrow::{
        compute::concat_batches,
        util::display::{ArrayFormatter, FormatOptions},
    },
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable, joins::HashJoinExec},
    prelude::{SessionConfig, SessionContext},
};
use futures::StreamExt;
use std::sync::Arc;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn dim_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("d_key", DataType::Int64, true),
        Field::new("d_k2", DataType::Int32, false),
        Field::new("d_date", DataType::Date32, true),
        Field::new("d_dec", DataType::Decimal128(12, 2), true),
        Field::new("d_name", DataType::Utf8, true),
    ]))
}

fn fact_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("f_key", DataType::Int64, true),
        Field::new("f_k2", DataType::Int32, false),
        Field::new("f_date", DataType::Date32, true),
        Field::new("f_dec", DataType::Decimal128(12, 2), true),
        Field::new("f_val", DataType::Int32, true),
        Field::new("f_s", DataType::Utf8View, true),
    ]))
}

/// The dimension: `rows` rows, `d_key` unique (one NULL) and large values,
/// `d_date`/`d_dec` with repeats.
fn dim(rows: usize) -> RecordBatch {
    let key: Int64Array = (0..rows as i64)
        .map(|i| (i != 3).then_some(i * 0x1_0000_0001 - 500))
        .collect();
    let k2: Int32Array = (0..rows as i32).map(|i| i % 3).collect();
    let date: Date32Array = (0..rows as i32)
        .map(|i| (i % 7 != 0).then_some(9000 + i % 50))
        .collect();
    let dec = Decimal128Array::from(
        (0..rows as i128)
            .map(|i| (i % 5 != 0).then_some(-1234 + (i % 40) * 25))
            .collect::<Vec<_>>(),
    )
    .with_precision_and_scale(12, 2)
    .unwrap();
    let name: StringArray = (0..rows)
        .map(|i| (i % 11 != 0).then(|| format!("n{i}")))
        .collect();
    RecordBatch::try_new(
        dim_schema(),
        vec![
            Arc::new(key),
            Arc::new(k2),
            Arc::new(date),
            Arc::new(dec),
            Arc::new(name),
        ],
    )
    .unwrap()
}

/// Fact batches: keys mostly hitting the dimension, some misses and NULLs.
fn fact(rows: usize, per_batch: usize, dim_rows: usize, seed: u64) -> Vec<RecordBatch> {
    let mut rng = Rng(seed | 1);
    let mut out = Vec::new();
    let mut start = 0;
    while start < rows {
        let n = per_batch.min(rows - start);
        let mut key = Vec::new();
        let mut k2 = Vec::new();
        let mut date = Vec::new();
        let mut dec = Vec::new();
        let mut val = Vec::new();
        let mut s = Vec::new();
        for _ in 0..n {
            let r = rng.next();
            let i = (r % (dim_rows as u64 + 20)) as i64;
            key.push(match (r >> 20) % 30 {
                0 => None,
                _ => Some(i * 0x1_0000_0001 - 500),
            });
            k2.push(((r >> 30) % 3) as i32);
            date.push((!(r >> 34).is_multiple_of(13)).then_some(9000 + ((r >> 38) % 60) as i32));
            dec.push(
                (!(r >> 44).is_multiple_of(9)).then_some(-1234 + ((r >> 48) % 45) as i128 * 25),
            );
            val.push((!(r >> 52).is_multiple_of(17)).then_some((r >> 40) as i32 % 1000));
            s.push((!(r >> 56).is_multiple_of(5)).then(|| format!("s{}", r % 97)));
        }
        out.push(
            RecordBatch::try_new(
                fact_schema(),
                vec![
                    Arc::new(Int64Array::from(key)),
                    Arc::new(Int32Array::from(k2)),
                    Arc::new(Date32Array::from(date)),
                    Arc::new(
                        Decimal128Array::from(dec)
                            .with_precision_and_scale(12, 2)
                            .unwrap(),
                    ),
                    Arc::new(Int32Array::from(val)),
                    Arc::new(StringViewArray::from_iter(s)),
                ],
            )
            .unwrap(),
        );
        start += n;
    }
    out
}

fn context(partitions: usize, executor: Option<Executor>) -> SessionContext {
    context_with(partitions, executor, true)
}

fn context_with(partitions: usize, executor: Option<Executor>, fusion: bool) -> SessionContext {
    context_config(
        SessionConfig::new().with_target_partitions(partitions),
        executor,
        fusion,
        (true, false),
        true,
    )
}

/// `partitions` partitions, with every hash join planned in Partitioned
/// mode (both sides hash-repartitioned on the keys).
fn partitioned_context(
    partitions: usize,
    executor: Option<Executor>,
    place_partitioned: bool,
) -> SessionContext {
    partitioned_context_with(partitions, executor, place_partitioned, false)
}

/// [`partitioned_context`], placing Partitioned semi and anti joins when
/// `semi` even if the others stay on CPU.
fn partitioned_context_with(
    partitions: usize,
    executor: Option<Executor>,
    place_partitioned: bool,
    semi: bool,
) -> SessionContext {
    let mut config = SessionConfig::new().with_target_partitions(partitions);
    let optimizer = &mut config.options_mut().optimizer;
    optimizer.hash_join_single_partition_threshold = 0;
    optimizer.hash_join_single_partition_threshold_rows = 0;
    context_config(config, executor, true, (place_partitioned, semi), true)
}

fn context_config(
    config: SessionConfig,
    executor: Option<Executor>,
    fusion: bool,
    (place_partitioned, semi): (bool, bool),
    chains: bool,
) -> SessionContext {
    let partitions = config.target_partitions();
    let ctx = match executor {
        Some(executor) => SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                AdapterOptions::with_executor(executor)
                    .with_join_placement(Placement::Device)
                    .with_group_aggregate_placement(Placement::Device)
                    .with_group_fusion(fusion)
                    .with_partitioned_joins(place_partitioned)
                    .with_partitioned_semi_joins(semi)
                    .with_join_chains(chains),
            )
            .build(),
        ),
        None => SessionContext::new_with_config(config),
    };
    let dim_rows = 1500;
    let facts = fact(40_000, 4096, dim_rows, 17);
    let mut fact_parts = vec![Vec::new(); partitions];
    for (i, batch) in facts.into_iter().enumerate() {
        fact_parts[i % partitions].push(batch);
    }
    ctx.register_table(
        "dim",
        Arc::new(MemTable::try_new(dim_schema(), vec![vec![dim(dim_rows)]]).unwrap()),
    )
    .unwrap();
    ctx.register_table(
        "fact",
        Arc::new(MemTable::try_new(fact_schema(), fact_parts).unwrap()),
    )
    .unwrap();
    // The dimension in many batches: a left semi/anti join keeps them apart.
    let whole = dim(dim_rows);
    let batches = (0..dim_rows)
        .step_by(97)
        .map(|start| whole.slice(start, 97.min(dim_rows - start)))
        .collect();
    ctx.register_table(
        "dimb",
        Arc::new(MemTable::try_new(dim_schema(), vec![batches]).unwrap()),
    )
    .unwrap();
    ctx
}

fn find<T: ExecutionPlan + 'static>(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<T>()) + plan.children().into_iter().map(find::<T>).sum::<usize>()
}

/// Rows formatted and sorted, so join output order does not matter.
async fn run(ctx: &SessionContext, sql: &str) -> (Arc<dyn ExecutionPlan>, Vec<String>) {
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
        let columns: Vec<_> = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap())
            .collect();
        for row in 0..batch.num_rows() {
            rows.push(
                columns
                    .iter()
                    .map(|c| c.value(row).to_string())
                    .collect::<Vec<_>>()
                    .join("|"),
            );
        }
    }
    rows.sort_unstable();
    (plan, rows)
}

const QUERIES: &[(&str, usize)] = &[
    // Unique Int64 key, Utf8 and Utf8View payloads.
    (
        "SELECT f_val, d_name, f_s FROM fact JOIN dim ON f_key = d_key",
        1,
    ),
    // Two keys (Int64, Int32).
    (
        "SELECT f_val, d_k2, d_name FROM fact JOIN dim ON f_key = d_key AND f_k2 = d_k2",
        1,
    ),
    // Date32 key: duplicate build keys, many pairs per probe row.
    (
        "SELECT f_val, d_name, d_date FROM fact JOIN dim ON f_date = d_date WHERE f_val < 40",
        1,
    ),
    // Decimal key with duplicates.
    (
        "SELECT f_dec, d_name FROM fact JOIN dim ON f_dec = d_dec WHERE f_val > 950",
        1,
    ),
    // A join below a CPU aggregate, and a filtered build side.
    (
        "SELECT d_k2, count(*), sum(f_val) FROM fact JOIN dim ON f_key = d_key WHERE d_name LIKE 'n1%' GROUP BY d_k2",
        1,
    ),
    // Two joins: fact x dim x dim.
    (
        "SELECT a.d_name, b.d_name, f_val FROM fact JOIN dim a ON f_key = a.d_key JOIN dim b ON f_date = b.d_date WHERE f_val < 20",
        2,
    ),
    // Only build columns in the output, and no output columns at all.
    ("SELECT d_name FROM fact JOIN dim ON f_key = d_key", 1),
    ("SELECT count(*) FROM fact JOIN dim ON f_key = d_key", 1),
];

async fn semantics(executor: Executor) {
    for partitions in [1, 4] {
        let cpu = context(partitions, None);
        let device = context(partitions, Some(executor.clone()));
        for &(sql, joins) in QUERIES {
            let (_, expected) = run(&cpu, sql).await;
            let (plan, actual) = run(&device, sql).await;
            let shown = displayable(plan.as_ref()).indent(true).to_string();
            assert_eq!(find::<CubeHashJoinExec>(&plan), joins, "{sql}\n{shown}");
            assert_eq!(find::<HashJoinExec>(&plan), 0, "{sql}\n{shown}");
            assert!(!expected.is_empty(), "{sql}");
            assert_eq!(actual.len(), expected.len(), "{sql}\n{shown}");
            assert_eq!(actual, expected, "{sql}\n{shown}");
        }
    }
}

/// Unsupported joins stay on CPU: keys of other types, and NULL-aware anti
/// joins (`NOT IN`).
async fn placement(executor: Executor) {
    let device = context(1, Some(executor));
    for sql in [
        "SELECT f_val FROM fact JOIN dim ON f_s = d_name",
        "SELECT d_name FROM dim WHERE d_key NOT IN (SELECT f_key FROM fact WHERE f_val > 500)",
    ] {
        let cpu = context(1, None);
        let (_, expected) = run(&cpu, sql).await;
        let (plan, actual) = run(&device, sql).await;
        assert_eq!(find::<CubeHashJoinExec>(&plan), 0, "{sql}");
        assert_eq!(actual, expected, "{sql}");
    }
}

fn first<T: ExecutionPlan + 'static>(plan: &Arc<dyn ExecutionPlan>) -> Option<&T> {
    if let Some(found) = plan.downcast_ref::<T>() {
        return Some(found);
    }
    plan.children().into_iter().find_map(first::<T>)
}

/// D0: aggregates above joins get proven row bounds and run on the device.
/// With unique build keys the bound is the probe side's rows; otherwise the
/// product of both sides.
async fn bounds(executor: Executor) {
    const FACT: u64 = 40_000;
    const DIM: u64 = 1500;
    let cpu = context(1, None);
    let device = context(1, Some(executor));
    for (sql, bound) in [
        // d_key is unique in the snapshot (NULL ignored).
        (
            "SELECT f_k2, count(*), sum(f_val) FROM fact JOIN dim ON f_key = d_key GROUP BY f_k2",
            FACT,
        ),
        // (d_key, d_k2) is unique because d_key is.
        (
            "SELECT f_k2, count(f_val), min(f_val) FROM fact JOIN dim ON f_key = d_key AND f_k2 = d_k2 GROUP BY f_k2",
            FACT,
        ),
        // A filter keeps the build keys unique.
        (
            "SELECT d_k2, sum(f_val) FROM fact JOIN dim ON f_key = d_key WHERE d_name LIKE 'n1%' GROUP BY d_k2",
            FACT,
        ),
        // d_date repeats: the bound is the product.
        (
            "SELECT f_k2, count(*) FROM fact JOIN dim ON f_date = d_date GROUP BY f_k2",
            FACT * DIM,
        ),
        // Join of a join: both builds unique.
        (
            "SELECT f_k2, count(*) FROM fact JOIN dim a ON f_key = a.d_key JOIN (SELECT d_key AS k FROM dim WHERE d_k2 = 1) b ON f_key = b.k GROUP BY f_k2",
            FACT,
        ),
        // The aggregate's group keys are unique: a build side of grouped rows.
        (
            "SELECT f_k2, count(*) FROM fact JOIN (SELECT d_k2 AS g, max(d_key) AS m FROM dim GROUP BY d_k2) x ON f_k2 = x.g GROUP BY f_k2",
            FACT,
        ),
    ] {
        let (_, expected) = run(&cpu, sql).await;
        let (plan, actual) = run(&device, sql).await;
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        assert_eq!(actual, expected, "{sql}");
        let exec = first::<CubeGroupAggregateExec>(&plan)
            .unwrap_or_else(|| panic!("grouped aggregate not placed: {sql}\n{shown}"));
        assert_eq!(exec.inspection().input_upper_bound, bound, "{sql}\n{shown}");
        // Unique build keys of an inner device join fuse the lookup into the
        // aggregate (D2), and so does the semi join of the last query (D3).
        let fused = shown.contains("join_lookup=fused");
        assert_eq!(fused, bound == FACT, "{sql}\n{shown}");
    }
    let sql = "SELECT count(*), sum(f_val), max(f_k2) FROM fact JOIN dim ON f_key = d_key";
    let (_, expected) = run(&cpu, sql).await;
    let (plan, actual) = run(&device, sql).await;
    assert_eq!(actual, expected);
    assert!(first::<CubeAggregateExec>(&plan).is_some());
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        shown.contains(&format!("input_upper_bound={FACT},")),
        "{shown}"
    );
}

/// D2: probe -> lookup -> aggregate with the pairs kept on the device. The
/// aggregate reads build columns (keys, arguments, filters) gathered on the
/// device; unmatched and NULL-key probe rows never reach the table.
async fn fused(executor: Executor) {
    let cpu = context(1, None);
    // The hash kernel evaluates the match flag and filters (default), or
    // they run as a selection chain over the same gathered planes.
    for fusion in [true, false] {
        let device = context_with(1, Some(executor.clone()), fusion);
        for sql in [
            // Group key from the build side.
            "SELECT d_k2, count(*), sum(f_val), min(f_val) FROM fact JOIN dim ON f_key = d_key GROUP BY d_k2",
            // Build-side arguments (Int32, Date32 days) and a NULL-able build key.
            "SELECT f_k2, count(d_date), min(d_k2), max(d_k2), sum(d_k2) FROM fact JOIN dim ON f_key = d_key GROUP BY f_k2",
            // Expressions over both sides' columns in the arguments.
            "SELECT f_k2, sum(f_val + d_k2), count(f_val - d_k2), max(f_val * d_k2) FROM fact JOIN dim ON f_key = d_key GROUP BY f_k2",
            // A build-side group key with a probe-side argument over 4 batches.
            "SELECT d_k2, count(f_date), min(f_val) FROM fact JOIN dim ON f_key = d_key GROUP BY d_k2",
            // Two-column join key.
            "SELECT d_k2, count(*), sum(f_val) FROM fact JOIN dim ON f_key = d_key AND f_k2 = d_k2 GROUP BY d_k2",
        ] {
            let sql = format!("{sql} ORDER BY 1");
            let (_, expected) = run(&cpu, &sql).await;
            let (plan, actual) = run(&device, &sql).await;
            let shown = displayable(plan.as_ref()).indent(true).to_string();
            assert!(shown.contains("join_lookup=fused"), "{sql}\n{shown}");
            assert!(!expected.is_empty(), "{sql}");
            assert_eq!(actual, expected, "{sql}\n{shown}");
        }
    }
}

/// D3: EXISTS / NOT EXISTS / IN as device semi and anti joins, with the
/// build on either side, duplicate and NULL keys, and several probe
/// partitions (left joins: the last probe stream emits the build rows).
async fn semi_anti(executor: Executor) {
    let mut seen = std::collections::BTreeSet::new();
    for partitions in [1, 4] {
        let cpu = context(partitions, None);
        let device = context(partitions, Some(executor.clone()));
        for sql in [
            // Probe the small dimension with the fact table.
            "SELECT f_val, f_s FROM fact WHERE EXISTS (SELECT 1 FROM dim WHERE d_key = f_key)",
            "SELECT f_val, f_key FROM fact WHERE NOT EXISTS (SELECT 1 FROM dim WHERE d_key = f_key)",
            // Duplicate build keys; two-column keys.
            "SELECT f_val FROM fact WHERE EXISTS (SELECT 1 FROM dim WHERE d_date = f_date) AND f_val < 100",
            "SELECT f_val FROM fact WHERE NOT EXISTS (SELECT 1 FROM dim WHERE d_key = f_key AND d_k2 = f_k2)",
            // Build rows that some fact row matches (or none does).
            "SELECT d_name, d_key FROM dim WHERE EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val < 50)",
            "SELECT d_name, d_date FROM dim WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val < 50)",
            "SELECT d_name FROM dim WHERE d_date IN (SELECT f_date FROM fact WHERE f_val > 990)",
            "SELECT d_dec FROM dim WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_dec = d_dec AND f_val > 900)",
            // Semi and anti joins below device aggregates.
            "SELECT f_k2, count(*), sum(f_val) FROM fact WHERE EXISTS (SELECT 1 FROM dim WHERE d_date = f_date AND d_k2 = 1) GROUP BY f_k2",
            "SELECT f_k2, count(f_val), min(f_val) FROM fact WHERE NOT EXISTS (SELECT 1 FROM dim WHERE d_key = f_key) GROUP BY f_k2",
            "SELECT count(*), sum(f_val) FROM fact WHERE EXISTS (SELECT 1 FROM dim WHERE d_key = f_key)",
        ] {
            let (_, expected) = run(&cpu, sql).await;
            let (plan, actual) = run(&device, sql).await;
            let shown = displayable(plan.as_ref()).indent(true).to_string();
            assert_eq!(find::<HashJoinExec>(&plan), 0, "{sql}\n{shown}");
            assert!(find::<CubeHashJoinExec>(&plan) > 0, "{sql}\n{shown}");
            for ty in ["LeftSemi", "LeftAnti", "RightSemi", "RightAnti"] {
                if shown.contains(&format!("join_type={ty}")) {
                    seen.insert(ty);
                }
            }
            // An aggregate that takes over the probe runs it itself.
            if !shown.contains("CubeGroupAggregateExec") && !shown.contains("CubeAggregateExec") {
                assert!(metric(&plan, "join_probe_device_ns") > 0, "{sql}\n{shown}");
            }
            assert!(!expected.is_empty(), "{sql}");
            assert_eq!(actual, expected, "{sql}\n{shown}");
        }
    }
    assert_eq!(seen.len(), 4, "{seen:?}");
}

/// Left semi/anti joins that mark build rows on the device concatenate only
/// the build side's key and device filter columns, and take the emitted rows
/// from the collected batches: keys and filter columns at other positions,
/// marks across batch boundaries, no row kept, every row kept, and an empty
/// build side.
async fn semi_anti_segments(executor: Executor) {
    for partitions in [1, 4] {
        // Keep the many-batch `dimb` on the build side.
        let config = || {
            let mut config = SessionConfig::new().with_target_partitions(partitions);
            config.options_mut().optimizer.join_reordering = false;
            config
        };
        let cpu = context_config(config(), None, true, (true, false), true);
        let device = context_config(config(), Some(executor.clone()), true, (true, false), true);
        for (sql, nonempty) in [
            (
                "SELECT d_name, d_key FROM dimb WHERE EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val < 50)",
                true,
            ),
            (
                "SELECT d_name, d_date, d_dec FROM dimb WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val < 50)",
                true,
            ),
            // Key in the third column.
            (
                "SELECT d_dec, d_name FROM dimb WHERE d_date IN (SELECT f_date FROM fact WHERE f_val > 990)",
                true,
            ),
            // Device filter over build columns after the key.
            (
                "SELECT d_name, d_k2 FROM dimb WHERE EXISTS (SELECT 1 FROM fact WHERE f_date = d_date AND f_val > d_k2 * 400)",
                true,
            ),
            (
                "SELECT d_name FROM dimb WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val > d_k2 * 400)",
                true,
            ),
            // No build row kept, every build row kept.
            (
                "SELECT d_name FROM dimb WHERE EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val > 5000)",
                false,
            ),
            (
                "SELECT d_name, d_key FROM dimb WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val > 5000)",
                true,
            ),
            // An empty build side.
            (
                "SELECT d_name FROM dimb WHERE d_k2 > 100 AND NOT EXISTS (SELECT 1 FROM fact WHERE f_key = d_key)",
                false,
            ),
        ] {
            let (_, expected) = run(&cpu, sql).await;
            let (plan, actual) = run(&device, sql).await;
            let shown = displayable(plan.as_ref()).indent(true).to_string();
            assert!(
                shown.contains("output=device_visited_build_rows"),
                "{sql}\n{shown}"
            );
            assert_eq!(expected.is_empty(), !nonempty, "{sql}");
            assert_eq!(actual, expected, "{sql}\n{shown}");
        }
    }
}

/// G9: a device join over device joins evaluates the chain as row IDs and
/// gathers columns for its output rows alone. Every query matches DataFusion
/// with chains and without, and the chain path runs.
async fn chains(executor: Executor) {
    // Without reordering, semi joins keep the inner join as their marked
    // build side.
    let config = || {
        let mut config = SessionConfig::new().with_target_partitions(1);
        config.options_mut().optimizer.join_reordering = false;
        config
    };
    let cpu = context_config(config(), None, true, (true, false), true);
    let chained = context_config(config(), Some(executor.clone()), true, (true, false), true);
    let streamed = context_config(config(), Some(executor), true, (true, false), false);
    for (sql, nonempty, origins) in [
        // Inner over inner, duplicate keys in the upper build.
        (
            "SELECT a.d_name, b.d_name, f_val FROM fact JOIN dim a ON f_key = a.d_key JOIN dimb b ON f_date = b.d_date WHERE f_val < 20",
            true,
            false,
        ),
        // Three inner joins, two-column key, payloads of every type.
        (
            "SELECT a.d_name, b.d_dec, c.d_name, f_s, f_dec FROM fact JOIN dim a ON f_key = a.d_key JOIN dimb b ON f_k2 = b.d_k2 AND f_date = b.d_date JOIN dim c ON b.d_key = c.d_key WHERE f_val < 5",
            true,
            false,
        ),
        // A semi join keeping few rows of an inner join (Q18's shape).
        (
            "SELECT d_name, f_val, f_s FROM fact JOIN dimb ON f_key = d_key WHERE f_key IN (SELECT f_key FROM fact GROUP BY f_key HAVING sum(f_val) > 1500)",
            true,
            false,
        ),
        // Anti and filtered semi joins over an inner join.
        (
            "SELECT d_name, f_s FROM fact JOIN dim ON f_key = d_key WHERE NOT EXISTS (SELECT 1 FROM dimb b WHERE b.d_date = fact.f_date AND b.d_k2 = 2)",
            true,
            false,
        ),
        (
            "SELECT d_name, f_val FROM fact JOIN dim ON f_key = d_key WHERE EXISTS (SELECT 1 FROM dimb b WHERE b.d_key = fact.f_key AND b.d_k2 * 400 < fact.f_val)",
            true,
            false,
        ),
        // No output columns; no output rows.
        (
            "SELECT count(*) FROM fact JOIN dim a ON f_key = a.d_key JOIN dimb b ON f_date = b.d_date",
            true,
            false,
        ),
        (
            "SELECT a.d_name, f_s FROM fact JOIN dim a ON f_key = a.d_key JOIN dimb b ON f_date = b.d_date WHERE f_val > 5000",
            false,
            false,
        ),
        // An inner join probing with keys of the lower join's dim side
        // (fewer rows than its pairs) against unique build keys.
        (
            "SELECT c.d_name, t.f_val FROM dim c JOIN (SELECT a.d_key, f_val FROM fact JOIN dim a ON f_key = a.d_key) t ON c.d_key = t.d_key WHERE c.d_k2 = 1",
            true,
            true,
        ),
        // Q11: a filtered unique dimension restricts the lower build.
        // With chains off the GROUP BY fuses its lookup; with chains on
        // only the matching pairs should reach that same device aggregate.
        (
            "SELECT t.f_k2, sum(t.f_val) FROM dim c JOIN (SELECT a.d_key, f_k2, f_val FROM dim a JOIN fact ON f_key = a.d_key) t ON c.d_key = t.d_key WHERE c.d_k2 = 1 GROUP BY t.f_k2",
            true,
            true,
        ),
        // A semi join keyed by the dim side of a fanned-out inner join marks
        // the dim rows (Q18's semi join on orders over lineitem pairs).
        (
            "SELECT d_name, f_val FROM dim JOIN fact ON d_key = f_key WHERE d_key IN (SELECT f_key FROM fact GROUP BY f_key HAVING sum(f_val) > 1500)",
            true,
            true,
        ),
        // A chain below a device GROUP BY.
        (
            "SELECT b.d_k2, count(*), sum(f_val) FROM fact JOIN dim a ON f_key = a.d_key JOIN dimb b ON f_date = b.d_date GROUP BY b.d_k2",
            true,
            false,
        ),
    ] {
        let (_, expected) = run(&cpu, sql).await;
        assert_eq!(!expected.is_empty(), nonempty, "{sql}");
        let (_, streamed_rows) = run(&streamed, sql).await;
        assert_eq!(streamed_rows, expected, "{sql}");
        let (plan, actual) = run(&chained, sql).await;
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        assert!(find::<CubeHashJoinExec>(&plan) >= 2, "{sql}\n{shown}");
        assert_eq!(actual, expected, "{sql}\n{shown}");
        assert!(metric(&plan, "join_chain_joins") >= 2, "{sql}\n{shown}");
        assert_eq!(
            metric(&plan, "join_chain_origins") > 0,
            origins,
            "{sql}\n{shown}"
        );
    }
}

/// `name` summed over every node of `plan`.
fn metric(plan: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
    plan.metrics()
        .and_then(|m| m.sum_by_name(name))
        .map_or(0, |v| v.as_usize())
        + plan
            .children()
            .into_iter()
            .map(|c| metric(c, name))
            .sum::<usize>()
}

/// D4: outer joins and join filters (inner, semi, anti, outer), with the
/// pairs filtered on the host; unmatched rows of an outer join come back
/// NULL-extended, the build side's from the last probe stream.
async fn outer_filters(executor: Executor) {
    let mut seen = std::collections::BTreeSet::new();
    for partitions in [1, 4] {
        let cpu = context(partitions, None);
        let device = context(partitions, Some(executor.clone()));
        for sql in [
            // Outer joins, either side as the build.
            "SELECT f_val, d_name, d_date FROM fact LEFT JOIN dim ON f_key = d_key",
            "SELECT d_name, f_val FROM dim LEFT JOIN fact ON f_key = d_key AND f_val < 30",
            "SELECT d_name, f_val FROM fact RIGHT JOIN dim ON f_key = d_key AND f_val < 30",
            "SELECT d_name, f_val, f_s FROM dim FULL JOIN fact ON f_key = d_key AND f_val < 30",
            "SELECT d_name, d_key, f_key FROM dim FULL JOIN (SELECT * FROM fact WHERE f_val < 30) ON f_key = d_key",
            "SELECT d_name, count(f_val) FROM dim LEFT JOIN fact ON f_date = d_date AND f_val < 10 GROUP BY d_name",
            // Join filters: inner, over both sides and several types.
            "SELECT f_val, d_name FROM fact JOIN dim ON f_key = d_key AND f_val > d_k2 * 300",
            "SELECT f_val, d_name FROM fact JOIN dim ON f_date = d_date AND f_dec < d_dec WHERE f_val < 50",
            // Semi and anti joins with filters, build on either side.
            "SELECT f_val FROM fact WHERE EXISTS (SELECT 1 FROM dim WHERE d_key = f_key AND d_k2 <> f_k2)",
            "SELECT f_val FROM fact WHERE NOT EXISTS (SELECT 1 FROM dim WHERE d_key = f_key AND d_k2 <> f_k2)",
            "SELECT d_name FROM dim WHERE EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val > d_k2 * 400)",
            "SELECT d_name FROM dim WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_date = d_date AND f_val < d_k2 * 5)",
            // G8: filters evaluated in the device mark kernel: nullable
            // Int64, Date32 and Decimal columns, OR, and a literal that
            // cannot be pushed to one side.
            "SELECT d_name FROM dim WHERE EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND (f_dec < d_dec OR f_date > d_date))",
            "SELECT d_name FROM dim WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND (f_dec < d_dec OR f_val > 900))",
            "SELECT a.f_val FROM fact a WHERE EXISTS (SELECT 1 FROM fact b WHERE b.f_date = a.f_date AND b.f_key <> a.f_key)",
            "SELECT a.f_val FROM fact a WHERE NOT EXISTS (SELECT 1 FROM fact b WHERE b.f_date = a.f_date AND b.f_dec >= a.f_dec)",
            // A string filter stays on the host.
            "SELECT d_name FROM dim WHERE EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_s <> d_name)",
            "SELECT d_name FROM dim WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_s <> d_name)",
            // A self join with duplicate keys and an inequality filter (Q21).
            "SELECT a.f_val FROM fact a WHERE a.f_val < 30 AND EXISTS (SELECT 1 FROM fact b WHERE b.f_date = a.f_date AND b.f_k2 <> a.f_k2 AND b.f_val < 30) AND NOT EXISTS (SELECT 1 FROM fact c WHERE c.f_date = a.f_date AND c.f_k2 <> a.f_k2 AND c.f_val > 995)",
            // Outer join and filtered join below device aggregates.
            "SELECT f_k2, count(*), count(d_k2), sum(f_val) FROM fact LEFT JOIN dim ON f_key = d_key GROUP BY f_k2",
            "SELECT count(*), sum(f_val) FROM fact JOIN dim ON f_key = d_key AND f_val > d_k2 * 300",
        ] {
            let (_, expected) = run(&cpu, sql).await;
            let (plan, actual) = run(&device, sql).await;
            let shown = displayable(plan.as_ref()).indent(true).to_string();
            assert_eq!(find::<HashJoinExec>(&plan), 0, "{sql}\n{shown}");
            assert!(find::<CubeHashJoinExec>(&plan) > 0, "{sql}\n{shown}");
            for line in shown.lines().filter(|l| l.contains("CubeHashJoinExec")) {
                let ty = line
                    .split("join_type=")
                    .nth(1)
                    .unwrap()
                    .split(',')
                    .next()
                    .unwrap();
                let filter = if line.contains("filter=host_pairs") {
                    "+filter"
                } else if line.contains("filter=device_mark") {
                    "+device_filter"
                } else {
                    ""
                };
                seen.insert(format!("{ty}{filter}"));
            }
            assert!(!expected.is_empty(), "{sql}");
            assert_eq!(actual, expected, "{sql}\n{shown}");
        }
    }
    for ty in [
        "Left",
        "Right",
        "Full",
        "Full+filter",
        "Inner+filter",
        "LeftSemi+filter",
        "LeftAnti+filter",
        "LeftSemi+device_filter",
        "LeftAnti+device_filter",
        "RightSemi+filter",
        "RightAnti+filter",
    ] {
        assert!(seen.contains(ty), "{ty} not covered: {seen:?}");
    }
}

/// G7: `HashJoinExec(Partitioned)`: probe partition `i` joins build
/// partition `i`; every join type, with and without filters, and joins below
/// device aggregates.
async fn partitioned(executor: Executor) {
    let cpu = partitioned_context(4, None, true);
    let device = partitioned_context(4, Some(executor.clone()), true);
    // The placement policy keeps Partitioned joins on CPU.
    let policy = partitioned_context(4, Some(executor.clone()), false);
    let sql = "SELECT f_val, d_name, f_s FROM fact JOIN dim ON f_key = d_key";
    let (plan, actual) = run(&policy, sql).await;
    assert!(find::<HashJoinExec>(&plan) > 0);
    assert_eq!(find::<CubeHashJoinExec>(&plan), 0);
    assert_eq!(actual, run(&cpu, sql).await.1);
    // Semi and anti joins are placed even so; the inner join is not.
    let semi = partitioned_context_with(4, Some(executor), false, true);
    let (plan, actual) = run(&semi, sql).await;
    assert_eq!(find::<CubeHashJoinExec>(&plan), 0);
    assert_eq!(actual, run(&cpu, sql).await.1);
    for sql in [
        "SELECT f_val, f_s FROM fact WHERE EXISTS (SELECT 1 FROM dim WHERE d_key = f_key)",
        "SELECT f_val, f_key FROM fact WHERE NOT EXISTS (SELECT 1 FROM dim WHERE d_key = f_key)",
        "SELECT d_name, d_key FROM dim WHERE EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val < 50)",
        "SELECT d_name, d_date FROM dim WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val < 50)",
    ] {
        let (plan, actual) = run(&semi, sql).await;
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        assert!(shown.contains("builds=partitioned"), "{sql}\n{shown}");
        assert_eq!(find::<HashJoinExec>(&plan), 0, "{sql}\n{shown}");
        assert_eq!(actual, run(&cpu, sql).await.1, "{sql}\n{shown}");
    }
    let mut seen = std::collections::BTreeSet::new();
    let queries = QUERIES.iter().map(|&(sql, _)| sql).chain([
        "SELECT f_val, f_s FROM fact WHERE EXISTS (SELECT 1 FROM dim WHERE d_key = f_key)",
        "SELECT f_val, f_key FROM fact WHERE NOT EXISTS (SELECT 1 FROM dim WHERE d_key = f_key)",
        "SELECT d_name, d_key FROM dim WHERE EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val < 50)",
        "SELECT d_name, d_date FROM dim WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val < 50)",
        "SELECT f_val, d_name, d_date FROM fact LEFT JOIN dim ON f_key = d_key",
        "SELECT d_name, f_val FROM fact RIGHT JOIN dim ON f_key = d_key AND f_val < 30",
        "SELECT d_name, f_val, f_s FROM dim FULL JOIN fact ON f_key = d_key AND f_val < 30",
        "SELECT f_val, d_name FROM fact JOIN dim ON f_date = d_date AND f_dec < d_dec WHERE f_val < 50",
        "SELECT d_name FROM dim WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_date = d_date AND f_val < d_k2 * 5)",
        "SELECT f_k2, count(*), count(d_k2), sum(f_val) FROM fact LEFT JOIN dim ON f_key = d_key GROUP BY f_k2",
        "SELECT f_k2, count(*), sum(f_val) FROM fact WHERE EXISTS (SELECT 1 FROM dim WHERE d_date = f_date AND d_k2 = 1) GROUP BY f_k2",
        // Device GROUP BY (one output partition) below a Partitioned join,
        // on either side (TPC-H Q15, Q17 at SF 1, 4 partitions).
        "SELECT d_name, g.c, g.s FROM dim JOIN (SELECT f_key, count(*) AS c, sum(f_val) AS s FROM fact GROUP BY f_key) g ON g.f_key = d_key",
        "SELECT g.k, g.c, f_val FROM (SELECT d_date AS k, count(*) AS c FROM dim GROUP BY d_date) g JOIN fact ON f_date = g.k WHERE f_val < 30",
    ]);
    for sql in queries {
        let (_, expected) = run(&cpu, sql).await;
        let (plan, actual) = run(&device, sql).await;
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        assert_eq!(find::<HashJoinExec>(&plan), 0, "{sql}\n{shown}");
        assert!(
            shown.contains("builds=partitioned"),
            "{sql} plans no Partitioned join\n{shown}"
        );
        for line in shown.lines().filter(|l| l.contains("builds=partitioned")) {
            seen.insert(
                line.split("join_type=")
                    .nth(1)
                    .unwrap()
                    .split(',')
                    .next()
                    .unwrap()
                    .to_string(),
            );
        }
        if sql.contains(") g ") {
            assert!(find::<CubeGroupAggregateExec>(&plan) > 0, "{sql}\n{shown}");
        }
        assert!(!expected.is_empty(), "{sql}");
        assert_eq!(actual, expected, "{sql}\n{shown}");
    }
    for ty in [
        "Inner",
        "Left",
        "Right",
        "Full",
        "LeftSemi",
        "LeftAnti",
        "RightSemi",
        "RightAnti",
    ] {
        assert!(seen.contains(ty), "{ty} not covered: {seen:?}");
    }
}

/// Composing the filter and join selections must preserve absolute offsets,
/// duplicates, projection order and the physical scale of both decimals.
async fn resident_builds(executor: Executor) {
    use cuberel::datafusion::{JoinBuildCache, SharedResources};
    use futures::TryStreamExt;
    let ds = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Int32, false),
    ]));
    let fs = Arc::new(Schema::new(vec![
        Field::new("fk", DataType::Int64, true),
        Field::new("x", DataType::Int32, false),
    ]));
    let keys: Vec<Option<i64>> = (0..2000).map(|i| (i != 13).then_some(i / 2)).collect();
    let fkeys: Vec<Option<i64>> = (0..4000)
        .map(|i| (i % 23 != 0).then_some(i % 1100))
        .collect();
    let batch = RecordBatch::try_new(
        ds.clone(),
        vec![
            Arc::new(Int64Array::from(keys.clone())),
            Arc::new(Int32Array::from_iter_values(0..2000)),
        ],
    )
    .unwrap();
    let fact = RecordBatch::try_new(
        fs.clone(),
        vec![
            Arc::new(Int64Array::from(fkeys.clone())),
            Arc::new(Int32Array::from_iter_values(0..4000)),
        ],
    )
    .unwrap();
    let expected = |threshold: i32, add: i32, sliced: bool| {
        let mut rows = vec![];
        for (i, k) in keys.iter().enumerate().skip(usize::from(sliced)) {
            if (i as i32 + add) < threshold {
                continue;
            }
            for (j, f) in fkeys.iter().enumerate() {
                if k.is_some() && k == f {
                    rows.push(format!("{}|{}", i as i32 + add, j));
                }
            }
        }
        rows.sort();
        rows
    };
    for partitions in [1, 4] {
        let mut config = SessionConfig::new().with_target_partitions(partitions);
        config.options_mut().optimizer.join_reordering = false;
        let cpu = SessionContext::new_with_config(config.clone());
        let resources = SharedResources::default();
        let cache = JoinBuildCache::new(64 << 20, 8 << 20, 1);
        let options =
            AdapterOptions::throughput_with_resources(executor.clone(), resources.clone())
                .with_min_device_rows(0)
                // These tests pin device joins; the cost model would keep their small
                // tables on CPU.
                .with_cost_model(None)
                .with_join_placement(Placement::Device)
                .with_row_fragment_placement(Placement::Device)
                .with_join_chains(false)
                .with_join_build_cache(cache.clone());
        let ctx = SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                options,
            )
            .build(),
        );
        for c in [&cpu, &ctx] {
            c.register_table(
                "d",
                Arc::new(MemTable::try_new(ds.clone(), vec![vec![batch.clone()]]).unwrap()),
            )
            .unwrap();
            let mut parts = vec![vec![]; partitions];
            for (i, start) in (0..4000).step_by(251).enumerate() {
                parts[i % partitions].push(fact.slice(start, 251.min(4000 - start)));
            }
            c.register_table("f", Arc::new(MemTable::try_new(fs.clone(), parts).unwrap()))
                .unwrap();
        }
        let sql = |threshold| {
            format!("SELECT d.v, f.x FROM d JOIN f ON d.k=f.fk WHERE d.v >= {threshold}")
        };
        for threshold in [5, 5, 6, 5] {
            let before = cache.stats();
            let (plan, got) = run(&ctx, &sql(threshold)).await;
            assert!(find::<CubeHashJoinExec>(&plan) > 0);
            assert_eq!(got, expected(threshold, 0, false));
            assert_eq!(got, run(&cpu, &sql(threshold)).await.1);
            let after = cache.stats();
            if threshold == 5 && before.inserts == 1 {
                assert!(after.hits > before.hits, "{after:?}");
            } else {
                assert!(after.misses > before.misses, "{before:?} -> {after:?}");
            }
            assert!(
                after.host_bytes <= after.max_host_bytes
                    && after.device_bytes <= after.max_device_bytes
                    && after.entries <= 1
            );
            drop(plan);
            let snap = resources.snapshot();
            assert_eq!(
                (
                    snap.active_streams,
                    snap.active_requests,
                    snap.device_bytes,
                    snap.host_bytes
                ),
                (0, 0, 0, 0),
                "{snap:?}"
            );
        }
        assert!(cache.stats().evictions >= 2);
        // A replay remains valid when its cache entry is cleared mid-stream.
        let plan = ctx
            .sql(&sql(5))
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let mut stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let first = stream.try_next().await.unwrap().unwrap();
        cache.clear();
        assert_eq!(cache.stats().entries, 0);
        let rest: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert!(first.num_rows() + rest.iter().map(RecordBatch::num_rows).sum::<usize>() > 0);
        drop(first);
        drop(rest);
        drop(plan);
        assert_eq!(resources.snapshot().device_bytes, 0);
        // Changed source values and slices are distinct, even with reused key buffers.
        let changed = RecordBatch::try_new(
            ds.clone(),
            vec![
                batch.column(0).clone(),
                Arc::new(Int32Array::from_iter_values(100..2100)),
            ],
        )
        .unwrap();
        for sliced in [false, true] {
            let changed = if sliced {
                changed.slice(1, 1999)
            } else {
                changed.clone()
            };
            ctx.deregister_table("d").unwrap();
            ctx.register_table(
                "d",
                Arc::new(MemTable::try_new(ds.clone(), vec![vec![changed]]).unwrap()),
            )
            .unwrap();
            let before = cache.stats();
            assert_eq!(run(&ctx, &sql(5)).await.1, expected(5, 100, sliced));
            assert!(cache.stats().misses > before.misses);
        }
        // A stateful join never uses the cached immutable inner-build object.
        let hits = cache.stats().hits;
        run(&ctx, "SELECT d.v FROM d LEFT ANTI JOIN f ON d.k=f.fk").await;
        assert_eq!(cache.stats().hits, hits);
        cache.clear();
        assert_eq!(
            (
                resources.snapshot().host_bytes,
                resources.snapshot().device_bytes,
                resources.snapshot().active_streams
            ),
            (0, 0, 0)
        );
        drop(ctx);
        assert_eq!(cache.stats().entries, 0);
    }
    // Oversized entries fail open: normal queries still complete correctly.
    for (host, device) in [(1, 8 << 20), (64 << 20, 1)] {
        let cache = JoinBuildCache::new(host, device, 1);
        let resources = SharedResources::default();
        let mut config = SessionConfig::new().with_target_partitions(1);
        config.options_mut().optimizer.join_reordering = false;
        let ctx = SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                AdapterOptions::throughput_with_resources(executor.clone(), resources.clone())
                    .with_min_device_rows(0)
                    // These tests pin device joins; the cost model would keep their small
                    // tables on CPU.
                    .with_cost_model(None)
                    .with_join_placement(Placement::Device)
                    .with_row_fragment_placement(Placement::Device)
                    .with_join_build_cache(cache.clone()),
            )
            .build(),
        );
        for (name, b) in [("d", batch.clone()), ("f", fact.clone())] {
            ctx.register_table(
                name,
                Arc::new(MemTable::try_new(b.schema(), vec![vec![b]]).unwrap()),
            )
            .unwrap();
        }
        let sql = "SELECT d.v, f.x FROM d JOIN f ON d.k=f.fk WHERE d.v>=5";
        assert_eq!(run(&ctx, sql).await.1, expected(5, 0, false));
        assert_eq!(run(&ctx, sql).await.1, expected(5, 0, false));
        assert_eq!(cache.stats().entries, 0);
        assert!(cache.stats().refused >= 2);
        assert_eq!(resources.snapshot().active_streams, 0);
    }
}

async fn selected_filter_probe(executor: Executor) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("day", DataType::Date32, false),
        Field::new("amount", DataType::Decimal128(16, 2), false),
        Field::new("qty", DataType::Int32, false),
    ]));
    let n = 9001;
    let batch = RecordBatch::try_new(
        Arc::new(schema.project(&[0, 1, 2]).unwrap()),
        vec![
            Arc::new(Int64Array::from_iter_values((0..n).map(|i| i as i64 % 17))),
            Arc::new(Date32Array::from_iter_values((0..n).map(|i| i as i32 % 3))),
            Arc::new(
                Decimal128Array::from_iter_values((0..n).map(|i| i as i128 * 7 - 500))
                    .with_precision_and_scale(16, 2)
                    .unwrap(),
            ),
        ],
    )
    .unwrap();
    let batch = RecordBatch::try_new(schema.clone(), {
        let mut cols = batch.columns().to_vec();
        cols.push(Arc::new(Int32Array::from_iter_values(
            (0..n).map(|i| i as i32 % 11 - 5),
        )));
        cols
    })
    .unwrap();
    let facts = vec![
        RecordBatch::new_empty(schema.clone()),
        batch.slice(1, 4096),
        RecordBatch::new_empty(schema.clone()),
        batch.slice(4097, n - 4097),
    ];
    for partitions in [1, 4] {
        for duplicate in [false, true] {
            let config = || {
                let mut c = SessionConfig::new().with_target_partitions(partitions);
                c.options_mut().optimizer.join_reordering = false;
                c
            };
            let cpu = SessionContext::new_with_config(config());
            let resources = cuberel::datafusion::SharedResources::default();
            let device = SessionContext::new_with_state(
                register(
                    SessionStateBuilder::new_with_default_features().with_config(config()),
                    AdapterOptions::throughput_with_resources(executor.clone(), resources.clone())
                        .with_min_device_rows(0)
                        // These tests pin device joins; the cost model would keep their small
                        // tables on CPU.
                        .with_cost_model(None)
                        .with_join_placement(Placement::Device)
                        .with_row_fragment_placement(Placement::Device)
                        .with_join_chains(false),
                )
                .build(),
            );
            let keys = if duplicate {
                vec![7, 7, 9, 11]
            } else {
                vec![7, 9, 11]
            };
            let dim = RecordBatch::try_from_iter([
                (
                    "dk",
                    Arc::new(Int64Array::from(keys.clone())) as arrow_array::ArrayRef,
                ),
                (
                    "v",
                    Arc::new(Int64Array::from(
                        keys.iter().map(|k| k * 10).collect::<Vec<_>>(),
                    )),
                ),
            ])
            .unwrap();
            let mut parts = vec![Vec::new(); partitions];
            for (i, b) in facts.iter().enumerate() {
                parts[i % partitions].push(b.clone());
            }
            for ctx in [&cpu, &device] {
                ctx.register_table(
                    "f",
                    Arc::new(MemTable::try_new(schema.clone(), parts.clone()).unwrap()),
                )
                .unwrap();
                ctx.register_batch("d", dim.clone()).unwrap();
            }
            let sql = "SELECT f.k, f.amount, d.v FROM d JOIN f ON d.dk=f.k WHERE f.day>=DATE '1970-01-02'";
            let (_, oracle) = run(&cpu, sql).await;
            let (plan, actual) = run(&device, sql).await;
            let mut expected = Vec::new();
            for i in 1..n {
                let k = i as i64 % 17;
                if i % 3 == 0 {
                    continue;
                }
                for _ in keys.iter().filter(|&&key| key == k) {
                    let cents = i as i64 * 7 - 500;
                    let sign = if cents < 0 { "-" } else { "" };
                    let a = cents.abs();
                    expected.push(format!("{k}|{sign}{}.{:02}|{}", a / 100, a % 100, k * 10));
                }
            }
            expected.sort_unstable();
            assert_eq!(actual, expected);
            assert_eq!(actual, oracle);
            let hits = metric(&plan, "selected_join_requests");
            assert_eq!(
                hits > 0,
                !duplicate,
                "{}",
                displayable(plan.as_ref()).indent(true)
            );
            drop(plan);
            let sql_qty =
                "SELECT f.k, f.qty, d.v FROM d JOIN f ON d.dk=f.k WHERE f.day>=DATE '1970-01-02'";
            let (_, oracle_qty) = run(&cpu, sql_qty).await;
            let (plan_qty, actual_qty) = run(&device, sql_qty).await;
            let mut expected_qty = Vec::new();
            for i in 1..n {
                let k = i as i64 % 17;
                if i % 3 == 0 {
                    continue;
                }
                for _ in keys.iter().filter(|&&key| key == k) {
                    expected_qty.push(format!("{k}|{}|{}", i as i32 % 11 - 5, k * 10));
                }
            }
            expected_qty.sort_unstable();
            assert_eq!(actual_qty, expected_qty);
            assert_eq!(actual_qty, oracle_qty);
            assert_eq!(metric(&plan_qty, "selected_join_requests") > 0, !duplicate);
            drop(plan_qty);
            let scalar = "SELECT count(*), sum(f.qty), min(f.qty), max(f.qty) FROM d JOIN f ON d.dk=f.k WHERE f.day>=DATE '1970-01-02'";
            let (_, oracle_scalar) = run(&cpu, scalar).await;
            let (scalar_plan, actual_scalar) = run(&device, scalar).await;
            let mut quantities = Vec::new();
            for i in 1..n {
                if i % 3 == 0 {
                    continue;
                }
                for _ in keys.iter().filter(|&&key| key == i as i64 % 17) {
                    quantities.push(i as i64 % 11 - 5);
                }
            }
            let expected_scalar = vec![format!(
                "{}|{}|{}|{}",
                quantities.len(),
                quantities.iter().sum::<i64>(),
                quantities.iter().min().unwrap(),
                quantities.iter().max().unwrap()
            )];
            assert_eq!(actual_scalar, expected_scalar);
            assert_eq!(actual_scalar, oracle_scalar);
            assert_eq!(
                metric(&scalar_plan, "selected_join_aggregate_requests") > 0,
                !duplicate,
                "{}",
                displayable(scalar_plan.as_ref()).indent(true)
            );
            if !duplicate {
                assert_eq!(
                    metric(&scalar_plan, "selected_join_requests"),
                    0,
                    "the unused row join must never run beside the scalar path"
                );
                assert_eq!(resources.snapshot().canceled_streams, 0);
            }
            drop(scalar_plan);
            let empty = "SELECT count(*), sum(f.qty) FROM d JOIN f ON d.dk=f.k WHERE f.day<DATE '1970-01-01'";
            let (_, empty_scalar) = run(&device, empty).await;
            assert_eq!(empty_scalar, vec!["0|NULL"]);
            assert_eq!(resources.snapshot().host_bytes, 0);
            assert_eq!(resources.snapshot().device_bytes, 0);
        }
    }
}

async fn semijoin_boundaries(executor: Executor) {
    for partitions in [1, 4] {
        let cpu = SessionContext::new_with_config(
            SessionConfig::new().with_target_partitions(partitions),
        );
        let device = SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features()
                    .with_config(SessionConfig::new().with_target_partitions(partitions)),
                AdapterOptions::throughput(executor.clone())
                    .with_min_device_rows(0)
                    // These tests pin device joins; the cost model would keep their small
                    // tables on CPU.
                    .with_cost_model(None)
                    .with_join_placement(Placement::Device),
            )
            .build(),
        );
        let r = RecordBatch::try_from_iter([(
            "rk",
            Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4])) as arrow_array::ArrayRef,
        )])
        .unwrap();
        let n = RecordBatch::try_from_iter([
            (
                "nk",
                Arc::new(Int64Array::from_iter_values(0..25)) as arrow_array::ArrayRef,
            ),
            (
                "nr",
                Arc::new(Int64Array::from_iter_values((0..25).map(|v| v % 5))),
            ),
        ])
        .unwrap();
        for ctx in [&cpu, &device] {
            ctx.register_batch("region", r.clone()).unwrap();
            ctx.register_batch("nation", n.clone()).unwrap();
        }
        for (sql, expected) in [
            (
                "SELECT count(*) FROM (region r JOIN nation b ON r.rk=b.nr) JOIN nation n ON r.rk=n.nr WHERE n.nk=7",
                5i64,
            ),
            (
                "SELECT count(*) FROM (region r JOIN (SELECT nr FROM nation WHERE nk>=6) b ON r.rk=b.nr) JOIN region n ON r.rk=n.rk WHERE n.rk=3",
                4,
            ),
            (
                "SELECT count(*) FROM (region r JOIN nation b ON r.rk=b.nr) JOIN nation n ON r.rk=n.nr WHERE n.nk=99",
                0,
            ),
            (
                "SELECT count(*) FROM (region r JOIN nation b ON r.rk=b.nr) JOIN nation n ON r.rk=n.nr WHERE n.nk IS NULL",
                0,
            ),
        ] {
            for ctx in [&cpu, &device] {
                let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
                let count = batches[0]
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .value(0);
                assert_eq!(count, expected, "{partitions} {sql}");
            }
        }
    }
}

async fn late_partitioned_exchange(executor: Executor) {
    use arrow_array::ArrayRef;
    use cuberel::datafusion::SharedResources;
    let pool = SharedResources::default();
    let mut config = SessionConfig::new().with_target_partitions(3);
    let opt = &mut config.options_mut().optimizer;
    opt.join_reordering = false;
    opt.hash_join_single_partition_threshold_rows = 16;
    opt.hash_join_single_partition_threshold = 128;
    let cpu = SessionContext::new_with_config(config.clone());
    let device = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config),
            AdapterOptions::with_resources(executor, pool.clone())
                .with_join_placement(Placement::Device)
                .with_partitioned_joins(false)
                .with_join_chains(false),
        )
        .build(),
    );
    let ints = |v: Vec<i64>| Arc::new(Int64Array::from(v)) as ArrayRef;
    let money = |v: Vec<Option<i128>>, scale| {
        Arc::new(
            Decimal128Array::from(v)
                .with_precision_and_scale(16, scale)
                .unwrap(),
        ) as ArrayRef
    };
    for ctx in [&cpu, &device] {
        let register = |name, batch| ctx.register_batch(name, batch).unwrap();
        register(
            "tiny",
            RecordBatch::try_from_iter([("n", ints(vec![0, 0, 1]))]).unwrap(),
        );
        register(
            "orders",
            RecordBatch::try_from_iter([
                ("id", ints((0..512).collect())),
                ("buyer", ints((0..512).map(|i| i % 128).collect())),
            ])
            .unwrap(),
        );
        register(
            "buyers",
            RecordBatch::try_from_iter([
                ("id", ints((0..256).collect())),
                ("nation", ints((0..256).map(|i| i % 5).collect())),
                (
                    "balance",
                    money((0..256).map(|i| Some(i * 13)).collect(), 1),
                ),
            ])
            .unwrap(),
        );
        for (name, nullable) in [("items", false), ("nullable_items", true)] {
            let n = 8192;
            let batch = RecordBatch::try_from_iter([
                ("unused", ints((0..n).collect())),
                ("k", ints((0..n).map(|i| i % 1024).collect())),
                (
                    "price",
                    money((0..n).map(|i| Some(i as i128 * 23 - 15)).collect(), 2),
                ),
                (
                    "flag",
                    Arc::new(Int32Array::from_iter_values((0..n).map(|i| (i % 3) as i32)))
                        as ArrayRef,
                ),
                (
                    "discount",
                    money(
                        (0..n)
                            .map(|i| (!(nullable && i == 1025)).then_some(i as i128 * 7))
                            .collect(),
                        4,
                    ),
                ),
            ])
            .unwrap();
            // Uneven slices, an empty batch and distinct values at equal
            // partition-local positions expose incorrect ID rebasing.
            let parts = vec![
                vec![
                    batch.slice(5, 997),
                    batch.slice(1002, 0),
                    batch.slice(1002, 1013),
                ],
                vec![batch.slice(2015, 3000)],
                vec![batch.slice(5015, 3177)],
            ];
            ctx.register_table(
                name,
                Arc::new(MemTable::try_new(batch.schema(), parts).unwrap()),
            )
            .unwrap();
        }
    }
    for name in ["items", "nullable_items"] {
        let sql = format!(
            "SELECT x.discount, x.balance, x.price, x.id FROM tiny t JOIN
             (SELECT f.discount,b.balance,f.price,o.id,b.nation FROM orders o JOIN buyers b
              ON o.buyer=b.id JOIN {name} f ON o.id=f.k WHERE f.flag>0) x ON t.n=x.nation"
        );
        let (_, expected) = run(&cpu, &sql).await;
        let (plan, actual) = run(&device, &sql).await;
        let show = displayable(plan.as_ref()).indent(true).to_string();
        assert!(!actual.is_empty());
        assert_eq!(actual, expected, "{show}");
        let candidates = metric(&plan, "late_decimal_candidates");
        let values = metric(&plan, "late_decimal_values");
        assert_eq!(
            actual.iter().any(|r| r.contains("NULL")),
            name == "nullable_items"
        );
        if name == "items" {
            assert!(
                candidates > values && values == 2 * actual.len(),
                "{candidates} / {values}\n{show}"
            );
        } else {
            assert_eq!((candidates, values), (0, 0), "{show}");
        }
        let stats = pool.snapshot();
        assert_eq!(
            (stats.host_bytes, stats.device_bytes, stats.active_streams),
            (0, 0, 0)
        );
    }
}

async fn late_payload(executor: Executor) {
    use cuberel::datafusion::SharedResources;
    let pool = SharedResources::default();
    let config = || {
        let mut config = SessionConfig::new().with_target_partitions(1);
        config.options_mut().optimizer.join_reordering = false;
        config
    };
    let cpu = SessionContext::new_with_config(config());
    let device = |chains| {
        SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config()),
                AdapterOptions::with_resources(executor.clone(), pool.clone())
                    .with_join_placement(Placement::Device)
                    .with_join_chains(chains),
            )
            .build(),
        )
    };
    let chain = device(true);
    let stream = device(false);
    let keys = RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int64Array::from(vec![1, 1, 2])) as arrow_array::ArrayRef,
    )])
    .unwrap();
    // Two requests. The second begins after an uneven slice and contains
    // another empty batch. Source positions differ from projected positions.
    let n = 270_010;
    let decimal = |scale, nullable| {
        let array: Decimal128Array = (0..n)
            .map(|i| (!(nullable && i == 262_153)).then_some(i as i128 * 7 - 500))
            .collect();
        Arc::new(array.with_precision_and_scale(16, scale).unwrap()) as arrow_array::ArrayRef
    };
    let facts = |nullable| {
        let batch = RecordBatch::try_from_iter([
            ("unused", decimal(1, false)),
            ("price", decimal(2, nullable)),
            (
                "k",
                Arc::new(Int64Array::from_iter_values(
                    (0..n).map(|i| (i % 11) as i64),
                )),
            ),
            ("discount", decimal(4, false)),
            (
                "flag",
                Arc::new(Int32Array::from_iter_values(
                    (0..n).map(|i| i32::from(i % 101 == 0 || i == 262_153)),
                )),
            ),
        ])
        .unwrap();
        vec![
            batch.slice(3, 130_000),
            batch.slice(130_003, 131_999),
            batch.slice(262_002, 0),
            batch.slice(262_002, 8000),
        ]
    };
    for ctx in [&cpu, &chain, &stream] {
        ctx.register_table(
            "d",
            Arc::new(MemTable::try_new(keys.schema(), vec![vec![keys.clone()]]).unwrap()),
        )
        .unwrap();
        for (name, nullable) in [("f", false), ("f_null", true)] {
            let parts = facts(nullable);
            ctx.register_table(
                name,
                Arc::new(MemTable::try_new(parts[0].schema(), vec![parts]).unwrap()),
            )
            .unwrap();
        }
    }
    for predicate in ["b.id = 1", "b.id = 999", "b.id IS NULL"] {
        let sql = format!(
            "SELECT f.price, f.k FROM f JOIN d a ON f.k=a.id JOIN d b ON a.id=b.id WHERE {predicate}"
        );
        let (_, expected) = run(&cpu, &sql).await;
        for ctx in [&chain, &stream] {
            let (_, actual) = run(ctx, &sql).await;
            assert_eq!(actual, expected, "{sql}");
        }
    }
    for (name, threshold) in [("f", 0), ("f_null", 0), ("f", 1)] {
        let sql = format!(
            "SELECT f.discount, f.k, f.price FROM d a JOIN d b ON a.id=b.id JOIN {name} f ON a.id=f.k WHERE f.flag > {threshold}"
        );
        let (_, expected) = run(&cpu, &sql).await;
        assert_eq!(expected.is_empty(), threshold == 1);
        for ctx in [&chain, &stream] {
            let (plan, actual) = run(ctx, &sql).await;
            let show = displayable(plan.as_ref()).indent(true).to_string();
            assert_eq!(actual, expected, "{sql}\n{show}");
            let candidates = metric(&plan, "late_decimal_candidates");
            let values = metric(&plan, "late_decimal_values");
            if name == "f" && threshold == 0 {
                assert!(
                    candidates > values && values == 2 * actual.len(),
                    "{candidates} / {values}\n{show}"
                );
            } else {
                assert_eq!((candidates, values), (0, 0), "{show}");
            }
            let snapshot = pool.snapshot();
            assert_eq!(
                (
                    snapshot.host_bytes,
                    snapshot.device_bytes,
                    snapshot.active_streams,
                    snapshot.active_requests
                ),
                (0, 0, 0, 0)
            );
        }
    }
}

/// The build and probe see the same filtered fact rows, including duplicates.
/// A changed predicate, projection, slice or batch order must miss.
async fn filtered_snapshot(executor: Executor) {
    use cuberel::datafusion::{SharedLimits, SharedResources};
    let pool = SharedResources::default();
    let config = || {
        let mut config = SessionConfig::new().with_target_partitions(1);
        config.options_mut().optimizer.join_reordering = false;
        config
    };
    let cpu = SessionContext::new_with_config(config());
    let adapter = |resources| {
        SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config()),
                AdapterOptions::with_resources(executor.clone(), resources)
                    .with_join_placement(Placement::Device),
            )
            .build(),
        )
    };
    let device = adapter(pool.clone());
    let batch = RecordBatch::try_from_iter([
        (
            "k",
            Arc::new(Int64Array::from(vec![1, 1, 1, 2, 2, 3, 4, 5])) as arrow_array::ArrayRef,
        ),
        (
            "v",
            Arc::new(Int64Array::from(vec![5, 5, 6, 7, 8, 9, 10, 11])),
        ),
        (
            "x",
            Arc::new(Int32Array::from(vec![
                Some(3),
                Some(3),
                Some(4),
                Some(2),
                None,
                Some(5),
                Some(3),
                Some(6),
            ])),
        ),
    ])
    .unwrap();
    for ctx in [&cpu, &device] {
        let a = batch.slice(0, 3);
        let b = batch.slice(3, 4);
        for (name, parts) in [
            ("t", vec![a.clone(), b.clone()]),
            ("reversed", vec![b, a]),
            ("shifted", vec![batch.slice(1, 3), batch.slice(4, 4)]),
        ] {
            ctx.register_table(
                name,
                Arc::new(MemTable::try_new(batch.schema(), vec![parts]).unwrap()),
            )
            .unwrap();
        }
    }
    // The probe needs only k, so its projection differs.
    let sql = "SELECT a.k, a.v FROM t a WHERE a.x > 2 AND NOT EXISTS (SELECT 1 FROM t b WHERE b.k = a.k AND b.x > 2)";
    let (plan, rows) = run(&device, sql).await;
    assert_eq!(rows, run(&cpu, sql).await.1);
    assert_eq!(metric(&plan, "filter_reuse_partitions"), 0);

    // Many small batches increase the conservative bound without a large
    // actual working set. Under tight headroom both filters must still run.
    let tight = adapter(SharedResources::new(SharedLimits {
        max_host_bytes: 256 << 10,
        ..Default::default()
    }));
    let mut batches = vec![batch.slice(0, 0); 300];
    batches.push(batch.clone());
    let padded = Arc::new(MemTable::try_new(batch.schema(), vec![batches]).unwrap());
    let sql = "SELECT a.k, a.v FROM padded a WHERE a.x > 2 AND NOT EXISTS (SELECT 1 FROM padded b WHERE b.k = a.k AND b.v <> a.v AND b.x > 2)";
    cpu.register_table("padded", padded.clone()).unwrap();
    let expected = run(&cpu, sql).await.1;
    for (ctx, hits) in [(&device, 1), (&tight, 0)] {
        ctx.register_table("padded", padded.clone()).unwrap();
        let (plan, rows) = run(ctx, sql).await;
        assert_eq!(rows, expected);
        assert_eq!(find::<CubeHashJoinExec>(&plan), 1);
        assert_eq!(metric(&plan, "filter_reuse_partitions"), hits);
    }

    for (op, table, threshold, hit) in [
        ("NOT EXISTS", "t", 2, true),
        ("EXISTS", "t", 2, true),
        ("NOT EXISTS", "t", 3, false),
        ("NOT EXISTS", "shifted", 2, false),
        ("NOT EXISTS", "reversed", 2, false),
    ] {
        let sql = format!(
            "SELECT a.k, a.v FROM t a WHERE a.x > 2 AND {op} (SELECT 1 FROM {table} b WHERE b.k = a.k AND b.v <> a.v AND b.x > {threshold})"
        );
        let (_, expected) = run(&cpu, &sql).await;
        let (plan, actual) = run(&device, &sql).await;
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        assert_eq!(actual, expected, "{sql}\n{shown}");
        assert_eq!(
            metric(&plan, "filter_reuse_partitions"),
            usize::from(hit),
            "{sql}\n{shown}"
        );
        if hit {
            assert_eq!(metric(&plan, "filter_reuse_rows"), 5);
            let before = metric(&plan, "requests_completed");
            // A second execution of the same physical plan must recompute.
            drop(collect(plan.clone(), device.task_ctx()).await.unwrap());
            assert_eq!(metric(&plan, "requests_completed"), 2 * before);
            assert_eq!(metric(&plan, "filter_reuse_rows"), 10);
        }
        let snap = pool.snapshot();
        assert_eq!(
            (
                snap.host_bytes,
                snap.device_bytes,
                snap.active_requests,
                snap.active_streams
            ),
            (0, 0, 0, 0),
            "{sql}"
        );
    }
}

async fn shared_builds(executor: Executor) {
    use cuberel::datafusion::SharedResources;
    use futures::TryStreamExt;
    let config = || {
        let mut c = SessionConfig::new().with_target_partitions(1);
        c.options_mut().optimizer.join_reordering = false;
        c
    };
    let cpu = context_config(config(), None, true, (true, false), false);
    let pool = SharedResources::default();
    let device = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config()),
            AdapterOptions::with_resources(executor, pool.clone())
                .with_join_placement(Placement::Device)
                .with_join_chains(false),
        )
        .build(),
    );
    let dimension = dim(1500);
    device
        .register_table(
            "dim",
            Arc::new(MemTable::try_new(dimension.schema(), vec![vec![dimension]]).unwrap()),
        )
        .unwrap();
    let facts = fact(40_000, 4096, 1500, 17);
    device
        .register_table(
            "fact",
            Arc::new(MemTable::try_new(fact_schema(), vec![facts]).unwrap()),
        )
        .unwrap();
    let sql = "SELECT f_val FROM dim JOIN fact ON d_key=f_key";
    let expected = cpu.sql(sql).await.unwrap().collect().await.unwrap();
    let a = device
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let b = device
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let c = device
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(find::<CubeHashJoinExec>(&a), 1);
    let task = device.task_ctx();
    let sa = a.execute(0, task.clone()).unwrap();
    let sb = b.execute(0, task.clone()).unwrap();
    let sc = c.execute(0, device.task_ctx()).unwrap();
    assert_eq!(metric(&b, "join_shared_builds"), 1);
    assert_eq!(metric(&c, "join_shared_builds"), 0);
    let (x, y, z) = futures::try_join!(
        sa.try_collect::<Vec<_>>(),
        sb.try_collect::<Vec<_>>(),
        sc.try_collect::<Vec<_>>()
    )
    .unwrap();
    let values = |batches: &[RecordBatch]| {
        let mut v: Vec<_> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .iter()
            })
            .collect();
        v.sort();
        v
    };
    for result in [&x, &y, &z] {
        assert_eq!(values(result), values(&expected));
    }
    drop((x, y, z));
    assert_eq!(
        (pool.snapshot().host_bytes, pool.snapshot().device_bytes),
        (0, 0)
    );
    // An idle completed query keeps no build alive in the weak cache.
    let before = metric(&a, "requests_completed");
    drop(collect(a.clone(), task).await.unwrap());
    assert!(metric(&a, "requests_completed") > before);
    assert_eq!(
        (pool.snapshot().host_bytes, pool.snapshot().device_bytes),
        (0, 0)
    );
}

/// A probe table of several requests per partition against a small build
/// table, for joins that read ahead. `z` is 0 in one late row.
fn ahead_context(
    executor: Option<(Executor, cuberel::datafusion::SharedResources, bool)>,
    partitions: usize,
    partitioned: bool,
    rows: usize,
    options: impl FnOnce(AdapterOptions) -> AdapterOptions,
) -> SessionContext {
    let mut config = SessionConfig::new().with_target_partitions(partitions);
    let optimizer = &mut config.options_mut().optimizer;
    optimizer.join_reordering = false;
    if partitioned {
        optimizer.hash_join_single_partition_threshold = 0;
        optimizer.hash_join_single_partition_threshold_rows = 0;
    }
    let ctx = match executor {
        Some((executor, pool, ahead)) => SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                options(
                    AdapterOptions::with_resources(executor, pool)
                        .with_join_placement(Placement::Device)
                        .with_join_chains(false)
                        // Keep the probe input on CPU.
                        .with_row_fragment_placement(Placement::Cpu)
                        .with_request_readahead(ahead),
                ),
            )
            .build(),
        ),
        None => SessionContext::new_with_config(config),
    };
    let build = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("bk", DataType::Int64, false),
            Field::new("bx", DataType::Int32, false),
            Field::new("bs", DataType::Utf8View, false),
        ])),
        vec![
            Arc::new(Int64Array::from_iter_values(0..5000)),
            Arc::new(Int32Array::from_iter_values((0..5000).map(|i| i % 7))),
            Arc::new(StringViewArray::from_iter_values(
                (0..5000).map(|i| format!("build row {i}")),
            )),
        ],
    )
    .unwrap();
    let probe = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("pk", DataType::Int64, false),
            Field::new("px", DataType::Int32, false),
            Field::new("z", DataType::Int32, false),
        ])),
        vec![
            // Every request finds its own part of the build keys.
            Arc::new(Int64Array::from_iter_values(
                (0..rows as i64).map(|i| (i / 300) * 3 % 9000),
            )),
            Arc::new(Int32Array::from_iter_values(
                (0..rows as i32).map(|i| i % 11),
            )),
            Arc::new(Int32Array::from_iter_values(
                (0..rows).map(|i| i32::from(i + 10 != rows)),
            )),
        ],
    )
    .unwrap();
    let mut parts = vec![Vec::new(); partitions];
    for (i, start) in (0..rows).step_by(8192).enumerate() {
        parts[i % partitions].push(probe.slice(start, 8192.min(rows - start)));
    }
    for (name, schema, parts) in [
        ("b", build.schema(), vec![vec![build.clone()]]),
        ("p", probe.schema(), parts),
    ] {
        ctx.register_table(name, Arc::new(MemTable::try_new(schema, parts).unwrap()))
            .unwrap();
    }
    ctx
}

const MARKS: &[&str] = &[
    "SELECT bk, bs FROM b WHERE EXISTS (SELECT 1 FROM p WHERE pk = bk AND z = 1)",
    "SELECT bk, bs FROM b WHERE NOT EXISTS (SELECT 1 FROM p WHERE pk = bk AND z = 1)",
    // Device filters.
    "SELECT bk FROM b WHERE EXISTS (SELECT 1 FROM p WHERE pk = bk AND px < bx)",
    "SELECT bk FROM b WHERE NOT EXISTS (SELECT 1 FROM p WHERE pk = bk AND px <> bx)",
];

/// Joins that return rows for each request.
const PROBES: &[&str] = &[
    "SELECT count(*), sum(pk), sum(px), sum(bx), min(bs), max(bs) FROM b JOIN p ON pk = bk",
    "SELECT bk, pk, px, bs FROM b JOIN p ON pk = bk AND px * 2 = bx + 3",
    "SELECT count(*), sum(pk), sum(px), sum(bk), max(bs) FROM b LEFT JOIN p ON pk = bk AND z = 1",
    "SELECT count(*), sum(pk), sum(px), sum(bk), max(bs) FROM b RIGHT JOIN p ON pk = bk",
    "SELECT count(*), sum(pk), sum(px), sum(bk), max(bs) FROM b FULL JOIN p ON pk = bk AND px < bx",
    "SELECT count(*), sum(pk), sum(px) FROM b RIGHT SEMI JOIN p ON pk = bk",
    "SELECT count(*), sum(pk), sum(px) FROM b RIGHT ANTI JOIN p ON pk = bk",
    "SELECT count(*), sum(pk), sum(px) FROM b RIGHT ANTI JOIN p ON pk = bk AND px < bx",
];

async fn drained(pool: &cuberel::datafusion::SharedResources) {
    let idle = async {
        loop {
            let s = pool.snapshot();
            if (
                s.active_streams,
                s.active_requests,
                s.host_bytes,
                s.device_bytes,
                s.readahead_bytes,
            ) == (0, 0, 0, 0, 0)
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(std::time::Duration::from_secs(60), idle)
        .await
        .unwrap_or_else(|_| panic!("{:?}", pool.snapshot()));
}

/// Probes that gather a request while one is in flight return what those
/// that wait do, around request boundaries and without room to read ahead.
async fn readahead(executor: Executor) {
    use cuberel::datafusion::{SharedLimits, SharedResources};
    const REQUEST: usize = 1 << 18;
    for (partitions, partitioned) in [(1, false), (3, false), (3, true)] {
        for rows in [1, REQUEST, REQUEST + 1, 3 * REQUEST * partitions + 5000] {
            let cpu = ahead_context(None, partitions, partitioned, rows, |o| o);
            let several = rows > 2 * REQUEST * partitions;
            let mut expected = Vec::new();
            for &sql in MARKS.iter().chain(PROBES) {
                expected.push((sql, run(&cpu, sql).await.1));
            }
            for (ahead, limit) in [(false, 64 << 20), (true, 64 << 20), (true, 0)] {
                let pool = SharedResources::new(SharedLimits {
                    max_readahead_bytes: limit,
                    ..Default::default()
                });
                let device = ahead_context(
                    Some((executor.clone(), pool.clone(), ahead)),
                    partitions,
                    partitioned,
                    rows,
                    |o| o,
                );
                for (sql, expected) in &expected {
                    let case = format!("{partitions} {partitioned} {rows} {ahead} {limit} {sql}");
                    let (plan, actual) = run(&device, sql).await;
                    assert_eq!(find::<CubeHashJoinExec>(&plan), 1, "{case}");
                    assert!(actual == *expected, "{case}");
                    // Requests read ahead, and refusals to: none with it off,
                    // one of them where the input surely is several requests.
                    let counted = (
                        metric(&plan, "readahead_requests") > 0,
                        metric(&plan, "readahead_denied") > 0,
                    );
                    if several && ahead {
                        assert_eq!(counted, (limit != 0, limit == 0), "{case}");
                    } else if !ahead {
                        assert_eq!(counted, (false, false), "{case}");
                    }
                    drained(&pool).await;
                }
                assert!(pool.snapshot().peak_readahead_bytes <= limit);
            }
        }
    }
}

/// Reading ahead keeps the order of the rows within a partition.
async fn readahead_order(executor: Executor) {
    let mut outputs = Vec::new();
    let mut pools = Vec::new();
    for ahead in [false, true] {
        let pool = cuberel::datafusion::SharedResources::default();
        let ctx = ahead_context(
            Some((executor.clone(), pool.clone(), ahead)),
            1,
            false,
            (3 << 18) + 5000,
            |o| o,
        );
        let mut results = Vec::new();
        for sql in [
            "SELECT pk, px, bs FROM b JOIN p ON pk = bk",
            "SELECT pk, px, bs FROM b RIGHT JOIN p ON pk = bk",
            "SELECT pk, px, z FROM b RIGHT SEMI JOIN p ON pk = bk",
        ] {
            let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
            results.push(concat_batches(&batches[0].schema(), &batches).unwrap());
        }
        // A consumer that stops early drops what was read ahead.
        let sql = "SELECT pk, px, bs FROM b JOIN p ON pk = bk LIMIT 10";
        let (_, rows) = run(&ctx, sql).await;
        assert_eq!(rows.len(), 10);
        pools.push(pool);
        outputs.push(results);
    }
    assert!(outputs[0] == outputs[1]);
    // The results hold their host memory until dropped.
    drop(outputs);
    for pool in &pools {
        drained(pool).await;
    }
}

/// Errors, cancellation and a single device permit while reading ahead.
async fn readahead_lifecycle(executor: Executor) {
    use cuberel::datafusion::{BatchPolicy, SharedLimits, SharedResources};
    const ROWS: usize = (3 << 18) + 5000;
    let error = async |ctx: &SessionContext, sql: &str| {
        ctx.sql(sql)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string()
    };
    // The last request's input fails: after the earlier requests succeeded,
    // and after an earlier request that failed itself.
    let sql = "SELECT bk FROM b WHERE EXISTS (SELECT 1 FROM p WHERE pk / z = bk)";
    let pool = SharedResources::default();
    let on = |o: AdapterOptions| o;
    let device = ahead_context(
        Some((executor.clone(), pool.clone(), true)),
        1,
        false,
        ROWS,
        on,
    );
    let e = error(&device, sql).await;
    assert!(e.to_lowercase().contains("divide by zero"), "{e}");
    drained(&pool).await;
    let strict = ahead_context(
        Some((executor.clone(), pool.clone(), true)),
        1,
        false,
        // One full request, then the failing rows.
        (1 << 18) + 100,
        |o| o.with_batch_policy(BatchPolicy::new(8192, 1 << 17).unwrap()),
    );
    let e = error(&strict, sql).await;
    assert!(!e.to_lowercase().contains("divide by zero"), "{e}");
    drained(&pool).await;

    // Joins with output return that of the requests before the error first.
    let sql = "SELECT bk, pk FROM b JOIN p ON pk / z = bk";
    let mut stream = device
        .sql(sql)
        .await
        .unwrap()
        .execute_stream()
        .await
        .unwrap();
    let (mut rows, mut failed) = (0, None);
    while let Some(batch) = stream.next().await {
        match batch {
            Ok(batch) => rows += batch.num_rows(),
            Err(error) => {
                failed = Some(error.to_string());
                break;
            }
        }
    }
    let failed = failed.expect("the error read ahead").to_lowercase();
    assert!(failed.contains("divide by zero"), "{failed}");
    // Three full requests, of which 5 in 9 rows match.
    assert!(rows > 3 * (1 << 18) / 2, "{rows}");
    assert!(stream.next().await.is_none());
    drop(stream);
    drained(&pool).await;

    // Dropped at any point, the stream gives everything back.
    for sql in [MARKS[0], PROBES[0]] {
        let plan = device
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        for wait in [0, 1, 2, 5, 10, 20, 50] {
            let collecting = collect(plan.clone(), device.task_ctx());
            let _ = tokio::time::timeout(std::time::Duration::from_millis(wait), collecting).await;
            drained(&pool).await;
        }
    }

    // A join reading ahead from a device join, on one permit.
    let one = SharedResources::new(SharedLimits {
        max_device_requests: 1,
        ..Default::default()
    });
    let marks = "SELECT bk FROM b WHERE NOT EXISTS (SELECT 1 FROM p WHERE pk = bk AND EXISTS (SELECT 1 FROM b c WHERE c.bk = p.pk + 3 AND c.bx < 5))";
    let pairs = "SELECT count(*), sum(p.pk), sum(b.bk) FROM b JOIN (SELECT c.bk AS ck, pk FROM b c RIGHT JOIN p ON c.bk = p.pk + 3) p ON p.ck = b.bk";
    for (partitions, sql) in [(1, marks), (3, marks), (1, pairs), (3, pairs)] {
        let cpu = ahead_context(None, partitions, true, ROWS, |o| o);
        let device = ahead_context(
            Some((executor.clone(), one.clone(), true)),
            partitions,
            true,
            ROWS,
            |o| o,
        );
        let (_, expected) = run(&cpu, sql).await;
        let (plan, actual) =
            tokio::time::timeout(std::time::Duration::from_secs(120), run(&device, sql))
                .await
                .expect("no deadlock");
        assert!(find::<CubeHashJoinExec>(&plan) >= 2);
        assert_eq!(actual, expected);
        drained(&one).await;
    }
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
    resident_builds,
    selected_filter_probe,
    semijoin_boundaries,
    shared_builds,
    late_payload,
    late_partitioned_exchange,
    filtered_snapshot,
    semantics,
    placement,
    bounds,
    fused,
    semi_anti,
    semi_anti_segments,
    chains,
    outer_filters,
    partitioned,
    readahead,
    readahead_order,
    readahead_lifecycle
);
