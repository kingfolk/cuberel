//! Filters whose conjuncts are evaluated in stages ordered by their sampled
//! cost, against DataFusion's own results (`docs/experiments/roadmap-2026-12.md`, Q12).
#![cfg(feature = "datafusion")]
use arrow_array::{ArrayRef, Date32Array, Int64Array, RecordBatch, StringArray, StringViewArray};
use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const PARTITIONS: usize = 4;
const ROWS: i64 = 30_000;

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn add(ctx: &SessionContext, name: &str, columns: Vec<(&str, ArrayRef)>) {
    let batch = RecordBatch::try_from_iter_with_nullable(
        columns.into_iter().map(|(name, array)| (name, array, true)),
    )
    .unwrap();
    let rows = batch.num_rows();
    let chunk = rows.div_ceil(PARTITIONS * 8);
    let mut parts = vec![vec![]; PARTITIONS];
    for (i, start) in (0..rows).step_by(chunk).enumerate() {
        parts[i % PARTITIONS].push(batch.slice(start, chunk.min(rows - start)));
    }
    ctx.register_table(
        name,
        Arc::new(MemTable::try_new(batch.schema(), parts).unwrap()),
    )
    .unwrap();
}

/// `line`, shaped like TPC-H lineitem's Q12 columns with some NULLs, a small
/// `modes` table to join, and `picks`, of which a filter keeps a few keys.
fn tables(ctx: &SessionContext) {
    const MODES: [&str; 7] = ["MAIL", "SHIP", "AIR", "RAIL", "TRUCK", "REG AIR", "FOB"];
    let mut state = 0x2545_f491u64;
    let (mut ship, mut commit, mut receipt, mut mode, mut note, mut qty) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for i in 0..ROWS {
        let order = (next(&mut state) % 2400) as i32;
        let s = order + 1 + (next(&mut state) % 121) as i32;
        let c = order + 30 + (next(&mut state) % 61) as i32;
        let r = s + 1 + (next(&mut state) % 30) as i32;
        let null = |state: &mut u64| next(state).is_multiple_of(29);
        ship.push((!null(&mut state)).then_some(s));
        commit.push((!null(&mut state)).then_some(c));
        receipt.push((!null(&mut state)).then_some(r));
        let m = MODES[(next(&mut state) % 7) as usize];
        mode.push((!null(&mut state)).then_some(m));
        note.push((i % 5 != 0).then(|| format!("{m} note number {} with a long tail", i % 211)));
        qty.push((!null(&mut state)).then_some((next(&mut state) % 50) as i64));
    }
    add(
        ctx,
        "line",
        vec![
            ("k", Arc::new((0..ROWS).map(Some).collect::<Int64Array>())),
            ("ship", Arc::new(Date32Array::from(ship))),
            ("commit", Arc::new(Date32Array::from(commit))),
            ("receipt", Arc::new(Date32Array::from(receipt))),
            ("mode", Arc::new(StringViewArray::from(mode))),
            ("note", Arc::new(StringArray::from(note))),
            ("qty", Arc::new(Int64Array::from(qty))),
        ],
    );
    add(
        ctx,
        "picks",
        vec![
            ("p_k", Arc::new((0..ROWS).map(Some).collect::<Int64Array>())),
            (
                "p_pick",
                Arc::new((0..ROWS).map(|k| Some(k % 997)).collect::<Int64Array>()),
            ),
        ],
    );
    add(
        ctx,
        "modes",
        vec![
            ("m_name", Arc::new(StringViewArray::from(MODES.to_vec()))),
            ("m_rank", Arc::new((0..7).map(Some).collect::<Int64Array>())),
        ],
    );
}

fn context(options: Option<AdapterOptions>) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(PARTITIONS);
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
    tables(&ctx);
    ctx
}

/// The plan and its rows.
async fn run(ctx: &SessionContext, sql: &str) -> (String, String) {
    let plan = ctx.sql(sql).await.unwrap();
    let plan = plan.create_physical_plan().await.unwrap();
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    let batches = collect(plan, ctx.task_ctx())
        .await
        .unwrap_or_else(|e| panic!("{e}\n{sql}\n{shown}"));
    (shown, pretty_format_batches(&batches).unwrap().to_string())
}

const Q12: &str = "mode IN ('MAIL', 'SHIP') AND commit < receipt AND ship < commit \
                   AND receipt >= DATE '1970-01-01' + INTERVAL '700' DAY \
                   AND receipt < DATE '1970-01-01' + INTERVAL '1065' DAY";

/// (SQL, whether its filter is staged)
fn queries() -> Vec<(String, bool)> {
    vec![
        (
            format!("SELECT k, mode FROM line WHERE {Q12} ORDER BY k"),
            true,
        ),
        // Every column out, so every stage keeps them all.
        (format!("SELECT * FROM line WHERE {Q12} ORDER BY k"), true),
        (
            format!(
                "SELECT mode, count(*), sum(qty) FROM line WHERE {Q12} GROUP BY mode ORDER BY mode"
            ),
            true,
        ),
        (format!("SELECT count(*) FROM line WHERE {Q12}"), true),
        // A limit on the filter itself.
        (
            format!("SELECT count(*) FROM (SELECT k FROM line WHERE {Q12} LIMIT 7)"),
            true,
        ),
        // Strings, LIKE, NOT, IS NULL, a widening cast and arithmetic.
        (
            "SELECT k, note FROM line WHERE note LIKE '%number 1%' AND NOT (qty > 40) \
             AND mode IS NOT NULL AND CAST(qty AS DOUBLE) * 2 < 70 AND qty < k \
             AND receipt < DATE '1970-01-01' + INTERVAL '500' DAY ORDER BY k"
                .into(),
            true,
        ),
        // Below a join.
        (
            format!(
                "SELECT m_rank, count(*) FROM line, modes WHERE mode = m_name AND {Q12} \
                 GROUP BY m_rank ORDER BY m_rank"
            ),
            true,
        ),
        // An addition may overflow on rows another conjunct dropped.
        (
            format!("SELECT k FROM line WHERE {Q12} AND qty + 1 < k ORDER BY k"),
            false,
        ),
        // A division may fail on them.
        (
            format!("SELECT k FROM line WHERE {Q12} AND 100 / (qty + 1) > 3 ORDER BY k"),
            false,
        ),
        // One conjunct.
        (
            "SELECT k FROM line WHERE mode IN ('MAIL', 'SHIP') OR ship < commit ORDER BY k".into(),
            false,
        ),
        // Both keep most rows: nothing to gain.
        (
            "SELECT k FROM line WHERE receipt > DATE '1970-01-01' + INTERVAL '200' DAY \
             AND qty > 3 ORDER BY k"
                .into(),
            false,
        ),
    ]
}

fn filters(plan: &str) -> usize {
    plan.matches("FilterExec:").count()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_rows_as_datafusion() {
    let plain = context(None);
    let staged = context(Some(AdapterOptions::throughput_cpu().with_filter_order(1)));
    let off = context(Some(AdapterOptions::throughput_cpu().with_filter_order(0)));
    // The table is smaller than the preset's threshold.
    let small = context(Some(AdapterOptions::throughput_cpu()));
    for (sql, expect) in queries() {
        let (shown, expected) = run(&plain, &sql).await;
        let written = filters(&shown);
        let (plan, got) = run(&staged, &sql).await;
        assert_eq!(got, expected, "{sql}\n{plan}");
        assert_eq!(filters(&plan) > written, expect, "{sql}\n{plan}");
        for ctx in [&off, &small] {
            let (plan, got) = run(ctx, &sql).await;
            assert_eq!(got, expected, "{sql}\n{plan}");
            assert_eq!(
                filters(&plan),
                filters(&run(&off, &sql).await.0),
                "{sql}\n{plan}"
            );
        }
    }
}

/// A conjunct that takes far longer than the others comes last, however it is
/// written. They are timed for real here, so Q12 will not do: where its strings
/// and dates cost about the same, it has another order. `filter_order.rs` tests
/// that one with fixed timings. The strings are slow to search, but quick to
/// copy to a later stage.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cheap_conjuncts_first() {
    let staged = context(Some(AdapterOptions::throughput_cpu().with_filter_order(1)));
    let rows = 0..8000_i64;
    let text = |k| Some("a".repeat(120) + if k % 3 == 0 { "b" } else { "" });
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "k",
            Arc::new(rows.clone().map(Some).collect::<Int64Array>()),
        ),
        (
            "part",
            Arc::new(rows.clone().map(|k| Some(k % 9)).collect::<Int64Array>()),
        ),
        ("text", Arc::new(rows.map(text).collect::<StringArray>())),
    ];
    add(&staged, "pages", columns);
    let sql = "SELECT count(*) FROM pages WHERE text LIKE '%a_a_a_b%' AND part = 3 AND k > 100";
    let (plan, rows) = run(&staged, sql).await;
    assert!(rows.contains("| 878 "), "{rows}");
    // The plan lists the last stage first.
    let stages = plan.lines().rev().filter(|l| l.contains("FilterExec:"));
    let stages: String = stages.collect();
    let place = |what: &str| stages.find(what).unwrap_or_else(|| panic!("{plan}"));
    assert!(place("LIKE") > place("part@").max(place("k@")), "{plan}");
}

/// A join's key test, which drops most rows, comes before every stage, as it
/// came before the predicate of the filter written (TPC-H Q19).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn key_tests_before_the_stages() {
    let sql = format!(
        "SELECT count(*), sum(qty) FROM line, picks WHERE k = p_k AND p_pick = 0 AND {Q12}"
    );
    let (_, expected) = run(&context(None), &sql).await;
    let options = AdapterOptions::throughput_cpu()
        .with_filter_order(1)
        .with_key_bitmaps(1);
    let (plan, got) = run(&context(Some(options)), &sql).await;
    assert_eq!(got, expected, "{plan}");
    let lines: Vec<&str> = plan.lines().collect();
    let tested = (lines.iter())
        .position(|l| l.contains("KeyFilterExec:"))
        .unwrap_or_else(|| panic!("{plan}"));
    assert!(lines[tested + 1].contains("DataSourceExec"), "{plan}");
    assert!(
        lines[..tested].iter().any(|l| l.contains(" FilterExec:")),
        "{plan}"
    );
}
