//! Proofs that a kernel computes what its expression means, for every row and
//! every value: values, NULLs and overflow flags of integers and booleans.
//!
//! One side is [`reference`], the other the CubeCL IR that the emitter builds
//! for a kernel; Z3 shows that they agree. docs/design/expression-proofs.md
//! says what this covers and what it takes for granted. [`aggregate`] goes on
//! with the kernels that aggregate the values of expressions.
mod aggregate;
mod kernel;
mod reference;
mod solver;
mod term;

use crate::ir_support::uint;
use crate::{Arithmetic, KernelProgram};
use crate::{
    Comparison, DataType, Expr, ExprId, ExprNode, Field, Schema,
    abi::{BindingLayout, BufferSource, InputValidity, PhysicalType, ScalarSource},
    col, param, prepare,
};
use cubecl::{
    Device,
    ir::dialect::cmp::UMinOp,
    prelude::{Client, KernelBuilder},
};
use kernel::{Kernel, Memory, Mutation, POSITION, ROWS, element, places, scalar, translate};
use reference::{Inputs, Nullable, meaning};
use solver::{Verdict, by_integers, counterexample, prove};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    io::Write as _,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use term::{Op, Sort, Term, Terms};

/// For each question to Z3. The slowest takes a few seconds.
const LIMIT: Duration = Duration::from_secs(60);

struct Case {
    name: String,
    expr: Expr,
    program: KernelProgram,
    validity: InputValidity,
    /// As on a device with 32-bit integers only.
    words: bool,
}

/// What a kernel reads for `row`, as the values that it stands for.
fn row_inputs(
    terms: &mut Terms,
    schema: &Schema,
    layout: &BindingLayout,
    words: bool,
    row: Term,
) -> Inputs {
    let mut validity = HashMap::new();
    let mut columns = HashMap::new();
    for (slot, buffer) in layout.buffers().iter().enumerate() {
        let at = places(terms, layout, slot, row, words);
        let mut var = |place, width| terms.var(&element(slot, place), Sort::Word(width));
        match buffer.source() {
            BufferSource::Column(id) => {
                let value = match buffer.element_type() {
                    PhysicalType::I32 => var(0, 32),
                    PhysicalType::I64 if words => {
                        let (low, high) = (var(0, 32), var(1, 32));
                        terms.op(Op::Concat, &[high, low])
                    }
                    PhysicalType::I64 => var(0, 64),
                    // Little-endian: the first row of a word is at the bottom.
                    PhysicalType::U8 | PhysicalType::U16 if words => {
                        let word = var(0, 32);
                        let bits = 8 * buffer.element_type().size_bytes() as u32;
                        let per_word = terms.word(32, (32 / bits).into());
                        let within = terms.op(Op::URem, &[row, per_word]);
                        let bits_term = terms.word(32, bits.into());
                        let shift = terms.op(Op::Mul, &[within, bits_term]);
                        let value = terms.op(Op::Shr, &[word, shift]);
                        terms.op(Op::Low(bits), &[value])
                    }
                    PhysicalType::U8 => var(0, 8),
                    PhysicalType::U16 => var(0, 16),
                    other => panic!("no proofs about {other:?}"),
                };
                columns.insert(schema.columns()[id.index()].name().to_owned(), value);
            }
            BufferSource::ColumnValidity(id) => {
                let word = var(0, 32);
                let bit = if layout.input_validity(id) == InputValidity::Bitmap {
                    let width = terms.word(32, 32);
                    let within = terms.op(Op::URem, &[row, width]);
                    let bit = terms.op(Op::Shr, &[word, within]);
                    let one = terms.word(32, 1);
                    terms.op(Op::BitAnd, &[bit, one])
                } else {
                    word
                };
                let zero = terms.word(32, 0);
                let null = terms.equal(bit, zero);
                let valid = terms.not(null);
                validity.insert(schema.columns()[id.index()].name().to_owned(), valid);
            }
            _ => assert_eq!(at, [row], "an output has one element per row"),
        }
    }
    let mut parameters = HashMap::new();
    let mut present = HashMap::new();
    for (slot, source) in layout.scalars().iter().enumerate() {
        let mut var = |word, width| terms.var(&scalar(slot, word), Sort::Word(width));
        match source.source() {
            ScalarSource::RowCount => {}
            ScalarSource::Parameter(id) => {
                let value = match source.element_type() {
                    PhysicalType::I32 => var(0, 32),
                    PhysicalType::I64 if words => {
                        let (low, high) = (var(0, 32), var(1, 32));
                        terms.op(Op::Concat, &[high, low])
                    }
                    PhysicalType::I64 => var(0, 64),
                    other => panic!("no proofs about {other:?}"),
                };
                parameters.insert(schema.parameters()[id.index()].name().to_owned(), value);
            }
            ScalarSource::ParameterValidity(id) => {
                let (word, zero) = (var(0, 32), terms.word(32, 0));
                let null = terms.equal(word, zero);
                let valid = terms.not(null);
                present.insert(schema.parameters()[id.index()].name().to_owned(), valid);
            }
        }
    }
    let mut nullable = |values: HashMap<String, Term>, valid: HashMap<String, Term>| {
        let all = terms.bool(true);
        values
            .into_iter()
            .map(|(name, value)| {
                let valid = valid.get(&name).copied().unwrap_or(all);
                let value = Nullable::new(terms, valid, value);
                (name, value)
            })
            .collect()
    };
    Inputs {
        columns: nullable(columns, validity),
        parameters: nullable(parameters, present),
    }
}

/// A kernel to prove right.
trait Subject: Sync {
    fn name(&self) -> &str;
    /// What must always be true, by name, and the kernel with this error.
    fn goals(
        &self,
        client: &Client,
        terms: &mut Terms,
        mutation: Option<Mutation>,
    ) -> (Vec<(String, Term)>, Kernel);
}

impl Subject for Case {
    fn name(&self) -> &str {
        &self.name
    }

    fn goals(
        &self,
        client: &Client,
        terms: &mut Terms,
        mutation: Option<Mutation>,
    ) -> (Vec<(String, Term)>, Kernel) {
        let case = self;
        let layout = BindingLayout::with_input_validities(&case.program, |_| case.validity);
        let kernel = translate(terms, client, &case.program, &layout, case.words, mutation);
        let row = terms.var(POSITION, Sort::Word(32));
        let schema = case.program.schema();
        let inputs = row_inputs(terms, schema, &layout, case.words, row);
        let expected = meaning(terms, &case.expr, &inputs);
        let t = terms;
        let position = t.var(POSITION, Sort::Word(32));
        let rows = t.var(ROWS, Sort::Word(32));
        // `BindingLayout::extent` keeps the bytes of every buffer within U32.
        let widest = layout.buffers().iter().map(|b| b.element_type());
        let widest = widest.map(PhysicalType::size_bytes).max().unwrap().max(4);
        let most = t.word(32, u64::from(u32::MAX) / widest);
        let more = t.op(Op::ULess, &[most, rows]);
        let accepted = t.not(more);
        let in_range = t.op(Op::ULess, &[position, rows]);
        let row = t.and(accepted, in_range);

        let mut goals = Vec::new();
        for (name, goal) in &kernel.defined {
            goals.push((name.clone(), t.implies(accepted, *goal)));
        }
        let flag = |t: &mut Terms, value| {
            let (one, zero) = (t.word(32, 1), t.word(32, 0));
            t.select(value, one, zero)
        };
        for (slot, buffer) in layout.buffers().iter().enumerate() {
            let (name, value) = match buffer.source() {
                BufferSource::Output if t.sort(expected.result.value) == Sort::Bool => {
                    ("the value", flag(t, expected.result.value))
                }
                BufferSource::Output => ("the value", expected.result.value),
                BufferSource::OutputValidity => ("the validity", flag(t, expected.result.valid)),
                BufferSource::OutputError => ("the overflow flag", flag(t, expected.overflow)),
                _ => continue,
            };
            let stores = kernel.stores.iter();
            let stores: Vec<_> = stores
                .filter(|s| s.memory == Memory::Buffer(slot))
                .collect();
            let [store] = stores.as_slice() else {
                panic!("{}: one store of {name}, not {}", case.name, stores.len());
            };
            let same = t.equal(store.value, value);
            goals.push((name.into(), t.implies(row, same)));
            let when = t.equal(store.when, in_range);
            goals.push((format!("when to store {name}"), t.implies(accepted, when)));
            let at = t.equal(store.at, position);
            goals.push((format!("where to store {name}"), t.implies(store.when, at)));
        }
        // Without a plane, nothing may need it.
        if !case.program.output_nullable() {
            goals.push(("no validity".into(), t.implies(row, expected.result.valid)));
        }
        if !case.program.has_integer_arithmetic() {
            let fits = t.not(expected.overflow);
            goals.push(("no overflow flag".into(), t.implies(row, fits)));
        }
        (goals, kernel)
    }
}

/// Runs `f` for every item on all cores.
fn each<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(at) else { break };
                    let result = f(item);
                    results.lock().unwrap().push((at, result));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(at, _)| *at);
    results.into_iter().map(|(_, result)| result).collect()
}

/// Past the capture of the test harness, which hides what a passing test says.
fn say(text: &str) {
    let _ = writeln!(std::io::stderr(), "{text}");
}

/// Whether to go on. `CUBEREL_REQUIRE_Z3` makes a missing Z3 a failure.
fn solver_is_there(test: &str) -> bool {
    if let Some(version) = solver::version() {
        say(&format!("{test}: {version}"));
        return true;
    }
    assert!(
        std::env::var_os("CUBEREL_REQUIRE_Z3").is_none(),
        "{test}: z3 is not installed"
    );
    say(&format!(
        "{test}: SKIPPED, nothing is proved: z3 is not installed"
    ));
    false
}

const I32: DataType = DataType::I32;
const I64: DataType = DataType::I64;

/// Columns `a`, `b`, `c`, `d` and parameters `p`, `q` of these types.
/// Uppercase names are nullable.
fn schema(columns: &[(&str, DataType)], parameters: &[(&str, DataType)]) -> Schema {
    let fields = |fields: &[(&str, DataType)]| {
        fields
            .iter()
            .map(|(name, ty)| {
                let nullable = name.chars().all(char::is_uppercase);
                Field::new(*name, *ty).with_nullable(nullable)
            })
            .collect::<Vec<_>>()
    };
    Schema::from_fields(&fields(columns), &fields(parameters)).unwrap()
}

#[derive(Default)]
struct Cases(Vec<Case>);

impl Cases {
    /// On both kinds of device, and with every form of validity if a column
    /// has one. The words of an I64 result are two cases, since a kernel has
    /// no I64 output.
    fn add(&mut self, name: &str, expr: Expr, schema: &Schema) {
        let program = prepare(&expr, schema).unwrap_or_else(|e| panic!("{name}: {e}"));
        if program.output_type() == I64 {
            self.add(&format!("high({name})"), expr.clone().high_word(), schema);
            self.add(&format!("low({name})"), expr.low_word_biased(), schema);
            return;
        }
        let nullable = |id: crate::ColumnId| schema.columns()[id.index()].is_nullable();
        let nullable = (program.nodes().iter())
            .any(|n| matches!(n.op(), crate::ScalarOp::Column(id) if nullable(id)));
        let forms: &[InputValidity] = if nullable {
            &[
                InputValidity::Dense,
                InputValidity::Bitmap,
                InputValidity::AllValid,
            ]
        } else {
            &[InputValidity::Dense]
        };
        for &validity in forms {
            for words in [false, true] {
                let device = if words { "words" } else { "native" };
                self.0.push(Case {
                    name: format!("{name} [{device}, {validity:?}]"),
                    expr: expr.clone(),
                    program: program.clone(),
                    validity,
                    words,
                });
            }
        }
    }
}

const COMPARISONS: [Comparison; 6] = [
    Comparison::Equal,
    Comparison::NotEqual,
    Comparison::LessThan,
    Comparison::LessThanOrEqual,
    Comparison::GreaterThan,
    Comparison::GreaterThanOrEqual,
];

fn binary(a: Expr, b: Expr, node: impl FnOnce(ExprId, ExprId) -> ExprNode) -> Expr {
    let mut nodes = a.nodes().to_vec();
    let (left, offset) = (a.root(), nodes.len());
    // One leaf, so there is nothing to rebase.
    assert_eq!(b.nodes().len(), 1);
    nodes.extend(b.nodes().iter().cloned());
    nodes.push(node(left, ExprId::new(offset)));
    let root = ExprId::new(nodes.len() - 1);
    Expr::from_nodes(nodes, root)
}

/// Each node over inputs of any value, for every nullability of its operands.
fn single_nodes() -> Vec<Case> {
    let mut cases = Cases::default();
    let u8 = DataType::U8;
    let u16 = DataType::U16;
    for ty in [I32, I64] {
        let inputs = schema(&[("a", ty), ("A", ty)], &[("p", ty), ("P", ty)]);
        for name in ["a", "A"] {
            cases.add(&format!("{ty} column {name}"), col(name), &inputs);
            let null = col(name).is_null();
            cases.add(&format!("{ty} column {name} is null"), null, &inputs);
        }
        for name in ["p", "P"] {
            cases.add(&format!("{ty} parameter {name}"), param(name), &inputs);
            let null = param(name).is_null();
            cases.add(&format!("{ty} parameter {name} is null"), null, &inputs);
        }
        let inputs = schema(&[("a", ty), ("A", ty), ("b", ty), ("B", ty)], &[]);
        for (a, b) in [("a", "b"), ("a", "B"), ("A", "b"), ("A", "B")] {
            let mut add = |name: &str, node: &dyn Fn(ExprId, ExprId) -> ExprNode| {
                let expr = binary(col(a), col(b), node);
                cases.add(&format!("{ty} {name}({a}, {b})"), expr, &inputs);
            };
            add("add", &ExprNode::Add);
            add("sub", &ExprNode::Sub);
            add("mul", &ExprNode::Mul);
            if ty == I32 {
                for op in [Arithmetic::Add, Arithmetic::Sub, Arithmetic::Mul] {
                    add(&format!("wrapping {op:?}"), &|a, b| {
                        ExprNode::Wrapping(op, a, b)
                    });
                }
            }
            for comparison in COMPARISONS {
                add(&format!("{comparison:?}"), &|a, b| {
                    ExprNode::Compare(comparison, a, b)
                });
            }
        }
        // `x < y` is any of true, false and NULL.
        for (condition, a, b) in [
            ("xy", "a", "b"),
            ("xy", "A", "b"),
            ("xy", "a", "B"),
            ("XY", "a", "b"),
            ("XY", "A", "B"),
        ] {
            let names: Vec<String> = condition.chars().map(String::from).collect();
            let columns = [
                (names[0].as_str(), I32),
                (names[1].as_str(), I32),
                (a, ty),
                (b, ty),
            ];
            let test = col(&names[0]).lt(col(&names[1]));
            cases.add(
                &format!("{ty} select({condition}, {a}, {b})"),
                test.select(col(a), col(b)),
                &schema(&columns, &[]),
            );
        }
    }
    for a in ["a", "A"] {
        for by in [1, 2, 7, 10, 86_400, 1 << 20, i32::MAX as u32] {
            let inputs = schema(&[(a, I32)], &[]);
            cases.add(&format!("i32 {a} / {by}"), col(a).quotient(by), &inputs);
        }
        // By 65535, the rest needs all of its 16 bits.
        for by in [1, 2, 7, 60, 1000, 65_535, 1 << 16, 1 << 31] {
            let inputs = schema(&[(a, I64)], &[]);
            cases.add(&format!("i64 {a} / {by}"), col(a).quotient(by), &inputs);
        }
        let mut cast = |from, to| {
            let inputs = schema(&[(a, from)], &[]);
            let name = format!("cast({from} {a}, {to})");
            cases.add(&name, col(a).cast(to), &inputs);
        };
        cast(I32, I64);
        for from in [u8, u16] {
            cast(from, I32);
            cast(from, I64);
        }
        for ty in [u8, u16] {
            let null = col(a).is_null();
            cases.add(&format!("{ty} {a} is null"), null, &schema(&[(a, ty)], &[]));
        }
    }
    let inputs = [
        ("u", I32),
        ("v", I32),
        ("x", I32),
        ("y", I32),
        ("U", I32),
        ("V", I32),
        ("X", I32),
        ("Y", I32),
    ];
    let inputs = schema(&inputs, &[]);
    let left = [
        ("bool", col("u").lt(col("v"))),
        ("BOOL", col("U").lt(col("V"))),
    ];
    let right = [
        ("bool", col("x").lt(col("y"))),
        ("BOOL", col("X").lt(col("Y"))),
    ];
    for (a, left) in &left {
        cases.add(&format!("not {a}"), !left.clone(), &inputs);
        cases.add(&format!("{a} is null"), left.clone().is_null(), &inputs);
        for (b, right) in &right {
            let and = left.clone().and(right.clone());
            cases.add(&format!("{a} and {b}"), and, &inputs);
            let or = left.clone().or(right.clone());
            cases.add(&format!("{a} or {b}"), or, &inputs);
            // Neither branch of a Bool select is a leaf.
            let select = left.clone().select(right.clone(), left.clone());
            cases.add(&format!("select({a}, {b}, {a})"), select, &inputs);
        }
    }
    cases.0
}

/// Nodes on nodes, mostly where the emitter or `prepare` looks at more than
/// one: overflow that a parent hides, NULLs that a condition excludes, shared
/// and unused nodes, and the order of the scalars.
fn combinations() -> Vec<Case> {
    let mut cases = Cases::default();
    let ints = schema(
        &[("a", I32), ("B", I32), ("c", I32), ("D", I32)],
        &[("p", I32), ("Q", I32)],
    );
    let longs = schema(
        &[("a", I64), ("B", I64), ("c", I32), ("D", I32)],
        &[("p", I64), ("q", I32), ("R", I64), ("S", I32), ("t", I64)],
    );
    for (name, expr) in [
        ("(a + B) - c", (col("a") + col("B")) - col("c")),
        ("a * p + Q", col("a") * param("p") + param("Q")),
        ("a * B + c", col("a") * col("B") + col("c")),
        ("a * a", {
            let a = ExprId::new(0);
            let nodes = vec![ExprNode::Column("a".into()), ExprNode::Mul(a, a)];
            Expr::from_nodes(nodes, ExprId::new(1))
        }),
        (
            "a + B > c and D is null",
            (col("a") + col("B")).gt(col("c")).and(col("D").is_null()),
        ),
        (
            "a + c overflows under a false and",
            col("a")
                .lt(col("a"))
                .and((col("a") + col("c")).gt(param("p"))),
        ),
        ("(a + c) is null", (col("a") + col("c")).is_null()),
        (
            "wrapping a + B, then checked - c",
            col("a").wrapping(Arithmetic::Add, col("B")) - col("c"),
        ),
        (
            "coalesce(B, D, a)",
            col("B")
                .is_null()
                .select(col("D"), col("B"))
                .is_null()
                .select(col("a"), col("B").is_null().select(col("D"), col("B"))),
        ),
        (
            "coalesce(B, a) is not nullable",
            col("B").is_null().select(col("a"), col("B")),
        ),
        (
            "case when B is not null then B else a",
            (!col("B").is_null()).select(col("B"), col("a")),
        ),
        (
            "case when B > D then B else a",
            col("B").gt(col("D")).select(col("B"), col("a")),
        ),
        (
            "case when B > D then D else B",
            col("B").gt(col("D")).select(col("D"), col("B")),
        ),
        ("nullif(B, a), by a parameter", {
            let equal = col("B").eq_expr(col("a"));
            equal.select(param("Q"), col("B"))
        }),
        (
            "case a when c then a + c when p then c - a else D",
            col("a").eq_expr(col("c")).select(
                col("a") + col("c"),
                col("a")
                    .eq_expr(param("p"))
                    .select(col("c") - col("a"), col("D")),
            ),
        ),
        (
            "not (B < a or D is null) and B <> D",
            (!col("B").lt(col("a")).or(col("D").is_null())).and(col("B").ne_expr(col("D"))),
        ),
        (
            "a - a / 7 * p",
            col("a") - col("a").quotient(7) * param("p"),
        ),
        ("an unused overflow", {
            let [a, c, sum] = [0, 1, 2].map(ExprId::new);
            let nodes = vec![
                ExprNode::Column("a".into()),
                ExprNode::Column("c".into()),
                ExprNode::Add(a, c),
                ExprNode::Compare(Comparison::LessThan, a, c),
            ];
            assert_eq!(sum.index() + 1, nodes.len() - 1);
            Expr::from_nodes(nodes, ExprId::new(3))
        }),
        ("an unused overflow next to a used one", {
            let [a, c] = [0, 1].map(ExprId::new);
            let nodes = vec![
                ExprNode::Column("a".into()),
                ExprNode::Column("c".into()),
                ExprNode::Add(a, c),
                ExprNode::Sub(a, c),
            ];
            Expr::from_nodes(nodes, ExprId::new(3))
        }),
    ] {
        cases.add(name, expr, &ints);
    }
    for (name, expr) in [
        ("i64 (a + B) - p", (col("a") + col("B")) - param("p")),
        ("i64 a + c", col("a") + col("c").cast(I64)),
        ("i64 a / 1000 / 60", col("a").quotient(1000).quotient(60)),
        ("i64 a / 1000 + p", col("a").quotient(1000) + param("p")),
        (
            "i64 (a - p) / 65536",
            (col("a") - param("p")).quotient(65_536),
        ),
        (
            "i64 a - p + R + t",
            col("a") - param("p") + param("R") + param("t"),
        ),
        (
            "i64 parameters among i32 ones",
            (param("R") + param("t"))
                .gt(param("p"))
                .select(param("q"), param("S")),
        ),
        (
            "i64 c * D, exactly",
            col("c").cast(I64) * col("D").cast(I64),
        ),
        ("i64 a * c + p", col("a") * col("c").cast(I64) + param("p")),
        (
            "i64 case when a > B then a else c",
            col("a").gt(col("B")).select(col("a"), col("c").cast(I64)),
        ),
        (
            "i64 case when B > D then B else p, through a cast",
            col("B")
                .gt(col("D").cast(I64))
                .select(col("D").cast(I64), param("p")),
        ),
        (
            "i64 high(a) + low(a), checked",
            col("a").high_word() + col("a").low_word_biased(),
        ),
        (
            "i64 a >= p and a < t",
            col("a").ge(param("p")).and(col("a").lt(param("t"))),
        ),
    ] {
        cases.add(name, expr, &longs);
    }
    let narrow = schema(&[("a", DataType::U8), ("B", DataType::U16)], &[("p", I32)]);
    let sum = col("a").cast(I32) + col("B").cast(I32) * param("p");
    cases.add("u8 a + u16 B * p", sum, &narrow);
    let wide = col("a").cast(I64).lt(col("B").cast(I64));
    cases.add("u8 a < u16 B as i64", wide, &narrow);
    cases.0
}

fn client() -> Client {
    Device::cpu().expect("CPU required").client()
}

/// Proves every goal of every case, or fails with those it cannot prove.
/// `CUBEREL_PROOF` leaves only the cases whose name contains it.
fn check<S: Subject>(test: &str, mut cases: Vec<S>) {
    if let Ok(part) = std::env::var("CUBEREL_PROOF") {
        cases.retain(|case| case.name().contains(&part));
    }
    if !solver_is_there(test) {
        return;
    }
    let client = client();
    let start = std::time::Instant::now();
    let results = each(&cases, |case| {
        let mut terms = Terms::default();
        let (goals, kernel) = case.goals(&client, &mut terms, None);
        let verdicts: Vec<_> = goals
            .into_iter()
            .map(|(name, goal)| {
                let start = std::time::Instant::now();
                (name, prove(&terms, goal, LIMIT), start.elapsed())
            })
            .collect();
        (verdicts, kernel.seen)
    });
    let mut by: BTreeMap<&str, usize> = BTreeMap::new();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut slowest = (Duration::ZERO, String::new());
    let mut failures = Vec::new();
    for (case, (verdicts, operations)) in cases.iter().zip(results) {
        for (name, count) in operations {
            *seen.entry(name).or_default() += count;
        }
        for (goal, verdict, took) in verdicts {
            let name = format!("{}: {goal}", case.name());
            match verdict {
                Verdict::Proved(encoding) => *by.entry(encoding).or_default() += 1,
                Verdict::Refuted(model) => failures.push(format!("FALSE {name}: {model:?}")),
                Verdict::Unknown(why) => failures.push(format!("NOT PROVED {name}: {why}")),
            }
            if took > slowest.0 {
                slowest = (took, name);
            }
        }
    }
    say(&format!(
        "{test}: {} kernels, goals proved by {by:?}, {} not proved, in {:.1?}; slowest {:.1?}, {}\n  \
         operations: {seen:?}",
        cases.len(),
        failures.len(),
        start.elapsed(),
        slowest.0,
        slowest.1
    ));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn every_node_means_what_it_should() {
    check("single nodes", single_nodes());
}

#[test]
fn combinations_mean_what_they_should() {
    check("combinations", combinations());
}

/// What became of the wrong operations.
struct Outcomes {
    refuted: usize,
    /// The kernel is still right, with other goals than before.
    proved: Vec<String>,
}

/// Every operation of these kernels, wrong one at a time.
fn refute<S: Subject>(test: &str, cases: &[S]) -> Outcomes {
    let client = client();
    let mut wrong = Vec::new();
    for case in cases {
        let (_, kernel) = case.goals(&client, &mut Terms::default(), None);
        wrong.extend((0..kernel.mutable.len()).map(|at| (case, Mutation { at })));
    }
    enum Outcome {
        /// No output depends on the operation.
        Unused,
        Refuted,
        /// No proof, and no counterexample either.
        Unproved(String),
        /// The kernel is still right.
        Proved(String),
    }
    let outcomes = each(&wrong, |&(case, mutation)| {
        let mut terms = Terms::default();
        let (right, _) = case.goals(&client, &mut terms, None);
        let (mut goals, kernel) = case.goals(&client, &mut terms, Some(mutation));
        // Those that are the same have their proof.
        goals.retain(|(_, goal)| !right.iter().any(|(_, known)| known == goal));
        if goals.is_empty() {
            return Outcome::Unused;
        }
        let limit = Duration::from_secs(10);
        for (_, goal) in &goals {
            // The integers prove by saying less than is true. So they must
            // not prove what is false for some values.
            let integers =
                solver::has_products(&terms, *goal) || solver::has_quotients(&terms, *goal);
            if integers && counterexample(&terms, *goal).is_some() {
                let proof = by_integers(&terms, *goal, limit);
                assert!(proof.is_err(), "{}: a false proof", case.name());
                return Outcome::Refuted;
            }
        }
        let operation = &kernel.mutable[mutation.at];
        let name = format!("{}: {operation} {}", case.name(), mutation.at);
        let mut proved = true;
        let changed: BTreeSet<&str> = goals.iter().map(|(name, _)| name.as_str()).collect();
        let changed = Vec::from_iter(changed).join(", ");
        for (_, term) in goals {
            match prove(&terms, term, limit) {
                Verdict::Refuted(_) => return Outcome::Refuted,
                Verdict::Proved(_) => {}
                Verdict::Unknown(_) => proved = false,
            }
        }
        if proved {
            Outcome::Proved(format!("{name}, in {changed}"))
        } else {
            Outcome::Unproved(name)
        }
    });
    let (mut unused, mut refuted) = (0, 0);
    let (mut unproved, mut proved) = (Vec::new(), Vec::new());
    for outcome in outcomes {
        match outcome {
            Outcome::Unused => unused += 1,
            Outcome::Refuted => refuted += 1,
            Outcome::Unproved(name) => unproved.push(name),
            Outcome::Proved(name) => proved.push(name),
        }
    }
    say(&format!(
        "{test}: {refuted} refuted, {} not proved {unproved:?}, {} still right, \
         {unused} without effect on an output",
        unproved.len(),
        proved.len()
    ));
    Outcomes { refuted, proved }
}

/// Every operation of some kernels, wrong one at a time, must be found out.
/// Otherwise the proofs above would not say much.
#[test]
fn a_wrong_operation_is_refuted() {
    if !solver_is_there("wrong operations") {
        return;
    }
    let chosen = [
        "i32 add(a, B)",
        "i32 sub(A, b)",
        "i32 mul(a, b)",
        "i32 mul(A, B)",
        "i32 wrapping Mul(a, b)",
        "i32 LessThanOrEqual(A, b)",
        "i32 select(XY, A, B)",
        "high(i64 add(a, b))",
        "high(i64 sub(a, b))",
        "high(i64 mul(a, b))",
        "low(i64 mul(a, b))",
        "i64 Equal(a, b)",
        "i64 LessThan(a, B)",
        "i64 GreaterThanOrEqual(a, b)",
        "i32 a / 7",
        "high(i64 a / 60)",
        "low(i64 a / 65536)",
        "high(cast(i32 a, i64))",
        "cast(u8 a, i32)",
        "low(cast(u16 A, i64))",
        "BOOL and BOOL",
        "BOOL or BOOL",
        "not BOOL",
        "BOOL is null",
    ];
    let mut cases = single_nodes();
    cases.retain(|case| {
        let name = case.name.split(" [").next().unwrap();
        chosen.contains(&name) && case.validity != InputValidity::AllValid
    });
    let found: std::collections::HashSet<_> = (cases.iter())
        .map(|case| case.name.split(" [").next().unwrap())
        .collect();
    assert_eq!(found.len(), chosen.len(), "{found:?}");
    let mut outcomes = refute("wrong operations", &cases);
    // Whether a zero counts as negative makes no difference to the overflow of
    // a sum: with a zero there is none, and the result has the other's sign.
    let harmless = |name: &String| {
        (name.starts_with("i32 add") || name.starts_with("i32 sub"))
            && name.contains(": cmp.s_less_than")
    };
    outcomes.proved.retain(|name| !harmless(name));
    assert!(outcomes.proved.is_empty(), "{}", outcomes.proved.join("\n"));
    assert!(outcomes.refuted > 500, "only {}", outcomes.refuted);
}

/// An operation without a meaning here stops the translation.
#[test]
#[should_panic(expected = "no meaning for cmp.u_min")]
fn an_unknown_operation_is_an_error() {
    let builder = KernelBuilder::new(kernel::settings());
    let (a, b) = (uint(&builder.scope, 1), uint(&builder.scope, 2));
    let scope = &builder.scope;
    scope.register_with_result(&UMinOp::new(scope.ctx_mut(), a, b));
    let program = prepare(&col("a"), &schema(&[("a", I32)], &[])).unwrap();
    let layout = BindingLayout::new(&program);
    let kernel = builder.build();
    let mut terms = Terms::default();
    let row = terms.var(POSITION, Sort::Word(32));
    kernel::read(&mut terms, &kernel, Some(&layout), row, false, None);
}
