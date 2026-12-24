//! Asks Z3 whether a term is always true, in two encodings. Either can prove
//! it. Bit vectors are exact, so they also refute; multiplications make them
//! slow. Integers say less about a product than is true, so they only prove.
use super::term::{Node, Op, Sort, Term, Terms, mask};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt::Write as _,
    io::Write as _,
    process::{Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// By this encoding.
    Proved(&'static str),
    /// These variables make it false, which evaluation confirms.
    Refuted(BTreeMap<String, u64>),
    /// Neither, for these reasons.
    Unknown(String),
}

/// `None` where Z3 is not installed.
pub(super) fn version() -> Option<String> {
    let out = Command::new("z3").arg("--version").output().ok()?;
    Some(String::from_utf8_lossy(&out.stdout).trim().into())
}

/// `CUBEREL_PROOF_FILES` is a directory for a copy of every question.
fn z3(text: &str, limit: Duration) -> String {
    if let Some(directory) = std::env::var_os("CUBEREL_PROOF_FILES") {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let name = format!("{}.smt2", NEXT.fetch_add(1, Ordering::Relaxed));
        std::fs::write(std::path::Path::new(&directory).join(name), text)
            .expect("write a question");
    }
    let mut child = Command::new("z3")
        .args(["-in", &format!("-T:{}", limit.as_secs().max(1))])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("start z3");
    let mut input = child.stdin.take().expect("piped");
    // Z3 may answer and leave before it has read everything.
    let _ = input.write_all(text.as_bytes());
    drop(input);
    let out = child.wait_with_output().expect("run z3");
    String::from_utf8_lossy(&out.stdout).trim().into()
}

/// Whether it multiplies two variables.
pub(super) fn has_products(terms: &Terms, goal: Term) -> bool {
    terms.needed(&[goal]).iter().any(|&t| {
        matches!(terms.node(t), Node::Op(Op::Mul, args)
            if args.iter().all(|&a| !matches!(terms.node(a), Node::Word(..))))
    })
}

/// Whether it divides.
pub(super) fn has_quotients(terms: &Terms, goal: Term) -> bool {
    (terms.needed(&[goal]).iter()).any(|&t| matches!(terms.node(t), Node::Op(Op::UDiv, _)))
}

/// Variables that make `goal` false, from a few thousand guesses.
pub(super) fn counterexample(terms: &Terms, goal: Term) -> Option<BTreeMap<String, u64>> {
    (assignments(terms, &[goal], 4000))
        .find(|variables| terms.evaluate(goal, variables) == 0)
        .map(|variables| variables.into_iter().collect())
}

/// Whether `goal` holds for every value of its variables.
pub(super) fn prove(terms: &Terms, goal: Term, limit: Duration) -> Verdict {
    let products = has_products(terms, goal);
    // Integers first for products. Long sums can be hard for bit vectors too.
    let mut reasons = String::new();
    let short = if products {
        None
    } else {
        Some(ask_bit_vectors(
            terms,
            goal,
            limit.min(Duration::from_secs(2)),
        ))
    };
    let answer = short.filter(|answer| !answer.starts_with("timeout"));
    let answer = match answer {
        Some(answer) => answer,
        None => match by_integers(terms, goal, limit) {
            Ok(()) => return Verdict::Proved("integers"),
            Err(why) => {
                write!(reasons, "integers: {why}; ").unwrap();
                ask_bit_vectors(terms, goal, limit)
            }
        },
    };
    match answer.lines().next() {
        Some("unsat") => Verdict::Proved("bit vectors"),
        Some("sat") => {
            let model = model(&answer);
            let variables = model.iter().map(|(k, v)| (k.clone(), *v)).collect();
            assert_eq!(
                terms.evaluate(goal, &variables),
                0,
                "Z3 and the evaluator disagree on {model:?}"
            );
            Verdict::Refuted(model)
        }
        _ => Verdict::Unknown(format!("{reasons}bit vectors: {answer}")),
    }
}

/// Separately for NULL and not NULL of every operand, which is a condition
/// `x != 0` here. Each question is then about numbers only.
pub(super) fn by_integers(terms: &Terms, goal: Term, limit: Duration) -> Result<(), String> {
    let mut terms = terms.clone();
    let mut left = vec![goal];
    while let Some(goal) = left.pop() {
        let needed = terms.needed(&[goal]);
        let valid = needed.iter().find_map(|&term| {
            let Node::Op(Op::Select, args) = terms.node(term) else {
                return None;
            };
            let Node::Op(Op::Not, equal) = terms.node(args[0]) else {
                return None;
            };
            matches!(terms.node(equal[0]), Node::Op(Op::Equal, args)
                if matches!(terms.node(args[1]), Node::Word(_, 0)))
            .then_some(args[0])
        });
        if let Some(valid) = valid {
            for case in [false, true] {
                let case = terms.bool(case);
                left.push(terms.replace(goal, valid, case));
            }
            continue;
        }
        let (terms, goal) = with_word_products(&terms, goal, limit);
        match z3(&integers(&terms, goal)?, limit).as_str() {
            "unsat" => {}
            other => return Err(other.into()),
        }
    }
    Ok(())
}

/// The high word of an unsigned product takes many steps from products of
/// halves. Where a term of `goal` seems to be one, prove that by itself and
/// go on with the product in its place.
fn with_word_products(terms: &Terms, mut goal: Term, limit: Duration) -> (Terms, Term) {
    let mut terms = terms.clone();
    let mut pairs = Vec::new();
    for term in terms.needed(&[goal]) {
        if let Node::Op(Op::Mul, args) = terms.node(term).clone()
            && terms.width(term) == 64
        {
            let words = [args[0], args[1]].map(|arg| match terms.node(arg) {
                Node::Op(Op::SignExtend(_) | Op::ZeroExtend(_), of) if terms.width(of[0]) == 32 => {
                    of[0]
                }
                _ => terms.op(Op::Low(32), &[arg]),
            });
            if !pairs.contains(&words) {
                pairs.push(words);
            }
        }
    }
    for pair in pairs {
        let [a, b] = pair.map(|word| terms.op(Op::ZeroExtend(64), &[word]));
        let product = terms.op(Op::Mul, &[a, b]);
        let high = terms.op(Op::High(32), &[product]);
        let samples = samples(&terms, &[goal, high]);
        let same = (terms.needed(&[goal]).into_iter()).find(|&term| {
            term != high
                && matches!(terms.node(term), Node::Op(..))
                && terms.sort(term) == Sort::Word(32)
                && samples.iter().all(|values| values[&term] == values[&high])
        });
        if let Some(term) = same {
            let lemma = terms.equal(term, high);
            if let Ok(text) = integers(&terms, lemma)
                && z3(&text, limit) == "unsat"
            {
                goal = terms.replace(goal, term, high);
            }
        }
    }
    (terms, goal)
}

/// The values of all that `roots` need, for some values of the variables.
pub(super) fn samples(terms: &Terms, roots: &[Term]) -> Vec<HashMap<Term, u64>> {
    assignments(terms, roots, 64)
        .map(|variables| terms.evaluate_all(roots, &variables))
        .collect()
}

/// Values for the variables of `roots`: random ones, and those near a limit.
fn assignments(
    terms: &Terms,
    roots: &[Term],
    count: usize,
) -> impl Iterator<Item = HashMap<String, u64>> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let variables: Vec<(String, u64)> = (terms.needed(roots).into_iter())
        .filter_map(|term| match terms.node(term) {
            Node::Var(name, Sort::Bool) => Some((name.clone(), 1)),
            Node::Var(name, Sort::Word(width)) => Some((name.clone(), mask(*width))),
            _ => None,
        })
        .collect();
    (0..count).map(move |_| {
        (variables.iter())
            .map(|(name, mask)| {
                let value = match random() % 4 {
                    0 => random() % 4,
                    // Around the smallest and the largest signed number.
                    1 => (mask / 2 + 3).wrapping_sub(random() % 4),
                    // Few bits, so that some products just fit.
                    2 => random() >> (random() % 64),
                    _ => random(),
                };
                (name.clone(), value & mask)
            })
            .collect()
    })
}

fn ask_bit_vectors(terms: &Terms, goal: Term, limit: Duration) -> String {
    z3(&bit_vectors(terms, goal), limit)
}

/// The variables of a goal, which are the lines after `sat`: `((name #x..))`.
fn model(answer: &str) -> BTreeMap<String, u64> {
    answer
        .lines()
        .skip(1)
        .map(|line| {
            let line = line.trim_matches(['(', ')']);
            let (name, value) = line.split_once(' ').expect("name and value");
            let value = match value {
                "true" => 1,
                "false" => 0,
                _ => match (value.strip_prefix("#x"), value.strip_prefix("#b")) {
                    (Some(hex), _) => u64::from_str_radix(hex, 16).expect("hex"),
                    (_, Some(bits)) => u64::from_str_radix(bits, 2).expect("bits"),
                    _ => panic!("a value of Z3: {line}"),
                },
            };
            (name.into(), value)
        })
        .collect()
}

fn bit_vectors(terms: &Terms, goal: Term) -> String {
    let needed = terms.needed(&[goal]);
    let mut text = String::from("(set-logic QF_BV)\n");
    let sort = |sort| match sort {
        Sort::Bool => "Bool".to_string(),
        Sort::Word(width) => format!("(_ BitVec {width})"),
    };
    let mut variables = Vec::new();
    for &term in &needed {
        let Term(id) = term;
        let body = match terms.node(term) {
            Node::Bool(value) => value.to_string(),
            Node::Word(width, value) => format!("(_ bv{value} {width})"),
            Node::Var(name, ty) => {
                variables.push(name);
                writeln!(text, "(declare-const {name} {})", sort(*ty)).unwrap();
                name.clone()
            }
            Node::Op(op, args) => {
                let from = match terms.sort(args[0]) {
                    Sort::Word(width) => width,
                    Sort::Bool => 0,
                };
                let name = match op {
                    Op::Add => "bvadd".into(),
                    Op::Sub => "bvsub".into(),
                    Op::Mul => "bvmul".into(),
                    Op::UDiv => "bvudiv".into(),
                    Op::URem => "bvurem".into(),
                    Op::BitAnd => "bvand".into(),
                    Op::BitXor => "bvxor".into(),
                    Op::Shl => "bvshl".into(),
                    Op::Shr => "bvlshr".into(),
                    Op::Equal => "=".into(),
                    Op::ULess => "bvult".into(),
                    Op::SLess => "bvslt".into(),
                    Op::And => "and".into(),
                    Op::Or => "or".into(),
                    Op::Not => "not".into(),
                    Op::Select => "ite".into(),
                    Op::Concat => "concat".into(),
                    Op::ZeroExtend(to) => format!("(_ zero_extend {})", to - from),
                    Op::SignExtend(to) => format!("(_ sign_extend {})", to - from),
                    Op::Low(to) => format!("(_ extract {} 0)", to - 1),
                    Op::High(to) => format!("(_ extract {} {})", from - 1, from - to),
                };
                let args: String = args.iter().map(|a| format!(" t{}", a.0)).collect();
                format!("({name}{args})")
            }
        };
        let ty = sort(terms.sort(term));
        writeln!(text, "(define-fun t{id} () {ty} {body})").unwrap();
    }
    writeln!(text, "(assert (not t{}))\n(check-sat)", goal.0).unwrap();
    for name in variables {
        writeln!(text, "(get-value ({name}))").unwrap();
    }
    text
}

const HALF: u128 = 1 << 16;

/// A nonnegative integer: how to write it, and its maximum.
type Atom = (String, u128);
/// A coefficient and what it multiplies.
type Summand = (u128, Atom);

/// Words are integers from 0 to 2^width - 1, and every wrap is a `mod`, but for
/// those that the bounds of the operands exclude. A word that is multiplied is a
/// sum of parts, halves or whole words, and a product of two parts is
/// `(prod a b)`, of which Z3 learns the bounds and nothing else. What is left is
/// linear. This is sound: the true product is one such function.
struct Integers<'a> {
    terms: &'a Terms,
    /// Whether some term takes the half of a word. Otherwise the factors are
    /// whole words, and there are fewer products.
    split: bool,
    text: String,
    halves: HashMap<Term, [Atom; 2]>,
    products: HashSet<(String, String)>,
    /// No word is larger, whatever the variables are.
    most: HashMap<Term, u128>,
}

fn integers(terms: &Terms, goal: Term) -> Result<String, String> {
    let needed = terms.needed(&[goal]);
    let split = needed.iter().any(|&term| match terms.node(term) {
        Node::Op(Op::Shr | Op::BitAnd, args) => {
            matches!(terms.node(args[1]), Node::Word(32, 16 | 0xffff))
        }
        _ => false,
    });
    let mut to = Integers {
        terms,
        split,
        // The older simplex: on these, the default one often never ends.
        text: "(set-option :smt.arith.solver 2)\n(declare-fun prod (Int Int) Int)\n(declare-fun shifted (Int Int) Int)\n".into(),
        halves: HashMap::new(),
        products: HashSet::new(),
        most: HashMap::new(),
    };
    for term in needed {
        if let Sort::Word(width) = terms.sort(term) {
            let most = to.bound(term).min(mask(width).into());
            to.most.insert(term, most);
        }
        // By what defines the quotient. From `div`, Z3 often does not find it.
        if let Node::Op(Op::UDiv, args) = terms.node(term)
            && let Some(by) = to.constant(args[1]).filter(|&by| by != 0)
        {
            let (quotient, value) = (term.0, args[0].0);
            writeln!(
                to.text,
                "(declare-const t{quotient} Int)(declare-const r{quotient} Int)\n\
                 (assert (and (<= 0 r{quotient} {}) (= t{value} (+ (* {by} t{quotient}) r{quotient}))))",
                by - 1
            )
            .unwrap();
            continue;
        }
        let body = to.body(term)?;
        let ty = match terms.sort(term) {
            Sort::Bool => "Bool",
            Sort::Word(_) => "Int",
        };
        writeln!(to.text, "(define-fun t{} () {ty} {body})", term.0).unwrap();
    }
    writeln!(to.text, "(assert (not t{}))\n(check-sat)", goal.0).unwrap();
    Ok(to.text)
}

impl Integers<'_> {
    fn constant(&self, term: Term) -> Option<u64> {
        match self.terms.node(term) {
            Node::Word(_, value) => Some(*value),
            _ => None,
        }
    }

    /// The largest value of a word whose operands have theirs in `most`. If it
    /// does not fit the word, the operation may wrap.
    fn bound(&self, term: Term) -> u128 {
        let Node::Op(op, args) = self.terms.node(term) else {
            return self.constant(term).map_or(u128::MAX, u128::from);
        };
        let most = |at: usize| self.most.get(&args[at]).copied();
        let constant = args.get(1).and_then(|&b| self.constant(b)).map(u128::from);
        let bound = match (op, constant) {
            (Op::Add, _) => most(0).zip(most(1)).map(|(a, b)| a + b),
            (Op::Mul, _) => most(0).zip(most(1)).and_then(|(a, b)| a.checked_mul(b)),
            // What is left of a division by a constant.
            (Op::Sub, _) if let Some(by) = self.divisor(args[0], args[1]) => Some(by - 1),
            (Op::UDiv, Some(by)) if by != 0 => most(0).map(|a| a / by),
            (Op::URem, Some(by)) if by != 0 => most(0).map(|a| a.min(by - 1)),
            (Op::Shl, Some(by)) if by < 64 => most(0).map(|a| a << by),
            (Op::Shr, Some(by)) if by < 64 => most(0).map(|a| a >> by),
            (Op::BitAnd, _) => most(0).zip(most(1)).map(|(a, b)| a.min(b)),
            (Op::ZeroExtend(_) | Op::Low(_), _) => most(0),
            (Op::Select, _) => most(1).zip(most(2)).map(|(a, b)| a.max(b)),
            _ => None,
        };
        bound.unwrap_or(u128::MAX)
    }

    /// `c` if `b` is `a / c * c`, which is at most `a`.
    fn divisor(&self, a: Term, b: Term) -> Option<u128> {
        let Node::Op(Op::Mul, product) = self.terms.node(b) else {
            return None;
        };
        let Node::Op(Op::UDiv, quotient) = self.terms.node(product[0]) else {
            return None;
        };
        let by = self.constant(quotient[1]).filter(|&by| by != 0)?;
        (quotient[0] == a && self.constant(product[1]) == Some(by)).then_some(by.into())
    }

    /// A word of 32 bits as its high and low 16. Where the form of the word
    /// tells them, both sides get the same names.
    fn halves(&mut self, term: Term) -> [Atom; 2] {
        if let Some(halves) = self.halves.get(&term) {
            return halves.clone();
        }
        let zero = || (String::from("0"), 0);
        let halves = match self.terms.node(term).clone() {
            Node::Op(Op::ZeroExtend(_), args) if self.terms.width(args[0]) <= 16 => {
                [zero(), (format!("t{}", args[0].0), HALF - 1)]
            }
            Node::Op(Op::Shr, args) if self.constant(args[1]) == Some(16) => {
                let [high, _] = self.halves(args[0]);
                [zero(), high]
            }
            Node::Op(Op::BitAnd, args) if self.constant(args[1]) == Some(0xffff) => {
                let [_, low] = self.halves(args[0]);
                [zero(), low]
            }
            // Zero where the condition is false.
            Node::Op(Op::Select, args) if self.constant(args[2]) == Some(0) => self
                .halves(args[1])
                .map(|half| Self::only_if(args[0], half)),
            _ => {
                let t = term.0;
                writeln!(
                    self.text,
                    "(declare-const h{t} Int)(declare-const l{t} Int)\n\
                     (assert (and (<= 0 h{t} 65535) (<= 0 l{t} 65535) \
                     (= t{t} (+ (* 65536 h{t}) l{t}))))"
                )
                .unwrap();
                [(format!("h{t}"), HALF - 1), (format!("l{t}"), HALF - 1)]
            }
        };
        self.halves.insert(term, halves.clone());
        halves
    }

    fn only_if(condition: Term, (name, max): Atom) -> Atom {
        if max == 0 {
            return (name, max);
        }
        (format!("(ite t{} {name} 0)", condition.0), max)
    }

    /// Summands of `term`, all of them counted.
    fn summands(&mut self, term: Term) -> Result<Vec<Summand>, String> {
        let width = self.terms.width(term);
        if let Some(value) = self.constant(term) {
            return Ok(vec![(value.into(), ("1".into(), 1))]);
        }
        if let Node::Op(Op::Select, args) = self.terms.node(term)
            && let Some(value) = self.constant(args[1])
            && self.constant(args[2]) == Some(0)
        {
            let holds = Self::only_if(args[0], ("1".into(), 1));
            return Ok(vec![(value.into(), holds)]);
        }
        if width <= 16 {
            return Ok(vec![(1, (format!("t{}", term.0), mask(width).into()))]);
        }
        if width == 32 && self.split {
            let [high, low] = self.halves(term);
            return Ok(vec![(HALF, high), (1, low)]);
        }
        match self.terms.node(term).clone() {
            Node::Op(Op::Concat, args) => {
                let shift = self.terms.width(args[1]);
                let mut all: Vec<Summand> = (self.summands(args[0])?.into_iter())
                    .map(|(c, atom)| (c << shift, atom))
                    .collect();
                all.extend(self.summands(args[1])?);
                Ok(all)
            }
            Node::Op(Op::ZeroExtend(_), args) => self.summands(args[0]),
            Node::Op(Op::SignExtend(to), args) => {
                let from = self.terms.width(args[0]);
                let mut all = self.summands(args[0])?;
                let sign = format!("(ite (>= t{} {}) 1 0)", args[0].0, 1_u128 << (from - 1));
                all.push(((1 << to) - (1 << from), (sign, 1)));
                Ok(all)
            }
            Node::Op(Op::Select, args) if self.constant(args[2]) == Some(0) => {
                let all = self.summands(args[1])?.into_iter();
                Ok(all
                    .map(|(c, atom)| (c, Self::only_if(args[0], atom)))
                    .collect())
            }
            _ if width == 32 => Ok(vec![(1, (format!("t{}", term.0), mask(width).into()))]),
            node => Err(format!("a factor of {width} bits, {node:?}")),
        }
    }

    fn product(&mut self, a: &Atom, b: &Atom) -> String {
        if a.1 == 0 || b.1 == 0 {
            return "0".into();
        }
        // A factor of 0 or 1 is a condition.
        for (bit, other) in [(a, b), (b, a)] {
            if bit.1 == 1 {
                return format!("(ite (= {} 1) {} 0)", bit.0, other.0);
            }
        }
        let (x, y) = if a.0 <= b.0 { (a, b) } else { (b, a) };
        let product = format!("(prod {} {})", x.0, y.0);
        let key = (x.0.clone(), y.0.clone());
        if self.products.insert(key) {
            let max = a.1 * b.1;
            writeln!(self.text, "(assert (<= 0 {product} {max}))").unwrap();
        }
        product
    }

    fn body(&mut self, term: Term) -> Result<String, String> {
        let t = |a: Term| format!("t{}", a.0);
        let (op, args) = match self.terms.node(term).clone() {
            Node::Bool(value) => return Ok(value.to_string()),
            Node::Word(_, value) => return Ok(value.to_string()),
            Node::Var(name, sort) => {
                let ty = if sort == Sort::Bool { "Bool" } else { "Int" };
                writeln!(self.text, "(declare-const {name} {ty})").unwrap();
                if let Sort::Word(width) = sort {
                    writeln!(self.text, "(assert (<= 0 {name} {}))", mask(width)).unwrap();
                }
                return Ok(name);
            }
            Node::Op(op, args) => (op, args),
        };
        // 2^width of the first operand.
        let size = match self.terms.sort(args[0]) {
            Sort::Word(width) => 1_u128 << width,
            Sort::Bool => 2,
        };
        let sign = |a: Term| format!("(ite (>= t{0} {1}) (- t{0} {size}) t{0})", a.0, size / 2);
        let (a, b) = (t(args[0]), args.get(1).map(|&b| t(b)).unwrap_or_default());
        let fits = self.bound(term) < size;
        Ok(match op {
            Op::Add if fits => format!("(+ {a} {b})"),
            Op::Sub if fits => format!("(- {a} {b})"),
            Op::Add => format!("(mod (+ {a} {b}) {size})"),
            Op::Sub => format!("(mod (- {a} {b}) {size})"),
            // Linear as it is. Halves would only hide that.
            Op::Mul if args.iter().any(|&a| self.constant(a).is_some()) => match fits {
                true => format!("(* {a} {b})"),
                false => format!("(mod (* {a} {b}) {size})"),
            },
            Op::Mul => {
                let (left, right) = (self.summands(args[0])?, self.summands(args[1])?);
                let mut sum = String::from("0");
                for (c, x) in &left {
                    for (d, y) in &right {
                        // Coefficients count modulo 2^width, which divides 2^128.
                        let factor = c.wrapping_mul(*d) % size;
                        if factor == 0 {
                            continue;
                        }
                        let value = self.product(x, y);
                        // The nearest to zero of the congruent coefficients.
                        if factor > size / 2 {
                            write!(sum, " (* (- {}) {value})", size - factor).unwrap();
                        } else {
                            write!(sum, " (* {factor} {value})").unwrap();
                        }
                    }
                }
                format!("(mod (+ {sum} 0) {size})")
            }
            // Quotients by a constant have no body.
            Op::UDiv => return Err("a division by a variable".into()),
            Op::URem => {
                let by = self.constant(args[1]).filter(|&by| by != 0);
                format!("(mod {a} {})", by.ok_or("a division by a variable")?)
            }
            Op::BitAnd => self.bit_and(args[0], args[1])?,
            // The top bit alone: adding it wraps where it was set.
            Op::BitXor if self.constant(args[1]).map(u128::from) == Some(size / 2) => {
                format!("(mod (+ {a} {}) {size})", size / 2)
            }
            // Equal arguments give equal results, which is all that is said.
            Op::Shr if self.constant(args[1]).is_none() && size == 1 << 32 => {
                let shifted = format!("(shifted {a} {b})");
                writeln!(self.text, "(assert (<= 0 {shifted} {a}))").unwrap();
                shifted
            }
            Op::Shl | Op::Shr => {
                let by = self.constant(args[1]).filter(|&by| 1_u128 << by < size);
                let by = by.ok_or("a shift by a variable")?;
                if op == Op::Shl && fits {
                    format!("(* {a} {})", 1_u128 << by)
                } else if op == Op::Shl {
                    format!("(mod (* {a} {}) {size})", 1_u128 << by)
                } else if by == 16 && size == 1 << 32 {
                    self.halves(args[0])[0].0.clone()
                } else {
                    format!("(div {a} {})", 1_u128 << by)
                }
            }
            Op::Equal => format!("(= {a} {b})"),
            Op::ULess => format!("(< {a} {b})"),
            Op::SLess => format!("(< {} {})", sign(args[0]), sign(args[1])),
            Op::And => format!("(and {a} {b})"),
            Op::Or => format!("(or {a} {b})"),
            Op::Not => format!("(not {a})"),
            Op::Select => format!("(ite {a} {b} {})", t(args[2])),
            Op::Concat => format!("(+ (* {} {a}) {b})", 1_u128 << self.terms.width(args[1])),
            Op::ZeroExtend(_) => a,
            Op::SignExtend(to) => {
                let more = (1_u128 << to) - size;
                format!("(ite (>= {a} {}) (+ {a} {more}) {a})", size / 2)
            }
            Op::Low(to) => format!("(mod {a} {})", 1_u128 << to),
            Op::High(to) => format!("(div {a} {})", size >> to),
            Op::BitXor => return Err("this bitwise operation".into()),
        })
    }

    /// With the low bits, or with a word that is all ones or zero.
    fn bit_and(&mut self, a: Term, b: Term) -> Result<String, String> {
        let ones = mask(self.terms.width(a));
        for (mask, other) in [(b, a), (a, b)] {
            if let Some(mask) = self.constant(mask)
                && (mask & mask.wrapping_add(1)) == 0
            {
                return Ok(if mask == 0xffff && ones == 0xffff_ffff {
                    self.halves(other)[1].0.clone()
                } else {
                    format!("(mod t{} {})", other.0, u128::from(mask) + 1)
                });
            }
            if let Node::Op(Op::Select, args) = self.terms.node(mask)
                && self.constant(args[1]) == Some(ones)
                && self.constant(args[2]) == Some(0)
            {
                return Ok(format!("(ite t{} t{} 0)", args[0].0, other.0));
            }
        }
        Err("this bitwise operation".into())
    }
}
