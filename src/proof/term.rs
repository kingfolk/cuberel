//! Terms over booleans and words, which both sides of a proof build: the
//! reference semantics and the IR of a kernel. Equal terms are one term.
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Sort {
    Bool,
    /// A bit pattern of this width. Operations choose its sign.
    Word(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Term(pub(super) usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Op {
    Add,
    Sub,
    Mul,
    UDiv,
    URem,
    BitAnd,
    BitXor,
    Shl,
    /// Logical: zeros come in at the top.
    Shr,
    Equal,
    ULess,
    SLess,
    And,
    Or,
    Not,
    Select,
    /// The high word, then the low one.
    Concat,
    ZeroExtend(u32),
    SignExtend(u32),
    Low(u32),
    High(u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Node {
    Bool(bool),
    Word(u32, u64),
    Var(String, Sort),
    Op(Op, Vec<Term>),
}

#[derive(Clone, Default)]
pub(super) struct Terms {
    nodes: Vec<(Node, Sort)>,
    interned: HashMap<Node, Term>,
}

pub(super) fn mask(width: u32) -> u64 {
    u64::MAX >> (64 - width)
}

fn signed(width: u32, value: u64) -> i64 {
    ((value << (64 - width)) as i64) >> (64 - width)
}

impl Terms {
    pub(super) fn node(&self, term: Term) -> &Node {
        &self.nodes[term.0].0
    }
    pub(super) fn sort(&self, term: Term) -> Sort {
        self.nodes[term.0].1
    }
    pub(super) fn width(&self, term: Term) -> u32 {
        match self.sort(term) {
            Sort::Word(width) => width,
            Sort::Bool => panic!("a word, not a bool"),
        }
    }
    fn intern(&mut self, node: Node, sort: Sort) -> Term {
        *self.interned.entry(node.clone()).or_insert_with(|| {
            self.nodes.push((node, sort));
            Term(self.nodes.len() - 1)
        })
    }
    fn known(&self, term: Term) -> Option<bool> {
        match self.node(term) {
            Node::Bool(value) => Some(*value),
            _ => None,
        }
    }
    pub(super) fn bool(&mut self, value: bool) -> Term {
        self.intern(Node::Bool(value), Sort::Bool)
    }
    pub(super) fn word(&mut self, width: u32, value: u64) -> Term {
        assert_eq!(value & !mask(width), 0, "a constant of {width} bits");
        self.intern(Node::Word(width, value), Sort::Word(width))
    }
    pub(super) fn var(&mut self, name: &str, sort: Sort) -> Term {
        self.intern(Node::Var(name.into(), sort), sort)
    }

    /// Panics if the sorts do not fit, so that no translation can mix widths.
    pub(super) fn op(&mut self, op: Op, args: &[Term]) -> Term {
        let sorts: Vec<_> = args.iter().map(|&a| self.sort(a)).collect();
        let sort = match (op, sorts.as_slice()) {
            (
                Op::Add
                | Op::Sub
                | Op::Mul
                | Op::UDiv
                | Op::URem
                | Op::BitAnd
                | Op::BitXor
                | Op::Shl
                | Op::Shr,
                [Sort::Word(a), Sort::Word(b)],
            ) if a == b => sorts[0],
            (Op::ULess | Op::SLess, [Sort::Word(a), Sort::Word(b)]) if a == b => Sort::Bool,
            (Op::Equal, [a, b]) if a == b => Sort::Bool,
            (Op::And | Op::Or, [Sort::Bool, Sort::Bool]) | (Op::Not, [Sort::Bool]) => Sort::Bool,
            (Op::Select, [Sort::Bool, a, b]) if a == b => *a,
            (Op::Concat, [Sort::Word(a), Sort::Word(b)]) => Sort::Word(a + b),
            (Op::ZeroExtend(to) | Op::SignExtend(to), [Sort::Word(from)]) if *from < to => {
                Sort::Word(to)
            }
            (Op::Low(to) | Op::High(to), [Sort::Word(from)]) if *from > to => Sort::Word(to),
            _ => panic!("{op:?} of {sorts:?}"),
        };
        // Constants, and what makes both sides name the words of an I64 alike.
        match (op, args) {
            (Op::Low(to), &[a]) => {
                if let Node::Op(Op::Concat, parts) = self.node(a)
                    && self.width(parts[1]) == to
                {
                    return parts[1];
                }
            }
            (Op::High(to), &[a]) => {
                if let Node::Op(Op::Concat, parts) = self.node(a)
                    && self.width(parts[0]) == to
                {
                    return parts[0];
                }
            }
            (Op::Select, &[condition, a, b]) if self.known(condition).is_some() => {
                return if self.known(condition) == Some(true) {
                    a
                } else {
                    b
                };
            }
            (Op::And | Op::Or, &[a, b]) if self.known(a).or(self.known(b)).is_some() => {
                let (known, other) = match self.known(a) {
                    Some(known) => (known, b),
                    None => (self.known(b) == Some(true), a),
                };
                // The neutral element, or the one that decides.
                return if known == (op == Op::And) {
                    other
                } else {
                    self.bool(known)
                };
            }
            (Op::Not, &[a]) if self.known(a).is_some() => {
                return self.bool(self.known(a) == Some(false));
            }
            (Op::Select, &[condition, a, b]) => {
                if let (Node::Op(Op::Concat, parts), &Node::Word(width, 0)) =
                    (self.node(a), self.node(b))
                {
                    let (high, low) = (parts[0], parts[1]);
                    let low_width = self.width(low);
                    let zero = self.word(width - low_width, 0);
                    let high = self.op(Op::Select, &[condition, high, zero]);
                    let zero = self.word(low_width, 0);
                    let low = self.op(Op::Select, &[condition, low, zero]);
                    return self.op(Op::Concat, &[high, low]);
                }
            }
            _ => {}
        }
        self.intern(Node::Op(op, args.to_vec()), sort)
    }

    pub(super) fn not(&mut self, a: Term) -> Term {
        self.op(Op::Not, &[a])
    }
    pub(super) fn and(&mut self, a: Term, b: Term) -> Term {
        self.op(Op::And, &[a, b])
    }
    pub(super) fn or(&mut self, a: Term, b: Term) -> Term {
        self.op(Op::Or, &[a, b])
    }
    pub(super) fn equal(&mut self, a: Term, b: Term) -> Term {
        self.op(Op::Equal, &[a, b])
    }
    pub(super) fn select(&mut self, condition: Term, a: Term, b: Term) -> Term {
        self.op(Op::Select, &[condition, a, b])
    }
    pub(super) fn implies(&mut self, a: Term, b: Term) -> Term {
        let not = self.not(a);
        self.or(not, b)
    }

    /// Every term that `roots` need, operands first.
    pub(super) fn needed(&self, roots: &[Term]) -> Vec<Term> {
        let mut used = vec![false; self.nodes.len()];
        for root in roots {
            used[root.0] = true;
        }
        for at in (0..self.nodes.len()).rev() {
            if used[at]
                && let Node::Op(_, args) = &self.nodes[at].0
            {
                args.iter().for_each(|a| used[a.0] = true);
            }
        }
        (0..used.len()).filter(|&at| used[at]).map(Term).collect()
    }

    /// `root` with one term in place of another.
    pub(super) fn replace(&mut self, root: Term, old: Term, new: Term) -> Term {
        let mut images: HashMap<Term, Term> = HashMap::from([(old, new)]);
        for term in self.needed(&[root]) {
            if term != old
                && let Node::Op(op, args) = self.node(term).clone()
            {
                let image: Vec<Term> = (args.iter())
                    .map(|a| images.get(a).copied().unwrap_or(*a))
                    .collect();
                if image != args {
                    let image = self.op(op, &image);
                    images.insert(term, image);
                }
            }
        }
        images.get(&root).copied().unwrap_or(root)
    }

    /// The value of `root` for these variables (false is 0), as a check of
    /// what the solver says.
    pub(super) fn evaluate(&self, root: Term, variables: &HashMap<String, u64>) -> u64 {
        self.evaluate_all(&[root], variables)[&root]
    }

    /// The same for `roots` and all that they need.
    pub(super) fn evaluate_all(
        &self,
        roots: &[Term],
        variables: &HashMap<String, u64>,
    ) -> HashMap<Term, u64> {
        let mut values: HashMap<Term, u64> = HashMap::new();
        for term in self.needed(roots) {
            let value = match self.node(term) {
                Node::Bool(value) => u64::from(*value),
                Node::Word(_, value) => *value,
                Node::Var(name, _) => variables.get(name).copied().unwrap_or(0),
                Node::Op(op, args) => {
                    let v: Vec<u64> = args.iter().map(|a| values[a]).collect();
                    let from = match self.sort(args[0]) {
                        Sort::Word(width) => width,
                        Sort::Bool => 1,
                    };
                    let shifted = |f: fn(u64, u32) -> u64| {
                        if v[1] < u64::from(from) {
                            f(v[0], v[1] as u32)
                        } else {
                            0
                        }
                    };
                    let value = match op {
                        Op::Add => v[0].wrapping_add(v[1]),
                        Op::Sub => v[0].wrapping_sub(v[1]),
                        Op::Mul => v[0].wrapping_mul(v[1]),
                        // As SMT-LIB defines a division by zero.
                        Op::UDiv => v[0].checked_div(v[1]).unwrap_or(u64::MAX),
                        Op::URem => v[0].checked_rem(v[1]).unwrap_or(v[0]),
                        Op::BitAnd => v[0] & v[1],
                        Op::BitXor => v[0] ^ v[1],
                        Op::Shl => shifted(|a, b| a << b),
                        Op::Shr => shifted(|a, b| a >> b),
                        Op::Equal => u64::from(v[0] == v[1]),
                        Op::ULess => u64::from(v[0] < v[1]),
                        Op::SLess => u64::from(signed(from, v[0]) < signed(from, v[1])),
                        Op::And => v[0] & v[1],
                        Op::Or => v[0] | v[1],
                        Op::Not => 1 - v[0],
                        Op::Select => v[if v[0] == 1 { 1 } else { 2 }],
                        Op::Concat => (v[0] << self.width(args[1])) | v[1],
                        Op::ZeroExtend(_) | Op::Low(_) => v[0],
                        Op::SignExtend(_) => signed(from, v[0]) as u64,
                        Op::High(to) => v[0] >> (from - to),
                    };
                    match self.sort(term) {
                        Sort::Word(width) => value & mask(width),
                        Sort::Bool => value,
                    }
                }
            };
            values.insert(term, value);
        }
        values
    }
}
