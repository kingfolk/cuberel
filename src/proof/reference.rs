//! What an expression means, for integers and booleans, without a look at the
//! emitter. docs/design/checked-i32.md and three-valued-predicates.md say it
//! in words.
use super::term::{Op, Sort, Term, Terms};
use crate::{Arithmetic, Comparison, DataType, Expr, ExprId, ExprNode};
use std::collections::HashMap;

/// A value or NULL. The value of a NULL is zero or false, which is also what a
/// kernel stores for it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Nullable {
    pub(super) valid: Term,
    pub(super) value: Term,
}

impl Nullable {
    pub(super) fn new(terms: &mut Terms, valid: Term, value: Term) -> Self {
        if valid == terms.bool(true) {
            return Self { valid, value };
        }
        let none = match terms.sort(value) {
            Sort::Bool => terms.bool(false),
            Sort::Word(width) => terms.word(width, 0),
        };
        let value = terms.select(valid, value, none);
        Self { valid, value }
    }
}

pub(super) struct Meaning {
    pub(super) result: Nullable,
    /// The row fails: a checked operation under the root overflowed.
    pub(super) overflow: Term,
}

pub(super) struct Inputs {
    pub(super) columns: HashMap<String, Nullable>,
    pub(super) parameters: HashMap<String, Nullable>,
}

pub(super) fn meaning(terms: &mut Terms, expr: &Expr, inputs: &Inputs) -> Meaning {
    let mut of = Evaluation {
        overflow: terms.bool(false),
        terms,
        expr,
        inputs,
        known: HashMap::new(),
    };
    let result = of.node(expr.root());
    Meaning {
        result,
        overflow: of.overflow,
    }
}

struct Evaluation<'a> {
    terms: &'a mut Terms,
    expr: &'a Expr,
    inputs: &'a Inputs,
    overflow: Term,
    known: HashMap<ExprId, Nullable>,
}

impl Evaluation<'_> {
    /// Every operand is evaluated, whatever the others are, so an overflow
    /// anywhere under the root counts.
    fn node(&mut self, id: ExprId) -> Nullable {
        if let Some(&known) = self.known.get(&id) {
            return known;
        }
        let result = match &self.expr.nodes()[id.index()] {
            ExprNode::Column(name) => self.inputs.columns[name],
            ExprNode::Parameter(name) => self.inputs.parameters[name],
            &ExprNode::Add(a, b) => self.arithmetic(Op::Add, a, b, true),
            &ExprNode::Sub(a, b) => self.arithmetic(Op::Sub, a, b, true),
            &ExprNode::Mul(a, b) => self.arithmetic(Op::Mul, a, b, true),
            &ExprNode::Wrapping(op, a, b) => {
                let op = match op {
                    Arithmetic::Add => Op::Add,
                    Arithmetic::Sub => Op::Sub,
                    Arithmetic::Mul => Op::Mul,
                };
                self.arithmetic(op, a, b, false)
            }
            &ExprNode::Compare(comparison, a, b) => {
                let (a, b) = (self.node(a), self.node(b));
                let t = &mut *self.terms;
                let value = match comparison {
                    Comparison::Equal | Comparison::NotEqual => t.equal(a.value, b.value),
                    Comparison::LessThan | Comparison::GreaterThanOrEqual => {
                        t.op(Op::SLess, &[a.value, b.value])
                    }
                    Comparison::GreaterThan | Comparison::LessThanOrEqual => {
                        t.op(Op::SLess, &[b.value, a.value])
                    }
                };
                let value = match comparison {
                    Comparison::NotEqual
                    | Comparison::GreaterThanOrEqual
                    | Comparison::LessThanOrEqual => t.not(value),
                    _ => value,
                };
                self.strict(&[a, b], value)
            }
            // Known if one operand decides, whatever the other is.
            &ExprNode::And(a, b) => {
                let (a, b) = (self.node(a), self.node(b));
                let [(a_true, a_false), (b_true, b_false)] = [a, b].map(|x| self.truth(x));
                let known_true = self.terms.and(a_true, b_true);
                let known_false = self.terms.or(a_false, b_false);
                self.known_as(known_true, known_false)
            }
            &ExprNode::Or(a, b) => {
                let (a, b) = (self.node(a), self.node(b));
                let [(a_true, a_false), (b_true, b_false)] = [a, b].map(|x| self.truth(x));
                let known_true = self.terms.or(a_true, b_true);
                let known_false = self.terms.and(a_false, b_false);
                self.known_as(known_true, known_false)
            }
            &ExprNode::Not(a) => {
                let a = self.node(a);
                let value = self.terms.not(a.value);
                self.strict(&[a], value)
            }
            &ExprNode::IsNull(a) => {
                let a = self.node(a);
                let value = self.terms.not(a.valid);
                self.strict(&[], value)
            }
            &ExprNode::Cast(a, to) => {
                let a = self.node(a);
                let to = match to {
                    DataType::I32 => 32,
                    DataType::I64 => 64,
                    other => panic!("a cast to {other}"),
                };
                // The narrow types are unsigned, I32 is not.
                let extend = match self.terms.width(a.value) {
                    8 | 16 => Op::ZeroExtend(to),
                    _ => Op::SignExtend(to),
                };
                let value = self.terms.op(extend, &[a.value]);
                self.strict(&[a], value)
            }
            // The bits count as an unsigned integer.
            &ExprNode::Quotient(a, by) => {
                let a = self.node(a);
                let by = self.terms.word(self.terms.width(a.value), by.into());
                let value = self.terms.op(Op::UDiv, &[a.value, by]);
                self.strict(&[a], value)
            }
            &ExprNode::HighWord(a) => {
                let a = self.node(a);
                let value = self.terms.op(Op::High(32), &[a.value]);
                self.strict(&[a], value)
            }
            &ExprNode::LowWordBiased(a) => {
                let a = self.node(a);
                let low = self.terms.op(Op::Low(32), &[a.value]);
                let bias = self.terms.word(32, 1 << 31);
                let value = self.terms.op(Op::Sub, &[low, bias]);
                self.strict(&[a], value)
            }
            &ExprNode::Select(condition, a, b) => {
                let (condition, a, b) = (self.node(condition), self.node(a), self.node(b));
                let (holds, _) = self.truth(condition);
                let valid = self.terms.select(holds, a.valid, b.valid);
                let value = self.terms.select(holds, a.value, b.value);
                Nullable::new(self.terms, valid, value)
            }
        };
        self.known.insert(id, result);
        result
    }

    /// NULL if an operand is.
    fn strict(&mut self, operands: &[Nullable], value: Term) -> Nullable {
        let mut valid = self.terms.bool(true);
        for (index, operand) in operands.iter().enumerate() {
            valid = if index == 0 {
                operand.valid
            } else {
                self.terms.and(valid, operand.valid)
            };
        }
        Nullable::new(self.terms, valid, value)
    }

    /// Whether it is true, and whether it is false. A NULL is neither.
    fn truth(&mut self, a: Nullable) -> (Term, Term) {
        let not = self.terms.not(a.value);
        (
            self.terms.and(a.valid, a.value),
            self.terms.and(a.valid, not),
        )
    }

    fn known_as(&mut self, known_true: Term, known_false: Term) -> Nullable {
        let valid = self.terms.or(known_true, known_false);
        Nullable::new(self.terms, valid, known_true)
    }

    /// I64 wraps. I32 does too, and a checked operation fails the row if the
    /// exact result, which 64 bits hold, is not an I32.
    fn arithmetic(&mut self, op: Op, a: ExprId, b: ExprId, checked: bool) -> Nullable {
        let (a, b) = (self.node(a), self.node(b));
        let t = &mut *self.terms;
        if t.width(a.value) == 64 {
            let value = t.op(op, &[a.value, b.value]);
            return self.strict(&[a, b], value);
        }
        let [wide_a, wide_b] = [a, b].map(|x| t.op(Op::SignExtend(64), &[x.value]));
        let exact = t.op(op, &[wide_a, wide_b]);
        let value = t.op(Op::Low(32), &[exact]);
        let same = t.op(Op::SignExtend(64), &[value]);
        let fits = t.equal(same, exact);
        let result = self.strict(&[a, b], value);
        if checked {
            let fails = self.terms.not(fits);
            let fails = self.terms.and(result.valid, fails);
            self.overflow = self.terms.or(self.overflow, fails);
        }
        result
    }
}
