//! The IR that the emitter really builds, as terms: what one invocation of an
//! expression kernel stores, where, and when.
use super::term::{Op, Sort, Term, Terms};
use crate::{
    KernelProgram,
    abi::{BindingLayout, BufferSource, PhysicalType, ScalarSource},
    cubecl_abi::with_words,
    emitter::ExpressionKernel,
};
use cubecl::{
    ir::{
        Builtin, ElemType, IntKind, UIntKind,
        attributes::{BoolAttr, IndexAttr},
        dialect::{
            branch::IfOp,
            general::{ReadBuiltinOp, ReadScalarOp},
        },
        interfaces::ScalarType,
        pliron::{
            attribute::Attribute,
            basic_block::BasicBlock,
            builtin::{attributes::IntegerAttr, ops::ConstantOp},
            context::{Context, Ptr},
            linked_list::ContainsLinkedList,
            operation::Operation,
            r#type::{TypeHandle, Typed, type_cast},
            value::Value,
        },
    },
    prelude::{
        AddressType, Client, CubeDim, CubeKernel, ExecutionMode, KernelDefinition, KernelSettings,
    },
};
use std::{
    collections::HashMap,
    sync::{Arc, atomic::AtomicUsize},
};

/// A deliberate error in the translation of one operation, as if the emitter
/// had chosen another.
#[derive(Clone, Copy, Debug)]
pub(super) struct Mutation {
    /// Counts the operations that [`mutate`] knows, in program order.
    pub(super) at: usize,
}

/// A term, or a place in a buffer.
#[derive(Clone, Copy, Debug)]
enum Meaning {
    Term(Term),
    /// The buffer with this index in the layout.
    Buffer(usize),
    Element(usize, Term),
    /// A constant that no integer program may use.
    Float,
    /// CubeCL's own flag for early returns, which these kernels do not use.
    Flag,
}

pub(super) struct Store {
    pub(super) source: BufferSource,
    pub(super) at: Term,
    pub(super) value: Term,
    /// Runs under this condition.
    pub(super) when: Term,
}

pub(super) struct Kernel {
    pub(super) stores: Vec<Store>,
    /// What must hold whenever it runs: loads are of the row's own elements,
    /// shifts are below the width, divisors are not zero.
    pub(super) defined: Vec<(String, Term)>,
    /// The mutations there are, with the operation each one changes.
    pub(super) mutable: Vec<String>,
    /// How often each operation occurs.
    pub(super) seen: HashMap<String, usize>,
}

/// The names of what the kernel reads. The reference semantics use them too.
pub(super) const POSITION: &str = "position";
pub(super) const ROWS: &str = "rows";

pub(super) fn element(slot: usize, place: usize) -> String {
    format!("buffer{slot}_{place}")
}
pub(super) fn scalar(slot: usize, word: usize) -> String {
    format!("scalar{slot}_{word}")
}

/// The elements of buffer `slot` that belong to `row`, with the U32 or native
/// index each has. An I64 in words has its low one first.
pub(super) fn places(
    terms: &mut Terms,
    layout: &BindingLayout,
    slot: usize,
    row: Term,
    words: bool,
) -> Vec<Term> {
    let buffer = &layout.buffers()[slot];
    let mut constant = |value| terms.word(32, value);
    let per_word = match buffer.source() {
        BufferSource::ColumnValidity(_) if layout.buffer_len(buffer, 32) == 1 => 32,
        _ => match buffer.element_type() {
            PhysicalType::I64 if words => {
                let (one, two) = (constant(1), constant(2));
                let low = terms.op(Op::Mul, &[two, row]);
                return vec![low, terms.op(Op::Add, &[low, one])];
            }
            PhysicalType::U8 if words => 4,
            PhysicalType::U16 if words => 2,
            _ => return vec![row],
        },
    };
    let per_word = constant(per_word);
    vec![terms.op(Op::UDiv, &[row, per_word])]
}

pub(super) fn translate(
    terms: &mut Terms,
    client: &Client,
    program: &KernelProgram,
    layout: &BindingLayout,
    words: bool,
    mutation: Option<Mutation>,
) -> Kernel {
    let count = Arc::new(AtomicUsize::new(0));
    let kernel = ExpressionKernel::new(program.clone(), client.clone(), settings(), count)
        .with_layout(layout.clone());
    let definition = with_words(words, || kernel.define());
    read(terms, &definition, layout, words, mutation)
}

pub(super) fn settings() -> KernelSettings {
    let one = CubeDim::new_1d(1).into();
    KernelSettings::new(one, ExecutionMode::Checked, AddressType::U32).no_contraction()
}

/// The meaning of a kernel whose first buffers are those of `layout`.
pub(super) fn read(
    terms: &mut Terms,
    definition: &KernelDefinition,
    layout: &BindingLayout,
    words: bool,
    mutation: Option<Mutation>,
) -> Kernel {
    let scope = &definition.body;
    let ctx = scope.ctx();
    let block = scope.state().entry_func.get_entry_block(ctx);
    let mut walk = Walk {
        terms,
        layout,
        words,
        ctx,
        values: HashMap::new(),
        mutation,
        out: Kernel {
            stores: Vec::new(),
            defined: Vec::new(),
            mutable: Vec::new(),
            seen: HashMap::new(),
        },
    };
    for (index, argument) in block.deref(ctx).arguments().enumerate() {
        walk.values.insert(argument, Meaning::Buffer(index));
    }
    let always = walk.terms.bool(true);
    walk.block(block, always);
    walk.out
}

struct Walk<'a> {
    terms: &'a mut Terms,
    layout: &'a BindingLayout,
    words: bool,
    ctx: &'a Context,
    values: HashMap<Value, Meaning>,
    mutation: Option<Mutation>,
    out: Kernel,
}

impl Walk<'_> {
    fn elem(&self, ty: TypeHandle) -> ElemType {
        let ty = ty.deref(self.ctx);
        type_cast::<dyn ScalarType>(&*ty)
            .expect("a scalar type")
            .elem_type(self.ctx)
    }

    /// An index has 32 bits, as the settings of every kernel here say.
    fn sort(elem: ElemType) -> Sort {
        match elem {
            ElemType::Bool => Sort::Bool,
            ElemType::Index => Sort::Word(32),
            ElemType::Int(kind) => Sort::Word(match kind {
                IntKind::I8 => 8,
                IntKind::I16 => 16,
                IntKind::I32 => 32,
                IntKind::I64 => 64,
            }),
            ElemType::UInt(kind) => Sort::Word(match kind {
                UIntKind::U8 => 8,
                UIntKind::U16 => 16,
                UIntKind::U32 => 32,
                UIntKind::U64 => 64,
            }),
            other => panic!("no terms of type {other:?}"),
        }
    }

    fn block(&mut self, block: Ptr<BasicBlock>, when: Term) {
        let operations: Vec<_> = block.deref(self.ctx).iter(self.ctx).collect();
        for operation in operations {
            self.operation(operation, when);
        }
    }

    fn term(&self, value: Value) -> Term {
        match self.values.get(&value) {
            Some(Meaning::Term(term)) => *term,
            other => panic!("an integer or a bool, not {other:?}"),
        }
    }

    fn operation(&mut self, ptr: Ptr<Operation>, when: Term) {
        let ctx = self.ctx;
        let name = Operation::get_opid(ptr, ctx).to_string();
        *self.out.seen.entry(name.clone()).or_default() += 1;
        let operation = ptr.deref(ctx);
        let operands: Vec<Value> = operation.operands().collect();
        let result = (operation.get_num_results() == 1).then(|| operation.get_result(0));
        let result_type = |walk: &Self| walk.elem(result.expect("a result").get_type(ctx));
        let operand_type = |walk: &Self, at: usize| walk.elem(operands[at].get_type(ctx));
        let meaning = match name.as_str() {
            "branch.if" => {
                let op = Operation::get_op::<IfOp>(ptr, ctx).expect("an if");
                let condition = self.term(operands[0]);
                let then = self.terms.and(when, condition);
                self.block(op.then_block(ctx), then);
                let not = self.terms.not(condition);
                let otherwise = self.terms.and(when, not);
                self.block(op.else_block(ctx), otherwise);
                return;
            }
            "branch.yield" => {
                assert!(operands.is_empty(), "a yield without values");
                return;
            }
            // Only at the end: a block has nothing after its terminator.
            "branch.return" => return,
            "memory.store" => {
                let Some(&Meaning::Element(slot, at)) = self.values.get(&operands[0]) else {
                    panic!("a store to an element");
                };
                let value = self.term(operands[1]);
                let source = self.layout.buffers()[slot].source();
                self.out.stores.push(Store {
                    source,
                    at,
                    value,
                    when,
                });
                return;
            }
            "memory.declare_variable" => Meaning::Flag,
            "memory.index" => {
                let Some(&Meaning::Buffer(slot)) = self.values.get(&operands[0]) else {
                    panic!("an index into a buffer");
                };
                Meaning::Element(slot, self.term(operands[1]))
            }
            "memory.load" => {
                let Some(&Meaning::Element(slot, at)) = self.values.get(&operands[0]) else {
                    panic!("a load of an element");
                };
                let sort = Self::sort(result_type(self));
                Meaning::Term(self.load(slot, at, sort, when))
            }
            "builtin.constant" => {
                let op = Operation::get_op::<ConstantOp>(ptr, ctx).expect("a constant");
                let value = op.get_value(ctx);
                let value: &dyn Attribute = &*value;
                if let Some(value) = value.downcast_ref::<BoolAttr>() {
                    Meaning::Term(self.terms.bool(value.0))
                } else if let Some(value) = value.downcast_ref::<IndexAttr>() {
                    Meaning::Term(self.terms.word(32, value.0 as u64))
                } else if let Some(value) = value.downcast_ref::<IntegerAttr>() {
                    let Sort::Word(width) = Self::sort(result_type(self)) else {
                        panic!("an integer constant")
                    };
                    let bits = value.value();
                    assert_eq!(bits.bw(), width as usize);
                    Meaning::Term(self.terms.word(width, bits.to_u64()))
                } else {
                    assert!(matches!(result_type(self), ElemType::Float(_)));
                    Meaning::Float
                }
            }
            "cube.read_builtin" => {
                let op = Operation::get_op::<ReadBuiltinOp>(ptr, ctx).expect("a builtin");
                assert_eq!(op.builtin(ctx).0, Builtin::AbsolutePos);
                Meaning::Term(self.terms.var(POSITION, Sort::Word(32)))
            }
            "cube.read_scalar" => {
                let op = Operation::get_op::<ReadScalarOp>(ptr, ctx).expect("a scalar");
                let elem = result_type(self);
                let id = op.id(ctx).0;
                Meaning::Term(self.scalar(elem, id))
            }
            _ => {
                let args: Vec<Term> = operands.iter().map(|&v| self.term(v)).collect();
                let from = operand_type(self, 0);
                let to = result_type(self);
                Meaning::Term(self.pure(&name, &args, from, to, when))
            }
        };
        self.values.insert(result.expect("a result"), meaning);
    }

    /// An operation on numbers, as CubeCL defines it for every backend.
    fn pure(
        &mut self,
        name: &str,
        args: &[Term],
        from: ElemType,
        to: ElemType,
        when: Term,
    ) -> Term {
        let unsigned = matches!(from, ElemType::UInt(_) | ElemType::Index);
        let op = match name {
            // An overflow of signed numbers is not defined.
            "math.i_add" if unsigned => Op::Add,
            "math.i_sub" if unsigned => Op::Sub,
            "math.i_mul" if unsigned => Op::Mul,
            "math.u_div" | "math.u_rem" if unsigned => {
                let zero = self.terms.word(self.terms.width(args[1]), 0);
                let is_zero = self.terms.equal(args[1], zero);
                let nonzero = self.terms.not(is_zero);
                self.require("a divisor", when, nonzero);
                if name == "math.u_div" {
                    Op::UDiv
                } else {
                    Op::URem
                }
            }
            "math.s_mul_hi" if from == ElemType::Int(IntKind::I32) => {
                let wide = |terms: &mut Terms, signed: bool| {
                    let extend = if signed {
                        Op::SignExtend(64)
                    } else {
                        Op::ZeroExtend(64)
                    };
                    let [a, b] = [args[0], args[1]].map(|a| terms.op(extend, &[a]));
                    let product = terms.op(Op::Mul, &[a, b]);
                    terms.op(Op::High(32), &[product])
                };
                let signed = !self.mutates(name);
                return wide(self.terms, signed);
            }
            "bitwise.and" if unsigned => Op::BitAnd,
            "bitwise.xor" if unsigned => Op::BitXor,
            // To the right, a signed number would bring in its sign.
            "bitwise.shl" | "bitwise.shr" if unsigned => {
                let width = self.terms.width(args[1]);
                let limit = self.terms.word(width, width.into());
                let below = self.terms.op(Op::ULess, &[args[1], limit]);
                self.require("a shift", when, below);
                if name == "bitwise.shl" {
                    Op::Shl
                } else {
                    Op::Shr
                }
            }
            "cmp.i_equal" => Op::Equal,
            "cmp.u_less_than" if unsigned => Op::ULess,
            "cmp.s_less_than" if !unsigned => Op::SLess,
            // The others in terms of the first two.
            "cmp.i_not_equal" => {
                let equal = self.mutated(name, Op::Equal, args);
                return self.terms.not(equal);
            }
            "cmp.s_greater_than" if !unsigned => {
                return self.mutated(name, Op::SLess, &[args[1], args[0]]);
            }
            "cmp.s_less_than_or_equal" if !unsigned => {
                let greater = self.mutated(name, Op::SLess, &[args[1], args[0]]);
                return self.terms.not(greater);
            }
            "cmp.s_greater_than_or_equal" if !unsigned => {
                let less = self.mutated(name, Op::SLess, args);
                return self.terms.not(less);
            }
            "cube.bool_and" => Op::And,
            "cube.bool_or" => Op::Or,
            "cube.bool_not" => Op::Not,
            "cube.select" => Op::Select,
            "cube.reinterpret_cast" => {
                assert_eq!(Self::sort(from), Self::sort(to), "a cast of the same bits");
                return args[0];
            }
            "cube.cast" => return self.cast(args[0], from, to),
            _ => panic!("no meaning for {name} of {from:?}: add it to src/proof/kernel.rs"),
        };
        self.mutated(name, op, args)
    }

    fn cast(&mut self, value: Term, from: ElemType, to: ElemType) -> Term {
        match (Self::sort(from), Self::sort(to)) {
            (a, b) if a == b => value,
            (Sort::Bool, Sort::Word(width)) => {
                let (one, zero) = (self.terms.word(width, 1), self.terms.word(width, 0));
                self.terms.select(value, one, zero)
            }
            (Sort::Word(width), Sort::Bool) => {
                let zero = self.terms.word(width, 0);
                let is_zero = self.terms.equal(value, zero);
                self.terms.not(is_zero)
            }
            (Sort::Word(a), Sort::Word(b)) if a > b => self.terms.op(Op::Low(b), &[value]),
            (_, Sort::Word(b)) => {
                let signed = matches!(from, ElemType::Int(_)) != self.mutates("cube.cast");
                let extend = if signed {
                    Op::SignExtend(b)
                } else {
                    Op::ZeroExtend(b)
                };
                self.terms.op(extend, &[value])
            }
            _ => unreachable!("equal sorts"),
        }
    }

    fn require(&mut self, what: &str, when: Term, condition: Term) {
        let goal = self.terms.implies(when, condition);
        self.out.defined.push((what.into(), goal));
    }

    fn load(&mut self, slot: usize, at: Term, sort: Sort, when: Term) -> Term {
        assert!(
            !matches!(
                self.layout.buffers()[slot].source(),
                BufferSource::Output | BufferSource::OutputValidity | BufferSource::OutputError
            ),
            "a load of an output"
        );
        let row = self.terms.var(POSITION, Sort::Word(32));
        let places = places(self.terms, self.layout, slot, row, self.words);
        // Some rows tell which element it means to be; the goal is that it is
        // that one for every row.
        let agrees = |walk: &Self, place: Term| {
            [0_u64, 1, 2, 3, 4, 5, 31, 32, 33, 1000].iter().all(|&row| {
                let row = HashMap::from([(POSITION.to_string(), row)]);
                walk.terms.evaluate(at, &row) == walk.terms.evaluate(place, &row)
            })
        };
        let place = places.iter().position(|&place| agrees(self, place));
        let place = place.unwrap_or(0);
        let same = self.terms.equal(at, places[place]);
        self.require("the address of a load", when, same);
        self.terms.var(&element(slot, place), sort)
    }

    /// The scalar `id` of its type. This is how [`crate::abi::ScalarArgument`]
    /// registers them: in layout order, an I64 in words as two U32, low first.
    fn scalar(&mut self, elem: ElemType, id: usize) -> Term {
        let mut next: HashMap<ElemType, usize> = HashMap::new();
        for (index, slot) in self.layout.scalars().iter().enumerate() {
            let split = slot.element_type() == PhysicalType::I64 && self.words;
            let ty = if split {
                UIntKind::U32.into()
            } else {
                slot.element_type().elem_type()
            };
            for word in 0..if split { 2 } else { 1 } {
                let next = next.entry(ty).or_default();
                if (ty, *next) == (elem, id) {
                    let name = match slot.source() {
                        ScalarSource::RowCount => ROWS.into(),
                        _ => scalar(index, word),
                    };
                    return self.terms.var(&name, Self::sort(elem));
                }
                *next += 1;
            }
        }
        panic!("no scalar {id} of type {elem:?}")
    }

    /// Whether this occurrence of an operation is the one to get wrong.
    fn mutates(&mut self, name: &str) -> bool {
        self.out.mutable.push(name.into());
        self.mutation
            .is_some_and(|m| m.at + 1 == self.out.mutable.len())
    }

    /// `op`, or a mistake that has the same types.
    fn mutated(&mut self, name: &str, op: Op, args: &[Term]) -> Term {
        if !self.mutates(name) {
            return self.terms.op(op, args);
        }
        let swapped: Vec<Term> = args.iter().rev().copied().collect();
        match op {
            Op::Add => self.terms.op(Op::Sub, args),
            Op::Sub | Op::Mul => self.terms.op(Op::Add, args),
            Op::UDiv => self.terms.op(Op::URem, args),
            Op::URem => self.terms.op(Op::UDiv, args),
            Op::BitAnd => self.terms.op(Op::BitXor, args),
            Op::BitXor => self.terms.op(Op::BitAnd, args),
            Op::Shl => self.terms.op(Op::Shr, args),
            Op::Shr => self.terms.op(Op::Shl, args),
            Op::And => self.terms.op(Op::Or, args),
            Op::Or => self.terms.op(Op::And, args),
            Op::Not => args[0],
            Op::Select => self.terms.select(args[0], args[2], args[1]),
            Op::Equal => {
                let equal = self.terms.equal(args[0], args[1]);
                self.terms.not(equal)
            }
            // `<=` for `<`.
            Op::ULess | Op::SLess => {
                let greater = self.terms.op(op, &swapped);
                self.terms.not(greater)
            }
            _ => unreachable!("not an operation of the IR"),
        }
    }
}
