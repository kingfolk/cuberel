//! The IR that a kernel really has, as terms: what one invocation stores, where,
//! and when. A loop is read once, for any of its iterations.
use super::{
    solver::samples,
    term::{Node, Op, Sort, Term, Terms},
};
use crate::{
    KernelProgram,
    abi::{BindingLayout, BufferSource, PhysicalType, ScalarSource},
    cubecl_abi::with_words,
    emitter::ExpressionKernel,
};
use cubecl::{
    ir::{
        AddressSpace, Builtin, ElemType, IntKind, UIntKind,
        attributes::{BoolAttr, IndexAttr},
        dialect::{
            branch::{IfOp, RangeLoopOp},
            general::{ReadBuiltinOp, ReadScalarOp},
            memory::DeclareVariableOp,
            synchronization::{SyncOp, SyncScope},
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

/// What is in memory: a buffer, by its place among the kernel's arguments, or
/// an array that the lanes of a work group share, in the order of declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Memory {
    Buffer(usize),
    Shared(usize),
}

/// A term, or a place in memory.
#[derive(Clone, Copy, Debug)]
enum Meaning {
    Term(Term),
    Memory(Memory),
    Element(Memory, Term),
    /// A variable of one lane.
    Local(usize),
    /// A constant that no integer program may use.
    Float,
}

/// A store, or a load of shared memory.
#[derive(Clone, Debug)]
pub(super) struct Access {
    pub(super) memory: Memory,
    pub(super) at: Term,
    pub(super) value: Term,
    /// Runs under this condition.
    pub(super) when: Term,
    /// Barriers, and the beginnings and ends of loops, separate the parts.
    pub(super) part: usize,
}

/// `for i in (start..end).step_by(step)`, of which one iteration is read. The
/// variables of a lane have any values before it.
#[derive(Clone, Debug)]
pub(super) struct Loop {
    /// Its body is this part, and those up to the next barrier.
    pub(super) part: usize,
    pub(super) index: Term,
    pub(super) range: [Term; 3],
    /// The variables before the loop, before and after the iteration, and after
    /// the loop. None has no value yet.
    pub(super) entry: Vec<Option<Term>>,
    pub(super) before: Vec<Option<Term>>,
    pub(super) after: Vec<Option<Term>>,
    pub(super) exit: Vec<Option<Term>>,
}

#[derive(Default)]
pub(super) struct Kernel {
    pub(super) stores: Vec<Access>,
    /// Of shared memory only. A load of a buffer has its address in `defined`.
    pub(super) loads: Vec<Access>,
    pub(super) loops: Vec<Loop>,
    /// The number of the shared arrays.
    pub(super) shared: usize,
    /// The part that is over.
    pub(super) part: usize,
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
/// The number of the work group, and that of the lane in it.
pub(super) const GROUP: &str = "group";
pub(super) const LANE: &str = "lane";

pub(super) fn index(number: usize) -> String {
    format!("loop{number}")
}

pub(super) fn element(slot: usize, place: usize) -> String {
    format!("buffer{slot}_{place}")
}
pub(super) fn scalar(slot: usize, word: usize) -> String {
    format!("scalar{slot}_{word}")
}

/// Whether `a` and `b` are the same for some values of their variables.
pub(super) fn seem_equal(terms: &Terms, a: Term, b: Term) -> bool {
    (samples(terms, &[a, b]).iter()).all(|values| values[&a] == values[&b])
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
    let row = terms.var(POSITION, Sort::Word(32));
    read(terms, &definition, Some(layout), row, words, mutation)
}

pub(super) fn settings() -> KernelSettings {
    let one = CubeDim::new_1d(1).into();
    KernelSettings::new(one, ExecutionMode::Checked, AddressType::U32).no_contraction()
}

/// The meaning of a kernel whose first buffers are those of `layout`, or those
/// that it only reads. What it loads of them has to be of `row`. The others are
/// planes of U32, as are all without a layout.
pub(super) fn read(
    terms: &mut Terms,
    definition: &KernelDefinition,
    layout: Option<&BindingLayout>,
    row: Term,
    words: bool,
    mutation: Option<Mutation>,
) -> Kernel {
    let scope = &definition.body;
    let ctx = scope.ctx();
    let block = scope.state().entry_func.get_entry_block(ctx);
    let mut walk = Walk {
        terms,
        layout,
        row,
        words,
        ctx,
        values: HashMap::new(),
        locals: Vec::new(),
        mutation,
        out: Kernel::default(),
    };
    for (index, argument) in block.deref(ctx).arguments().enumerate() {
        let buffer = Memory::Buffer(index);
        walk.values.insert(argument, Meaning::Memory(buffer));
    }
    let always = walk.terms.bool(true);
    walk.block(block, always);
    walk.out
}

struct Walk<'a> {
    terms: &'a mut Terms,
    layout: Option<&'a BindingLayout>,
    row: Term,
    words: bool,
    ctx: &'a Context,
    values: HashMap<Value, Meaning>,
    /// The variables of the lane as they are now.
    locals: Vec<Option<Term>>,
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
            "branch.range_loop" => {
                let op = Operation::get_op::<RangeLoopOp>(ptr, ctx).expect("a loop");
                assert_eq!(self.terms.node(when), &Node::Bool(true), "a loop in an if");
                let range = [0, 1, 2].map(|at| self.term(operands[at]));
                self.iterate(op.iter_var(ctx), op.loop_body(ctx), range);
                return;
            }
            "sync.sync" => {
                let op = Operation::get_op::<SyncOp>(ptr, ctx).expect("a barrier");
                assert_eq!(op.scope(ctx).0, SyncScope::Cube);
                // All lanes have to come to it.
                assert_eq!(
                    self.terms.node(when),
                    &Node::Bool(true),
                    "a barrier in an if"
                );
                if !self.mutates(&name) {
                    self.out.part += 1;
                }
                return;
            }
            "memory.store" => {
                let value = self.term(operands[1]);
                match self.values.get(&operands[0]) {
                    Some(&Meaning::Element(memory, at)) => self.out.stores.push(Access {
                        memory,
                        at,
                        value,
                        when,
                        part: self.out.part,
                    }),
                    Some(&Meaning::Local(local)) => {
                        let value = match self.locals[local] {
                            Some(before) => self.terms.select(when, value, before),
                            None => {
                                let always = self.terms.node(when) == &Node::Bool(true);
                                assert!(always, "a variable that only some lanes set");
                                value
                            }
                        };
                        self.locals[local] = Some(value);
                    }
                    other => panic!("a store to an element or a variable, not {other:?}"),
                }
                return;
            }
            "memory.declare_variable" => {
                let op = Operation::get_op::<DeclareVariableOp>(ptr, ctx).expect("a variable");
                if op.addr_space(ctx).0 == AddressSpace::Shared {
                    self.out.shared += 1;
                    Meaning::Memory(Memory::Shared(self.out.shared - 1))
                } else {
                    self.locals.push(None);
                    Meaning::Local(self.locals.len() - 1)
                }
            }
            "memory.index" => {
                let Some(&Meaning::Memory(memory)) = self.values.get(&operands[0]) else {
                    panic!("an index into a buffer or an array");
                };
                Meaning::Element(memory, self.term(operands[1]))
            }
            "memory.load" => {
                let sort = Self::sort(result_type(self));
                Meaning::Term(match self.values.get(&operands[0]) {
                    Some(&Meaning::Element(Memory::Buffer(slot), at)) => {
                        self.load(slot, at, sort, when)
                    }
                    Some(&Meaning::Element(memory, at)) => self.load_shared(memory, at, sort, when),
                    Some(&Meaning::Local(local)) => self.locals[local].expect("a variable is set"),
                    other => panic!("a load of an element or a variable, not {other:?}"),
                })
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
                let name = match op.builtin(ctx).0 {
                    Builtin::AbsolutePos => POSITION,
                    Builtin::CubePos => GROUP,
                    Builtin::UnitPos => LANE,
                    other => panic!("no variable for {other:?}"),
                };
                Meaning::Term(self.terms.var(name, Sort::Word(32)))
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
            "cmp.u_greater_than" if unsigned => {
                return self.mutated(name, Op::ULess, &[args[1], args[0]]);
            }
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

    /// One iteration, before and after which the lane's variables are unknown.
    fn iterate(&mut self, index_value: Value, body: Ptr<BasicBlock>, range: [Term; 3]) {
        let number = self.out.loops.len();
        let unknown = |walk: &mut Self, when: &str| -> Vec<Option<Term>> {
            let locals = walk.locals.clone().into_iter().enumerate();
            let any = locals.map(|(at, value)| {
                let sort = walk.terms.sort(value?);
                Some(walk.terms.var(&format!("local{at}_{when}{number}"), sort))
            });
            any.collect()
        };
        let entry = self.locals.clone();
        let before = unknown(self, "before");
        let index = self.terms.var(&index(number), Sort::Word(32));
        self.values.insert(index_value, Meaning::Term(index));
        self.locals = before.clone();
        self.out.part += 1;
        self.out.loops.push(Loop {
            part: self.out.part,
            index,
            range,
            entry,
            before,
            after: Vec::new(),
            exit: Vec::new(),
        });
        let always = self.terms.bool(true);
        self.block(body, always);
        assert_eq!(self.out.loops.len(), number + 1, "a loop in a loop");
        // What the loop declares is gone after it.
        self.locals.truncate(self.out.loops[number].entry.len());
        let after = std::mem::take(&mut self.locals);
        self.locals.clone_from(&after);
        let exit = unknown(self, "exit");
        self.locals.clone_from(&exit);
        self.out.part += 1;
        self.out.loops[number].after = after;
        self.out.loops[number].exit = exit;
    }

    fn load(&mut self, slot: usize, at: Term, sort: Sort, when: Term) -> Term {
        let source = self.layout.and_then(|layout| layout.buffers().get(slot));
        let written = matches!(
            source.map(|buffer| buffer.source()),
            Some(BufferSource::Output | BufferSource::OutputValidity | BufferSource::OutputError)
        );
        let stored = |s: &Access| s.memory == Memory::Buffer(slot);
        assert!(
            !written && !self.out.stores.iter().any(stored),
            "a load of an output"
        );
        let places = match (self.layout, source) {
            (Some(layout), Some(_)) => places(self.terms, layout, slot, self.row, self.words),
            _ => vec![self.row],
        };
        // Some rows tell which element it means to be; the goal is that it is
        // that one for every row.
        let place = (places.iter())
            .position(|&place| seem_equal(self.terms, at, place))
            .unwrap_or(0);
        let same = self.terms.equal(at, places[place]);
        self.require("the address of a load", when, same);
        self.terms.var(&element(slot, place), sort)
    }

    /// What another lane, or this one, stored before the last barrier.
    fn load_shared(&mut self, memory: Memory, at: Term, sort: Sort, when: Term) -> Term {
        let part = self.out.part;
        let stored = |s: &Access| s.part == part && s.memory == memory;
        if self.out.stores.iter().any(stored) {
            let [always, never] = [true, false].map(|value| self.terms.bool(value));
            self.require("a barrier before the load", always, never);
        }
        let known = (self.out.loads.iter())
            .find(|l| l.memory == memory && l.part == part && l.at == at)
            .map(|l| l.value);
        let value = known.unwrap_or_else(|| {
            let name = format!("shared{}", self.out.loads.len());
            self.terms.var(&name, sort)
        });
        self.out.loads.push(Access {
            memory,
            at,
            value,
            when,
            part,
        });
        value
    }

    /// The scalar `id` of its type. This is how [`crate::abi::ScalarArgument`]
    /// registers them: in layout order, an I64 in words as two U32, low first.
    fn scalar(&mut self, elem: ElemType, id: usize) -> Term {
        let Some(layout) = self.layout else {
            assert_eq!((elem, id), (UIntKind::U32.into(), 0));
            return self.terms.var(ROWS, Sort::Word(32));
        };
        let mut next: HashMap<ElemType, usize> = HashMap::new();
        for (index, slot) in layout.scalars().iter().enumerate() {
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
