use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use cubecl::{
    ir::{
        Builtin, ConstantValue, FloatKind, IntKind, OpInserter, UIntKind,
        attributes::{BoolAttr, FloatAttr},
        dialect::{
            bitwise::{BitwiseAndOp, BitwiseXorOp, ShiftLeftOp, ShiftRightOp},
            branch::{IfOp, ReturnOp},
            cmp::{
                FEqualOp, FGreaterThanOp, FGreaterThanOrEqualOp, FLessThanOp, FLessThanOrEqualOp,
                FNotEqualOp, IEqualOp, INotEqualOp, SGreaterThanOp, SGreaterThanOrEqualOp,
                SLessThanOp, SLessThanOrEqualOp, ULessThanOp,
            },
            general::{
                BoolAndOp, BoolNotOp, BoolOrOp, CastOp, ReadBuiltinOp, ReinterpretCastOp, SelectOp,
            },
            math::{FMulOp, FmaOp, IAddOp, IMulOp, ISubOp, SMulHiOp, UDivOp, URemOp},
            memory::{IndexOp, LoadOp, StoreOp},
        },
        pliron::{
            builtin::{attributes::IntegerAttr, ops::ConstantOp},
            op::Op,
            operation::verify_operation,
            value::Value,
        },
    },
    prelude::{
        Client, CubeKernel, ElemType, KernelDefinition, KernelId, KernelMetadata, KernelSettings,
        Scope,
    },
};

use crate::ColumnId;
use crate::kernel_key::WithSettings;
use crate::{
    Arithmetic, Comparison, DataType, ExprId, KernelProgram, ScalarOp, TypedExpr,
    abi::{BindingLayout, InputValidity, PhysicalType},
    cubecl_abi::KernelDeclaration,
    ir_support::{load, uint},
    wide::{Words, high_signed},
};

// Change when emitted semantics or instruction policy changes. Programs using
// only the original operations keep their identities; new operations (I64,
// Sub, Cast, word splits) are distinguished by their typed nodes.
pub const CODEGEN_VERSION: u32 = 11;
const COMPACT_INPUT_CODEGEN_VERSION: u32 = 12;

/// Structural identity for compilation and caching of an expression kernel.
/// Dynamic values, handles, and row counts are absent.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExpressionIdentity {
    pub version: u32,
    pub normalization_version: u32,
    pub settings: KernelSettings,
    pub target_name: String,
    pub nodes: Vec<TypedExpr>,
    pub root: ExprId,
    pub layout: BindingLayout,
    pub device_checksum: u64,
}

pub(crate) struct ExpressionKernel {
    program: KernelProgram,
    selected: bool,
    layout: BindingLayout,
    client: Client,
    settings: KernelSettings,
    define_count: Arc<AtomicUsize>,
}

impl ExpressionKernel {
    pub(crate) fn new(
        program: KernelProgram,
        client: Client,
        settings: KernelSettings,
        define_count: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            selected: false,
            layout: BindingLayout::new(&program),
            program,
            client,
            settings,
            define_count,
        }
    }

    pub(crate) fn selected(
        program: KernelProgram,
        client: Client,
        settings: KernelSettings,
        define_count: Arc<AtomicUsize>,
    ) -> Self {
        let mut kernel = Self::new(program, client, settings, define_count);
        kernel.selected = true;
        kernel
    }
    pub(crate) fn with_layout(mut self, layout: BindingLayout) -> Self {
        self.layout = layout;
        self
    }
    pub(crate) fn identity(&self) -> ExpressionIdentity {
        let mut nodes = Vec::new();
        let mut remapped: Vec<ExprId> = Vec::with_capacity(self.program.nodes().len());
        let mut interned = HashMap::new();
        // Remove duplicate pure nodes; preserve operand order and floating-point
        // grouping. All arena nodes, including dead inputs, still participate.
        for node in self.program.nodes() {
            let op = node.op().map_operands(|a| remapped[a.index()]);
            let canonical = node.with_op(op);
            let id = *interned.entry(canonical.clone()).or_insert_with(|| {
                let id = ExprId::new(nodes.len());
                nodes.push(canonical);
                id
            });
            remapped.push(id);
        }
        ExpressionIdentity {
            version: if self.layout.version() == 4 {
                CODEGEN_VERSION
            } else {
                COMPACT_INPUT_CODEGEN_VERSION
            },
            normalization_version: 1,
            nodes,
            root: remapped[self.program.root().index()],
            layout: self.layout.clone(),
            device_checksum: self.client.properties().checksum(),
            target_name: self.client.name().into(),
            settings: self.settings.clone(),
        }
    }
}

impl KernelMetadata for ExpressionKernel {
    fn id(&self) -> KernelId {
        let id = KernelId::new::<Self>();
        let id = if self.selected {
            id.with_info((self.identity(), "selected-prefix-v1"))
        } else {
            id.with_info(self.identity())
        };
        id.with_settings(&self.settings)
    }

    fn address_type(&self) -> ElemType {
        self.settings.address_type.unsigned_type()
    }
}

impl CubeKernel for ExpressionKernel {
    fn define(&self) -> KernelDefinition {
        self.define_count.fetch_add(1, Ordering::Relaxed);
        let settings = self
            .settings
            .clone()
            .kernel_name(self.id().entrypoint_name("cuberel_expr"));
        let declaration = if self.selected {
            self.layout.declare_selected(&self.client, settings)
        } else {
            self.layout.declare(&self.client, settings)
        }
        .expect("trusted emitter settings");
        let scope = declaration.scope();
        // No contraction, reassociation, or assumptions about finite inputs.
        scope.state_mut().modes.fp_math_mode = Default::default();
        let index_ty = ElemType::Index.to_type(scope.ctx());
        let index = scope.register_with_result(&ReadBuiltinOp::new(
            scope.ctx_mut(),
            index_ty,
            Builtin::AbsolutePos,
        ));
        let in_range = scope.register_with_result(&ULessThanOp::new(
            scope.ctx_mut(),
            index,
            declaration.row_count(),
        ));
        branch(scope, in_range, |outer| {
            if let Some((indices, count)) = declaration.selected() {
                let zero = literal(outer, ConstantValue::UInt(0), UIntKind::U32.into());
                let zero =
                    outer.register_with_result(&CastOp::new(outer.ctx_mut(), index_ty, zero));
                let ptr = outer.register_with_result(&IndexOp::maybe_checked(
                    outer.ctx_mut(),
                    count,
                    zero,
                    true,
                ));
                let count = outer.register_with_result(&LoadOp::new(outer.ctx_mut(), ptr));
                let count =
                    outer.register_with_result(&CastOp::new(outer.ctx_mut(), index_ty, count));
                let active =
                    outer.register_with_result(&ULessThanOp::new(outer.ctx_mut(), index, count));
                branch(outer, active, |active| {
                    let ptr = active.register_with_result(&IndexOp::maybe_checked(
                        active.ctx_mut(),
                        indices,
                        index,
                        true,
                    ));
                    let row = active.register_with_result(&LoadOp::new(active.ctx_mut(), ptr));
                    let row =
                        active.register_with_result(&CastOp::new(active.ctx_mut(), index_ty, row));
                    let valid_row = active.register_with_result(&ULessThanOp::new(
                        active.ctx_mut(),
                        row,
                        declaration.row_count(),
                    ));
                    branch(active, valid_row, |body| {
                        self.emit_row(&declaration, body, row, index)
                    });
                });
            } else {
                self.emit_row(&declaration, outer, index, index);
            }
        });
        scope.register(&ReturnOp::new(scope.ctx_mut()));
        verify_operation(scope.state().module.get_operation(), scope.ctx())
            .expect("Cuberel emitted invalid IR");
        declaration.build()
    }
}

impl ExpressionKernel {
    fn emit_row(
        &self,
        declaration: &KernelDeclaration,
        body: &Scope,
        index: Value,
        output_index: Value,
    ) {
        let emitted = emit_scalar(&self.program, declaration, body, index);
        let values = emitted.values;
        let validities = emitted.validities;
        let overflow_any = emitted.overflow;
        let ptr = body.register_with_result(&IndexOp::maybe_checked(
            body.ctx_mut(),
            declaration.output(),
            output_index,
            true,
        ));
        let result = values[self.program.root().index()];
        // Device booleans stay in SSA. The portable buffer ABI stores 0/1 U32,
        // avoiding backend-dependent bool sizes and host bool bit patterns.
        let result = if self.program.output_type() == DataType::Bool {
            let ty = ElemType::UInt(UIntKind::U32).to_type(body.ctx());
            body.register_with_result(&CastOp::new(body.ctx_mut(), ty, result))
        } else {
            result
        };
        body.register(&StoreOp::new(body.ctx_mut(), ptr, result));
        if let Some(buffer) = declaration.output_validity() {
            let ptr = body.register_with_result(&IndexOp::maybe_checked(
                body.ctx_mut(),
                buffer,
                output_index,
                true,
            ));
            let ty = ElemType::UInt(UIntKind::U32).to_type(body.ctx());
            let valid = body.register_with_result(&CastOp::new(
                body.ctx_mut(),
                ty,
                validities[self.program.root().index()],
            ));
            body.register(&StoreOp::new(body.ctx_mut(), ptr, valid));
        }
        if let Some(buffer) = declaration.output_error() {
            let ptr = body.register_with_result(&IndexOp::maybe_checked(
                body.ctx_mut(),
                buffer,
                output_index,
                true,
            ));
            let ty = ElemType::UInt(UIntKind::U32).to_type(body.ctx());
            let flag = if self.selected {
                let row = body.register_with_result(&CastOp::new(body.ctx_mut(), ty, index));
                let one = literal(body, ConstantValue::UInt(1), UIntKind::U32.into());
                let row = body.register_with_result(&IAddOp::new(body.ctx_mut(), row, one));
                let zero = literal(body, ConstantValue::UInt(0), UIntKind::U32.into());
                body.register_with_result(&SelectOp::new(body.ctx_mut(), overflow_any, row, zero))
            } else {
                body.register_with_result(&CastOp::new(body.ctx_mut(), ty, overflow_any))
            };
            body.register(&StoreOp::new(body.ctx_mut(), ptr, flag));
        }
    }
}

pub(crate) struct ScalarEmission {
    pub(crate) values: Vec<Value>,
    pub(crate) validities: Vec<Value>,
    pub(crate) overflow: Value,
}
pub(crate) fn emit_scalar(
    program: &KernelProgram,
    declaration: &KernelDeclaration,
    body: &Scope,
    index: Value,
) -> ScalarEmission {
    emit_scalar_at(program, declaration, body, &|_| index)
}

/// [`emit_scalar`] with each column (values and validity) read at its own
/// row: `index_of(column)`, an `Index`-typed value.
pub(crate) fn emit_scalar_at(
    program: &KernelProgram,
    declaration: &KernelDeclaration,
    body: &Scope,
    index_of: &dyn Fn(ColumnId) -> Value,
) -> ScalarEmission {
    let scope = body;
    let f32_ty = ElemType::Float(FloatKind::F32).to_type(scope.ctx());
    let one = FloatAttr::from_f64(scope.ctx(), f32_ty, 1.0);
    let one = scope.register_with_result(&ConstantOp::new(scope.ctx_mut(), Box::new(one)));
    let zero = FloatAttr::from_f64(scope.ctx(), f32_ty, 0.0);
    let zero = scope.register_with_result(&ConstantOp::new(scope.ctx_mut(), Box::new(zero)));
    let valid_true =
        scope.register_with_result(&ConstantOp::new(scope.ctx_mut(), Box::new(BoolAttr(true))));
    let int_zero = literal(scope, ConstantValue::Int(0), ElemType::Int(IntKind::I32));
    let split = declaration.in_words(PhysicalType::I64);
    let long_zero =
        (!split).then(|| literal(scope, ConstantValue::Int(0), ElemType::Int(IntKind::I64)));
    let mut overflow_any =
        scope.register_with_result(&ConstantOp::new(scope.ctx_mut(), Box::new(BoolAttr(false))));
    let bool_ty = ElemType::Bool.to_type(body.ctx());
    let mut validities: Vec<Value> = Vec::with_capacity(program.nodes().len());
    let mut values: Vec<Value> = Vec::with_capacity(program.nodes().len());
    // The I64 values on a device without I64; `values` then has their low word.
    let mut longs: Vec<Option<Words>> = vec![None; program.nodes().len()];
    // This match runs once while constructing IR, not once per row on a device.
    // Arena order preserves DAG sharing and the original arithmetic grouping.
    for (node_index, node) in program.nodes().iter().enumerate() {
        let mut overflow = None;
        let long = |a: ExprId| longs[a.index()].expect("a split I64");
        let mut words = None;
        let value = match node.op() {
            op if split && node.data_type() == DataType::I64 => {
                let result = match op {
                    ScalarOp::Column(id) => {
                        let buffer = declaration.column(id).expect("prepared column in layout");
                        let row = to_word(body, index_of(id));
                        let one = uint(body, 1);
                        let at =
                            body.register_with_result(&ShiftLeftOp::new(body.ctx_mut(), row, one));
                        let low = load(body, buffer, at);
                        let at = body.register_with_result(&IAddOp::new(body.ctx_mut(), at, one));
                        let high = load(body, buffer, at);
                        Words { low, high }
                    }
                    ScalarOp::Parameter(id) => declaration
                        .long_parameter(id)
                        .expect("prepared parameter in layout"),
                    ScalarOp::Add(a, b) => Words::add(body, long(a), long(b)),
                    ScalarOp::Sub(a, b) => Words::sub(body, long(a), long(b)),
                    ScalarOp::Mul(a, b) => Words::mul(body, long(a), long(b)),
                    ScalarOp::Cast(a, _) => match program.nodes()[a.index()].data_type() {
                        DataType::I64 => long(a),
                        DataType::I32 => {
                            Words::extend(body, reinterpret(body, values[a.index()], UIntKind::U32))
                        }
                        _ => Words {
                            low: to_word(body, values[a.index()]),
                            high: uint(body, 0),
                        },
                    },
                    ScalarOp::Select(c, a, b) => {
                        Words::select(body, values[c.index()], long(a), long(b))
                    }
                    ScalarOp::Quotient(a, by) => Words::quotient(body, long(a), by),
                    _ => unreachable!("prepared I64 operation"),
                };
                words = Some(result);
                result.low
            }
            ScalarOp::HighWord(a) if split => reinterpret(body, long(a).high, IntKind::I32),
            ScalarOp::LowWordBiased(a) if split => {
                let bias = uint(body, 0x8000_0000);
                let low = body.register_with_result(&BitwiseXorOp::new(
                    body.ctx_mut(),
                    long(a).low,
                    bias,
                ));
                reinterpret(body, low, IntKind::I32)
            }
            ScalarOp::Compare(comparison, a, b) if longs[a.index()].is_some() => {
                let (a, b) = (long(a), long(b));
                let (value, negate) = match comparison {
                    Comparison::Equal => (Words::equal(body, a, b), false),
                    Comparison::NotEqual => (Words::equal(body, a, b), true),
                    Comparison::LessThan => (Words::less(body, a, b), false),
                    Comparison::GreaterThanOrEqual => (Words::less(body, a, b), true),
                    Comparison::GreaterThan => (Words::less(body, b, a), false),
                    Comparison::LessThanOrEqual => (Words::less(body, b, a), true),
                };
                if negate {
                    body.register_with_result(&BoolNotOp::new(body.ctx_mut(), value))
                } else {
                    value
                }
            }
            ScalarOp::Column(id)
                if node.data_type().is_storage()
                    && declaration.in_words(PhysicalType::for_numeric(node.data_type())) =>
            {
                let buffer = declaration.column(id).expect("prepared column in layout");
                // The first row of a word is in its low bits.
                let (shift, bits) = match node.data_type() {
                    DataType::U8 => (2, 8),
                    _ => (1, 16),
                };
                let row = to_word(body, index_of(id));
                let shift = uint(body, shift);
                let at = body.register_with_result(&ShiftRightOp::new(body.ctx_mut(), row, shift));
                let word = load(body, buffer, at);
                let first = body.register_with_result(&ShiftLeftOp::new(body.ctx_mut(), at, shift));
                let place = body.register_with_result(&ISubOp::new(body.ctx_mut(), row, first));
                let width = uint(body, bits);
                let place = body.register_with_result(&IMulOp::new(body.ctx_mut(), place, width));
                let word =
                    body.register_with_result(&ShiftRightOp::new(body.ctx_mut(), word, place));
                let mask = uint(body, (1 << bits) - 1);
                body.register_with_result(&BitwiseAndOp::new(body.ctx_mut(), word, mask))
            }
            ScalarOp::Column(id) => {
                let buffer = declaration.column(id).expect("prepared column in layout");
                let ptr = body.register_with_result(&IndexOp::maybe_checked(
                    body.ctx_mut(),
                    buffer,
                    index_of(id),
                    true,
                ));
                body.register_with_result(&LoadOp::new(body.ctx_mut(), ptr))
            }
            ScalarOp::Parameter(id) => declaration
                .parameter(id)
                .expect("prepared parameter in layout"),
            // Pinned CubeCL unconditionally fuses FMul -> FAdd despite
            // fp_math_mode. fma(1,a,b) is exactly one rounded addition
            // (1*a is exact), including signed zeros. It avoids that
            // pattern and never fuses arithmetic across expression nodes.
            ScalarOp::Add(a, b) | ScalarOp::Sub(a, b) | ScalarOp::Mul(a, b)
                if node.data_type() == DataType::I32 =>
            {
                let op = match node.op() {
                    ScalarOp::Add(..) => Arithmetic::Add,
                    ScalarOp::Sub(..) => Arithmetic::Sub,
                    _ => Arithmetic::Mul,
                };
                let (a, b) = (values[a.index()], values[b.index()]);
                let (value, flag) = checked_i32(body, a, b, op, split);
                overflow = Some(flag);
                value
            }
            ScalarOp::Add(a, b) | ScalarOp::Sub(a, b) | ScalarOp::Mul(a, b)
                if node.data_type() == DataType::I64 =>
            {
                let op = match node.op() {
                    ScalarOp::Add(..) => Arithmetic::Add,
                    ScalarOp::Sub(..) => Arithmetic::Sub,
                    _ => Arithmetic::Mul,
                };
                let bits = (UIntKind::U64, IntKind::I64);
                wrapping(body, values[a.index()], values[b.index()], op, bits)
            }
            ScalarOp::Wrapping(op, a, b) => {
                let bits = (UIntKind::U32, IntKind::I32);
                wrapping(body, values[a.index()], values[b.index()], op, bits)
            }
            ScalarOp::Quotient(a, by) => {
                let (unsigned, signed) = match node.data_type() {
                    DataType::I64 => (UIntKind::U64, IntKind::I64),
                    _ => (UIntKind::U32, IntKind::I32),
                };
                let value = reinterpret(body, values[a.index()], unsigned);
                let by = literal(body, ConstantValue::UInt(by.into()), unsigned.into());
                let value = body.register_with_result(&UDivOp::new(body.ctx_mut(), value, by));
                reinterpret(body, value, signed)
            }
            ScalarOp::Sub(a, b) => {
                // fma(-1,b,a) is exactly one rounded subtraction (-1*b is exact).
                let minus_one = FloatAttr::from_f64(scope.ctx(), f32_ty, -1.0);
                let minus_one = scope
                    .register_with_result(&ConstantOp::new(scope.ctx_mut(), Box::new(minus_one)));
                body.register_with_result(&FmaOp::new(
                    body.ctx_mut(),
                    minus_one,
                    values[b.index()],
                    values[a.index()],
                ))
            }
            ScalarOp::Cast(a, to) => {
                // Exact widening: sign extension from I32, zero extension
                // from the unsigned U8 / U16 storage.
                let kind = if to == DataType::I64 {
                    IntKind::I64
                } else {
                    IntKind::I32
                };
                let ty = ElemType::Int(kind).to_type(body.ctx());
                body.register_with_result(&CastOp::new(body.ctx_mut(), ty, values[a.index()]))
            }
            ScalarOp::HighWord(a) | ScalarOp::LowWordBiased(a) => {
                let u64_ty = ElemType::UInt(UIntKind::U64).to_type(body.ctx());
                let u32_ty = ElemType::UInt(UIntKind::U32).to_type(body.ctx());
                let i32_ty = ElemType::Int(IntKind::I32).to_type(body.ctx());
                let bits = body.register_with_result(&ReinterpretCastOp::new(
                    body.ctx_mut(),
                    u64_ty,
                    values[a.index()],
                ));
                let word = if matches!(node.op(), ScalarOp::HighWord(_)) {
                    // Logical shift of the unsigned bits, then reinterpretation:
                    // the high word's own sign bit carries the sign.
                    let shift = literal(body, ConstantValue::UInt(32), UIntKind::U64.into());
                    let high =
                        body.register_with_result(&ShiftRightOp::new(body.ctx_mut(), bits, shift));
                    body.register_with_result(&CastOp::new(body.ctx_mut(), u32_ty, high))
                } else {
                    let low = body.register_with_result(&CastOp::new(body.ctx_mut(), u32_ty, bits));
                    let bias =
                        literal(body, ConstantValue::UInt(0x8000_0000), UIntKind::U32.into());
                    body.register_with_result(&BitwiseXorOp::new(body.ctx_mut(), low, bias))
                };
                body.register_with_result(&ReinterpretCastOp::new(body.ctx_mut(), i32_ty, word))
            }
            ScalarOp::Add(a, b) => body.register_with_result(&FmaOp::new(
                body.ctx_mut(),
                one,
                values[a.index()],
                values[b.index()],
            )),
            ScalarOp::Mul(a, b) => body.register_with_result(&FMulOp::new(
                body.ctx_mut(),
                values[a.index()],
                values[b.index()],
            )),
            ScalarOp::Compare(comparison, a, b) => {
                let integer = matches!(
                    program.nodes()[a.index()].data_type(),
                    DataType::I32 | DataType::I64
                );
                let (a, b) = (values[a.index()], values[b.index()]);
                if integer {
                    match comparison {
                        Comparison::Equal => {
                            body.register_with_result(&IEqualOp::new(body.ctx_mut(), a, b))
                        }
                        Comparison::NotEqual => {
                            body.register_with_result(&INotEqualOp::new(body.ctx_mut(), a, b))
                        }
                        Comparison::LessThan => {
                            body.register_with_result(&SLessThanOp::new(body.ctx_mut(), a, b))
                        }
                        Comparison::LessThanOrEqual => body
                            .register_with_result(&SLessThanOrEqualOp::new(body.ctx_mut(), a, b)),
                        Comparison::GreaterThan => {
                            body.register_with_result(&SGreaterThanOp::new(body.ctx_mut(), a, b))
                        }
                        Comparison::GreaterThanOrEqual => body.register_with_result(
                            &SGreaterThanOrEqualOp::new(body.ctx_mut(), a, b),
                        ),
                    }
                } else {
                    match comparison {
                        Comparison::Equal => {
                            body.register_with_result(&FEqualOp::new(body.ctx_mut(), a, b))
                        }
                        Comparison::NotEqual => {
                            body.register_with_result(&FNotEqualOp::new(body.ctx_mut(), a, b))
                        }
                        Comparison::LessThan => {
                            body.register_with_result(&FLessThanOp::new(body.ctx_mut(), a, b))
                        }
                        Comparison::LessThanOrEqual => body
                            .register_with_result(&FLessThanOrEqualOp::new(body.ctx_mut(), a, b)),
                        Comparison::GreaterThan => {
                            body.register_with_result(&FGreaterThanOp::new(body.ctx_mut(), a, b))
                        }
                        Comparison::GreaterThanOrEqual => body.register_with_result(
                            &FGreaterThanOrEqualOp::new(body.ctx_mut(), a, b),
                        ),
                    }
                }
            }
            ScalarOp::And(a, b) => body.register_with_result(&BoolAndOp::new(
                body.ctx_mut(),
                values[a.index()],
                values[b.index()],
            )),
            ScalarOp::Or(a, b) => body.register_with_result(&BoolOrOp::new(
                body.ctx_mut(),
                values[a.index()],
                values[b.index()],
            )),
            ScalarOp::Not(a) => {
                body.register_with_result(&BoolNotOp::new(body.ctx_mut(), values[a.index()]))
            }
            ScalarOp::IsNull(a) => {
                body.register_with_result(&BoolNotOp::new(body.ctx_mut(), validities[a.index()]))
            }
            // An invalid condition's payload is canonical false: the else
            // branch, as SQL CASE takes it.
            ScalarOp::Select(c, a, b) => body.register_with_result(&SelectOp::new(
                body.ctx_mut(),
                values[c.index()],
                values[a.index()],
                values[b.index()],
            )),
        };
        let valid = match node.op() {
            ScalarOp::Column(id) if node.is_nullable() => {
                match declaration.layout().input_validity(id) {
                    InputValidity::AllValid => valid_true,
                    InputValidity::Dense => {
                        let buffer = declaration.column_validity(id).expect("dense validity");
                        let ptr = body.register_with_result(&IndexOp::maybe_checked(
                            body.ctx_mut(),
                            buffer,
                            index_of(id),
                            true,
                        ));
                        let raw = body.register_with_result(&LoadOp::new(body.ctx_mut(), ptr));
                        body.register_with_result(&CastOp::new(body.ctx_mut(), bool_ty, raw))
                    }
                    InputValidity::Bitmap => {
                        let u32_ty = ElemType::UInt(UIntKind::U32).to_type(body.ctx());
                        let row = body.register_with_result(&CastOp::new(
                            body.ctx_mut(),
                            u32_ty,
                            index_of(id),
                        ));
                        let width = literal(body, ConstantValue::UInt(32), UIntKind::U32.into());
                        let word =
                            body.register_with_result(&UDivOp::new(body.ctx_mut(), row, width));
                        let bit =
                            body.register_with_result(&URemOp::new(body.ctx_mut(), row, width));
                        let address = body.register_with_result(&CastOp::new(
                            body.ctx_mut(),
                            ElemType::Index.to_type(body.ctx()),
                            word,
                        ));
                        let buffer = declaration.column_validity(id).expect("bitmap validity");
                        let ptr = body.register_with_result(&IndexOp::maybe_checked(
                            body.ctx_mut(),
                            buffer,
                            address,
                            true,
                        ));
                        let bits = body.register_with_result(&LoadOp::new(body.ctx_mut(), ptr));
                        let bits = body.register_with_result(&ShiftRightOp::new(
                            body.ctx_mut(),
                            bits,
                            bit,
                        ));
                        let one = literal(body, ConstantValue::UInt(1), UIntKind::U32.into());
                        let raw = body.register_with_result(&BitwiseAndOp::new(
                            body.ctx_mut(),
                            bits,
                            one,
                        ));
                        body.register_with_result(&CastOp::new(body.ctx_mut(), bool_ty, raw))
                    }
                }
            }
            ScalarOp::Parameter(id) if node.is_nullable() => {
                let raw = declaration
                    .parameter_validity(id)
                    .expect("nullable parameter validity");
                body.register_with_result(&CastOp::new(body.ctx_mut(), bool_ty, raw))
            }
            ScalarOp::Add(a, b)
            | ScalarOp::Sub(a, b)
            | ScalarOp::Mul(a, b)
            | ScalarOp::Wrapping(_, a, b)
            | ScalarOp::Compare(_, a, b)
                if node.is_nullable() =>
            {
                body.register_with_result(&BoolAndOp::new(
                    body.ctx_mut(),
                    validities[a.index()],
                    validities[b.index()],
                ))
            }
            ScalarOp::And(a, b) | ScalarOp::Or(a, b) if node.is_nullable() => {
                // Payloads of unknown Bool operands are canonical false.
                // AND is known when true or either operand is known false.
                // OR is known when true or both operands are known false.
                let not_a =
                    body.register_with_result(&BoolNotOp::new(body.ctx_mut(), values[a.index()]));
                let not_b =
                    body.register_with_result(&BoolNotOp::new(body.ctx_mut(), values[b.index()]));
                let a_false = body.register_with_result(&BoolAndOp::new(
                    body.ctx_mut(),
                    validities[a.index()],
                    not_a,
                ));
                let b_false = body.register_with_result(&BoolAndOp::new(
                    body.ctx_mut(),
                    validities[b.index()],
                    not_b,
                ));
                let known_false = match node.op() {
                    ScalarOp::And(..) => {
                        body.register_with_result(&BoolOrOp::new(body.ctx_mut(), a_false, b_false))
                    }
                    ScalarOp::Or(..) => {
                        body.register_with_result(&BoolAndOp::new(body.ctx_mut(), a_false, b_false))
                    }
                    _ => unreachable!(),
                };
                body.register_with_result(&BoolOrOp::new(body.ctx_mut(), value, known_false))
            }
            ScalarOp::Select(c, a, b) if node.is_nullable() => {
                body.register_with_result(&SelectOp::new(
                    body.ctx_mut(),
                    values[c.index()],
                    validities[a.index()],
                    validities[b.index()],
                ))
            }
            ScalarOp::Not(a)
            | ScalarOp::Cast(a, _)
            | ScalarOp::HighWord(a)
            | ScalarOp::LowWordBiased(a)
            | ScalarOp::Quotient(a, _)
                if node.is_nullable() =>
            {
                validities[a.index()]
            }
            op => {
                assert!(!node.is_nullable(), "no validity of {op:?}");
                valid_true
            }
        };
        // Every payload load is initialized. Canonicalize invalid F32 to +0
        // and invalid Bool to false before consumers use them.
        let value = if node.is_nullable() {
            match node.data_type() {
                DataType::F32 => {
                    body.register_with_result(&SelectOp::new(body.ctx_mut(), valid, value, zero))
                }
                DataType::Bool => {
                    body.register_with_result(&BoolAndOp::new(body.ctx_mut(), valid, value))
                }
                DataType::I32 => body.register_with_result(&SelectOp::new(
                    body.ctx_mut(),
                    valid,
                    value,
                    int_zero,
                )),
                DataType::I64 => match (words, long_zero) {
                    (Some(known), _) => {
                        let zero = uint(body, 0);
                        let zero = Words {
                            low: zero,
                            high: zero,
                        };
                        let known = Words::select(body, valid, known, zero);
                        words = Some(known);
                        known.low
                    }
                    (None, zero) => body.register_with_result(&SelectOp::new(
                        body.ctx_mut(),
                        valid,
                        value,
                        zero.expect("native I64"),
                    )),
                },
                // Read only by a Cast, which canonicalizes.
                DataType::U8 | DataType::U16 => value,
            }
        } else {
            value
        };
        if program.reachable()[node_index]
            && let Some(flag) = overflow
        {
            let flag = body.register_with_result(&BoolAndOp::new(body.ctx_mut(), valid, flag));
            overflow_any =
                body.register_with_result(&BoolOrOp::new(body.ctx_mut(), overflow_any, flag));
        }
        validities.push(valid);
        values.push(value);
        longs[node_index] = words;
    }
    ScalarEmission {
        values,
        validities,
        overflow: overflow_any,
    }
}

fn reinterpret(scope: &Scope, value: Value, ty: impl Into<ElemType>) -> Value {
    let ty = ty.into().to_type(scope.ctx());
    scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), ty, value))
}

/// A row number or an unsigned value of at most 32 bits, as U32.
fn to_word(scope: &Scope, value: Value) -> Value {
    let ty = ElemType::UInt(UIntKind::U32).to_type(scope.ctx());
    scope.register_with_result(&CastOp::new(scope.ctx_mut(), ty, value))
}

fn branch(scope: &Scope, condition: Value, f: impl FnOnce(&Scope)) {
    let op = IfOp::new(scope.ctx_mut(), condition);
    let body = scope.branch_child(OpInserter::new_at_block_end(op.then_block(scope.ctx())));
    f(&body);
    body.terminate_yield();
    let other = scope.branch_child(OpInserter::new_at_block_end(op.else_block(scope.ctx())));
    other.terminate_yield();
    scope.register(&op);
    scope.update_flags_after_branch(&[body, other]);
}

fn literal(scope: &Scope, value: ConstantValue, ty: ElemType) -> Value {
    let attribute = value.as_attribute(scope.ctx(), ty);
    scope.register_with_result(&ConstantOp::new(
        scope.ctx_mut(),
        Box::new(
            attribute
                .downcast_ref::<IntegerAttr>()
                .expect("integer literal")
                .clone(),
        ),
    ))
}

fn unsigned_op(scope: &Scope, a: Value, b: Value, op: Arithmetic) -> Value {
    match op {
        Arithmetic::Add => scope.register_with_result(&IAddOp::new(scope.ctx_mut(), a, b)),
        Arithmetic::Sub => scope.register_with_result(&ISubOp::new(scope.ctx_mut(), a, b)),
        Arithmetic::Mul => scope.register_with_result(&IMulOp::new(scope.ctx_mut(), a, b)),
    }
}

// Two's-complement wrapping arithmetic on signed values, evaluated on the
// unsigned bits so no signed overflow is ever evaluated.
fn wrapping(
    scope: &Scope,
    a: Value,
    b: Value,
    op: Arithmetic,
    (unsigned, signed): (UIntKind, IntKind),
) -> Value {
    let a = reinterpret(scope, a, unsigned);
    let b = reinterpret(scope, b, unsigned);
    reinterpret(scope, unsigned_op(scope, a, b, op), signed)
}

// All low-word arithmetic is U32 modulo 2^32, so no signed overflow is
// evaluated; overflow is a separate flag. Multiplication overflowed exactly
// when the signed high half of the 64-bit product is not the sign extension of
// the low half. One high multiply replaces the former limit / |b| division,
// which the GPU emulates in a long instruction sequence. Addition overflowed
// when both operands share a sign the result lacks; subtraction when the
// operands' signs differ and the result's sign differs from the minuend's.
// Without I64 (`split`), CubeCL's signed high half is that of an unsigned product.
fn checked_i32(scope: &Scope, a: Value, b: Value, op: Arithmetic, split: bool) -> (Value, Value) {
    let multiply = op == Arithmetic::Mul;
    let u32_ty = ElemType::UInt(UIntKind::U32).to_type(scope.ctx());
    let i32_ty = ElemType::Int(IntKind::I32).to_type(scope.ctx());
    let int_zero = literal(scope, ConstantValue::Int(0), IntKind::I32.into());
    let ua = scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u32_ty, a));
    let ub = scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u32_ty, b));
    let low = unsigned_op(scope, ua, ub, op);
    let result = scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), i32_ty, low));
    let negative_result =
        scope.register_with_result(&SLessThanOp::new(scope.ctx_mut(), result, int_zero));
    let overflow = if multiply {
        let high = if split {
            reinterpret(scope, high_signed(scope, ua, ub), IntKind::I32)
        } else {
            scope.register_with_result(&SMulHiOp::new(scope.ctx_mut(), a, b))
        };
        let minus_one = literal(scope, ConstantValue::Int(-1), IntKind::I32.into());
        let extension = scope.register_with_result(&SelectOp::new(
            scope.ctx_mut(),
            negative_result,
            minus_one,
            int_zero,
        ));
        scope.register_with_result(&INotEqualOp::new(scope.ctx_mut(), high, extension))
    } else {
        let neg_a = scope.register_with_result(&SLessThanOp::new(scope.ctx_mut(), a, int_zero));
        let neg_b = scope.register_with_result(&SLessThanOp::new(scope.ctx_mut(), b, int_zero));
        let same_sign = bool_equal(scope, neg_a, neg_b);
        let same_sign = if op == Arithmetic::Sub {
            scope.register_with_result(&BoolNotOp::new(scope.ctx_mut(), same_sign))
        } else {
            same_sign
        };
        let same_result_sign = bool_equal(scope, neg_a, negative_result);
        let changed_sign =
            scope.register_with_result(&BoolNotOp::new(scope.ctx_mut(), same_result_sign));
        scope.register_with_result(&BoolAndOp::new(scope.ctx_mut(), same_sign, changed_sign))
    };
    (result, overflow)
}

// Pinned Metal cannot emit cmp.bool_equal; equivalent supported Bool ops.
fn bool_equal(scope: &Scope, a: Value, b: Value) -> Value {
    let both = scope.register_with_result(&BoolAndOp::new(scope.ctx_mut(), a, b));
    let na = scope.register_with_result(&BoolNotOp::new(scope.ctx_mut(), a));
    let nb = scope.register_with_result(&BoolNotOp::new(scope.ctx_mut(), b));
    let neither = scope.register_with_result(&BoolAndOp::new(scope.ctx_mut(), na, nb));
    scope.register_with_result(&BoolOrOp::new(scope.ctx_mut(), both, neither))
}
