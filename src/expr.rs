use std::{
    ops::{Add, Mul, Not, Sub},
    sync::Arc,
};

use crate::{ColumnId, DataType, Error, InputKind, ParameterId, Schema, schema::Field};

/// An expression-local node index. Raw indexes are validated by prepare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExprId(usize);

impl ExprId {
    pub const fn new(index: usize) -> Self {
        Self(index)
    }
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Same-type numeric comparisons. F32 uses IEEE semantics: unordered comparisons are false except
/// NotEqual, which is true. NaN is a floating-point value, not SQL NULL.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Comparison {
    Equal,
    NotEqual,
    LessThan,
    LessThanOrEqual,
    GreaterThan,
    GreaterThanOrEqual,
}

/// An operation of [`ExprNode::Wrapping`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arithmetic {
    Add,
    Sub,
    Mul,
}

/// An unbound node. Binary operands must precede their parent in the arena.
///
/// Arithmetic is same-type: F32 is IEEE, I32 is checked (overflow is a row
/// error) and I64 wraps in two's complement. `Wrapping` is I32 arithmetic that
/// wraps too: without a check there is no error plane to write and read back,
/// so a caller that knows its operands' ranges uses it where nothing can
/// overflow. `Cast` widens exactly: I32 to I64 (sign extension), or a U8 / U16
/// storage column to I32 or I64 (zero extension); a storage column has no
/// other use.
/// `HighWord` / `LowWordBiased` split an I64 `x` into I32 halves with
/// `x = HighWord(x) * 2^32 + LowWordBiased(x) + 2^31`, so exact wide sums can
/// reuse I32 reductions. `Select(c, a, b)` is SQL `CASE WHEN c THEN a ELSE
/// b END`: `a` where `c` is true, `b` where it is false or NULL. Both branches
/// are evaluated, so a checked I32 overflow in either one is a row error.
/// `Quotient(x, by)` divides the bits of `x`, as an unsigned integer, by a
/// constant, see [`Expr::quotient`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExprNode {
    Column(String),
    Parameter(String),
    Add(ExprId, ExprId),
    Mul(ExprId, ExprId),
    Compare(Comparison, ExprId, ExprId),
    And(ExprId, ExprId),
    Or(ExprId, ExprId),
    Not(ExprId),
    IsNull(ExprId),
    Sub(ExprId, ExprId),
    Cast(ExprId, DataType),
    HighWord(ExprId),
    LowWordBiased(ExprId),
    Select(ExprId, ExprId, ExprId),
    Wrapping(Arithmetic, ExprId, ExprId),
    Quotient(ExprId, u32),
}

impl ExprNode {
    fn rebased(self, offset: usize) -> Self {
        // Keep malformed raw indexes invalid instead of overflowing during DSL composition.
        let rebase = |id: ExprId| ExprId(id.0.saturating_add(offset));
        match self {
            Self::Add(a, b) => Self::Add(rebase(a), rebase(b)),
            Self::Sub(a, b) => Self::Sub(rebase(a), rebase(b)),
            Self::Mul(a, b) => Self::Mul(rebase(a), rebase(b)),
            Self::Compare(op, a, b) => Self::Compare(op, rebase(a), rebase(b)),
            Self::And(a, b) => Self::And(rebase(a), rebase(b)),
            Self::Or(a, b) => Self::Or(rebase(a), rebase(b)),
            Self::Not(a) => Self::Not(rebase(a)),
            Self::IsNull(a) => Self::IsNull(rebase(a)),
            Self::Cast(a, ty) => Self::Cast(rebase(a), ty),
            Self::HighWord(a) => Self::HighWord(rebase(a)),
            Self::LowWordBiased(a) => Self::LowWordBiased(rebase(a)),
            Self::Select(c, a, b) => Self::Select(rebase(c), rebase(a), rebase(b)),
            Self::Wrapping(op, a, b) => Self::Wrapping(op, rebase(a), rebase(b)),
            Self::Quotient(a, by) => Self::Quotient(rebase(a), by),
            leaf => leaf,
        }
    }
}

/// An owned, flat expression arena. Construction and drop are non-recursive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expr {
    nodes: Vec<ExprNode>,
    root: ExprId,
}

impl Expr {
    /// Construct a raw graph for programmatic frontends. All nodes, including
    /// unreachable nodes, are checked during preparation. Forward references and
    /// cycles are rejected; operands must refer to earlier nodes.
    pub fn from_nodes(nodes: Vec<ExprNode>, root: ExprId) -> Self {
        Self { nodes, root }
    }
    pub fn nodes(&self) -> &[ExprNode] {
        &self.nodes
    }
    pub fn root(&self) -> ExprId {
        self.root
    }

    /// Compare same-type F32 or I32 expressions. Use eq_expr/ne_expr to distinguish query
    /// construction from Rust's structural PartialEq implementation.
    pub fn eq_expr(self, rhs: Self) -> Self {
        self.compare(rhs, Comparison::Equal)
    }
    pub fn ne_expr(self, rhs: Self) -> Self {
        self.compare(rhs, Comparison::NotEqual)
    }
    pub fn lt(self, rhs: Self) -> Self {
        self.compare(rhs, Comparison::LessThan)
    }
    pub fn le(self, rhs: Self) -> Self {
        self.compare(rhs, Comparison::LessThanOrEqual)
    }
    pub fn gt(self, rhs: Self) -> Self {
        self.compare(rhs, Comparison::GreaterThan)
    }
    pub fn ge(self, rhs: Self) -> Self {
        self.compare(rhs, Comparison::GreaterThanOrEqual)
    }
    pub fn and(self, rhs: Self) -> Self {
        self.combine(rhs, ExprNode::And)
    }
    pub fn or(self, rhs: Self) -> Self {
        self.combine(rhs, ExprNode::Or)
    }

    /// I32 arithmetic in two's complement: never a row error.
    pub fn wrapping(self, op: Arithmetic, rhs: Self) -> Self {
        self.combine(rhs, |a, b| ExprNode::Wrapping(op, a, b))
    }

    /// Construct a non-nullable Bool expression testing numeric or Bool validity.
    pub fn is_null(self) -> Self {
        self.unary(ExprNode::IsNull)
    }
    /// Exact conversion; only I32 to I64 is supported.
    pub fn cast(self, to: DataType) -> Self {
        self.unary(|a| ExprNode::Cast(a, to))
    }
    /// The signed high 32 bits of an I64 (arithmetic shift right by 32).
    pub fn high_word(self) -> Self {
        self.unary(ExprNode::HighWord)
    }
    /// The value divided by the constant `by`, without the remainder: an I32
    /// by less than 2^31, an I64 by less than 2^16 or by a power of two. Two
    /// in a row divide by the product. A negative value counts as the unsigned
    /// integer with the same bits, so `-x` of the least `x` is divided right.
    pub fn quotient(self, by: u32) -> Self {
        self.unary(|a| ExprNode::Quotient(a, by))
    }
    /// The low 32 bits of an I64 minus 2^31, as I32 (no overflow is possible).
    pub fn low_word_biased(self) -> Self {
        self.unary(ExprNode::LowWordBiased)
    }

    /// SQL `CASE WHEN self THEN then ELSE otherwise END` over a Bool `self`;
    /// `then` and `otherwise` have one type. A NULL condition selects
    /// `otherwise`.
    pub fn select(mut self, then: Self, otherwise: Self) -> Self {
        let mut invalid = self.root.0 >= self.nodes.len();
        let condition = self.root;
        let mut append = |nodes: &mut Vec<ExprNode>, other: Self| {
            let offset = nodes.len();
            invalid |= other.root.0 >= other.nodes.len();
            nodes.extend(other.nodes.into_iter().map(|node| node.rebased(offset)));
            ExprId(other.root.0.saturating_add(offset))
        };
        let then = append(&mut self.nodes, then);
        let otherwise = append(&mut self.nodes, otherwise);
        let root = ExprId(self.nodes.len());
        self.nodes
            .push(ExprNode::Select(condition, then, otherwise));
        // Appending other arenas must not make a bad raw root valid.
        self.root = if invalid { ExprId(usize::MAX) } else { root };
        self
    }

    fn unary(mut self, op: impl FnOnce(ExprId) -> ExprNode) -> Self {
        let invalid_root = self.root.index() >= self.nodes.len();
        let root = ExprId(self.nodes.len());
        self.nodes.push(op(self.root));
        self.root = if invalid_root {
            ExprId(usize::MAX)
        } else {
            root
        };
        self
    }

    /// Keep the original value in the arena when its own validity or
    /// equality test guards a replacement (COALESCE and NULLIF).
    #[cfg(feature = "datafusion")]
    pub(crate) fn replace_if(self, test: impl FnOnce(Self) -> Self, replacement: Self) -> Self {
        let original = self.root;
        test(self).combine(replacement, |c, a| ExprNode::Select(c, a, original))
    }

    fn compare(self, rhs: Self, comparison: Comparison) -> Self {
        self.combine(rhs, |a, b| ExprNode::Compare(comparison, a, b))
    }

    fn combine(mut self, rhs: Self, op: impl FnOnce(ExprId, ExprId) -> ExprNode) -> Self {
        let offset = self.nodes.len();
        let invalid_root = self.root.0 >= offset || rhs.root.0 >= rhs.nodes.len();
        let rhs_root = ExprId(rhs.root.0.saturating_add(offset));
        self.nodes
            .extend(rhs.nodes.into_iter().map(|node| node.rebased(offset)));
        let root = ExprId(self.nodes.len());
        self.nodes.push(op(self.root, rhs_root));
        // Appending another arena must not accidentally make a bad raw root valid.
        self.root = if invalid_root {
            ExprId(usize::MAX)
        } else {
            root
        };
        self
    }
}

pub fn col(name: impl Into<String>) -> Expr {
    Expr::from_nodes(vec![ExprNode::Column(name.into())], ExprId(0))
}

pub fn param(name: impl Into<String>) -> Expr {
    Expr::from_nodes(vec![ExprNode::Parameter(name.into())], ExprId(0))
}

impl Add for Expr {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.combine(rhs, ExprNode::Add)
    }
}

impl Mul for Expr {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.combine(rhs, ExprNode::Mul)
    }
}

impl Sub for Expr {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self.combine(rhs, ExprNode::Sub)
    }
}

impl Not for Expr {
    type Output = Self;
    fn not(self) -> Self {
        self.unary(ExprNode::Not)
    }
}

/// Bounds checked before allocating the prepared arena. Leaf depth is one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrepareLimits {
    pub max_nodes: usize,
    pub max_depth: usize,
}

impl Default for PrepareLimits {
    fn default() -> Self {
        Self {
            max_nodes: 4096,
            max_depth: 128,
        }
    }
}

/// Bound operations. These indexes refer to this program's schema and arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarOp {
    Column(ColumnId),
    Parameter(ParameterId),
    Add(ExprId, ExprId),
    Mul(ExprId, ExprId),
    Compare(Comparison, ExprId, ExprId),
    And(ExprId, ExprId),
    Or(ExprId, ExprId),
    Not(ExprId),
    IsNull(ExprId),
    Sub(ExprId, ExprId),
    Cast(ExprId, DataType),
    HighWord(ExprId),
    LowWordBiased(ExprId),
    Select(ExprId, ExprId, ExprId),
    Wrapping(Arithmetic, ExprId, ExprId),
    Quotient(ExprId, u32),
}

impl ScalarOp {
    /// Operands in order; leaves have none.
    pub fn operands(self) -> impl Iterator<Item = ExprId> {
        let (a, b) = match self {
            Self::Select(c, a, b) => {
                return [Some(c), Some(a), Some(b)].into_iter().flatten();
            }
            Self::Column(_) | Self::Parameter(_) => (None, None),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Wrapping(_, a, b)
            | Self::Compare(_, a, b)
            | Self::And(a, b)
            | Self::Or(a, b) => (Some(a), Some(b)),
            Self::Not(a)
            | Self::IsNull(a)
            | Self::Cast(a, _)
            | Self::HighWord(a)
            | Self::LowWordBiased(a)
            | Self::Quotient(a, _) => (Some(a), None),
        };
        [a, b, None].into_iter().flatten()
    }
    /// The same operation with every operand mapped; leaves are unchanged.
    pub(crate) fn map_operands(self, mut f: impl FnMut(ExprId) -> ExprId) -> Self {
        match self {
            Self::Add(a, b) => Self::Add(f(a), f(b)),
            Self::Sub(a, b) => Self::Sub(f(a), f(b)),
            Self::Mul(a, b) => Self::Mul(f(a), f(b)),
            Self::Compare(op, a, b) => Self::Compare(op, f(a), f(b)),
            Self::And(a, b) => Self::And(f(a), f(b)),
            Self::Or(a, b) => Self::Or(f(a), f(b)),
            Self::Not(a) => Self::Not(f(a)),
            Self::IsNull(a) => Self::IsNull(f(a)),
            Self::Cast(a, ty) => Self::Cast(f(a), ty),
            Self::HighWord(a) => Self::HighWord(f(a)),
            Self::LowWordBiased(a) => Self::LowWordBiased(f(a)),
            Self::Select(c, a, b) => Self::Select(f(c), f(a), f(b)),
            Self::Wrapping(op, a, b) => Self::Wrapping(op, f(a), f(b)),
            Self::Quotient(a, by) => Self::Quotient(f(a), by),
            leaf => leaf,
        }
    }
}

/// Reachability from `root` over an operand-before-parent arena.
fn reachable_from(nodes: &[TypedExpr], root: ExprId) -> Vec<bool> {
    let mut reachable = vec![false; nodes.len()];
    reachable[root.index()] = true;
    for index in (0..nodes.len()).rev() {
        if reachable[index] {
            for operand in nodes[index].op.operands() {
                reachable[operand.index()] = true;
            }
        }
    }
    reachable
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TypedExpr {
    op: ScalarOp,
    data_type: DataType,
    nullable: bool,
}

impl TypedExpr {
    pub fn is_nullable(&self) -> bool {
        self.nullable
    }
    pub(crate) fn with_op(&self, op: ScalarOp) -> Self {
        Self {
            op,
            data_type: self.data_type,
            nullable: self.nullable,
        }
    }
    pub fn op(&self) -> ScalarOp {
        self.op
    }
    pub fn data_type(&self) -> DataType {
        self.data_type
    }
}

/// Immutable, bound arithmetic or predicate program, independent of CubeCL contexts/devices.
/// Clones share owned data. IDs are local to this program, not cross-program handles.
#[derive(Clone, Debug)]
pub struct KernelProgram {
    schema: Arc<Schema>,
    nodes: Arc<[TypedExpr]>,
    root: ExprId,
    reachable: Arc<[bool]>,
}

impl KernelProgram {
    pub(crate) fn rebind_schema(&self, schema: &Schema) -> Self {
        let nodes = self
            .nodes()
            .iter()
            .map(|node| {
                node.with_op(match node.op() {
                    ScalarOp::Column(id) => ScalarOp::Column(
                        schema
                            .column_id(self.schema().columns()[id.index()].name())
                            .expect("union column"),
                    ),
                    ScalarOp::Parameter(id) => ScalarOp::Parameter(
                        schema
                            .parameter_id(self.schema().parameters()[id.index()].name())
                            .expect("union parameter"),
                    ),
                    other => other,
                })
            })
            .collect::<Vec<_>>();
        Self {
            schema: Arc::new(schema.clone()),
            nodes: nodes.into(),
            root: self.root,
            reachable: self.reachable.clone(),
        }
    }
    /// The same program reading other parameters: `names` by the present ones.
    #[cfg(feature = "datafusion")]
    pub(crate) fn rename_parameters(
        &self,
        names: &std::collections::HashMap<String, String>,
    ) -> Self {
        if names.is_empty() {
            return self.clone();
        }
        let rename = |field: &Field| match names.get(field.name()) {
            Some(name) => Field::new(name, field.data_type()).with_nullable(field.is_nullable()),
            None => field.clone(),
        };
        let parameters: Vec<_> = self.schema.parameters().iter().map(rename).collect();
        let schema = Schema::from_fields(self.schema.columns(), &parameters);
        Self {
            schema: Arc::new(schema.expect("names that differ")),
            ..self.clone()
        }
    }
    pub(crate) fn reachable(&self) -> &[bool] {
        &self.reachable
    }
    /// Whether the output depends on checked I32 add/sub/mul (requires an
    /// error plane). Wrapping arithmetic, all of I64, has no error plane.
    pub fn has_integer_arithmetic(&self) -> bool {
        self.nodes
            .iter()
            .zip(self.reachable.iter())
            .any(|(node, &used)| {
                used && node.data_type == DataType::I32
                    && matches!(
                        node.op,
                        ScalarOp::Add(..) | ScalarOp::Sub(..) | ScalarOp::Mul(..)
                    )
            })
    }

    /// Whether both programs compute the same value from the same
    /// declarations: clones of one prepared program, or separately prepared
    /// programs with equal arenas, schemas and roots (as SQL planning yields
    /// for `count(x)`, `sum(x)`, `min(x)`, which then share one argument).
    pub(crate) fn same_program(&self, other: &Self) -> bool {
        self.root == other.root
            && (Arc::ptr_eq(&self.nodes, &other.nodes) || self.nodes == other.nodes)
            && (Arc::ptr_eq(&self.schema, &other.schema) || self.schema == other.schema)
    }
    pub fn schema(&self) -> &Schema {
        &self.schema
    }
    pub fn nodes(&self) -> &[TypedExpr] {
        &self.nodes
    }
    pub fn root(&self) -> ExprId {
        self.root
    }
    pub fn output_nullable(&self) -> bool {
        self.nodes[self.root.0].nullable
    }
    pub fn output_type(&self) -> DataType {
        self.nodes[self.root.0].data_type
    }
}

pub fn prepare(expr: &Expr, schema: &Schema) -> Result<KernelProgram, Error> {
    prepare_with_limits(expr, schema, PrepareLimits::default())
}

/// Validate the entire topologically ordered arena and resolve names to IDs.
/// Referenced inputs must be F32, I32 or I64; operands must match exactly. No reassociation, constant
/// folding or device compilation is performed.
pub fn prepare_with_limits(
    expr: &Expr,
    schema: &Schema,
    limits: PrepareLimits,
) -> Result<KernelProgram, Error> {
    let node_count = expr.nodes.len();
    if node_count == 0 {
        return Err(Error::EmptyExpression);
    }
    if node_count > limits.max_nodes {
        return Err(Error::ExpressionTooLarge {
            node_count,
            limit: limits.max_nodes,
        });
    }
    if expr.root.0 >= node_count {
        return Err(Error::InvalidRoot {
            root: expr.root,
            node_count,
        });
    }
    let mut nodes: Vec<TypedExpr> = Vec::with_capacity(node_count);
    let mut depths = Vec::<usize>::with_capacity(node_count);
    for (index, node) in expr.nodes.iter().enumerate() {
        let node_id = ExprId(index);
        let (op, depth, data_type) = match node {
            ExprNode::Column(name) => {
                let kind = InputKind::Column;
                let id = schema.column_id(name).ok_or_else(|| Error::UnknownName {
                    kind,
                    name: name.clone(),
                })?;
                let ty = schema.columns()[id.index()].data_type();
                if !ty.is_storage() {
                    require_numeric(kind, name, ty)?;
                }
                (ScalarOp::Column(id), 1, ty)
            }
            ExprNode::Parameter(name) => {
                let kind = InputKind::Parameter;
                let id = schema
                    .parameter_id(name)
                    .ok_or_else(|| Error::UnknownName {
                        kind,
                        name: name.clone(),
                    })?;
                let ty = schema.parameters()[id.index()].data_type();
                require_numeric(kind, name, ty)?;
                (ScalarOp::Parameter(id), 1, ty)
            }
            ExprNode::Add(a, b)
            | ExprNode::Sub(a, b)
            | ExprNode::Mul(a, b)
            | ExprNode::Compare(_, a, b)
            | ExprNode::And(a, b)
            | ExprNode::Or(a, b) => {
                let expected = match node {
                    ExprNode::And(..) | ExprNode::Or(..) => DataType::Bool,
                    _ => {
                        let ty = nodes
                            .get(a.index())
                            .ok_or(Error::InvalidReference {
                                node: node_id,
                                operand: *a,
                            })?
                            .data_type;
                        if ty == DataType::Bool || ty.is_storage() {
                            return Err(Error::OperandTypeMismatch {
                                node: node_id,
                                operand: *a,
                                expected: DataType::F32,
                                actual: ty,
                            });
                        }
                        ty
                    }
                };
                for &operand in [a, b] {
                    validate_operand(&nodes, node_id, operand, expected)?;
                }
                let depth = depths[a.0].max(depths[b.0]) + 1;
                let (op, ty) = match node {
                    ExprNode::Add(..) => (ScalarOp::Add(*a, *b), expected),
                    ExprNode::Sub(..) => (ScalarOp::Sub(*a, *b), expected),
                    ExprNode::Mul(..) => (ScalarOp::Mul(*a, *b), expected),
                    ExprNode::Compare(cmp, ..) => (ScalarOp::Compare(*cmp, *a, *b), DataType::Bool),
                    ExprNode::And(..) => (ScalarOp::And(*a, *b), DataType::Bool),
                    ExprNode::Or(..) => (ScalarOp::Or(*a, *b), DataType::Bool),
                    _ => unreachable!(),
                };
                (op, depth, ty)
            }
            ExprNode::Wrapping(op, a, b) => {
                for &operand in [a, b] {
                    validate_operand(&nodes, node_id, operand, DataType::I32)?;
                }
                let depth = depths[a.0].max(depths[b.0]) + 1;
                (ScalarOp::Wrapping(*op, *a, *b), depth, DataType::I32)
            }
            ExprNode::Not(a) => {
                validate_operand(&nodes, node_id, *a, DataType::Bool)?;
                (ScalarOp::Not(*a), depths[a.0] + 1, DataType::Bool)
            }
            ExprNode::IsNull(a) => {
                if a.index() >= index {
                    return Err(Error::InvalidReference {
                        node: node_id,
                        operand: *a,
                    });
                }
                (ScalarOp::IsNull(*a), depths[a.0] + 1, DataType::Bool)
            }
            ExprNode::Cast(a, to) => {
                // Exact widenings only: I32 -> I64, U8 / U16 -> I32 / I64.
                let from = nodes
                    .get(a.index())
                    .ok_or(Error::InvalidReference {
                        node: node_id,
                        operand: *a,
                    })?
                    .data_type;
                match (from, *to) {
                    (DataType::I32, DataType::I64) => {}
                    (DataType::U8 | DataType::U16, DataType::I32 | DataType::I64) => {}
                    (_, DataType::I32 | DataType::I64) => {
                        let expected = if *to == DataType::I64 {
                            DataType::I32
                        } else {
                            DataType::U16
                        };
                        return Err(Error::OperandTypeMismatch {
                            node: node_id,
                            operand: *a,
                            expected,
                            actual: from,
                        });
                    }
                    _ => {
                        return Err(Error::OperandTypeMismatch {
                            node: node_id,
                            operand: *a,
                            expected: DataType::I64,
                            actual: *to,
                        });
                    }
                }
                (ScalarOp::Cast(*a, *to), depths[a.0] + 1, *to)
            }
            ExprNode::Select(c, a, b) => {
                validate_operand(&nodes, node_id, *c, DataType::Bool)?;
                let ty = nodes
                    .get(a.index())
                    .ok_or(Error::InvalidReference {
                        node: node_id,
                        operand: *a,
                    })?
                    .data_type;
                if ty.is_storage() {
                    return Err(Error::OperandTypeMismatch {
                        node: node_id,
                        operand: *a,
                        expected: DataType::I32,
                        actual: ty,
                    });
                }
                validate_operand(&nodes, node_id, *b, ty)?;
                let depth = depths[c.0].max(depths[a.0]).max(depths[b.0]) + 1;
                (ScalarOp::Select(*c, *a, *b), depth, ty)
            }
            ExprNode::Quotient(a, by) => {
                let ty = nodes
                    .get(a.index())
                    .ok_or(Error::InvalidReference {
                        node: node_id,
                        operand: *a,
                    })?
                    .data_type;
                let allowed = match ty {
                    DataType::I32 => (1..1 << 31).contains(by),
                    DataType::I64 => (1..1 << 16).contains(by) || by.is_power_of_two(),
                    actual => {
                        return Err(Error::OperandTypeMismatch {
                            node: node_id,
                            operand: *a,
                            expected: DataType::I32,
                            actual,
                        });
                    }
                };
                if !allowed {
                    return Err(Error::InvalidDivisor {
                        node: node_id,
                        by: *by,
                    });
                }
                (ScalarOp::Quotient(*a, *by), depths[a.0] + 1, ty)
            }
            ExprNode::HighWord(a) | ExprNode::LowWordBiased(a) => {
                validate_operand(&nodes, node_id, *a, DataType::I64)?;
                let op = match node {
                    ExprNode::HighWord(_) => ScalarOp::HighWord(*a),
                    _ => ScalarOp::LowWordBiased(*a),
                };
                (op, depths[a.0] + 1, DataType::I32)
            }
        };
        if depth > limits.max_depth {
            return Err(Error::ExpressionTooDeep {
                node: node_id,
                depth,
                limit: limits.max_depth,
            });
        }
        let nullable = match op {
            ScalarOp::Column(id) => schema.columns()[id.index()].is_nullable(),
            ScalarOp::Parameter(id) => schema.parameters()[id.index()].is_nullable(),
            ScalarOp::IsNull(_) => false,
            ScalarOp::Select(c, a, b) => {
                // A true comparison proves both operands valid. A NULL
                // condition reaches ELSE, so only IS NULL guards that arm.
                // Widening casts preserve validity in either direction.
                let source = |mut id: ExprId| {
                    while let ScalarOp::Cast(child, _) = nodes[id.index()].op {
                        id = child;
                    }
                    nodes[id.index()].op
                };
                let mut then_null = nodes[a.index()].nullable;
                let mut else_null = nodes[b.index()].nullable;
                match nodes[c.index()].op {
                    ScalarOp::Compare(_, x, y) => {
                        then_null &= source(a) != source(x) && source(a) != source(y);
                    }
                    ScalarOp::Not(n) => {
                        if let ScalarOp::IsNull(x) = nodes[n.index()].op {
                            then_null &= source(a) != source(x);
                        }
                    }
                    ScalarOp::IsNull(x) => else_null &= source(b) != source(x),
                    _ => {}
                }
                then_null || else_null
            }
            op => op.operands().any(|a| nodes[a.index()].nullable),
        };
        nodes.push(TypedExpr {
            op,
            data_type,
            nullable,
        });
        depths.push(depth);
    }
    // A storage column is read only through a widening Cast (or IsNull).
    if let ty @ (DataType::U8 | DataType::U16) = nodes[expr.root.index()].data_type {
        return Err(Error::OperandTypeMismatch {
            node: expr.root,
            operand: expr.root,
            expected: DataType::I32,
            actual: ty,
        });
    }
    let reachable = reachable_from(&nodes, expr.root);
    Ok(KernelProgram {
        reachable: reachable.into(),
        schema: Arc::new(schema.clone()),
        nodes: nodes.into(),
        root: expr.root,
    })
}

fn require_numeric(kind: InputKind, name: &str, data_type: DataType) -> Result<(), Error> {
    if !matches!(data_type, DataType::F32 | DataType::I32 | DataType::I64) {
        return Err(Error::UnsupportedType {
            kind,
            name: name.into(),
            data_type,
        });
    }
    Ok(())
}

fn validate_operand(
    nodes: &[TypedExpr],
    node: ExprId,
    operand: ExprId,
    expected: DataType,
) -> Result<(), Error> {
    let value = nodes
        .get(operand.index())
        .ok_or(Error::InvalidReference { node, operand })?;
    if value.data_type != expected {
        return Err(Error::OperandTypeMismatch {
            node,
            operand,
            expected,
            actual: value.data_type,
        });
    }
    Ok(())
}

/// Rebind programs to one schema and intern identical typed nodes. No algebraic
/// reassociation. Conflicting declarations decline fusion rather than changing
/// the independently prepared programs' input contracts.
pub(crate) fn merge_programs(
    programs: &[&KernelProgram],
) -> Result<(KernelProgram, Vec<ExprId>), &'static str> {
    use std::collections::{BTreeMap, HashMap};
    let mut columns = BTreeMap::new();
    let mut parameters = BTreeMap::new();
    for program in programs {
        for node in program.nodes() {
            let (map, field) = match node.op() {
                ScalarOp::Column(id) => (&mut columns, &program.schema().columns()[id.index()]),
                ScalarOp::Parameter(id) => {
                    (&mut parameters, &program.schema().parameters()[id.index()])
                }
                _ => continue,
            };
            if let Some(old) = map.insert(field.name().to_owned(), field.clone())
                && old != *field
            {
                return Err("fusion requires consistent input declarations");
            }
        }
    }
    let schema = Schema::from_fields(
        &columns.into_values().collect::<Vec<_>>(),
        &parameters.into_values().collect::<Vec<_>>(),
    )
    .map_err(|_| "invalid fused schema")?;
    let mut nodes = Vec::new();
    let mut interned = HashMap::new();
    let mut roots = Vec::new();
    for program in programs {
        let mut remap: Vec<ExprId> = Vec::new();
        for node in program.nodes() {
            let op = match node.op() {
                ScalarOp::Column(id) => ScalarOp::Column(
                    schema
                        .column_id(program.schema().columns()[id.index()].name())
                        .expect("merged column"),
                ),
                ScalarOp::Parameter(id) => ScalarOp::Parameter(
                    schema
                        .parameter_id(program.schema().parameters()[id.index()].name())
                        .expect("merged parameter"),
                ),
                op => op.map_operands(|a| remap[a.index()]),
            };
            let canonical = node.with_op(op);
            let id = *interned.entry(canonical.clone()).or_insert_with(|| {
                let id = ExprId::new(nodes.len());
                nodes.push(canonical);
                id
            });
            remap.push(id);
        }
        roots.push(remap[program.root().index()]);
    }
    if roots.is_empty() {
        return Err("fusion needs a predicate or argument");
    }
    // An artificial Bool root marks all real roots reachable. It is not exported.
    let mut root = None;
    for &id in &roots {
        let null = ExprId::new(nodes.len());
        nodes.push(TypedExpr {
            op: ScalarOp::IsNull(id),
            data_type: DataType::Bool,
            nullable: false,
        });
        if let Some(old) = root {
            let id = ExprId::new(nodes.len());
            nodes.push(TypedExpr {
                op: ScalarOp::Or(old, null),
                data_type: DataType::Bool,
                nullable: false,
            });
            root = Some(id);
        } else {
            root = Some(null);
        }
    }
    if nodes.len() > PrepareLimits::default().max_nodes {
        return Err("fused arena exceeds node limit");
    }
    let root = root.expect("roots");
    let reachable = reachable_from(&nodes, root);
    Ok((
        KernelProgram {
            schema: Arc::new(schema),
            nodes: nodes.into(),
            root,
            reachable: reachable.into(),
        },
        roots,
    ))
}
