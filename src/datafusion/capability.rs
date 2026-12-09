//! Conservative translation of bound physical expressions, never SQL text.
use std::{collections::BTreeMap, fmt, sync::Arc};

use ::datafusion::{
    common::ScalarValue as SqlScalar,
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, CastExpr, Column, IsNotNullExpr, IsNullExpr, Literal, NotExpr},
    },
};
use arrow_schema::{DataType as ArrowType, Schema as ArrowSchema};

use super::range::{Interval, pow10};
use crate::{
    DataType, Expr, Field, KernelProgram, Parameters, ScalarValue, Schema, col, param, prepare,
};

/// A stable reason for keeping an expression in the original CPU plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported {
    pub code: &'static str,
    pub detail: String,
}
impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.detail)
    }
}
impl std::error::Error for Unsupported {}
fn reject(code: &'static str, detail: impl Into<String>) -> Unsupported {
    Unsupported {
        code,
        detail: detail.into(),
    }
}

/// One typed expression and immutable scalar bindings. Input columns use `cN`
/// names tied to physical field positions, independent of SQL aliases.
#[derive(Clone, Debug)]
pub struct TranslatedExpression {
    pub program: KernelProgram,
    pub parameters: Parameters,
    pub input_columns: Vec<usize>,
    pub(crate) bindings: Vec<(String, ScalarValue)>,
    /// Proven payload interval of the result, if known.
    pub(crate) range: Option<Interval>,
    /// Whether evaluation can raise a row error (checked arithmetic).
    pub(crate) effect: bool,
}

impl TranslatedExpression {
    /// Literal values are execution bindings, separate from the typed program.
    pub fn literal_bindings(&self) -> &[(String, ScalarValue)] {
        &self.bindings
    }
}

/// Translate one expression without allocation on a device or changing SQL settings.
/// Without snapshot value ranges, wrapping I32 arithmetic, decimals and
/// unverified floating operations stay on CPU; wrapping Int64 arithmetic is
/// exactly the device's I64 arithmetic.
pub fn translate_expression(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
) -> Result<TranslatedExpression, Unsupported> {
    translate_named(expr, schema, "expr", &[])
}

pub(crate) fn check_expression_limits(expr: &Arc<dyn PhysicalExpr>) -> Result<(), Unsupported> {
    // Bound traversal before invoking recursive DataFusion type/nullability APIs.
    let mut pending = vec![(expr, 0)];
    let mut nodes = 0;
    while let Some((node, depth)) = pending.pop() {
        nodes += 1;
        if depth > 64 || nodes > 1024 {
            return Err(reject("expression_limit", "translation depth/node limit"));
        }
        pending.extend(node.children().into_iter().map(|child| (child, depth + 1)));
    }
    Ok(())
}

/// `ranges[i]` is the proven payload interval of `schema` column `i`, if known.
pub(crate) fn translate_named(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
    namespace: &str,
    ranges: &[Option<Interval>],
) -> Result<TranslatedExpression, Unsupported> {
    check_expression_limits(expr)?;
    let mut translator = Translator {
        schema,
        namespace,
        ranges,
        columns: BTreeMap::new(),
        bindings: Vec::new(),
        fields: Vec::new(),
        visited: 0,
    };
    let value = translator.visit(expr, 0)?;
    let columns: Vec<_> = translator.columns.values().cloned().collect();
    let own_schema = Schema::from_fields(&columns, &translator.fields)
        .map_err(|e| reject("binding", e.to_string()))?;
    let program =
        prepare(&value.expr, &own_schema).map_err(|e| reject("expression_limit", e.to_string()))?;
    let sql_type = translator.sql_type(expr)?;
    let output = match sql_type {
        ArrowType::Boolean => DataType::Bool,
        ref other => device_type(other)?,
    };
    if output != program.output_type()
        || expr
            .nullable(schema)
            .map_err(|e| reject("binding", e.to_string()))?
            != program.output_nullable()
    {
        return Err(reject(
            "semantic_mismatch",
            "output type/nullability differs",
        ));
    }
    let mut parameters = Parameters::new();
    for (name, value) in &translator.bindings {
        parameters = parameters
            .with(name, *value)
            .map_err(|e| reject("binding", e.to_string()))?;
    }
    Ok(TranslatedExpression {
        program,
        parameters,
        input_columns: translator.columns.keys().copied().collect(),
        bindings: translator.bindings,
        range: value.range,
        effect: value.effect,
    })
}

/// The device payload of a SQL input/value type. Date32 is I32 days and
/// Decimal128 is its unscaled value as I64 (placed only with a range proof).
pub(crate) fn device_type(ty: &ArrowType) -> Result<DataType, Unsupported> {
    match ty {
        ArrowType::Int32 | ArrowType::Date32 => Ok(DataType::I32),
        ArrowType::Float32 => Ok(DataType::F32),
        ArrowType::Int64 | ArrowType::Decimal128(..) => Ok(DataType::I64),
        _ => Err(reject("unsupported_type", format!("input {ty:?}"))),
    }
}

/// One translated node: the expression, whether evaluating it may raise a
/// checked error, and its proven payload interval (integers only).
struct Value {
    expr: Expr,
    effect: bool,
    range: Option<Interval>,
}

struct Translator<'a> {
    schema: &'a ArrowSchema,
    namespace: &'a str,
    ranges: &'a [Option<Interval>],
    columns: BTreeMap<usize, Field>,
    bindings: Vec<(String, ScalarValue)>,
    fields: Vec<Field>,
    visited: usize,
}
impl Translator<'_> {
    fn sql_type(&self, expr: &Arc<dyn PhysicalExpr>) -> Result<ArrowType, Unsupported> {
        expr.data_type(self.schema)
            .map_err(|e| reject("binding", e.to_string()))
    }

    fn bind(&mut self, ty: DataType, value: ScalarValue, nullable: bool) -> Expr {
        let name = format!("p{}_{}", self.namespace, self.bindings.len());
        self.fields
            .push(Field::new(&name, ty).with_nullable(nullable));
        self.bindings.push((name.clone(), value));
        param(name)
    }

    /// `value * factor` for a positive exact factor; `factor == 1` is the value.
    fn scale(&mut self, value: Value, factor: i128) -> Result<Value, Unsupported> {
        if factor == 1 {
            return Ok(value);
        }
        let range = value
            .range
            .and_then(|r| r.mul(Interval::point(factor)))
            .filter(|r| r.fits_i64())
            .ok_or_else(|| reject("range_unproven", "decimal rescale may exceed I64"))?;
        let factor = i64::try_from(factor)
            .map_err(|_| reject("range_unproven", "decimal rescale factor exceeds I64"))?;
        let factor = self.bind(DataType::I64, ScalarValue::NullableI64(Some(factor)), false);
        Ok(Value {
            expr: value.expr * factor,
            effect: value.effect,
            range: Some(range),
        })
    }

    // DataFusion short-circuits boolean RHS evaluation, while the DSL is eager:
    // compositions whose right side can raise a checked error are rejected.
    fn visit(&mut self, expr: &Arc<dyn PhysicalExpr>, depth: usize) -> Result<Value, Unsupported> {
        self.visited += 1;
        if depth > 64 || self.visited > 1024 {
            return Err(reject("expression_limit", "translation depth/node limit"));
        }
        if expr
            .return_field(self.schema)
            .map_err(|e| reject("binding", e.to_string()))?
            .metadata()
            .keys()
            .any(|k| k.starts_with("ARROW:extension:"))
        {
            return Err(reject(
                "semantic_mismatch",
                "extension expression semantics",
            ));
        }
        if let Some(column) = expr.downcast_ref::<Column>() {
            let index = column.index();
            let field = self
                .schema
                .fields()
                .get(index)
                .ok_or_else(|| reject("binding", "column index outside schema"))?;
            if field
                .metadata()
                .keys()
                .any(|k| k.starts_with("ARROW:extension:"))
            {
                return Err(reject("semantic_mismatch", "extension column semantics"));
            }
            let ty = device_type(field.data_type())?;
            let range = self.ranges.get(index).copied().flatten();
            if matches!(field.data_type(), ArrowType::Decimal128(..))
                && !range.is_some_and(Interval::fits_i64)
            {
                return Err(reject(
                    "range_unproven",
                    "decimal column values are not proven to fit I64",
                ));
            }
            self.columns.insert(
                index,
                Field::new(format!("c{index}"), ty).with_nullable(field.is_nullable()),
            );
            return Ok(Value {
                expr: col(format!("c{index}")),
                effect: false,
                range,
            });
        }
        if let Some(literal) = expr.downcast_ref::<Literal>() {
            let (ty, value, raw) = match literal.value() {
                SqlScalar::Int32(v) | SqlScalar::Date32(v) => (
                    DataType::I32,
                    ScalarValue::NullableI32(*v),
                    v.map(i128::from),
                ),
                SqlScalar::Int64(v) => (
                    DataType::I64,
                    ScalarValue::NullableI64(*v),
                    v.map(i128::from),
                ),
                SqlScalar::Decimal128(v, ..) => {
                    let narrow = v
                        .map(i64::try_from)
                        .transpose()
                        .map_err(|_| reject("range_unproven", "decimal literal exceeds I64"))?;
                    (DataType::I64, ScalarValue::NullableI64(narrow), *v)
                }
                SqlScalar::Float32(v) => (DataType::F32, ScalarValue::NullableF32(*v), None),
                _ => {
                    return Err(reject(
                        "unsupported_type",
                        format!("literal {:?}", literal.value().data_type()),
                    ));
                }
            };
            let null = literal.value().is_null();
            let expr = self.bind(ty, value, null);
            return Ok(Value {
                expr,
                effect: false,
                range: (ty != DataType::F32).then(|| Interval::point(raw.unwrap_or(0))),
            });
        }
        if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
            return self.binary(expr, binary, depth);
        }
        if let Some(unary) = expr.downcast_ref::<IsNullExpr>() {
            let arg = self.visit(unary.arg(), depth + 1)?;
            return Ok(Value {
                expr: arg.expr.is_null(),
                effect: arg.effect,
                range: None,
            });
        }
        if let Some(unary) = expr.downcast_ref::<IsNotNullExpr>() {
            let arg = self.visit(unary.arg(), depth + 1)?;
            return Ok(Value {
                expr: !arg.expr.is_null(),
                effect: arg.effect,
                range: None,
            });
        }
        if let Some(unary) = expr.downcast_ref::<NotExpr>() {
            let arg = self.visit(unary.arg(), depth + 1)?;
            return Ok(Value {
                expr: !arg.expr,
                effect: arg.effect,
                range: None,
            });
        }
        if let Some(cast) = expr.downcast_ref::<CastExpr>() {
            return self.cast(expr, cast, depth);
        }
        Err(reject("unsupported_operator", expr.to_string()))
    }

    fn binary(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        binary: &BinaryExpr,
        depth: usize,
    ) -> Result<Value, Unsupported> {
        let op = *binary.op();
        let left_type = self.sql_type(binary.left())?;
        let right_type = self.sql_type(binary.right())?;
        match op {
            Operator::And | Operator::Or => {
                let left = self.visit(binary.left(), depth + 1)?;
                let right = self.visit(binary.right(), depth + 1)?;
                if left.effect || right.effect {
                    return Err(reject(
                        "semantic_mismatch",
                        "short-circuit checked effects differ from eager DSL",
                    ));
                }
                let expr = match op {
                    Operator::And => left.expr.and(right.expr),
                    _ => left.expr.or(right.expr),
                };
                Ok(Value {
                    expr,
                    effect: false,
                    range: None,
                })
            }
            Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq => {
                // Same-type integer payloads (equal decimal scales) order like
                // their SQL values. Float total order/NaN and Bool comparisons
                // differ from the device's IEEE comparisons.
                if left_type != right_type
                    || !matches!(
                        left_type,
                        ArrowType::Int32
                            | ArrowType::Date32
                            | ArrowType::Int64
                            | ArrowType::Decimal128(..)
                    )
                {
                    return Err(reject(
                        "semantic_mismatch",
                        "float total-order/NaN and boolean comparisons are not IEEE I32 comparisons",
                    ));
                }
                let left = self.visit(binary.left(), depth + 1)?;
                let right = self.visit(binary.right(), depth + 1)?;
                let (a, b) = (left.expr, right.expr);
                let expr = match op {
                    Operator::Eq => a.eq_expr(b),
                    Operator::NotEq => a.ne_expr(b),
                    Operator::Lt => a.lt(b),
                    Operator::LtEq => a.le(b),
                    Operator::Gt => a.gt(b),
                    _ => a.ge(b),
                };
                Ok(Value {
                    expr,
                    effect: left.effect || right.effect,
                    range: None,
                })
            }
            Operator::Plus | Operator::Minus | Operator::Multiply => {
                let output = self.sql_type(expr)?;
                let checked = BinaryExpr::new(binary.left().clone(), op, binary.right().clone())
                    .with_fail_on_overflow(true);
                let checked = binary == &checked;
                let combine = |a: Interval, b: Interval| match op {
                    Operator::Plus => a.add(b),
                    Operator::Minus => a.sub(b),
                    _ => a.mul(b),
                };
                let apply = |a: Expr, b: Expr| match op {
                    Operator::Plus => a + b,
                    Operator::Minus => a - b,
                    _ => a * b,
                };
                match (&left_type, &right_type, &output) {
                    (ArrowType::Int32, ArrowType::Int32, ArrowType::Int32) => {
                        let left = self.visit(binary.left(), depth + 1)?;
                        let right = self.visit(binary.right(), depth + 1)?;
                        let range = left.range.zip(right.range).and_then(|(a, b)| combine(a, b));
                        // Proven: checked never fires, equal to wrapping. Unproven
                        // checked SQL keeps its error as a device row error.
                        let proven = range.is_some_and(Interval::fits_i32);
                        if !proven && !checked {
                            return Err(reject(
                                "semantic_mismatch",
                                "wrapping I32 is not checked I32",
                            ));
                        }
                        Ok(Value {
                            expr: apply(left.expr, right.expr),
                            effect: left.effect || right.effect || !proven,
                            range: range.filter(|r| r.fits_i32()),
                        })
                    }
                    (ArrowType::Int64, ArrowType::Int64, ArrowType::Int64) => {
                        let left = self.visit(binary.left(), depth + 1)?;
                        let right = self.visit(binary.right(), depth + 1)?;
                        let range = left
                            .range
                            .zip(right.range)
                            .and_then(|(a, b)| combine(a, b))
                            .filter(|r| r.fits_i64());
                        // Device I64 wraps exactly like DataFusion's default.
                        if checked && range.is_none() {
                            return Err(reject(
                                "range_unproven",
                                "checked Int64 arithmetic may overflow",
                            ));
                        }
                        Ok(Value {
                            expr: apply(left.expr, right.expr),
                            effect: left.effect || right.effect,
                            range,
                        })
                    }
                    (
                        &ArrowType::Decimal128(_, sa),
                        &ArrowType::Decimal128(_, sb),
                        &ArrowType::Decimal128(_, s),
                    ) => {
                        // Arrow: products keep raw values with scale sa+sb; sums
                        // first rescale the smaller-scale side to max(sa, sb).
                        let expected = if op == Operator::Multiply {
                            i16::from(sa) + i16::from(sb)
                        } else {
                            i16::from(sa.max(sb))
                        };
                        if i16::from(s) != expected || sa < 0 || sb < 0 {
                            return Err(reject(
                                "semantic_mismatch",
                                "decimal result scale differs from Arrow arithmetic",
                            ));
                        }
                        let mut left = self.visit(binary.left(), depth + 1)?;
                        let mut right = self.visit(binary.right(), depth + 1)?;
                        if op != Operator::Multiply {
                            let factor = |from: i8| {
                                pow10((s - from) as u32)
                                    .ok_or_else(|| reject("range_unproven", "decimal rescale"))
                            };
                            left = self.scale(left, factor(sa)?)?;
                            right = self.scale(right, factor(sb)?)?;
                        }
                        let range = left
                            .range
                            .zip(right.range)
                            .and_then(|(a, b)| combine(a, b))
                            .filter(|r| r.fits_i64())
                            .ok_or_else(|| {
                                reject("range_unproven", "decimal arithmetic may exceed I64")
                            })?;
                        Ok(Value {
                            expr: apply(left.expr, right.expr),
                            effect: left.effect || right.effect,
                            range: Some(range),
                        })
                    }
                    _ => Err(reject(
                        "semantic_mismatch",
                        "floating arithmetic profile is not verified",
                    )),
                }
            }
            _ => Err(reject("unsupported_operator", op.to_string())),
        }
    }

    fn cast(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        cast: &CastExpr,
        depth: usize,
    ) -> Result<Value, Unsupported> {
        let from = self.sql_type(cast.expr())?;
        let to = self.sql_type(expr)?;
        if !expr
            .return_field(self.schema)
            .map_err(|e| reject("binding", e.to_string()))?
            .metadata()
            .is_empty()
        {
            return Err(reject("unsupported_cast", "cast with field metadata"));
        }
        if from == to {
            return self.visit(cast.expr(), depth + 1);
        }
        match (&from, &to) {
            (ArrowType::Int32, ArrowType::Int64) => {
                let value = self.visit(cast.expr(), depth + 1)?;
                Ok(Value {
                    expr: value.expr.cast(DataType::I64),
                    ..value
                })
            }
            (ArrowType::Int32 | ArrowType::Int64, &ArrowType::Decimal128(p, s))
            | (&ArrowType::Decimal128(_, _), &ArrowType::Decimal128(p, s)) => {
                let from_scale = match from {
                    ArrowType::Decimal128(_, scale) => scale,
                    _ => 0,
                };
                if s < from_scale || from_scale < 0 {
                    return Err(reject(
                        "unsupported_cast",
                        "decimal casts that round are not supported",
                    ));
                }
                let mut value = self.visit(cast.expr(), depth + 1)?;
                if from == ArrowType::Int32 {
                    value.expr = value.expr.cast(DataType::I64);
                }
                let factor = pow10((s - from_scale) as u32)
                    .ok_or_else(|| reject("range_unproven", "decimal rescale"))?;
                let value = self.scale(value, factor)?;
                // Arrow rejects values beyond the target precision; prove none.
                let limit = pow10(u32::from(p))
                    .ok_or_else(|| reject("range_unproven", "decimal precision"))?
                    - 1;
                if !value.range.is_some_and(|r| r.within(-limit, limit)) {
                    return Err(reject(
                        "range_unproven",
                        "cast may exceed the target decimal precision",
                    ));
                }
                Ok(value)
            }
            _ => Err(reject(
                "unsupported_cast",
                "only identity, Int32->Int64 and exact decimal widening casts",
            )),
        }
    }
}
