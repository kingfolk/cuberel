//! Conservative translation of bound physical expressions, never SQL text.
use std::{collections::BTreeMap, fmt, sync::Arc};

use ::datafusion::{
    common::ScalarValue as SqlScalar,
    functions::{
        core::{coalesce::CoalesceFunc, nullif::NullIfFunc},
        datetime::{date_bin::DateBinFunc, date_part::DatePartFunc, date_trunc::DateTruncFunc},
    },
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr, ScalarFunctionExpr,
        expressions::{
            BinaryExpr, CaseExpr, CastExpr, Column, IsNotNullExpr, IsNullExpr, Literal, NotExpr,
        },
    },
};
use arrow_array::temporal_conversions::date32_to_datetime;
use arrow_schema::{DataType as ArrowType, Schema as ArrowSchema, TimeUnit};

use super::dictionary::{self, Dictionary};
use super::range::{ColumnRanges, Interval, pow10};
use crate::{
    Arithmetic, Comparison, DataType, Expr, ExprId, ExprNode, Field, KernelProgram, Parameters,
    ScalarValue, Schema, col, param, prepare,
};

/// Years [`Translator::calendar`] spans with nested selects.
const MAX_YEARS: i128 = 64;
/// Months, quarters or years whose first days [`Translator::period`] lists.
const MAX_PERIODS: i128 = 64;
/// Nanoseconds in a second and in a day.
const SECOND: i128 = 1_000_000_000;
const DAY: i128 = 86_400 * SECOND;

/// Nanoseconds in one unit of a timestamp.
fn nanos(unit: TimeUnit) -> i128 {
    match unit {
        TimeUnit::Second => SECOND,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    }
}

/// Whether the clock of a timestamp's zone is that of UTC.
fn is_utc(zone: Option<&str>) -> bool {
    zone.is_none_or(|zone| matches!(zone, "UTC" | "Etc/UTC" | "Z" | "+00:00"))
}

/// Whether two types count from the same midnight. A date has no zone.
fn same_zone(a: &ArrowType, b: &ArrowType) -> bool {
    let zone = |ty: &ArrowType| match ty {
        ArrowType::Timestamp(_, zone) => zone.clone(),
        _ => None,
    };
    zone(a) == zone(b)
}

/// The nanoseconds in a unit of a timestamp type whose clock is that of UTC.
fn clock(ty: &ArrowType) -> Option<i128> {
    match ty {
        ArrowType::Timestamp(unit, zone) if is_utc(zone.as_deref()) => Some(nanos(*unit)),
        _ => None,
    }
}

/// The proleptic Gregorian year and month of a Date32 day count (days since
/// 1970-01-01), after H. Hinnant's `civil_from_days`.
fn civil_month(days: i128) -> (i128, i128) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let year = yoe + era * 400 + i128::from(mp >= 10);
    (year, if mp < 10 { mp + 3 } else { mp - 9 })
}

fn civil_year(days: i128) -> i128 {
    civil_month(days).0
}

/// The Date32 day count of the first day of a month (`days_from_civil`).
fn month_first(year: i128, month: i128) -> i128 {
    // January and February are the last months of the previous March-based
    // year.
    let y = year - i128::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * ((month + 9) % 12) + 2) / 5;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// The Date32 day count of January 1 of `year`.
fn january_first(year: i128) -> i128 {
    month_first(year, 1)
}

/// A stable reason for keeping an expression in the original CPU plan.
/// Resolves a string column of the translated schema to its snapshot
/// dictionary (B4), or `None` when it has none.
pub(crate) type StringColumns<'a> = &'a dyn Fn(usize) -> Option<Arc<Dictionary>>;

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
    /// Input columns read as dictionary codes, with their dictionaries.
    pub(crate) dictionaries: Vec<(usize, Arc<Dictionary>)>,
    /// Proven payload interval of the result, if known.
    pub(crate) range: Option<Interval>,
    /// Of a key read as its steps, see [`translate_key`].
    pub(crate) steps: Option<KeySteps>,
    /// How many values such a key has at most, when its range has more.
    pub(crate) periods: Option<u128>,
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
    translate_named(expr, schema, "expr", &|_| None)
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

/// `ranges(i)` is the proven payload interval of `schema` column `i`, if known.
pub(crate) fn translate_named(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
    namespace: &str,
    ranges: ColumnRanges<'_>,
) -> Result<TranslatedExpression, Unsupported> {
    translate_with(expr, schema, namespace, ranges, None)
}

/// [`translate_named`], with Boolean predicates over one dictionary string
/// column evaluated on its dictionary and read as code ranges.
pub(crate) fn translate_with(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
    namespace: &str,
    ranges: ColumnRanges<'_>,
    strings: Option<StringColumns<'_>>,
) -> Result<TranslatedExpression, Unsupported> {
    translate_checked(expr, schema, namespace, ranges, strings, false)
}

/// [`translate_with`] for a GROUP BY key. A Boolean is 0 or 1, and a time that
/// is rounded down to an hour, say, is the number of hours since the first
/// one, so that its groups have small numbers.
pub(crate) fn translate_key(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
    namespace: &str,
    ranges: ColumnRanges<'_>,
    strings: Option<StringColumns<'_>>,
) -> Result<TranslatedExpression, Unsupported> {
    translate_checked(expr, schema, namespace, ranges, strings, true)
}

fn translate_checked(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
    namespace: &str,
    ranges: ColumnRanges<'_>,
    strings: Option<StringColumns<'_>>,
    key: bool,
) -> Result<TranslatedExpression, Unsupported> {
    check_expression_limits(expr)?;
    let reads_string = |i: &usize| {
        let field = schema.fields().get(*i);
        field.is_some_and(|f| dictionary::is_string(f.data_type()))
    };
    if strings.is_some() && dictionary::columns(expr).iter().any(reads_string) {
        // Refuse what no dictionary could make translatable before building
        // one and evaluating a predicate on all of its values.
        translate_pass(expr, schema, namespace, ranges, strings, key, true)?;
    }
    translate_pass(expr, schema, namespace, ranges, strings, key, false)?
        .ok_or_else(|| reject("binding", "undecided translation"))
}

/// One translation. With `preflight`, string predicates become placeholders
/// that read no dictionary, and the result is only an error the translation
/// itself would also raise; `None` when a placeholder may differ from it.
fn translate_pass(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
    namespace: &str,
    ranges: ColumnRanges<'_>,
    strings: Option<StringColumns<'_>>,
    key: bool,
    preflight: bool,
) -> Result<Option<TranslatedExpression>, Unsupported> {
    let mut translator = Translator {
        schema,
        namespace,
        ranges,
        columns: BTreeMap::new(),
        bindings: Vec::new(),
        fields: Vec::new(),
        visited: 0,
        strings,
        dictionaries: BTreeMap::new(),
        preflight,
        undecided: false,
    };
    let sql_type = translator.sql_type(expr)?;
    let (mut steps, mut periods) = (None, None);
    let value = match key.then(|| translator.steps(expr, 0, true)).transpose()? {
        Some(Some(found)) if !found.wide => {
            periods = found.periods;
            steps = Some(match found.listed {
                Some(values) => KeySteps::Listed(values),
                None => KeySteps::Every {
                    origin: found.origin,
                    step: found.step,
                },
            });
            found.index
        }
        _ => translator.visit(expr, 0)?,
    };
    if translator.undecided {
        return Ok(None);
    }
    let mut value = if key && sql_type == ArrowType::Boolean {
        if expr.is::<Column>() {
            // Its device column.
            let nodes = value.expr.nodes()[..1].to_vec();
            Value {
                expr: Expr::from_nodes(nodes, ExprId::new(0)),
                range: Some(Interval { lo: 0, hi: 1 }),
                ..value
            }
        } else {
            translator.bit(value)?
        }
    } else {
        value
    };
    let mut program = translator.program(&value.expr)?;
    // Of two answers to whether it is ever NULL, "no" is the better one.
    let nullable = expr
        .nullable(schema)
        .map_err(|e| reject("binding", e.to_string()))?;
    if program.output_nullable() && !nullable {
        value.expr = translator.never_null(value.expr, program.output_type());
        program = translator.program(&value.expr)?;
    }
    debug_assert!(value.effect || !program.has_integer_arithmetic());
    let output = match sql_type {
        _ if steps.is_some() => DataType::I32,
        ArrowType::Boolean if !key => DataType::Bool,
        ref other => device_type(other)?,
    };
    if output != program.output_type() || program.output_nullable() && !nullable {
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
    Ok(Some(TranslatedExpression {
        program,
        parameters,
        input_columns: translator.columns.keys().copied().collect(),
        bindings: translator.bindings,
        dictionaries: translator.dictionaries.into_iter().collect(),
        range: value.range,
        steps,
        periods,
        effect: value.effect,
    }))
}

/// A dictionary string column read as its I32 codes (a GROUP BY key).
pub(crate) fn translate_dictionary_column(
    index: usize,
    schema: &ArrowSchema,
    dictionary: Arc<Dictionary>,
) -> Result<TranslatedExpression, Unsupported> {
    let field = schema
        .fields()
        .get(index)
        .ok_or_else(|| reject("binding", "column index outside schema"))?;
    if !dictionary::is_string(field.data_type()) || field.data_type() != dictionary.data_type() {
        return Err(reject("unsupported_type", "not a dictionary string column"));
    }
    let name = format!("c{index}");
    let own = Schema::from_fields(
        &[Field::new(&name, DataType::I32).with_nullable(field.is_nullable())],
        &[],
    )
    .map_err(|e| reject("binding", e.to_string()))?;
    let program = prepare(&col(name), &own).map_err(|e| reject("binding", e.to_string()))?;
    Ok(TranslatedExpression {
        program,
        parameters: Parameters::new(),
        input_columns: vec![index],
        bindings: Vec::new(),
        dictionaries: vec![(index, dictionary)],
        range: None,
        steps: None,
        periods: None,
        effect: false,
    })
}

/// The device payload of a SQL input/value type. Date32 is I32 days, a
/// timestamp its I64 count of units, Decimal128 its unscaled value as I64
/// (placed only with a range proof), a Boolean column 0 or 1, and Float64 an
/// I64 of the same order, for comparisons only (`crate::arrow::order_key`).
pub(crate) fn device_type(ty: &ArrowType) -> Result<DataType, Unsupported> {
    match ty {
        ArrowType::Int32 | ArrowType::Date32 | ArrowType::Boolean => Ok(DataType::I32),
        ArrowType::Float32 => Ok(DataType::F32),
        ArrowType::Int64
        | ArrowType::Float64
        | ArrowType::Decimal128(..)
        | ArrowType::Timestamp(..) => Ok(DataType::I64),
        _ => Err(reject("unsupported_type", format!("input {ty:?}"))),
    }
}

/// One translated node: the expression, whether evaluating it may raise a
/// checked error, and its proven payload interval (integers only).
#[derive(Clone)]
struct Value {
    expr: Expr,
    effect: bool,
    range: Option<Interval>,
}

/// The lower-case text of a string literal.
fn text(expr: &Arc<dyn PhysicalExpr>) -> Option<String> {
    match expr.downcast_ref::<Literal>()?.value() {
        SqlScalar::Utf8(Some(s)) | SqlScalar::Utf8View(Some(s)) | SqlScalar::LargeUtf8(Some(s)) => {
            Some(s.to_ascii_lowercase())
        }
        _ => None,
    }
}

fn union(a: Option<Interval>, b: Option<Interval>) -> Option<Interval> {
    a.zip(b).map(|(a, b)| Interval {
        lo: a.lo.min(b.lo),
        hi: a.hi.max(b.hi),
    })
}

/// A value that is always `origin + step * index`; the index is an I64 when
/// `wide`, else an I32.
struct Steps {
    index: Value,
    wide: bool,
    origin: i128,
    step: i128,
    /// Only for a key: the values, instead of the origin and the step.
    listed: Option<Vec<i128>>,
    /// How many values there are at most, when fewer than the steps.
    periods: Option<u128>,
}

/// The values of a key that is read as the numbers of its steps.
#[derive(Clone, Debug)]
pub(crate) enum KeySteps {
    Every {
        origin: i128,
        step: i128,
    },
    /// The value of each number, for steps that are not equally long.
    Listed(Vec<i128>),
}

struct Translator<'a> {
    schema: &'a ArrowSchema,
    namespace: &'a str,
    ranges: ColumnRanges<'a>,
    columns: BTreeMap<usize, Field>,
    bindings: Vec<(String, ScalarValue)>,
    fields: Vec<Field>,
    visited: usize,
    strings: Option<StringColumns<'a>>,
    dictionaries: BTreeMap<usize, Arc<Dictionary>>,
    /// See [`translate_pass`].
    preflight: bool,
    undecided: bool,
}
impl Translator<'_> {
    fn sql_type(&self, expr: &Arc<dyn PhysicalExpr>) -> Result<ArrowType, Unsupported> {
        expr.data_type(self.schema)
            .map_err(|e| reject("binding", e.to_string()))
    }

    fn bind(&mut self, ty: DataType, value: ScalarValue, nullable: bool) -> Expr {
        param(self.bind_name(ty, value, nullable))
    }

    fn bind_name(&mut self, ty: DataType, value: ScalarValue, nullable: bool) -> String {
        let name = format!("p{}_{}", self.namespace, self.bindings.len());
        self.fields
            .push(Field::new(&name, ty).with_nullable(nullable));
        self.bindings.push((name.clone(), value));
        name
    }

    fn code_literal(&mut self, value: i32) -> Expr {
        self.bind(DataType::I32, ScalarValue::NullableI32(Some(value)), false)
    }

    /// A Boolean predicate over exactly one dictionary string column (and
    /// literals): evaluated by DataFusion on the dictionary, then read as a
    /// union of code ranges. `None` when `expr` is not such a predicate.
    fn string_predicate(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
    ) -> Result<Option<Expr>, Unsupported> {
        let Some(resolve) = self.strings else {
            return Ok(None);
        };
        let columns = dictionary::columns(expr);
        let Some(&index) = columns.first() else {
            return Ok(None);
        };
        let field = self
            .schema
            .fields()
            .get(index)
            .ok_or_else(|| reject("binding", "column index outside schema"))?
            .clone();
        if columns.len() != 1
            || !dictionary::is_string(field.data_type())
            || expr
                .data_type(self.schema)
                .map_err(|e| reject("binding", e.to_string()))?
                != ArrowType::Boolean
        {
            return Ok(None);
        }
        if !dictionary::deterministic(expr) {
            return Err(reject(
                "semantic_mismatch",
                "string predicate is not deterministic",
            ));
        }
        let name = format!("c{index}");
        let input = Field::new(&name, DataType::I32).with_nullable(field.is_nullable());
        self.columns.insert(index, input);
        let code = || col(name.clone());
        if self.preflight {
            // Over a nullable column, whether the result is NULL depends on
            // the predicate's value for NULL.
            self.undecided |= field.is_nullable();
            return Ok(Some(code().ge(self.code_literal(0))));
        }
        let dictionary = resolve(index).ok_or_else(|| {
            reject(
                "unsupported_type",
                "string column without a snapshot dictionary",
            )
        })?;
        let (ranges, null) = dictionary.evaluate(expr, index, field.name())?;
        self.dictionaries.insert(index, dictionary.clone());
        let mut terms = Vec::with_capacity(ranges.len().max(1));
        for &(start, end) in &ranges {
            terms.push(if start == end {
                code().eq_expr(self.code_literal(start))
            } else if start == 0 && end as usize + 1 == dictionary.len() {
                code().ge(self.code_literal(0))
            } else {
                code()
                    .ge(self.code_literal(start))
                    .and(code().le(self.code_literal(end)))
            });
        }
        // No matching code: FALSE for every value, NULL for NULL.
        let matches = terms
            .into_iter()
            .reduce(Expr::or)
            .unwrap_or_else(|| code().lt(self.code_literal(0)));
        Ok(Some(match (field.is_nullable(), null) {
            (true, Some(true)) => code().is_null().or(matches),
            (true, Some(false)) => (!code().is_null()).and(matches),
            _ => matches,
        }))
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
        if let Some(predicate) = self.string_predicate(expr)? {
            return Ok(Value {
                expr: predicate,
                effect: false,
                range: None,
            });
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
            let range = (self.ranges)(index);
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
            if field.data_type() == &ArrowType::Boolean {
                return Ok(Value {
                    expr: col(format!("c{index}")).ne_expr(self.code_literal(0)),
                    effect: false,
                    range: None,
                });
            }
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
                SqlScalar::Boolean(v) => {
                    // No Bool parameter: 1 != 0 is TRUE, NULL != 0 is NULL.
                    let bit = ScalarValue::NullableI32(v.map(i32::from));
                    let bit = self.bind(DataType::I32, bit, v.is_none());
                    return Ok(Value {
                        expr: bit.ne_expr(self.code_literal(0)),
                        effect: false,
                        range: None,
                    });
                }
                SqlScalar::Int64(v)
                | SqlScalar::TimestampSecond(v, _)
                | SqlScalar::TimestampMillisecond(v, _)
                | SqlScalar::TimestampMicrosecond(v, _)
                | SqlScalar::TimestampNanosecond(v, _) => (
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
                SqlScalar::Float64(v) => {
                    let key = ScalarValue::NullableI64(v.map(crate::arrow::order_key));
                    return Ok(Value {
                        expr: self.bind(DataType::I64, key, v.is_none()),
                        effect: false,
                        range: None,
                    });
                }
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
        if let Some(case) = expr.downcast_ref::<CaseExpr>() {
            return self.case(expr, case, depth);
        }
        if let Some(steps) = self.steps(expr, depth, false)? {
            return self.stepped(steps);
        }
        if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() {
            let udf = function.fun().inner();
            if let Some(binary) = super::checked::arithmetic_of(expr) {
                return self.binary(expr, &binary, depth);
            }
            if udf.is::<DatePartFunc>() {
                return self.date_part(expr, function, depth);
            }
            if udf.is::<CoalesceFunc>() {
                let ty = self.sql_type(expr)?;
                device_type(&ty)?;
                let mut values = Vec::new();
                for arg in function.args() {
                    if self.sql_type(arg)? != ty {
                        return Err(reject("semantic_mismatch", "COALESCE argument type"));
                    }
                    let value = self.visit(arg, depth + 1)?;
                    if !values.is_empty() && value.effect {
                        return Err(reject(
                            "semantic_mismatch",
                            "COALESCE may skip checked errors",
                        ));
                    }
                    values.push(value);
                }
                let mut result = values
                    .pop()
                    .ok_or_else(|| reject("binding", "empty COALESCE"))?;
                while let Some(value) = values.pop() {
                    result.range = union(value.range, result.range);
                    result.effect |= value.effect;
                    result.expr = value.expr.replace_if(Expr::is_null, result.expr);
                }
                return Ok(result);
            }
            if udf.is::<NullIfFunc>()
                && let [left, right] = function.args()
            {
                let ty = self.sql_type(expr)?;
                if self.sql_type(left)? != ty
                    || self.sql_type(right)? != ty
                    // To this function, -0 is not 0.
                    || matches!(
                        ty,
                        ArrowType::Float32 | ArrowType::Float64 | ArrowType::Boolean
                    )
                {
                    return Err(reject(
                        "semantic_mismatch",
                        "NULLIF needs exact integer equality",
                    ));
                }
                let a = self.visit(left, depth + 1)?;
                let b = self.visit(right, depth + 1)?;
                let null = self.null_value(device_type(&ty)?)?;
                return Ok(Value {
                    expr: a.expr.replace_if(|x| x.eq_expr(b.expr), null.expr),
                    effect: a.effect || b.effect,
                    range: a.range,
                });
            }
        }
        Err(reject("unsupported_operator", expr.to_string()))
    }

    fn null_value(&mut self, ty: DataType) -> Result<Value, Unsupported> {
        let null = match ty {
            DataType::I32 => ScalarValue::NullableI32(None),
            DataType::I64 => ScalarValue::NullableI64(None),
            DataType::F32 => ScalarValue::NullableF32(None),
            DataType::Bool => {
                return Err(reject("unsupported_type", "Boolean CASE without ELSE"));
            }
            // Translation never yields a storage value.
            DataType::U8 | DataType::U16 => {
                return Err(reject("unsupported_type", "storage CASE result"));
            }
        };
        Ok(Value {
            expr: self.bind(ty, null, true),
            effect: false,
            range: (ty != DataType::F32).then(|| Interval::point(0)),
        })
    }

    /// `CASE WHEN c1 THEN v1 ... ELSE e END` as nested selects (G4). The
    /// device evaluates every branch, DataFusion only the rows that reach it,
    /// so a branch (or a later condition) that can raise a row error stays on
    /// CPU. A missing ELSE is NULL.
    fn case(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        case: &CaseExpr,
        depth: usize,
    ) -> Result<Value, Unsupported> {
        let output = self.sql_type(expr)?;
        let ty = match output {
            ArrowType::Boolean => DataType::Bool,
            ref other => device_type(other)?,
        };
        let branch = |this: &mut Self, value: &Arc<dyn PhysicalExpr>| {
            if this.sql_type(value)? != output {
                return Err(reject(
                    "semantic_mismatch",
                    "CASE branch type differs from its result",
                ));
            }
            let value = this.visit(value, depth + 1)?;
            if value.effect {
                return Err(reject(
                    "semantic_mismatch",
                    "CASE branch effects differ from eager evaluation",
                ));
            }
            Ok(value)
        };
        let mut arms = Vec::with_capacity(case.when_then_expr().len());
        for (i, (when, then)) in case.when_then_expr().iter().enumerate() {
            // Simple CASE compares with SQL equality. NULL never matches NULL.
            let comparison: Arc<dyn PhysicalExpr>;
            let when = if let Some(base) = case.expr() {
                // DataFusion takes -0 for another value than 0 here.
                if self.sql_type(base)? == ArrowType::Float64 {
                    return Err(reject("semantic_mismatch", "simple CASE of a float"));
                }
                comparison = Arc::new(BinaryExpr::new(base.clone(), Operator::Eq, when.clone()));
                &comparison
            } else {
                when
            };
            if self.sql_type(when)? != ArrowType::Boolean {
                return Err(reject("semantic_mismatch", "CASE condition is not Boolean"));
            }
            let condition = self.visit(when, depth + 1)?;
            // Only the first searched condition necessarily runs on every
            // row. Simple CASE may skip WHEN expressions for a NULL base.
            if (i > 0 || case.expr().is_some()) && condition.effect {
                return Err(reject(
                    "semantic_mismatch",
                    "CASE condition effects differ from eager evaluation",
                ));
            }
            arms.push((condition, branch(self, then)?));
        }
        let otherwise = match case.else_expr() {
            Some(value) => branch(self, value)?,
            None => self.null_value(ty)?,
        };
        let effect = arms.first().is_some_and(|(c, _)| c.effect);
        let mut range = otherwise.range;
        let mut result = otherwise.expr;
        for (condition, value) in arms.into_iter().rev() {
            range = union(range, value.range);
            result = condition.expr.select(value.expr, result);
        }
        Ok(Value {
            expr: result,
            effect,
            range,
        })
    }

    /// Piecewise constant on sorted day boundaries. Share the input DAG
    /// across comparisons and balance the selects to bound expression depth.
    fn calendar_lookup(
        &mut self,
        input: Expr,
        table: &[(i128, i128)],
        subtract: bool,
    ) -> Result<Expr, Unsupported> {
        fn push(nodes: &mut Vec<ExprNode>, node: ExprNode) -> ExprId {
            let id = ExprId::new(nodes.len());
            nodes.push(node);
            id
        }
        fn tree(
            t: &mut Translator<'_>,
            nodes: &mut Vec<ExprNode>,
            input: ExprId,
            table: &[(i128, i128)],
        ) -> Result<ExprId, Unsupported> {
            let mid = table.len() / 2;
            let v = if mid == 0 { table[0].1 } else { table[mid].0 };
            let v = i32::try_from(v).map_err(|_| reject("range_unproven", "calendar bound"))?;
            let name = t.bind_name(DataType::I32, ScalarValue::NullableI32(Some(v)), false);
            let literal = push(nodes, ExprNode::Parameter(name));
            if mid == 0 {
                return Ok(literal);
            }
            let condition = push(
                nodes,
                ExprNode::Compare(Comparison::GreaterThanOrEqual, input, literal),
            );
            let before = tree(t, nodes, input, &table[..mid])?;
            let after = tree(t, nodes, input, &table[mid..])?;
            Ok(push(nodes, ExprNode::Select(condition, after, before)))
        }

        let mut nodes = input.nodes().to_vec();
        let mut root = tree(self, &mut nodes, input.root(), table)?;
        if subtract {
            // Between a date and a start of its own year or month.
            root = push(
                &mut nodes,
                ExprNode::Wrapping(Arithmetic::Sub, input.root(), root),
            );
        }
        Ok(Expr::from_nodes(nodes, root))
    }

    fn integer(&mut self, wide: bool, value: i128) -> Result<Expr, Unsupported> {
        let outside = || reject("range_unproven", "constant outside its integer type");
        Ok(if wide {
            let value = i64::try_from(value).map_err(|_| outside())?;
            self.bind(DataType::I64, ScalarValue::NullableI64(Some(value)), false)
        } else {
            self.code_literal(i32::try_from(value).map_err(|_| outside())?)
        })
    }

    /// `a + b`, an integer constant, that is known not to overflow.
    fn shifted(&mut self, a: Value, wide: bool, b: i128) -> Result<Value, Unsupported> {
        if b == 0 {
            return Ok(a);
        }
        let b64 = self.integer(wide, b)?;
        Ok(Value {
            expr: if wide {
                a.expr + b64
            } else {
                a.expr.wrapping(Arithmetic::Add, b64)
            },
            effect: a.effect,
            range: a.range.and_then(|r| r.add(Interval::point(b))),
        })
    }

    /// `a - b * by`, that is known not to overflow, in `range`.
    fn rest(
        &mut self,
        (a, b): (Value, Value),
        wide: bool,
        by: i128,
        range: Interval,
    ) -> Result<Value, Unsupported> {
        let by = self.integer(wide, by)?;
        Ok(Value {
            expr: if wide {
                a.expr - b.expr * by
            } else {
                let product = b.expr.wrapping(Arithmetic::Mul, by);
                a.expr.wrapping(Arithmetic::Sub, product)
            },
            effect: a.effect,
            range: Some(range),
        })
    }

    /// An I64 value that fits an I32, as one.
    fn low_word(&mut self, expr: Expr) -> Expr {
        if let ExprNode::Cast(narrow, _) = expr.nodes()[expr.root().index()] {
            // Its operands precede it.
            let nodes = expr.nodes()[..=narrow.index()].to_vec();
            return Expr::from_nodes(nodes, narrow);
        }
        let bias = self.code_literal(i32::MIN);
        expr.low_word_biased().wrapping(Arithmetic::Add, bias)
    }

    /// `value`, read without a sign, divided by a constant and rounded down;
    /// whether the quotient still is an I64.
    fn quotient(
        &mut self,
        value: Value,
        mut wide: bool,
        by: i128,
    ) -> Result<(Value, bool), Unsupported> {
        let Value {
            mut expr,
            effect,
            mut range,
        } = value;
        let mut left = by;
        loop {
            if wide && range.is_some_and(Interval::fits_i32) {
                expr = self.low_word(expr);
                wide = false;
            }
            if left == 1 {
                break;
            }
            // A 64-bit device divides by anything, but the words of a 64-bit
            // value only by a constant of 16 bits: by one factor after another.
            let factor = if !wide {
                (left < 1 << 31).then_some(left)
            } else if left % 2 == 0 {
                Some(1 << left.trailing_zeros().min(31))
            } else {
                (1..1 << 15)
                    .rev()
                    .map(|n| 2 * n + 1)
                    .find(|f| left % f == 0)
            };
            let factor = factor.ok_or_else(|| reject("unsupported_operator", "divisor"))?;
            expr = expr.quotient(u32::try_from(factor).expect("a factor of 31 bits"));
            left /= factor;
            range = range.map(|r| Interval {
                lo: r.lo / factor,
                hi: r.hi / factor,
            });
        }
        let value = Value {
            expr,
            effect,
            range,
        };
        Ok((value, wide))
    }

    /// `value` divided by a constant and rounded towards zero, as SQL does.
    fn truncated(
        &mut self,
        value: Value,
        wide: bool,
        by: i128,
    ) -> Result<(Value, bool), Unsupported> {
        let all = if wide {
            (i128::from(i64::MIN), i128::from(i64::MAX))
        } else {
            (i128::from(i32::MIN), i128::from(i32::MAX))
        };
        let range = value.range.unwrap_or(Interval {
            lo: all.0,
            hi: all.1,
        });
        if range.lo >= 0 {
            return self.quotient(value, wide, by);
        }
        let quotient = Interval {
            lo: range.lo / by,
            hi: range.hi / by,
        };
        let (value, wide) = if wide && range.fits_i32() {
            let expr = self.low_word(value.expr);
            (Value { expr, ..value }, false)
        } else {
            (value, wide)
        };
        let zero = self.integer(wide, 0)?;
        let negated = |zero: Expr, expr: Expr| {
            if wide {
                zero - expr
            } else {
                zero.wrapping(Arithmetic::Sub, expr)
            }
        };
        let negative = value.expr.clone().lt(zero.clone());
        // The size of the least value is right without a sign.
        let size = Value {
            expr: negative
                .clone()
                .select(negated(zero.clone(), value.expr.clone()), value.expr),
            effect: value.effect,
            range: Some(Interval {
                lo: 0,
                hi: range.hi.max(-range.lo),
            }),
        };
        let (size, still) = self.quotient(size, wide, by)?;
        let value = if still == wide {
            Value {
                expr: negative.select(negated(zero, size.expr.clone()), size.expr),
                effect: size.effect,
                range: Some(quotient),
            }
        } else {
            let zero = self.integer(false, 0)?;
            let minus = zero.wrapping(Arithmetic::Sub, size.expr.clone());
            Value {
                expr: negative.select(minus, size.expr),
                effect: size.effect,
                range: Some(quotient),
            }
        };
        Ok((value, still))
    }

    /// An integer divided by a positive constant, or what is left of it.
    fn divided(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        binary: &BinaryExpr,
        depth: usize,
    ) -> Result<Value, Unsupported> {
        let ty = self.sql_type(expr)?;
        let by = binary.right().downcast_ref::<Literal>();
        let by = by.and_then(|literal| match literal.value() {
            SqlScalar::Int32(Some(by)) => Some(i128::from(*by)),
            SqlScalar::Int64(Some(by)) => Some(i128::from(*by)),
            _ => None,
        });
        let types = [binary.left(), binary.right()];
        let by = by.filter(|by| *by > 0 && matches!(ty, ArrowType::Int32 | ArrowType::Int64));
        let (Some(by), true) = (
            by,
            types
                .iter()
                .all(|e| self.sql_type(e).is_ok_and(|t| t == ty)),
        ) else {
            return Err(reject("unsupported_operator", expr.to_string()));
        };
        let wide = ty == ArrowType::Int64;
        let mut value = self.visit(binary.left(), depth + 1)?;
        let (mut result, narrow) = if *binary.op() == Operator::Divide {
            let (value, wide) = self.truncated(value, wide, by)?;
            (value, !wide)
        } else {
            let all = by - 1;
            let left = value
                .range
                .map_or(Interval { lo: -all, hi: all }, |range| Interval {
                    lo: range.lo.clamp(-all, 0),
                    hi: range.hi.clamp(0, all),
                });
            if value.range.is_some_and(|r| r.within(-all, all)) {
                return Ok(value);
            }
            let (quotient, still) = self.truncated(value.clone(), wide, by)?;
            if wide && value.range.is_some_and(Interval::fits_i32) {
                value.expr = self.low_word(value.expr);
                (self.rest((value, quotient), false, by, left)?, true)
            } else {
                let mut quotient = quotient;
                if wide && !still {
                    quotient.expr = quotient.expr.cast(DataType::I64);
                }
                (self.rest((value, quotient), wide, by, left)?, !wide)
            }
        };
        if wide && narrow {
            result.expr = result.expr.cast(DataType::I64);
        }
        Ok(result)
    }

    /// The numbers of the steps of a timestamp, from the last multiple of
    /// `align` steps after `phase` that is not after any of its values.
    fn steps_of(
        &mut self,
        value: Value,
        (step, phase): (i128, i128),
        align: i128,
    ) -> Result<Steps, Unsupported> {
        let range = value
            .range
            .ok_or_else(|| reject("range_unproven", "steps of an unbounded time"))?;
        let whole = step * align;
        let origin = (range.lo - phase).div_euclid(whole) * whole + phase;
        if !Interval::point(range.hi - origin).fits_i64() {
            return Err(reject("range_unproven", "steps of an unbounded time"));
        }
        let value = self.shifted(value, true, -origin)?;
        let (index, wide) = self.quotient(value, true, step)?;
        Ok(Steps {
            index,
            wide,
            origin,
            step,
            listed: None,
            periods: None,
        })
    }

    /// The I64 value of `steps`.
    fn stepped(&mut self, steps: Steps) -> Result<Value, Unsupported> {
        let mut value = steps.index;
        if !steps.wide {
            value.expr = value.expr.cast(DataType::I64);
        }
        let value = self.scale(value, steps.step)?;
        self.shifted(value, true, steps.origin)
    }

    /// A time rounded down to a multiple of something, as its steps.
    fn steps(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        depth: usize,
        key: bool,
    ) -> Result<Option<Steps>, Unsupported> {
        let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() else {
            return Ok(None);
        };
        let (udf, args) = (function.fun().inner(), function.args());
        let unsupported = || reject("unsupported_operator", expr.to_string());
        if udf.is::<DateTruncFunc>()
            && let [part, time] = args
        {
            let part = text(part).ok_or_else(unsupported)?;
            let ty = self.sql_type(time)?;
            let unit = clock(&ty).ok_or_else(unsupported)?;
            return self.date_trunc(&part, time, unit, depth, key).map(Some);
        }
        if udf.is::<DateBinFunc>()
            && let [stride, time, origin @ ..] = args
        {
            let ty = self.sql_type(time)?;
            let unit = clock(&ty).ok_or_else(unsupported)?;
            let literal =
                |e: &Arc<dyn PhysicalExpr>| Some(e.downcast_ref::<Literal>()?.value().clone());
            let stride = match literal(stride) {
                Some(SqlScalar::IntervalMonthDayNano(Some(v))) if v.months == 0 => {
                    i128::from(v.days) * DAY + i128::from(v.nanoseconds)
                }
                Some(SqlScalar::IntervalDayTime(Some(v))) => {
                    i128::from(v.days) * DAY
                        + i128::from(v.milliseconds) * nanos(TimeUnit::Millisecond)
                }
                _ => return Err(unsupported()),
            };
            let origin = match origin {
                [] => 0,
                [origin] => match literal(origin) {
                    Some(SqlScalar::TimestampNanosecond(Some(v), _)) => i128::from(v),
                    _ => return Err(unsupported()),
                },
                _ => return Err(unsupported()),
            };
            if stride <= 0 || stride % unit != 0 || origin % unit != 0 {
                return Err(unsupported());
            }
            let value = self.visit(time, depth + 1)?;
            // DataFusion counts nanoseconds, and a time that it cannot count
            // is NULL.
            let counted = value.range.is_some_and(|r| {
                let lo = r.lo * unit - origin.max(0) - stride;
                Interval {
                    lo,
                    hi: r.hi * unit - origin.min(0),
                }
                .fits_i64()
            });
            if !counted {
                return Err(reject("range_unproven", "date_bin outside its range"));
            }
            let mut steps = self.steps_of(value, (stride / unit, origin / unit), 1)?;
            // SQL says that every date_bin may be NULL.
            let ty = if steps.wide {
                DataType::I64
            } else {
                DataType::I32
            };
            let null = self.null_value(ty)?.expr;
            let index = steps.index.expr;
            steps.index.expr = index.clone().is_null().select(null, index);
            return Ok(Some(steps));
        }
        Ok(None)
    }

    fn date_trunc(
        &mut self,
        part: &str,
        time: &Arc<dyn PhysicalExpr>,
        unit: i128,
        depth: usize,
        key: bool,
    ) -> Result<Steps, Unsupported> {
        let fine = match part {
            "microsecond" => 1_000,
            "millisecond" => 1_000_000,
            "second" => SECOND,
            "minute" => 60 * SECOND,
            "hour" => 3_600 * SECOND,
            _ => 0,
        };
        // DataFusion counts nanoseconds.
        let counted = |range: Interval, unit: i128| {
            let (lo, hi) = (range.lo * unit, range.hi * unit);
            Interval {
                lo: lo - 366 * DAY,
                hi,
            }
            .fits_i64()
        };
        let outside = || reject("range_unproven", "date_trunc outside its range");
        if fine != 0 {
            let value = self.visit(time, depth + 1)?;
            if !value.range.is_some_and(|r| counted(r, unit)) {
                return Err(outside());
            }
            return self.steps_of(value, ((fine / unit).max(1), 0), 1);
        }
        let days = self.days(time, depth)?;
        let range = days
            .range
            .filter(|r| counted(*r, DAY))
            .ok_or_else(outside)?;
        // The first day of the period of each day, by its number of days or
        // weeks since the first of them.
        let mut periods = None;
        let (index, origin, step) = match part {
            "day" => (days, range.lo, 1),
            "week" => {
                // 1970-01-05 was a Monday.
                let monday = (range.lo - 4).div_euclid(7) * 7 + 4;
                (days, monday, 7)
            }
            "month" | "quarter" | "year" => {
                let (start, listed, count) = self.period(days, part, key)?;
                periods = u128::try_from(count).ok();
                if let Some(firsts) = listed {
                    let day = DAY / unit;
                    return Ok(Steps {
                        index: start,
                        wide: false,
                        origin: 0,
                        step: 1,
                        listed: Some(firsts.into_iter().map(|first| first * day).collect()),
                        periods: None,
                    });
                }
                let first = start.range.expect("the range of its table").lo;
                (start, first, 1)
            }
            _ => {
                return Err(reject(
                    "unsupported_operator",
                    format!("date_trunc({part})"),
                ));
            }
        };
        let index = self.shifted(index, false, -origin)?;
        let (index, wide) = self.quotient(index, false, step)?;
        let day = DAY / unit;
        Ok(Steps {
            index,
            wide,
            origin: origin * day,
            step: step * day,
            listed: None,
            periods,
        })
    }

    /// The first day of the month, quarter or year of a day. If it is
    /// `numbered` and there are few, its number, and the first days: the
    /// groups of 12 numbers fit where those of 365 days do not. Last, how many
    /// periods there are.
    fn period(
        &mut self,
        days: Value,
        part: &str,
        numbered: bool,
    ) -> Result<(Value, Option<Vec<i128>>, i128), Unsupported> {
        let range = days.range.expect("a proven range");
        let months = match part {
            "month" => 1,
            "quarter" => 3,
            _ => 12,
        };
        let number = |day| {
            let (year, month) = civil_month(day);
            (year * 12 + month - 1).div_euclid(months)
        };
        let first = |number: i128| {
            let month = number * months;
            month_first(month.div_euclid(12), month.rem_euclid(12) + 1)
        };
        let (from, to) = (number(range.lo), number(range.hi));
        let starts = Interval {
            lo: first(from),
            hi: first(to),
        };
        let few = to - from < MAX_PERIODS;
        let numbered = numbered && few;
        let expr = if few {
            let value = |n| if numbered { n - from } else { first(n) };
            let table: Vec<_> = (from..=to).map(|n| (first(n), value(n))).collect();
            let start = self.calendar_lookup(days.expr.clone(), &table, false)?;
            self.known(days.expr, start, DataType::I32)?
        } else if part == "month" {
            let day = self.calendar(days.clone(), "day")?;
            let day = self.shifted(day, false, -1)?;
            days.expr.wrapping(Arithmetic::Sub, day.expr)
        } else {
            return Err(reject(
                "range_unproven",
                format!("{part}s of {MAX_PERIODS} years"),
            ));
        };
        let numbers = Interval {
            lo: 0,
            hi: to - from,
        };
        let value = Value {
            expr,
            effect: days.effect,
            range: Some(if numbered { numbers } else { starts }),
        };
        let listed = numbered.then(|| (from..=to).map(first).collect());
        Ok((value, listed, to - from + 1))
    }

    fn program(&self, value: &Expr) -> Result<KernelProgram, Unsupported> {
        let columns: Vec<_> = self.columns.values().cloned().collect();
        let schema = Schema::from_fields(&columns, &self.fields)
            .map_err(|e| reject("binding", e.to_string()))?;
        prepare(value, &schema).map_err(|e| reject("expression_limit", e.to_string()))
    }

    /// `value`, which no row makes NULL, in a form that shows it.
    fn never_null(&mut self, value: Expr, ty: DataType) -> Expr {
        let zero = self.code_literal(0);
        match ty {
            DataType::Bool => {
                let one = self.code_literal(1);
                value.select(one, zero.clone()).ne_expr(zero)
            }
            DataType::I32 => value.replace_if(Expr::is_null, zero),
            _ => value.replace_if(Expr::is_null, zero.cast(ty)),
        }
    }

    /// `value`, NULL where `input` is.
    fn known(&mut self, input: Expr, value: Expr, ty: DataType) -> Result<Expr, Unsupported> {
        if !self.program(&input)?.output_nullable() {
            return Ok(value);
        }
        let null = self.null_value(ty)?.expr;
        Ok(input.is_null().select(null, value))
    }

    /// 1 for TRUE, 0 for FALSE.
    fn bit(&mut self, value: Value) -> Result<Value, Unsupported> {
        let (one, zero) = (self.code_literal(1), self.code_literal(0));
        let bit = value.expr.clone().select(one, zero);
        Ok(Value {
            expr: self.known(value.expr, bit, DataType::I32)?,
            effect: value.effect,
            range: Some(Interval { lo: 0, hi: 1 }),
        })
    }

    /// The days since 1970 of a date or of a timestamp.
    fn days(&mut self, date: &Arc<dyn PhysicalExpr>, depth: usize) -> Result<Value, Unsupported> {
        let ty = self.sql_type(date)?;
        if ty == ArrowType::Date32 {
            return self.visit(date, depth + 1);
        }
        let unsupported = || reject("unsupported_type", format!("days of {ty}"));
        let day = DAY / clock(&ty).ok_or_else(unsupported)?;
        // A date that a function reads as a timestamp.
        if let Some(cast) = date.downcast_ref::<CastExpr>()
            && self.sql_type(cast.expr())? == ArrowType::Date32
        {
            let days = self.visit(cast.expr(), depth + 1)?;
            let fits = |r: Interval| r.mul(Interval::point(day)).is_some_and(Interval::fits_i64);
            if days.range.is_some_and(fits) {
                return Ok(days);
            }
        }
        let time = self.visit(date, depth + 1)?;
        let steps = self.steps_of(time, (day, 0), 1)?;
        if steps.wide {
            return Err(reject("range_unproven", "days outside I32"));
        }
        self.shifted(steps.index, false, steps.origin / day)
    }

    fn date_part(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        function: &ScalarFunctionExpr,
        depth: usize,
    ) -> Result<Value, Unsupported> {
        let unsupported = || reject("unsupported_operator", expr.to_string());
        let [part, date] = function.args() else {
            return Err(unsupported());
        };
        let part = text(part).ok_or_else(unsupported)?;
        // DataFusion takes off one pair of quotes, and rejects a part with more.
        let quote = |c| c == '\'' || c == '"';
        let inner = part.strip_prefix(quote);
        let inner = inner.and_then(|part| part.strip_suffix(quote));
        let part = inner.unwrap_or(&part);
        if self.sql_type(expr)? != ArrowType::Int32 {
            return Err(unsupported());
        }
        let ty = self.sql_type(date)?;
        // How many of them the next larger part has.
        let clock_part = match part {
            "hour" => Some((3_600 * SECOND, 24)),
            "minute" => Some((60 * SECOND, 60)),
            "second" => Some((SECOND, 60)),
            _ => None,
        };
        if let (Some((step, count)), Some(unit)) = (clock_part, clock(&ty)) {
            let value = self.visit(date, depth + 1)?;
            for time in value.range.iter().flat_map(|r| [r.lo, r.hi]) {
                self.in_calendar((time * unit).div_euclid(DAY))?;
            }
            let steps = self.steps_of(value, (step / unit, 0), count)?;
            return self.remainder(steps.index, steps.wide, count);
        }
        if !(ty == ArrowType::Date32 || clock(&ty).is_some()) || clock_part.is_some() {
            return Err(unsupported());
        }
        let days = self.days(date, depth)?;
        let range = days.range.ok_or_else(|| {
            reject(
                "range_unproven",
                format!("date_part({part}) of an unbounded date"),
            )
        })?;
        for day in [range.lo, range.hi] {
            self.in_calendar(day)?;
        }
        // 1970-01-01 was a Thursday.
        let weekday = match part {
            "dow" => Some((4, 0)),
            "isodow" => Some((3, 1)),
            _ => None,
        };
        if let Some((thursday, first)) = weekday {
            let start = (range.lo + thursday).div_euclid(7) * 7 - thursday;
            let days = self.shifted(days, false, -start)?;
            let day = self.remainder(days, false, 7)?;
            return self.shifted(day, false, first);
        }
        if !matches!(part, "year" | "month" | "quarter" | "day" | "doy") {
            return Err(unsupported());
        }
        self.calendar(days, part)
    }

    /// Arrow returns NULL outside its representable calendar, even though the
    /// Date32 payload itself can cover a much wider interval.
    fn in_calendar(&self, day: i128) -> Result<(), Unsupported> {
        let day = i32::try_from(day).ok().and_then(date32_to_datetime);
        day.map(|_| ())
            .ok_or_else(|| reject("range_unproven", "Date32 outside Arrow calendar"))
    }

    /// An I32 that is not negative modulo `by`.
    fn remainder(&mut self, value: Value, wide: bool, by: i128) -> Result<Value, Unsupported> {
        let hi = value.range.map_or(i128::MAX, |r| r.hi);
        if wide {
            return Err(reject("range_unproven", "a time outside I32"));
        }
        if hi < by {
            return Ok(value);
        }
        let (quotient, _) = self.quotient(value.clone(), false, by)?;
        self.rest((value, quotient), false, by, Interval { lo: 0, hi: by - 1 })
    }

    /// Calendar parts of a day without integer division on the device.
    fn calendar(&mut self, value: Value, part: &str) -> Result<Value, Unsupported> {
        let range = value.range.expect("a proven range");
        let (first, last) = (civil_year(range.lo), civil_year(range.hi));
        if last - first > MAX_YEARS {
            return Err(reject(
                "range_unproven",
                format!("date_part({part}) over more than {MAX_YEARS} years"),
            ));
        }
        let mut table = Vec::new();
        for year in first..=last {
            let jan = january_first(year);
            table.push(match part {
                "year" => (jan, year),
                "doy" => (jan, jan - 1),
                _ => (jan, jan),
            });
            // Map every date onto a zero-based leap-year calendar. In a
            // common year, skip slot 59 (Feb 29) from March 1 onwards.
            if !matches!(part, "year" | "doy") && january_first(year + 1) - jan == 365 {
                table.push((jan + 59, jan - 1));
            }
        }
        let mut result = self.calendar_lookup(value.expr.clone(), &table, part != "year")?;
        let range = match part {
            "year" => Interval {
                lo: first,
                hi: last,
            },
            "doy" => Interval { lo: 1, hi: 366 },
            _ => {
                // The first subtraction is in 0..=365. For DAY subtract
                // month_start - 1 so even January 1 returns a one-based day.
                let starts = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335];
                table.clear();
                for (i, start) in starts.into_iter().enumerate() {
                    let i = i as i128;
                    let output = match part {
                        "quarter" if i % 3 != 0 => continue,
                        "quarter" => i / 3 + 1,
                        "day" => start - 1,
                        _ => i + 1,
                    };
                    table.push((start, output));
                }
                result = self.calendar_lookup(result, &table, part == "day")?;
                Interval {
                    lo: 1,
                    hi: if part == "day" {
                        31
                    } else {
                        table.len() as i128
                    },
                }
            }
        };
        Ok(Value {
            expr: self.known(value.expr, result, DataType::I32)?,
            effect: value.effect,
            range: Some(range),
        })
    }

    /// Whether both are the same value, or both NULL. Never NULL itself.
    fn not_distinct(&mut self, binary: &BinaryExpr, depth: usize) -> Result<Expr, Unsupported> {
        let (left, right) = (binary.left(), binary.right());
        let ty = self.sql_type(left)?;
        let refused = || reject("semantic_mismatch", format!("IS DISTINCT FROM of {ty}"));
        if self.sql_type(right)? != ty {
            return Err(refused());
        }
        let (mut a, mut b) = (self.visit(left, depth + 1)?, self.visit(right, depth + 1)?);
        match ty {
            ArrowType::Int32
            | ArrowType::Date32
            | ArrowType::Int64
            | ArrowType::Float64
            | ArrowType::Timestamp(..)
            | ArrowType::Decimal128(..) => {}
            ArrowType::Boolean => (a, b) = (self.bit(a)?, self.bit(b)?),
            _ => return Err(refused()),
        }
        if a.effect || b.effect {
            return Err(refused());
        }
        let (no_a, no_b) = (a.expr.clone().is_null(), b.expr.clone().is_null());
        let both = (!no_a.clone()).and(!no_b.clone());
        Ok(no_a.and(no_b).or(both.and(a.expr.eq_expr(b.expr))))
    }

    /// `CAST(x AS DOUBLE) < 1.5`, which SQL makes of an integer `x`, as
    /// `x <= 1`. None for other comparisons.
    fn integer_with_float(
        &mut self,
        binary: &BinaryExpr,
        depth: usize,
    ) -> Result<Option<Value>, Unsupported> {
        let mut op = *binary.op();
        let (mut left, mut right) = (binary.left(), binary.right());
        if left.is::<Literal>() {
            (left, right) = (right, left);
            op = op.swap().expect("a comparison");
        }
        let (Some(cast), Some(literal)) = (
            left.downcast_ref::<CastExpr>(),
            right.downcast_ref::<Literal>(),
        ) else {
            return Ok(None);
        };
        let from = self.sql_type(cast.expr())?;
        let &SqlScalar::Float64(Some(limit)) = literal.value() else {
            return Ok(None);
        };
        let wide = match (&from, self.sql_type(left)?) {
            (ArrowType::Int32, ArrowType::Float64) => false,
            (ArrowType::Int64, ArrowType::Float64) => true,
            _ => return Ok(None),
        };
        // The integers that a Float64 has exactly.
        const EXACT: i128 = 1 << 53;
        let refused = || reject("semantic_mismatch", "an integer compared with this float");
        if !limit.is_finite() || limit.abs() >= EXACT as f64 {
            return Err(refused());
        }
        let value = self.visit(cast.expr(), depth + 1)?;
        if wide && !value.range.is_some_and(|r| r.within(-EXACT, EXACT)) {
            return Err(refused());
        }
        let limit = match op {
            Operator::Lt | Operator::GtEq => limit.ceil(),
            Operator::Gt | Operator::LtEq => limit.floor(),
            _ if limit.fract() == 0.0 => limit,
            _ => return Err(refused()),
        } as i64;
        let limit = match wide {
            true => self.bind(DataType::I64, ScalarValue::NullableI64(Some(limit)), false),
            false => match i32::try_from(limit) {
                Ok(limit) => self.code_literal(limit),
                Err(_) => return Err(refused()),
            },
        };
        let expr = match op {
            Operator::Eq => value.expr.eq_expr(limit),
            Operator::NotEq => value.expr.ne_expr(limit),
            Operator::Lt => value.expr.lt(limit),
            Operator::LtEq => value.expr.le(limit),
            Operator::Gt => value.expr.gt(limit),
            _ => value.expr.ge(limit),
        };
        Ok(Some(Value {
            expr,
            effect: value.effect,
            range: None,
        }))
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
                if let Some(compared) = self.integer_with_float(binary, depth)? {
                    return Ok(compared);
                }
                // Same-type integer payloads (equal decimal scales) order like
                // their SQL values, as do the keys of Float64. Float32 total
                // order/NaN and Bool comparisons differ from the device's IEEE
                // comparisons.
                if left_type != right_type
                    || !matches!(
                        left_type,
                        ArrowType::Int32
                            | ArrowType::Date32
                            | ArrowType::Int64
                            | ArrowType::Float64
                            | ArrowType::Timestamp(..)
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
            Operator::IsDistinctFrom | Operator::IsNotDistinctFrom => {
                let same = self.not_distinct(binary, depth)?;
                Ok(Value {
                    expr: match op {
                        Operator::IsNotDistinctFrom => same,
                        _ => !same,
                    },
                    effect: false,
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
                let arithmetic = match op {
                    Operator::Plus => Arithmetic::Add,
                    Operator::Minus => Arithmetic::Sub,
                    _ => Arithmetic::Mul,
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
                        // Proven: nothing overflows, so the device need not
                        // check. Unproven checked SQL keeps its error as a
                        // device row error.
                        let proven = range.is_some_and(Interval::fits_i32);
                        if !proven && !checked {
                            return Err(reject(
                                "semantic_mismatch",
                                "wrapping I32 is not checked I32",
                            ));
                        }
                        let expr = if proven {
                            left.expr.wrapping(arithmetic, right.expr)
                        } else {
                            apply(left.expr, right.expr)
                        };
                        Ok(Value {
                            expr,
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
            Operator::Divide | Operator::Modulo => self.divided(expr, binary, depth),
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
            (ArrowType::Timestamp(..), ArrowType::Date32) if clock(&from).is_some() => {
                self.days(cast.expr(), depth)
            }
            // Between the units of one zone, exactly.
            (ArrowType::Date32, ArrowType::Timestamp(_, None))
            | (ArrowType::Timestamp(..), ArrowType::Timestamp(..))
                if same_zone(&from, &to) =>
            {
                let length = |ty: &ArrowType| match ty {
                    ArrowType::Timestamp(unit, _) => nanos(*unit),
                    _ => DAY,
                };
                let (from, to) = (length(&from), length(&to));
                let mut value = self.visit(cast.expr(), depth + 1)?;
                if from == DAY {
                    value.expr = value.expr.cast(DataType::I64);
                }
                if from >= to {
                    return self.scale(value, from / to);
                }
                let (mut value, wide) = self.truncated(value, true, to / from)?;
                if !wide {
                    value.expr = value.expr.cast(DataType::I64);
                }
                Ok(value)
            }
            _ => Err(reject(
                "unsupported_cast",
                "only identity, Int32->Int64, exact decimal widening and time casts",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{civil_year, january_first};
    use arrow_array::{Date32Array, Int32Array};

    /// Year boundaries match Arrow's `date_part(YEAR)` (proleptic Gregorian),
    /// including leap centuries and days before 1970.
    #[test]
    fn years_match_arrow() {
        let days: Vec<i32> = (-800_000..800_000).step_by(7).chain(-2..3).collect();
        let dates = Date32Array::from(days.clone());
        let years = ::datafusion::arrow::compute::kernels::temporal::date_part(
            &dates,
            ::datafusion::arrow::compute::kernels::temporal::DatePart::Year,
        )
        .unwrap();
        let years = years.as_any().downcast_ref::<Int32Array>().unwrap();
        for (i, &day) in days.iter().enumerate() {
            let year = civil_year(i128::from(day));
            assert_eq!(year, i128::from(years.value(i)), "day {day}");
            assert!(january_first(year) <= i128::from(day), "day {day}");
            assert!(i128::from(day) < january_first(year + 1), "day {day}");
        }
        assert_eq!(january_first(1970), 0);
        assert_eq!(january_first(2000), 10_957);
        assert_eq!(january_first(1969), -365);
    }
}
