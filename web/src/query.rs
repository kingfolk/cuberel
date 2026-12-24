//! A query, and the values that JavaScript gives for its parameters.
use datafusion::{
    common::{ParamValues, Result as DataFusionResult, ScalarValue},
    dataframe::DataFrame,
    execution::context::SQLOptions,
    prelude::SessionContext,
};
use js_sys::{Array, Date, Object, Uint8Array};
use std::collections::HashMap;
use wasm_bindgen::{JsCast, JsValue};

/// Up to here, a number of JavaScript is the integer that it seems to be.
const EXACT: f64 = 9_007_199_254_740_991.0;

#[derive(Clone)]
pub(crate) struct Query {
    pub(crate) sql: String,
    values: Option<ParamValues>,
}

impl From<String> for Query {
    fn from(sql: String) -> Self {
        Self { sql, values: None }
    }
}

impl Query {
    /// `parameters` is an array for `$1` and `$2`, an object for `$name` and
    /// `$other`, or undefined.
    pub(crate) fn new(sql: String, parameters: &JsValue) -> Result<Self, String> {
        if parameters.is_undefined() {
            return Ok(sql.into());
        }
        let values = if let Some(list) = parameters.dyn_ref::<Array>() {
            let values = (1..).zip(list.iter());
            let values = values.map(|(at, value)| scalar(&format!("${at}"), &value));
            values.collect::<Result<Vec<_>, _>>()?.into()
        } else if let Some(object) = parameters.dyn_ref::<Object>() {
            let mut values = HashMap::new();
            for entry in Object::entries(object).iter() {
                let entry = entry.unchecked_into::<Array>();
                let name = entry.get(0).as_string().expect("a key");
                let value = scalar(&format!("${name}"), &entry.get(1))?;
                values.insert(name, value);
            }
            values.into()
        } else {
            return Err("parameters must be an array or an object".into());
        };
        Ok(Self {
            sql,
            values: Some(values),
        })
    }

    /// Its rows, which are not computed yet.
    pub(crate) async fn read(
        &self,
        session: &SessionContext,
        options: SQLOptions,
    ) -> DataFusionResult<DataFrame> {
        let rows = session.sql_with_options(&self.sql, options).await?;
        match &self.values {
            Some(values) => rows.with_param_values(values.clone()),
            None => Ok(rows),
        }
    }
}

/// The value of the parameter `name`.
fn scalar(name: &str, value: &JsValue) -> Result<ScalarValue, String> {
    if value.is_null() {
        return Ok(ScalarValue::Null);
    }
    if let Some(value) = value.as_bool() {
        return Ok(value.into());
    }
    if let Some(value) = value.as_f64() {
        // -0 is a number that no integer is.
        let integer = value.fract() == 0.0 && value.abs() <= EXACT;
        return Ok(
            match integer && !(value == 0.0 && value.is_sign_negative()) {
                true => (value as i64).into(),
                false => value.into(),
            },
        );
    }
    if let Some(value) = value.as_string() {
        return Ok(value.into());
    }
    if value.is_bigint() {
        let signed = i64::try_from(value.clone()).map(ScalarValue::from);
        return signed
            .or_else(|value| u64::try_from(value).map(ScalarValue::from))
            .map_err(|_| format!("the parameter {name} does not fit into 64 bits"));
    }
    if let Some(date) = value.dyn_ref::<Date>() {
        let time = date.get_time();
        if time.is_nan() {
            return Err(format!("the parameter {name} is an invalid Date"));
        }
        // An instant, and no time of some place.
        let zone = Some("UTC".into());
        return Ok(ScalarValue::TimestampMillisecond(Some(time as i64), zone));
    }
    if let Some(bytes) = value.dyn_ref::<Uint8Array>() {
        return Ok(ScalarValue::Binary(Some(bytes.to_vec())));
    }
    let class = match value.dyn_ref::<Object>() {
        Some(object) => String::from(object.constructor().name()),
        None => "undefined".into(),
    };
    Err(format!("the parameter {name} cannot be {class}"))
}
