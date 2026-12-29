use crate::{BudgetError, ExecutionError, datafusion::SharedResourceError};
use ::datafusion::{common::DataFusionError, parquet::errors::ParquetError};
use arrow_schema::ArrowError;
use std::{error::Error as StdError, fmt, io};

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Who can do something about an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The statement, the data or the settings are at fault.
    User,
    /// Out of memory, disk or time. A larger limit may help.
    Resource,
    /// [`super::Connection::interrupt`] stopped the statement.
    Interrupted,
    /// A bug. [`Error::report`] has what a bug report needs.
    Internal,
}

/// Why a statement failed.
#[derive(Debug)]
pub struct Error {
    kind: ErrorKind,
    message: String,
    report: Option<String>,
    source: Option<Box<DataFusionError>>,
}

impl Error {
    fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            report: None,
            source: None,
        }
    }

    pub(super) fn user(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::User, message)
    }

    pub(super) fn internal(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Internal, message)
    }

    pub(super) fn interrupted() -> Self {
        Self::new(ErrorKind::Interrupted, "the query was interrupted")
    }

    /// With what reproduces it, if it is an internal error.
    pub(super) fn reported(mut self, settings: &str, sql: &str, plan: Option<String>) -> Self {
        if self.kind == ErrorKind::Internal && self.report.is_none() {
            let plan = plan.map_or(String::new(), |plan| format!("\nPlan:\n{plan}"));
            self.report = Some(format!(
                "Error: {}\nSettings: {settings}\nStatement:\n{sql}\n{plan}",
                self.message
            ));
        }
        self
    }

    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// What went wrong, without its kind.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// For an internal error: the settings, the statement and its plan. The
    /// statement and the plan may contain values from the data.
    pub fn report(&self) -> Option<&str> {
        self.report.as_deref()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            ErrorKind::User | ErrorKind::Interrupted => f.write_str(&self.message),
            ErrorKind::Resource => write!(f, "out of resources: {}", self.message),
            ErrorKind::Internal => write!(
                f,
                "internal error, this is a bug in Cuberel: {}",
                self.message
            ),
        }
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source.as_ref().map(|e| e as &(dyn StdError + 'static))
    }
}

impl From<DataFusionError> for Error {
    fn from(error: DataFusionError) -> Self {
        Self {
            kind: kind(&error),
            message: error.strip_backtrace(),
            report: None,
            source: Some(Box::new(error)),
        }
    }
}

/// The worst of several errors decides.
fn worst(kinds: impl Iterator<Item = ErrorKind>) -> ErrorKind {
    kinds
        .max_by_key(|k| *k as u8)
        .unwrap_or(ErrorKind::Internal)
}

fn kind(error: &DataFusionError) -> ErrorKind {
    use DataFusionError as E;
    match error {
        E::SQL(..)
        | E::Plan(_)
        | E::Configuration(_)
        | E::SchemaError(..)
        | E::NotImplemented(_)
        | E::ObjectStore(_) => ErrorKind::User,
        // The adapter's own errors, which a statement should not cause.
        // Of an operator on the device.
        E::Execution(message)
            if message.starts_with("Cuberel: checked I32 arithmetic overflow") =>
        {
            ErrorKind::User
        }
        E::Execution(message) if message.starts_with("Cuberel: ") => ErrorKind::Internal,
        E::Execution(_) => ErrorKind::User,
        E::ResourcesExhausted(_) => ErrorKind::Resource,
        E::IoError(e) => io(e),
        E::ArrowError(e, _) => arrow(e),
        E::ParquetError(e) => parquet(e),
        E::External(e) => other(e.as_ref()),
        // A rule made a plan that does not hold together.
        E::Context(context, _) if context.starts_with("SanityCheckPlan") => ErrorKind::Internal,
        E::Context(_, e) | E::Diagnostic(_, e) => kind(e),
        E::Shared(e) => kind(e),
        E::Collection(errors) => worst(errors.iter().map(kind)),
        _ => ErrorKind::Internal,
    }
}

fn io(error: &io::Error) -> ErrorKind {
    match error.kind() {
        io::ErrorKind::StorageFull
        | io::ErrorKind::QuotaExceeded
        | io::ErrorKind::OutOfMemory
        | io::ErrorKind::TimedOut => ErrorKind::Resource,
        _ => match error.get_ref() {
            Some(inner) => other(inner),
            None => ErrorKind::User,
        },
    }
}

fn arrow(error: &ArrowError) -> ErrorKind {
    use ArrowError as E;
    match error {
        E::NotYetImplemented(_)
        | E::CastError(_)
        | E::ParseError(_)
        | E::ComputeError(_)
        | E::DivideByZero
        | E::ArithmeticOverflow(_)
        | E::CsvError(_)
        | E::JsonError(_)
        | E::AvroError(_)
        | E::IpcError(_)
        | E::ParquetError(_) => ErrorKind::User,
        // What an INSERT into a NOT NULL column says.
        E::InvalidArgumentError(message)
            if message.contains("declared as non-nullable but contains null values") =>
        {
            ErrorKind::User
        }
        E::MemoryError(_) => ErrorKind::Resource,
        E::IoError(_, e) => io(e),
        E::ExternalError(e) => other(e.as_ref()),
        _ => ErrorKind::Internal,
    }
}

fn parquet(error: &ParquetError) -> ErrorKind {
    match error {
        ParquetError::External(e) => other(e.as_ref()),
        // A damaged file.
        _ => ErrorKind::User,
    }
}

fn other(error: &(dyn StdError + 'static)) -> ErrorKind {
    if let Some(e) = error.downcast_ref::<DataFusionError>() {
        kind(e)
    } else if let Some(e) = error.downcast_ref::<ArrowError>() {
        arrow(e)
    } else if let Some(e) = error.downcast_ref::<ParquetError>() {
        parquet(e)
    } else if let Some(e) = error.downcast_ref::<io::Error>() {
        io(e)
    } else if error.is::<crate::datafusion::TimeLimit>() || error.is::<BudgetError>() {
        ErrorKind::Resource
    } else if let Some(e) = error.downcast_ref::<SharedResourceError>() {
        match e {
            SharedResourceError::Exhausted { .. } => ErrorKind::Resource,
            _ => ErrorKind::Internal,
        }
    } else if let Some(e) = error.downcast_ref::<ExecutionError>() {
        match e {
            ExecutionError::Budget(_) => ErrorKind::Resource,
            ExecutionError::IntegerOverflow { .. } => ErrorKind::User,
            _ => ErrorKind::Internal,
        }
    } else {
        // Readers of files and stores have types of their own.
        ErrorKind::User
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn kinds() {
        let of = |e: DataFusionError| Error::from(e).kind();
        let full = || DataFusionError::ResourcesExhausted("pool".into());
        assert_eq!(of(DataFusionError::Plan("x".into())), ErrorKind::User);
        assert_eq!(of(full()), ErrorKind::Resource);
        assert_eq!(
            of(DataFusionError::Shared(Arc::new(
                full().context("building")
            ))),
            ErrorKind::Resource
        );
        let nested = ArrowError::ExternalError(Box::new(full()));
        assert_eq!(
            of(DataFusionError::ArrowError(Box::new(nested), None)),
            ErrorKind::Resource
        );
        assert_eq!(
            of(DataFusionError::Plan("order".into()).context("SanityCheckPlan: the plan of")),
            ErrorKind::Internal
        );
        assert_eq!(
            of(DataFusionError::Execution("Cuberel: no slot".into())),
            ErrorKind::Internal
        );
        let disk = io::Error::from(io::ErrorKind::StorageFull);
        assert_eq!(of(DataFusionError::IoError(disk)), ErrorKind::Resource);
        let mixed = vec![DataFusionError::Plan("x".into()), full()];
        assert_eq!(of(DataFusionError::Collection(mixed)), ErrorKind::Resource);
    }

    #[test]
    fn only_internal_errors_have_a_report() {
        let error = Error::user("no table t").reported("here", "SELECT 1", None);
        assert_eq!(error.report(), None);
        assert_eq!(error.to_string(), "no table t");
        let error = Error::internal("panic: x").reported("here", "SELECT 1", Some("Scan".into()));
        assert_eq!(
            error.report().unwrap(),
            "Error: panic: x\nSettings: here\nStatement:\nSELECT 1\n\nPlan:\nScan"
        );
    }
}
