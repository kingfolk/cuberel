//! An embedded analytical SQL database. [`connect`] opens one; [`db`] has the
//! rest of it.
//!
//! Below it, Cuberel compiles runtime query expressions into portable CubeCL
//! kernels. Build expressions with [`col`] and [`param`], bind them with [`prepare`], and
//! execute them on a selected CubeCL client with [`Executor::execute`].
//! Expressions lower directly to IR at runtime, without generating Rust source.
//! Supports nullable `f32` and checked `i32` arithmetic and nullable boolean predicates; use
//! [`Executor::execute_nullable`] for value/validity projection output and
//! [`Executor::execute_predicate`] for three-valued Bool projections, or
//! [`Executor::execute_mask`] for dense WHERE flags, or [`Executor::select`]
//! for stable device selection indices and a device-side count.
//! [`Executor::upload`] creates an immutable [`DeviceBatch`] for repeated
//! [`Executor::execute_resident`] / [`Executor::select_resident`] calls;
//! [`DeviceResult::complete`] and materialize expose explicit blocking boundaries.
//! [`Executor::filter_selected`] refines a selection in original row coordinates;
//! [`Executor::project_selected`] computes only its active rows and returns a
//! [`DeviceProjection`] for compact host or Arrow export.
//! [`Executor::aggregate_resident`] and [`Executor::aggregate_selected`] return
//! pending single-batch COUNT/MIN/MAX/SUM scalars through [`DeviceAggregates`].
//!
//! [`Executor::execute_pipeline`] combines resident filters, projections and
//! aggregates with an inspectable [`StageGraph`], safe aggregate fusion and one
//! explicit completion/export boundary through [`DevicePipeline`].
//!
//! [`ResourceBudget`] limits request bytes, output capacity and stages before
//! allocation. [`Executor::estimate_pipeline`] exposes conservative plan costs;
//! [`Executor::execute_pipeline_host`] budgets upload and execution atomically.
//!
//! Features:
//! - `database` (default): [`connect`], SQL over files and tables, with the
//!   Metal device of a Mac and no CubeCL runtime elsewhere.
//! - `cpu`: CubeCL's LLVM-based CPU runtime.
//! - `metal`: CubeCL's native Metal runtime on Apple platforms.
//! - `arrow`: Arrow 60.3 host array/RecordBatch adapters, independent of runtimes.
//! - `datafusion`: optional DataFusion 56.1 SQL adapter, implying `arrow`.
//!
//! `cpu` and `metal` can be enabled together. Backend selection must be explicit in
//! examples and tests, so a missing GPU cannot silently fall back to the CPU.

/// Compiles the examples of the README.
#[cfg(all(doctest, feature = "database"))]
#[doc = include_str!("../README.md")]
struct Readme;

/// Host Arrow 60.3 adapters, available with the `arrow` feature.
#[cfg(feature = "arrow")]
pub mod arrow;

/// Opt-in DataFusion SQL integration. Independent of CubeCL runtime features.
#[cfg(feature = "datafusion")]
pub mod datafusion;

/// An embedded database: connections, SQL and its results.
#[cfg(feature = "database")]
pub mod db;
#[cfg(feature = "database")]
pub use db::{Config, Connection, connect, open};

/// Bounded opt-in host timelines, available with SQL integration.
#[cfg(feature = "datafusion")]
pub mod trace;

pub mod abi;
#[path = "device_abi.rs"]
pub mod cubecl_abi;

mod aggregate;
mod allocator;
mod backing;
mod budget;
mod completion;
mod emitter;
mod error;
mod executor;
mod expr;
mod group;
mod group_kernel;
mod group_top;
mod input;
mod input_bytes;
mod ir_support;
mod join;
mod join_kernel;
mod kernel_key;
mod pipeline;
mod profiling;
#[cfg(all(test, feature = "cpu"))]
mod proof;
mod reduction_kernel;
mod reduction_mode;
mod resident;
mod schema;
mod selected;
mod selection;
mod selection_kernel;
mod upload;
mod wide;

pub use aggregate::{
    Aggregate, AggregateReadbackMode, AggregateResult, AggregateStats, AggregateValue,
    DeviceAggregates,
};
pub use allocator::Allocator;
pub use budget::{BudgetError, BudgetResource, ResourceBudget, ResourceEstimate};
pub use emitter::{CODEGEN_VERSION, ExpressionIdentity};
pub use error::{Error, InputKind};
pub use executor::{ExecutionError, Executor, NullableBool, NullableF32, NullableI32};
pub use expr::{
    Arithmetic, Comparison, Expr, ExprId, ExprNode, KernelProgram, PrepareLimits, ScalarOp,
    TypedExpr, col, param, prepare, prepare_with_limits,
};
pub use group::{
    DeviceGroupTable, GroupTableStats, GroupedResult, MAX_GROUP_INPUT_ROWS, MAX_GROUP_KEYS,
    MAX_GROUPS,
};
pub use input::{Batch, ColumnData, Parameters, ScalarValue};
pub use join::{
    DeviceJoinTable, JoinKeyColumn, JoinKeys, JoinMatches, SelectedJoinProbe, VisitedRows,
};
pub use pipeline::{
    DevicePipeline, FusionMode, Pipeline, PipelineResult, PipelineStage, StageGraph, StageKind,
};
pub use reduction_mode::AggregateReductionMode;
pub use resident::{DeviceBatch, DeviceResult, ExecutionStats, HostColumn};
pub use schema::{ColumnId, DataType, Field, ParameterId, Schema};
pub use selected::{DeviceProjection, SelectedColumn};
pub use selection::{DeviceSelection, SelectionResidency, SelectionStats};

pub use upload::InputUploadMode;

mod validity;
pub use validity::InputValidityMode;
