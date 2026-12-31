//! Optional DataFusion integration, pinned to DataFusion 56.1 / Arrow 60.3.
//!
//! Registration preserves DataFusion's default planning pipeline. Only an
//! explicitly supplied executor enables supported device fragments.

mod admission;
pub use admission::{AdmissionExec, TimeLimit};
mod balanced;
mod batch_policy;
mod bounds;
mod capability;
mod capture;
mod checked;
mod clustered;
mod collected;
pub use collected::SharedViewsExec;
mod completion_mode;
mod cost;
pub use cost::{CostEstimate, CostModel, GroupPoint, Linear, ScanSides, Sides};
mod device_rows;
mod diagnostics;
mod direct_join;
pub use direct_join::DirectBuildExec;
mod dictionary;
mod distinct;
mod early_groups;
mod estimate;
mod exec;
mod filter_order;
mod first_rows;
mod fixes;
mod fragment;
mod fused;
mod global;
mod group;
mod group_top;
mod input_cache;
mod join;
mod key_bitmap;
mod late_columns;
pub use key_bitmap::{KeyBitmapJoinExec, KeyFilterExec};
mod key_filter;
mod lineage;
mod lookup;
mod narrow;
mod nested;
mod observation;
#[cfg(feature = "parquet")]
mod parquet;
#[cfg(feature = "parquet")]
pub use parquet::{ColumnCache, ColumnCacheStats, ParquetTable, enable_parquet, register_parquet};
#[cfg(feature = "database")]
pub(crate) use parquet::{holding, unmarked};
mod pool;
pub use pool::{QueryPool, QueryPoolStats};
mod prepared;
pub use prepared::SnapshotQuery;
mod profile;
pub use profile::{ProfiledQuery, QueryAnalysis, QueryProfile};
mod query_cost;
mod radix;
mod range;
mod recursion;
mod resources;
mod result_cache;
mod rewrites;
mod scan;
mod snapshot;
mod sort;
mod star;
mod string_agg;
mod task;
#[cfg(feature = "parquet")]
mod text;
mod wide;
mod window;
mod yields;
pub use dictionary::plan_in_steps;
pub use query_cost::{QueryCostChoice, QueryCostKey, QueryCostModel, QueryCostPhase};
#[cfg(target_arch = "wasm32")]
pub use yields::without_tasks;
mod magic_set;
mod scalar;
mod semi_pushdown;
mod semijoin;
mod shared;
mod sizes;
pub use crate::profiling::ProfilingMode;
pub use balanced::BalancedScanExec;
pub use batch_policy::{BatchPolicy, BatchPolicyError};
pub use capability::{TranslatedExpression, Unsupported, translate_expression};
pub use capture::{CapturedPartition, SubmittedStageGraph};
pub use completion_mode::{AggregateCompletionMode, MAX_WINDOW_REQUESTS};
pub use device_rows::{DeviceColumn, DeviceRows};
pub use diagnostics::{
    Placement, PlacementDecision, PlacementMode, PlacementReport, placement_report,
};
pub use exec::CubeExec;
pub use fragment::{FragmentInspection, inspect_fragment};
pub use global::{CubeAggregateExec, GlobalAggregateInspection, inspect_global_aggregate};
pub use group::{CubeGroupAggregateExec, GroupAggregateInspection};
pub use input_cache::{InputCache, InputCacheStats};
pub use join::CubeHashJoinExec;
pub use join::{JoinBuildCache, JoinBuildCacheStats};
pub use resources::{ResourceSnapshot, SharedLimits, SharedResourceError, SharedResources};
pub use result_cache::{CachedJoinResultExec, JoinResultCache, JoinResultCacheStats};
pub use shared::SharedSubplanExec;
pub use snapshot::{ExecutionSnapshot, SnapshotMetadata, execution_snapshot};

use rewrites::Rewrites;
use std::sync::Arc;

use ::datafusion::{
    common::{Result, config::ConfigOptions},
    execution::session_state::SessionStateBuilder,
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::ExecutionPlan,
};

/// SQL adapter configuration. Disabled by default; existing sessions are unchanged.
#[derive(Clone, Debug, Default)]
pub struct AdapterOptions {
    pub enabled: bool,
    pub(crate) profiling_mode: ProfilingMode,
    pub(crate) batch_policy: Option<BatchPolicy>,
    pub(crate) engine: Option<Arc<exec::Engine>>,
    pub(crate) rewrites: Rewrites,
    pub(crate) placement_mode: PlacementMode,
    pub(crate) query_cost_model: Option<QueryCostModel>,
    pub(crate) native_grouped_distinct: bool,
    pub(crate) scalar_subquery_joins: bool,
    pub(crate) checked_integers: bool,
}

impl AdapterOptions {
    /// Register CPU-only SQL planning without device placement.
    pub fn planning_only() -> Self {
        Self {
            enabled: true,
            profiling_mode: ProfilingMode::Off,
            batch_policy: None,
            engine: None,
            rewrites: Rewrites::default(),
            placement_mode: PlacementMode::OptIn,
            query_cost_model: None,
            native_grouped_distinct: false,
            scalar_subquery_joins: false,
            checked_integers: true,
        }
    }

    /// Explicit opt-in. Clones share one in-flight device request across queries.
    pub fn with_executor(executor: crate::Executor) -> Self {
        Self::with_resources(executor, SharedResources::default())
    }

    /// The CPU part of the throughput preset, for sessions without a device:
    /// [`Self::throughput`]'s plan rewrites and CPU operators. Needs no CubeCL
    /// runtime.
    pub fn throughput_cpu() -> Self {
        Self::planning_only().with_cpu_preset()
    }

    /// Settings of the throughput preset that need no executor.
    fn with_cpu_preset(self) -> Self {
        self.with_native_grouped_distinct(true)
            .with_scalar_subquery_joins(true)
            .with_magic_sets(true)
            .with_join_domains(true)
            .with_collected_builds(THROUGHPUT_COLLECTED_BUILD_ROWS)
            .with_key_filtered_builds(THROUGHPUT_KEY_FILTERED_BUILD_ROWS)
            .with_direct_join_density(THROUGHPUT_DIRECT_JOIN_DENSITY)
            .with_key_bitmaps(THROUGHPUT_KEY_BITMAP_ROWS)
            .with_late_columns(THROUGHPUT_LATE_COLUMN_ROWS)
            .with_early_groups(THROUGHPUT_EARLY_GROUP_ROWS)
            .with_balanced_scans(THROUGHPUT_BALANCED_SCAN_ROWS)
            .with_radix_aggregates(THROUGHPUT_RADIX_AGGREGATE_ROWS)
            .with_radix_sorts(THROUGHPUT_RADIX_SORT_ROWS)
            .with_direct_windows(true)
            .with_direct_recursion(true)
            .with_fused_aggregates(THROUGHPUT_FUSED_AGGREGATE_ROWS)
            .with_narrow_payloads(THROUGHPUT_NARROW_PAYLOAD_ROWS)
            .with_filter_order(THROUGHPUT_FILTER_ORDER_ROWS)
    }

    /// Throughput preset: the configuration the CPU-win acceptance and later
    /// screens measured, in one explicit call. Equivalent to
    /// [`Self::throughput_with_resources`] with default shared limits.
    pub fn throughput(executor: crate::Executor) -> Self {
        Self::throughput_with_resources(executor, SharedResources::default())
    }

    /// Throughput preset sharing `resources` with other adapters:
    ///
    /// - MultiRow aggregate reduction, Compact input validity and Batched
    ///   aggregate readback on `executor`;
    /// - Batched input upload on the native CPU and Metal runtimes, where it was
    ///   verified; other runtimes keep the executor's upload mode;
    /// - global aggregate requests of [`THROUGHPUT_AGGREGATE_REQUEST_ROWS`]
    ///   gathered source rows ([`Self::with_aggregate_request_rows`]);
    /// - Windowed aggregate completion with up to [`MAX_WINDOW_REQUESTS`]
    ///   requests per window (growth stays within the shared limits and their
    ///   fair reserve);
    /// - filter/projection fragments kept on CPU
    ///   ([`Self::with_row_fragment_placement`]);
    /// - on the native Metal runtime, fragments with fewer than
    ///   [`THROUGHPUT_MIN_DEVICE_ROWS`] input rows kept on CPU
    ///   ([`Self::with_min_device_rows`]); other runtimes place every size;
    /// - GROUP BY regions whose proven groups bound exceeds
    ///   [`THROUGHPUT_MAX_DEVICE_GROUPS`] kept on CPU
    ///   ([`Self::with_max_device_groups`]), unless the bound fits the table
    ///   cap with [`THROUGHPUT_LARGE_GROUP_ROWS`] input rows per group
    ///   ([`Self::with_large_group_rows`]);
    /// - `Partitioned` hash joins kept on CPU ([`Self::with_partitioned_joins`]):
    ///   DataFusion runs them on every partition in parallel, and on TPC-H
    ///   SF 1 with 4 partitions the device joins were slower (Q18 221 ms on
    ///   CPU vs 272 ms, Q12 40 vs 60 ms; `docs/experiments/tpch-g7-partitioned-joins.md`);
    ///   semi and anti joins among them are placed
    ///   ([`Self::with_partitioned_semi_joins`]): on TPC-H SF 10 with 8
    ///   partitions Q4 took 19% and Q22 8% less time with them on the device
    ///   (`docs/experiments/roadmap-2026-12.md`);
    /// - other semi and anti joins whose probe input is a table scan kept on
    ///   CPU ([`Self::with_scan_semi_joins`]);
    /// - GROUP BY inputs filtered by the keys their join looks up
    ///   ([`Self::with_magic_sets`]);
    /// - propagate exact key domains from small filtered memory dimensions
    ///   through inner join chains, on both CPU and Metal;
    /// - hash join builds estimated at up to
    ///   [`THROUGHPUT_COLLECTED_BUILD_ROWS`] rows, and no larger than their
    ///   probe, collected once for every partition
    ///   ([`Self::with_collected_builds`]);
    /// - joins whose collected build is estimated at
    ///   [`THROUGHPUT_KEY_FILTERED_BUILD_ROWS`] rows or more built on their
    ///   other input instead, where the keys of a filtered table make it
    ///   smaller ([`Self::with_key_filtered_builds`]);
    /// - hash join builds on an integer key with
    ///   [`THROUGHPUT_DIRECT_JOIN_DENSITY`] rows per key value addressed
    ///   directly ([`Self::with_direct_join_density`]);
    /// - the [`THROUGHPUT_KEY_BITMAP_ROWS`] probe rows or more of a CPU hash
    ///   join tested against a bitmap of its build's keys first, where few of
    ///   them match ([`Self::with_key_bitmaps`]);
    /// - GROUP BY over [`THROUGHPUT_LATE_COLUMN_ROWS`] rows or more below a
    ///   limit on the key alone, where it determines string columns that are
    ///   looked up after the limit ([`Self::with_late_columns`]);
    /// - GROUP BY the strings of one side of a join over
    ///   [`THROUGHPUT_EARLY_GROUP_ROWS`] rows or more of the other one after
    ///   those are added up by the join's key, by several grouping sets after
    ///   grouping by all their columns, and by regular expressions computed
    ///   once for each value ([`Self::with_early_groups`]);
    /// - the partitions of memory scans of [`THROUGHPUT_BALANCED_SCAN_ROWS`]
    ///   rows or more take their rows from one list
    ///   ([`Self::with_balanced_scans`]);
    /// - CPU GROUP BY over a million rows or more as a
    ///   radix aggregate ([`Self::with_radix_aggregates`]);
    /// - sorts that keep many rows as radix sorts ([`Self::with_radix_sorts`]);
    /// - window functions on whole columns ([`Self::with_direct_windows`]);
    /// - the levels of a recursive query without a plan for each
    ///   ([`Self::with_direct_recursion`]);
    /// - CPU aggregates with few groups over
    ///   [`THROUGHPUT_FUSED_AGGREGATE_ROWS`] rows or more in one pass with the
    ///   filters, projections and joins with small tables below them
    ///   ([`Self::with_fused_aggregates`]);
    /// - the decimals that joins only take along from Parquet tables of
    ///   [`THROUGHPUT_NARROW_PAYLOAD_ROWS`] rows or more cached in the fewest
    ///   bytes ([`Self::with_narrow_payloads`]);
    /// - the conjuncts of CPU filters over memory snapshots of
    ///   [`THROUGHPUT_FILTER_ORDER_ROWS`] rows or more evaluated in stages
    ///   ordered by their sampled cost ([`Self::with_filter_order`]);
    /// - on the native Metal runtime, GROUP BY regions and hash joins are
    ///   eligible for device placement. The calibrated [`CostModel`]
    ///   ([`Self::with_cost_model`]) decides for the supported GROUP BY,
    ///   join and global aggregate shapes, replacing their thresholds;
    ///   other runtimes keep GROUP BY and joins on CPU.
    ///
    /// Crate and adapter defaults are unchanged. Later builder calls override
    /// individual settings.
    pub fn throughput_with_resources(
        executor: crate::Executor,
        resources: SharedResources,
    ) -> Self {
        let metal = executor.client.name() == "metal";
        let min_rows = if metal { THROUGHPUT_MIN_DEVICE_ROWS } else { 0 };
        let placement = if metal {
            Placement::Device
        } else {
            Placement::Cpu
        };
        let upload = if matches!(executor.client.name(), "cpu" | "metal") {
            crate::InputUploadMode::Batched
        } else {
            executor.input_upload_mode()
        };
        let executor = executor
            .with_aggregate_reduction_mode(crate::AggregateReductionMode::MultiRow)
            .with_input_validity_mode(crate::InputValidityMode::Compact)
            .with_aggregate_readback_mode(crate::AggregateReadbackMode::Batched)
            .with_input_upload_mode(upload);
        Self::with_resources(executor, resources)
            .with_cpu_preset()
            .with_aggregate_completion_mode(AggregateCompletionMode::Windowed)
            .with_aggregate_window_requests(MAX_WINDOW_REQUESTS)
            .with_aggregate_request_rows(THROUGHPUT_AGGREGATE_REQUEST_ROWS)
            .with_row_fragment_placement(Placement::Cpu)
            .with_group_aggregate_placement(placement)
            .with_join_placement(placement)
            .with_min_device_rows(min_rows)
            .with_max_device_groups(THROUGHPUT_MAX_DEVICE_GROUPS)
            .with_large_group_rows(THROUGHPUT_LARGE_GROUP_ROWS)
            .with_partitioned_joins(false)
            .with_partitioned_semi_joins(true)
            .with_scan_semi_joins(false)
            .with_cost_model(metal.then(CostModel::default))
    }

    /// Place GROUP BY regions, hash joins (inner, and most semi and anti
    /// joins) and global aggregates by
    /// estimated device and CPU cost ([`CostModel`]). For those operators it
    /// replaces [`Self::with_min_device_rows`],
    /// [`Self::with_max_device_groups`], [`Self::with_large_group_rows`],
    /// [`Self::with_partitioned_joins`],
    /// [`Self::with_partitioned_semi_joins`] and
    /// [`Self::with_scan_semi_joins`]; a GROUP BY still stays on CPU when its
    /// groups bound exceeds the device table cap. `Partitioned` semi and anti
    /// joins that output build rows or have a join filter, and row fragments
    /// keep their rules. With an input cache ([`Self::with_input_cache`]), an
    /// aggregate over a table snapshot is placed as if the cache already held
    /// what it can of the input: its first query may be slower than on CPU.
    /// The throughput preset sets the calibrated default on
    /// Metal; `None` restores the thresholds. Rebuild queries to apply it.
    pub fn with_cost_model(mut self, model: Option<CostModel>) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).cost_model = model;
        }
        self
    }

    /// Share one admission gate and logical byte limits with other adapters.
    pub fn with_resources(executor: crate::Executor, resources: SharedResources) -> Self {
        Self {
            enabled: true,
            profiling_mode: ProfilingMode::Off,
            batch_policy: None,
            engine: Some(Arc::new(exec::Engine::with_resources(executor, resources))),
            rewrites: Rewrites::default(),
            placement_mode: PlacementMode::OptIn,
            query_cost_model: None,
            native_grouped_distinct: false,
            scalar_subquery_joins: false,
            checked_integers: true,
        }
    }
    /// Keep a native grouped COUNT(DISTINCT Int32/Int64) with string keys.
    /// Avoids an intermediate wide-key deduplication aggregate. Enabled by
    /// the throughput preset. Other aggregates retain the caller's rules.
    pub fn with_native_grouped_distinct(mut self, enabled: bool) -> Self {
        self.native_grouped_distinct = enabled;
        self
    }

    /// Plan proven single-row immutable built-in AVG scalar subqueries with
    /// DataFusion's relational join rule when a nonzero cache is configured. This lets a cached
    /// join include both the scalar producer and its consumers in its key.
    /// Other aggregate shapes retain the caller's rules. Enabled by the
    /// throughput preset. Set false to preserve the caller's
    /// scalar-subquery planning configuration. Rebuild queries after changing it.
    pub fn with_scalar_subquery_joins(mut self, enabled: bool) -> Self {
        self.scalar_subquery_joins = enabled;
        self
    }

    /// Fail a query whose integer `+`, `-`, `*`, unary `-` or `sum` overflows
    /// (default), where DataFusion wraps to a wrong number. `sum` adds exactly
    /// and fails only if its total does not fit, whatever the order of the
    /// rows. Set false for DataFusion's own arithmetic. Applies to sessions
    /// registered with these options.
    pub fn with_checked_integers(mut self, checked: bool) -> Self {
        self.checked_integers = checked;
        self
    }

    /// Explicitly configure source granularity and cap actual device-worker input rows.
    /// Does not enable a disabled adapter or coalesce/split any input internally.
    /// Registration changes the session batch size, including CPU operators/sources.
    /// Rebuild queries to apply it; already-rewritten plans retain their engine.
    pub fn with_batch_policy(mut self, policy: BatchPolicy) -> Self {
        self.batch_policy = Some(policy);
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).batch_policy = Some(policy);
        }
        self
    }
    /// Queue at most two original global-aggregate input batches before checked
    /// completion. Explicit opt-in; shared caps, admission and final EOF output
    /// remain enforced. Device profiling retains its per-batch windows.
    pub fn with_aggregate_completion_mode(mut self, mode: AggregateCompletionMode) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).aggregate_completion = mode;
        }
        self
    }
    /// Let a `Windowed` completion retain up to `requests` original batches
    /// (clamped to `2..=MAX_WINDOW_REQUESTS`; default 2). Explicit opt-in.
    ///
    /// A window past two requests only polls its next input batch while the
    /// shared limits still have room for the largest request this stream has
    /// admitted: host bytes for one more such request, device bytes for every
    /// request in the window, and one more request slot. It also keeps a
    /// base window (two request slots) free for every other active stream and
    /// for one stream yet to start, plus host/device bytes for each other active
    /// stream's next requests, so a large window does not make concurrent
    /// queries fail admission. Admission is unchanged: a
    /// later batch larger than predicted is rejected exactly as an explicit
    /// window under tight caps is, with no fallback or retry.
    pub fn with_aggregate_window_requests(mut self, requests: usize) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).aggregate_window_requests = requests.clamp(
                completion_mode::DEFAULT_WINDOW_REQUESTS,
                MAX_WINDOW_REQUESTS,
            );
        }
        self
    }
    /// Gather a global aggregate's source batches into device requests of at
    /// least `rows` rows (the last request may be smaller; a
    /// [`BatchPolicy`]'s `max_request_rows` caps it). 0 (default) keeps one
    /// request per source batch. Each request pays a fixed upload, launch and
    /// completion cost, which DataFusion's 8192-row batches would otherwise
    /// pay per batch. Cached windowed aggregates use deterministic snapshot
    /// row ranges so gathered requests retain stable cache keys. Other cached
    /// completion modes retain their source batches. Rebuild queries to apply it.
    pub fn with_aggregate_request_rows(mut self, rows: usize) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).aggregate_request_rows = rows;
        }
        self
    }
    /// Enable fine-grained SQL worker diagnostics. Host adds no synchronization;
    /// Device adds coarse backend windows, which commit queued work but read
    /// their GPU time only when the operator's stream ends. Existing
    /// rewritten plans retain their engine; rebuild queries to change this mode.
    pub fn with_profiling_mode(mut self, mode: ProfilingMode) -> Self {
        self.profiling_mode = mode;
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).profiling_mode = mode;
        }
        self
    }
    /// Retain the first `limit` submitted stage graphs per node/partition (max 64).
    /// Zero disables capture (default). Graphs over 4096 stages are omitted and
    /// counted; this bounds diagnostics without changing execution. No clocks,
    /// device calls or device synchronization are added. Rebuild plans to change it.
    /// Graphs describe successful submission, before checked completion/export.
    pub fn with_stage_graph_capture(mut self, limit: usize) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).stage_graph_limit = limit.min(64);
        }
        self
    }
    /// Attach a query-local host timeline to newly rewritten plans. Default is
    /// None. Use a fresh context/plan per query, keep its execution parent alive
    /// through collect/drain, then seal/export the trace. No extra device calls.
    pub fn with_trace_context(mut self, context: crate::trace::TraceContext) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).trace = Some(context);
        }
        self
    }
    /// Place filter/projection fragments, whose output is proportional to their
    /// input rows, on the device (default) or keep them on CPU. Global
    /// aggregates are placed as before. Measured on Apple M1, such fragments
    /// were 1.7-2x slower on Metal than DataFusion CPU at 64K, 1M and 8M rows:
    /// they upload their input and read back as much again. The placement
    /// report marks kept fragments `placement_policy`, which
    /// [`PlacementMode::RequireCandidates`] does not treat as a failure.
    /// Rebuild queries to apply it.
    pub fn with_row_fragment_placement(mut self, placement: Placement) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).row_fragments = placement;
        }
        self
    }
    /// Place single-key Int32 GROUP BY regions on the device as one
    /// [`CubeGroupAggregateExec`], or keep them on CPU (default). Opt-in: on
    /// Apple M1 it takes 0.75-1.31x the time of 4-partition DataFusion,
    /// depending on the number of groups; 1024 groups is still slower
    /// (`docs/experiments/benchmarks/gpu-group-by-pipeline.md`). Rebuild queries to apply
    /// it.
    pub fn with_group_aggregate_placement(mut self, placement: Placement) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).group_aggregates = placement;
        }
        self
    }
    /// Place equi-joins (`HashJoinExec` in CollectLeft or Partitioned mode,
    /// Int32/Date32/Int64/Decimal(<=18) keys) on the device as one
    /// [`CubeHashJoinExec`], or keep them on CPU (default). Each build side's
    /// keys are hashed into a device table once per execution (one per build
    /// partition in Partitioned mode); probe keys are matched on the device
    /// and the output gathered on the host.
    /// Rebuild queries to apply it.
    pub fn with_join_placement(mut self, placement: Placement) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).joins = placement;
        }
        self
    }

    /// Propagate exact key domains from small filtered memory dimensions
    /// through inner join chains. The throughput presets enable this CPU
    /// rewrite. Without an explicit setting, device join opt-in enables it.
    pub fn with_join_domains(mut self, enabled: bool) -> Self {
        self.rewrites.join_domains = Some(enabled);
        self
    }
    /// Evaluate a device GROUP BY's key, aggregate arguments and filters
    /// inside its hash kernel (default, one launch per request) or as
    /// separate expression and selection kernels whose planes the hash
    /// kernel reads. Results and errors are the same; the unfused path exists
    /// for comparison. Rebuild queries to apply it.
    pub fn with_group_fusion(mut self, enabled: bool) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).group_fusion = enabled;
        }
        self
    }
    /// Keep a fragment on CPU when its input has fewer than `rows` rows.
    /// Zero (default) places every eligible fragment. Only a proven row bound
    /// counts: an immutable memory-source snapshot, as global aggregates
    /// already require. A filter/projection fragment without one is placed
    /// as before. Small inputs pay a fixed device round trip that the CPU does
    /// not. The placement report marks kept fragments `placement_policy`,
    /// which [`PlacementMode::RequireCandidates`] does not treat as a failure.
    /// Rebuild queries to apply it.
    pub fn with_min_device_rows(mut self, rows: u64) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).min_device_rows = rows;
        }
        self
    }
    /// Keep a device GROUP BY on CPU when its proven groups bound exceeds
    /// `groups`. Zero (default) places every size. The bound is the input
    /// row bound, or the product of the keys' domains (proven value ranges
    /// and snapshot dictionaries, plus NULL) when smaller; it is shown as
    /// `groups_upper_bound`. Many groups make the device hash table slower
    /// than DataFusion's (random access, host spills past the table cap; see
    /// `docs/experiments/tpch-group-cardinality.md`). The placement report marks kept
    /// aggregates `placement_policy`. Rebuild queries to apply it.
    pub fn with_max_device_groups(mut self, groups: u64) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).max_device_groups = groups;
        }
        self
    }
    /// Place a GROUP BY whose groups bound exceeds
    /// [`Self::with_max_device_groups`] when the bound fits the device table
    /// cap ([`crate::MAX_GROUPS`]) and its input row bound has at least
    /// `rows_per_group` rows per group: many rows per group amortize the
    /// table's random access. Zero (default) keeps every such GROUP BY on
    /// CPU. Rebuild queries to apply it.
    pub fn with_large_group_rows(mut self, rows_per_group: u64) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).large_group_rows = rows_per_group;
        }
        self
    }
    /// Place `HashJoinExec(Partitioned)` joins on the device (default) when
    /// joins are placed ([`Self::with_join_placement`]): probe partition `i`
    /// joins a device table built from build partition `i` alone. `false`
    /// keeps them on CPU; `CollectLeft` joins are placed either way. Rebuild
    /// queries to apply it.
    pub fn with_partitioned_joins(mut self, place: bool) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).partitioned_joins = place;
        }
        self
    }
    /// Place `Partitioned` semi and anti joins on the device even when
    /// [`Self::with_partitioned_joins`] keeps the other `Partitioned` joins
    /// on CPU (off by default, on in the throughput preset). Rebuild queries
    /// to apply it.
    pub fn with_partitioned_semi_joins(mut self, place: bool) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).partitioned_semi_joins = place;
        }
        self
    }
    /// Place `CollectLeft` semi and anti joins whose probe input is a table
    /// scan on the device (default), or keep them on CPU. Such a probe is
    /// uploaded request by request, and device probes cost about four times
    /// DataFusion's per row; at TPC-H SF 10 with 8 partitions, keeping them
    /// on CPU took Q20 47%, Q17 22% and Q18 18% less time
    /// (`docs/experiments/roadmap-2026-12.md`, phase 2). Rebuild queries to apply it.
    pub fn with_scan_semi_joins(mut self, place: bool) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).scan_semi_joins = place;
        }
        self
    }
    /// Evaluate chains of device joins (default): a device join whose input
    /// is another one evaluates the whole chain as row IDs and gathers
    /// columns only for the rows it emits, instead of every join
    /// materializing its output. `false` streams every join on its own.
    /// Rebuild queries to apply it.
    pub fn with_join_chains(mut self, chains: bool) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).join_chains = chains;
        }
        self
    }
    /// Reuse uploaded snapshot inputs across queries through `cache`
    /// (default: none). Global aggregates consult it only under windowed
    /// completion ([`AggregateCompletionMode::Windowed`], set by
    /// [`Self::throughput`]). A request whose input columns are exactly the Arrow arrays
    /// of an earlier successful upload launches on that resident upload
    /// instead of encoding and uploading them again. Device GROUP BY requests
    /// (not fused lookups) consult it too: they are then cut from the memory
    /// snapshot as row ranges and keyed by them, so a warm query reads no host
    /// input; their string columns are the adapter's dictionary codes,
    /// so those hit only between queries through the same adapter (clones of
    /// these options). Share one cache between adapters (and the sessions
    /// built from them) to keep it across queries.
    ///
    /// Aggregates require an immutable memory snapshot's own arrays
    /// (through coalesces, round-robin repartitions and plain-column projections).
    /// Row fragments over a direct immutable memory source also cache primitive
    /// inputs, keyed by the original ordered source slices before gathering.
    /// Row fragments using string dictionaries retain their original path.
    ///
    /// The cache holds up to its capacity of device memory outside the shared
    /// limits, which still admit each request with its full estimate, and
    /// keeps its source arrays alive; see [`InputCache`]. Rebuild queries to
    /// apply it.
    pub fn with_input_cache(mut self, cache: InputCache) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).input_cache = Some(cache);
        }
        self
    }
    /// Reuse completed immutable inner-join builds across queries.
    /// Cache host/device quotas are additional to SharedResources; each hit
    /// still admits its full active table and payload. See [`JoinBuildCache`].
    pub fn with_join_build_cache(mut self, cache: JoinBuildCache) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).resident_build_cache = Some(cache);
        }
        self
    }
    /// Reuse complete results of immutable join subtrees across queries
    /// (default: none). The topmost join of a subtree of memory snapshots,
    /// filters, projections, coalesces, hash repartitions, device fragments
    /// and hash joins is wrapped in a [`CachedJoinResultExec`]; a later
    /// execution with the same structure, expressions and source arrays
    /// replays the copied output partitions instead of running the joins.
    /// Compact mode may replay native partial decimal sums grouped by
    /// multiple string keys directly over a join. Final aggregation still runs.
    /// Joins that [`Self::with_fused_aggregates`] computes together with the
    /// aggregate above them have no result of their own to keep.
    /// The cache quota is additional to SharedResources. See
    /// [`JoinResultCache`]. Rebuild queries to apply it.
    pub fn with_join_result_cache(mut self, cache: JoinResultCache) -> Self {
        self.rewrites.result_cache = Some(cache);
        self
    }
    /// Evaluate a semi join on one plain-column key where that key enters
    /// the plan (default: off): `LeftSemi(Inner(A, B), S) ON k = s` becomes
    /// `Inner(RightSemi(S, A), B)` when `k` comes from `A`, descending
    /// through inner joins, filters, projections and repartitions, so the
    /// joins above see only matching rows (TPC-H Q18). Plans whose schema,
    /// partitioning or ordering would change are left unchanged. See
    /// `docs/experiments/tpch-g25-semi-join-pushdown.md`. Rebuild queries to apply it.
    pub fn with_semi_join_pushdown(mut self, push: bool) -> Self {
        self.rewrites.semi_pushdown = push;
        self
    }
    /// Filter a GROUP BY's input by the keys a join looks up (default: off):
    /// `J(B, Aggregate(T) GROUP BY g) ON b = g`, for joins that drop
    /// unmatched groups, becomes `J(B, Aggregate(RightSemi(S, T)))`, where
    /// `S` is the join-free, filtered subtree `b` comes from (TPC-H Q17's
    /// filtered `part`). Plans whose schema, partitioning or ordering would
    /// change are left unchanged. Rebuild queries to apply it.
    pub fn with_magic_sets(mut self, filter: bool) -> Self {
        self.rewrites.magic_sets = filter;
        self
    }
    /// Collect a hash join's build into one table every probe partition reads
    /// when it is estimated at up to `max_rows` rows and no larger than the
    /// probe, instead of hashing both inputs into partitions (default: 0,
    /// DataFusion's own choice: builds under 128K rows), and build the side
    /// estimated smaller. A build's string columns then share their data
    /// buffers ([`SharedViewsExec`]). The one build is hashed on one thread.
    /// Applies to sessions registered with these options.
    pub fn with_collected_builds(mut self, max_rows: u64) -> Self {
        self.rewrites.collected_builds = max_rows;
        self
    }
    /// Build an inner hash join on one input filtered by the keys of a
    /// filtered table its other input was joined with, when the estimate
    /// finds that at most half as large as a build of `min_rows` rows or more
    /// (default: 0, never). The filtered table is read a second time. Needs
    /// [`Self::with_collected_builds`], whose limit applies to the new build.
    /// Applies to sessions registered with these options.
    pub fn with_key_filtered_builds(mut self, min_rows: u64) -> Self {
        self.rewrites.key_filtered_builds = min_rows;
        self
    }
    /// Test the probe rows of a CPU hash join against a bitmap of its build's
    /// keys ([`KeyBitmapJoinExec`]), when there are `min_rows` of them or more
    /// and at most half are estimated to match (default: 0, never). The test
    /// runs in the scan the key comes from, below inner joins. Rebuild queries
    /// to apply it.
    pub fn with_key_bitmaps(mut self, min_rows: u64) -> Self {
        self.rewrites.key_bitmaps = min_rows;
        self
    }
    /// Group by an integer key alone, without the columns it determines, when
    /// a limit of at most 4096 rows follows a GROUP BY of `min_rows` estimated
    /// input rows or more (default: 0, never), and look the columns up for the
    /// rows within the limit (TPC-H Q10's customer names and addresses). The
    /// columns must come, through inner joins, from memory snapshots in which
    /// the key is proven unique and never NULL, and some must be strings.
    /// Applies to sessions registered with these options.
    pub fn with_late_columns(mut self, min_rows: u64) -> Self {
        self.rewrites.late_columns = min_rows;
        self
    }
    /// Have the partitions of a memory scan of `min_rows` rows or more
    /// (default: 0, never) take their rows from one list ([`BalancedScanExec`]).
    /// Rebuild queries to apply it.
    pub fn with_balanced_scans(mut self, min_rows: u64) -> Self {
        self.rewrites.balanced_scans = min_rows;
        self
    }
    /// Add up the rows of a join's large input by the integers the join
    /// compares, before it, when a GROUP BY of `min_rows` estimated input rows
    /// or more (default: 0, never) groups them by strings of its other input
    /// (orders by the name and address of their customer), and merge the sums
    /// of each group after the join. Needs four rows or more per key, at least
    /// half of which find a partner, `sum`, `count`, `avg`, `min` and `max`
    /// of arguments that cannot fail, no checked sum of 64-bit integers, and
    /// thousands of groups. Where it does not apply to so many groups, a build
    /// that has their strings is not collected
    /// ([`Self::with_collected_builds`]).
    ///
    /// A GROUP BY of as many rows with several grouping sets (CUBE, ROLLUP)
    /// groups them by all the columns of the sets first, and makes the groups
    /// of each set from those, where samples show four rows or more for each.
    /// See `docs/experiments/grouping-sets-2026-12-30.md`.
    ///
    /// A GROUP BY of as many rows by what a regular expression makes of a
    /// column groups them by the column first, and computes the expression once
    /// for each of its values, where samples show that they are few. See
    /// `docs/experiments/regex-groups-2026-12-31.md`.
    ///
    /// Applies to sessions registered with these options.
    pub fn with_early_groups(mut self, min_rows: u64) -> Self {
        self.rewrites.early_groups = min_rows;
        self
    }
    /// Evaluate the conjuncts of a CPU filter over a memory snapshot of
    /// `min_rows` rows or more (default: 0, never) as a chain of filters,
    /// cheap conjuncts that drop most rows first, each stage keeping only the
    /// columns the ones after it read. The order and the stages are chosen by
    /// the rows each prefix keeps on a sample of the snapshot, and by what
    /// each conjunct and copying each column took on it: a few hundred
    /// microseconds the first time a filter over a snapshot is planned, a
    /// few after. Only filters whose conjuncts cannot fail (comparisons, `IN`, `LIKE`,
    /// `IS NULL`, boolean logic, casts that widen, `+`, `-` and `*` of
    /// floating point numbers) are rewritten, and only when the estimate falls by a fifth or
    /// more. Shared subplans are left alone. Applies to sessions registered
    /// with these options.
    pub fn with_filter_order(mut self, min_rows: u64) -> Self {
        self.rewrites.filter_order = min_rows;
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).filter_order_rows = min_rows;
        }
        self
    }
    /// Address a CPU hash join build on one integer key directly by the key,
    /// without a hash table, from `density` build rows per value of the key's
    /// range (default: 0, the session's own setting); below it, where the
    /// probe side is estimated large enough to pay for the table
    /// ([`DirectBuildExec`]). The table takes 4 bytes per value, up to 256 MB
    /// below `density`. Sets DataFusion's
    /// `execution.perfect_hash_join_min_key_density` for sessions registered
    /// with these options. Ignored when the session changed that option or
    /// `execution.perfect_hash_join_small_build_threshold`, or when its memory
    /// pool is limited, unless by a [`QueryPool`]: the table must fit the pool.
    pub fn with_direct_join_density(mut self, density: f64) -> Self {
        self.rewrites.direct_join_density = density;
        self
    }
    /// Run a two-phase CPU GROUP BY as one radix partitioned aggregate when
    /// its input has no proven bound below `min_rows` rows (default: 0,
    /// never). Its keys are integers, decimals, booleans, dates, timestamps
    /// and strings, up to 64 bytes a row, where a string takes 16 and its hash
    /// another 8. It computes COUNT, SUM and AVG of integers, doubles and
    /// decimals up to 18 digits, MIN and MAX of dates, strings, integers and
    /// such decimals, variances and standard deviations, or nothing (DISTINCT).
    /// Its output keeps the hash partitioning. It holds its partial groups in memory; a query whose
    /// memory limit may be too low for them runs DataFusion's own aggregate,
    /// which can spill.
    pub fn with_radix_aggregates(mut self, min_rows: u64) -> Self {
        self.rewrites.radix_aggregates = min_rows;
        self
    }
    /// Run an ORDER BY, and the sort below a window function, as a radix sort
    /// when its input has no proven bound below `min_rows` rows (default: 0,
    /// never). It uses all threads until the last row, where DataFusion merges
    /// sorted partitions on one. With a limit, that is only done where a large
    /// part of the rows comes before its end, as with a large OFFSET: at least
    /// one of 600, or of 60 if they come in about the right order. Rows that do
    /// not fit the query's memory are handed on to DataFusion's sort, which can
    /// spill. The first sort expression must be a number, a Boolean, a date, a
    /// timestamp or a string. Rows that are equal by all of them can come in
    /// another order than with DataFusion, and a limit can keep others of them.
    ///
    /// Also sort for a GROUP BY that only computes `first_value` or
    /// `last_value` by one order, as `DISTINCT ON` does, when a sample shows
    /// many groups for its rows.
    pub fn with_radix_sorts(mut self, min_rows: u64) -> Self {
        self.rewrites.radix_sorts = min_rows;
        self
    }
    /// Compute window functions on whole columns instead of one row at a time
    /// (default: off), where all functions of an operator are `sum`, `avg`,
    /// `count`, `min` or `max` of numbers, dates or times, `first_value`,
    /// `last_value` or `nth_value`, `row_number`, `rank`, `dense_rank`,
    /// `percent_rank`, `cume_dist`, `ntile`, or `lag` or `lead` without a
    /// default value. Their frames are ROWS or RANGE with any bounds. The
    /// results are those of DataFusion, which computes all others.
    pub fn with_direct_windows(mut self, enabled: bool) -> Self {
        self.rewrites.direct_windows = enabled;
        self
    }
    /// Compute the levels of `WITH RECURSIVE` without running a plan for each
    /// (default: off), where the recursive term only filters, computes and
    /// joins the rows of the last level with others by inner joins. Those are
    /// read once and kept in memory; if they do not fit, they are read for each
    /// level. The joins stay with DataFusion's plan, and so can run on the
    /// device, where joins are placed there without a cost model.
    pub fn with_direct_recursion(mut self, enabled: bool) -> Self {
        self.rewrites.direct_recursion = enabled;
        self
    }
    /// Run a CPU partial aggregate together with the filters and projections
    /// below it, one block of rows at a time, when its input may have
    /// `min_rows` rows or more (default: 0, never). It computes COUNT, SUM,
    /// AVG, MIN and MAX of integers and decimals and of their sums,
    /// differences and products, without groups or with the few groups a
    /// sample of the memory snapshot below shows. Its output are the partial
    /// states DataFusion's final aggregate merges.
    ///
    /// Joins of that input with small tables of unique keys, which the rows
    /// are filtered and grouped by ([`Self::with_collected_builds`]), are part
    /// of the pass: a row's key is the place of a number in a table. With
    /// [`Placement::Device`] for GROUP BY the device has the same operator,
    /// one kernel over the rows, and the cost model
    /// ([`Self::with_cost_model`]) picks one of the two.
    ///
    /// The columns that an aggregate without joins reads from Parquet files or
    /// from a database on disk are cached in the fewest bytes that hold their
    /// values, for either side. Rebuild queries to apply it. See
    /// `docs/experiments/cpu-fused-aggregate-2026-12-22.md`,
    /// `docs/experiments/cpu-narrow-columns-2026-12-23.md` and
    /// `docs/experiments/star-join-2026-12-23.md`.
    pub fn with_fused_aggregates(mut self, min_rows: u64) -> Self {
        self.rewrites.fused_aggregates = min_rows;
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).star_rows = min_rows;
        }
        self
    }
    /// Cache the decimals of a Parquet table of `min_rows` rows or more
    /// (default: 0, never) in the fewest bytes that hold their values, when a
    /// query only takes them along to the rows that its joins and filters
    /// keep, and compares none of them. A decimal takes 16 bytes a row, and
    /// those of TPC-H's lineitem fit in 1 to 4. A column that another query
    /// needs in its own type is cached in both. With
    /// [`Self::with_balanced_scans`] and [`Self::with_key_bitmaps`] the filters
    /// over such a table read what is stored, and give only the rows they keep
    /// their SQL types. With
    /// [`Placement::Device`] for joins and no cost model
    /// ([`Self::with_cost_model`]) it has no effect: joins on the device read
    /// plain columns. Applies to sessions registered with these
    /// options. See `docs/experiments/narrow-payloads-2026-12-30.md`.
    pub fn with_narrow_payloads(mut self, min_rows: u64) -> Self {
        self.rewrites.narrow_payloads = min_rows;
        self
    }
    /// Stream CPU aggregates grouped by one integer column of a memory
    /// snapshot whose partitions hold it non-NULL and sorted (default: off):
    /// the scan declares the order, and when the partitions' key ranges are
    /// disjoint a two-phase aggregate below a `CoalescePartitionsExec`
    /// becomes one per-partition aggregate (TPC-H Q18's lineitem GROUP BY
    /// l_orderkey). The proof is scanned from the snapshot and cached by
    /// array identity; unclustered data keeps its plan. See
    /// `docs/experiments/tpch-g25-semi-join-pushdown.md`. Rebuild queries to apply it.
    pub fn with_clustered_aggregates(mut self, stream: bool) -> Self {
        self.rewrites.clustered_aggregates = stream;
        self
    }
    /// Run repeated join and aggregate subtrees of one query once (default:
    /// 0, off). A hash join subtree that reads a subset of another's columns
    /// becomes a projection of it (TPC-H Q11's two partsupp joins); after
    /// placement, equal subtrees over the same memory snapshots read one
    /// execution through [`SharedSubplanExec`] (Q15's two revenue
    /// aggregates). Only fixed-width output estimated to fit `max_bytes`
    /// qualifies. Batches are buffered until every reader has read them. If
    /// they exceed the limit, a reader that has not started runs its subtree
    /// on its own instead.
    /// See `docs/experiments/tpch-g26-shared-subplans.md`. Rebuild queries to
    /// apply it.
    pub fn with_shared_subplans(mut self, max_bytes: u64) -> Self {
        self.rewrites.shared_subplans = max_bytes;
        self
    }
    /// Use paired query timings for this machine and adapter configuration.
    /// Unknown plans and snapshots keep the existing placement policy.
    pub fn with_query_cost_model(mut self, model: QueryCostModel) -> Self {
        self.query_cost_model = Some(model);
        self
    }
    pub fn with_placement_mode(mut self, mode: PlacementMode) -> Self {
        self.placement_mode = mode;
        self
    }
}

/// Estimated build rows up to which [`AdapterOptions::throughput`] collects a
/// hash join's build ([`AdapterOptions::with_collected_builds`]).
pub const THROUGHPUT_COLLECTED_BUILD_ROWS: u64 = 16 << 20;

/// Estimated build rows from which [`AdapterOptions::throughput`] looks for a
/// smaller build behind a key set
/// ([`AdapterOptions::with_key_filtered_builds`]).
pub const THROUGHPUT_KEY_FILTERED_BUILD_ROWS: u64 = 1 << 17;

/// Probe rows from which [`AdapterOptions::throughput`] tests a join's keys
/// against a bitmap ([`AdapterOptions::with_key_bitmaps`]).
pub const THROUGHPUT_KEY_BITMAP_ROWS: u64 = 1 << 20;

/// Estimated GROUP BY input rows from which [`AdapterOptions::throughput`]
/// looks up the columns the key determines after the limit
/// ([`AdapterOptions::with_late_columns`]).
pub const THROUGHPUT_LATE_COLUMN_ROWS: u64 = 1 << 17;

/// Rows from which [`AdapterOptions::throughput`] has the partitions of a
/// memory scan share them ([`AdapterOptions::with_balanced_scans`]).
pub const THROUGHPUT_BALANCED_SCAN_ROWS: u64 = 1 << 17;

/// Estimated GROUP BY input rows from which [`AdapterOptions::throughput`]
/// adds up a join's large input before it, groups by all the columns of
/// grouping sets first, and by the columns that regular expressions read
/// ([`AdapterOptions::with_early_groups`]).
pub const THROUGHPUT_EARLY_GROUP_ROWS: u64 = 1 << 17;

/// Build rows per key value from which [`AdapterOptions::throughput`]
/// addresses a CPU hash join build directly
/// ([`AdapterOptions::with_direct_join_density`]): at most 100 bytes of table
/// per build row, where a hash table takes about 30.
pub const THROUGHPUT_DIRECT_JOIN_DENSITY: f64 = 0.04;

/// Snapshot rows from which [`AdapterOptions::throughput`] orders a filter's
/// conjuncts by their sampled cost ([`AdapterOptions::with_filter_order`]).
/// A stage saves a few nanoseconds a row: on TPC-H SF10's part table (2
/// million rows) Q2 took about 1 ms longer with its stages, for the planning
/// and the second filter.
pub const THROUGHPUT_FILTER_ORDER_ROWS: u64 = 4 << 20;

/// Input rows from which [`AdapterOptions::throughput`] runs a CPU GROUP BY on
/// integer or string keys as a radix aggregate
/// ([`AdapterOptions::with_radix_aggregates`]).
pub const THROUGHPUT_RADIX_AGGREGATE_ROWS: u64 = 1 << 20;

/// Input rows from which [`AdapterOptions::throughput`] sorts with a radix
/// sort ([`AdapterOptions::with_radix_sorts`]).
pub const THROUGHPUT_RADIX_SORT_ROWS: u64 = 1 << 16;

/// Input rows from which [`AdapterOptions::throughput`] runs a CPU aggregate
/// with few groups in one pass with what is below it
/// ([`AdapterOptions::with_fused_aggregates`]).
pub const THROUGHPUT_FUSED_AGGREGATE_ROWS: u64 = 1 << 16;

/// Rows of a Parquet table from which [`AdapterOptions::throughput`] caches the
/// decimals that joins only take along in fewer bytes
/// ([`AdapterOptions::with_narrow_payloads`]).
pub const THROUGHPUT_NARROW_PAYLOAD_ROWS: u64 = 1 << 16;

/// Rows per global aggregate request in [`AdapterOptions::throughput`].
pub const THROUGHPUT_AGGREGATE_REQUEST_ROWS: usize = 1 << 17;

/// Input rows below which [`AdapterOptions::throughput`] keeps fragments on CPU
/// on the native Metal runtime. Measured on Apple M1 for the F6 global
/// aggregate (one batch, one partition): Metal / DataFusion CPU was 1.4-1.7x
/// from 4K to 64K rows, about 1.0x (20% NULLs) and 1.35x (no NULLs) at 256K,
/// and 0.68x / 1.06x at 512K.
pub const THROUGHPUT_MIN_DEVICE_ROWS: u64 = 512 * 1024;

/// Proven groups bound above which [`AdapterOptions::throughput`] keeps a
/// GROUP BY on CPU, unless [`THROUGHPUT_LARGE_GROUP_ROWS`] places it. Measured
/// on Apple M1 with `bench_group_by` (6M rows, one partition): the device SQL
/// GROUP BY took 0.45x DataFusion's time at 16K groups, 0.37x at 256K, 0.52x
/// at 512K, 0.87x at 1M and 1.15x at 2M; past the table cap it also spills to
/// the host. The bound is an upper bound, so a query placed on CPU by it may
/// have fewer groups.
pub const THROUGHPUT_MAX_DEVICE_GROUPS: u64 = 1 << 20;

/// Input rows per group at which [`AdapterOptions::throughput`] places a
/// GROUP BY whose groups bound exceeds [`THROUGHPUT_MAX_DEVICE_GROUPS`] but
/// fits the table cap, [`crate::MAX_GROUPS`]. On TPC-H SF 10 with 8
/// partitions, 2M groups over 60M rows (Q17, 30 rows per group) took 27% less
/// time on the device, and over 8M rows (Q2 and Q11, 4 per group) 15-18%
/// more; `bench_group_by` had the device slower at 3 rows per group (6M rows,
/// 2M groups) and faster at 6 (1M groups) (`docs/experiments/roadmap-2026-12.md`).
pub const THROUGHPUT_LARGE_GROUP_ROWS: u64 = 8;

/// Add the adapter after the builder's standard physical optimizer rules, then
/// validate the resulting properties. Does not replace the default rule set.
pub fn register(
    mut builder: SessionStateBuilder,
    mut options: AdapterOptions,
) -> SessionStateBuilder {
    if !options.enabled {
        return builder;
    }
    // Before the pool's planner, which plans a query again with this one.
    if options.checked_integers {
        builder = checked::install(builder);
    }
    let pool = builder
        .runtime_env()
        .as_ref()
        .and_then(|env| QueryPool::of(&env.memory_pool));
    if let Some(pool) = &pool {
        builder = admission::install(builder, pool.clone());
        pool::attach(pool, &options);
    }
    // Under a QueryPool, a build that does not fit runs again without one.
    if !(pool.is_some() || unlimited_memory(&mut builder)) || own_direct_joins(&mut builder) {
        options = options.with_direct_join_density(0.0);
    }
    builder = string_agg::install(fixes::install(wide::install(builder)));
    builder = builder.with_physical_optimizer_rule(Arc::new(yields::YieldRule));
    if options.native_grouped_distinct {
        builder = distinct::install(builder);
    }
    if options.scalar_subquery_joins
        && options
            .rewrites
            .result_cache
            .as_ref()
            .is_some_and(|c| c.enabled())
    {
        builder = scalar::install(builder);
    }
    let rewrites = &options.rewrites;
    #[cfg(feature = "parquet")]
    if rewrites.fused_aggregates > 0 {
        builder = parquet::mark_fused_scans(builder, rewrites.fused_aggregates);
    }
    // After that one, whose marks it reads.
    #[cfg(feature = "parquet")]
    if rewrites.narrow_payloads > 0
        && (options.engine.as_ref())
            .is_none_or(|e| e.joins == Placement::Cpu || e.cost_model.is_some())
    {
        builder = parquet::mark_carried_columns(builder, rewrites.narrow_payloads);
    }
    if rewrites.late_columns > 0 {
        builder = late_columns::install(builder, rewrites.late_columns);
    }
    // After that one, whose aggregates group by fewer strings.
    if rewrites.early_groups > 0 {
        builder = early_groups::install(builder, rewrites.early_groups);
    }
    if rewrites.collected_builds > 0 {
        builder = collected::install(
            builder,
            rewrites.collected_builds,
            rewrites.key_filtered_builds,
            rewrites.join_domains.unwrap_or_else(|| {
                options
                    .engine
                    .as_ref()
                    .is_some_and(|e| e.joins == Placement::Device)
            }),
            rewrites.direct_join_density,
            rewrites.early_groups,
        );
    }
    if rewrites.direct_join_density > 0.0 {
        let mut config = builder.config().take().unwrap_or_default();
        config
            .options_mut()
            .execution
            .perfect_hash_join_min_key_density = rewrites.direct_join_density;
        builder = builder.with_config(config);
    }
    if let Some(policy) = options.batch_policy {
        let config = builder.config().take().unwrap_or_default();
        builder = builder.with_config(config.with_batch_size(policy.source_rows()));
    }
    builder = builder.with_physical_optimizer_rule(Arc::new(CubeRule { options }));
    #[cfg(target_arch = "wasm32")]
    {
        builder = builder.with_physical_optimizer_rule(Arc::new(yields::OneThreadRule));
    }
    builder
}

/// `state`, whose session was registered with `options`, without their device:
/// the same rewrites and operators on the CPU.
#[cfg(feature = "database")]
pub(crate) fn on_host(
    state: ::datafusion::execution::SessionState,
    options: &AdapterOptions,
) -> ::datafusion::execution::SessionState {
    let options = AdapterOptions {
        engine: None,
        ..options.clone()
    };
    let host: Arc<dyn PhysicalOptimizerRule + Send + Sync> = Arc::new(CubeRule { options });
    let rules = state.physical_optimizers().iter();
    let rules = rules
        .map(|rule| match rule.name() == host.name() {
            true => host.clone(),
            false => rule.clone(),
        })
        .collect();
    SessionStateBuilder::new_from_existing(state)
        .with_physical_optimizer_rules(rules)
        .build()
}

/// What tells queries apart, constants and spaces aside: a hash of the other
/// tokens. None for text that has none.
pub fn query_shape(sql: &str) -> Option<u64> {
    use ::datafusion::sql::sqlparser::{
        dialect::GenericDialect,
        tokenizer::{Token, Tokenizer},
    };
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    for token in Tokenizer::new(&GenericDialect {}, sql).tokenize().ok()? {
        match token {
            Token::Whitespace(_) => {}
            Token::Number(..) | Token::SingleQuotedString(_) => 0_u8.hash(&mut hash),
            token => token.hash(&mut hash),
        }
    }
    Some(hash.finish())
}

/// Whether any operator of `plan` runs on a device.
pub fn uses_device(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<CubeExec>()
        || plan.is::<CubeAggregateExec>()
        || plan.is::<CubeGroupAggregateExec>()
        || plan.is::<CubeHashJoinExec>()
        || plan.children().into_iter().any(uses_device)
}

/// Whether the session's memory pool has no limit. DataFusion fails a query
/// whose directly addressed build does not fit the pool, where the smaller
/// hash table might have.
fn unlimited_memory(builder: &mut SessionStateBuilder) -> bool {
    use ::datafusion::execution::memory_pool::MemoryLimit;
    builder
        .runtime_env()
        .as_ref()
        .is_none_or(|env| matches!(env.memory_pool.memory_limit(), MemoryLimit::Infinite))
}

/// Whether the session already chose which builds to address directly.
fn own_direct_joins(builder: &mut SessionStateBuilder) -> bool {
    let default = ::datafusion::common::config::ExecutionOptions::default();
    builder.config().as_ref().is_some_and(|config| {
        let own = &config.options().execution;
        own.perfect_hash_join_min_key_density != default.perfect_hash_join_min_key_density
            || own.perfect_hash_join_small_build_threshold
                != default.perfect_hash_join_small_build_threshold
    })
}

#[derive(Debug)]
struct CubeRule {
    options: AdapterOptions,
}

impl PhysicalOptimizerRule for CubeRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let _span = profile::planning_span("cuberel_rule");
        let mut capture = profile::Capture::start(&self.options);
        if self.options.placement_mode == PlacementMode::CpuOnly {
            return Ok(capture.finish(exec::restore_cpu(plan)?, "cpu_only"));
        }
        let measured = self
            .options
            .query_cost_model
            .as_ref()
            .and_then(|model| model.choice(&plan).map(|choice| (model, choice)));
        if let Some((model, choice)) = measured
            && choice.placement == Placement::Cpu
        {
            let plan = exec::restore_cpu(plan)?;
            model.remember_execution(&plan, choice);
            return Ok(capture.finish(plan, "measured_cpu"));
        }
        if self.options.placement_mode == PlacementMode::RequireCandidates {
            diagnostics::require(&placement_report(plan.clone(), &self.options)?)?;
        }
        let engine = self.options.engine.as_ref().map(|e| capture.engine(e));
        let rewrites = &self.options.rewrites;
        let result = rewrites.apply(plan, engine.as_ref(), &mut capture)?;
        if let Some((model, choice)) = measured {
            model.remember_execution(&result, choice);
        }
        Ok(capture.finish(
            result,
            if self.options.engine.is_some() {
                "native_operator"
            } else {
                "planning_only"
            },
        ))
    }

    fn name(&self) -> &str {
        "cuberel"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

#[cfg(all(test, any(feature = "cpu", feature = "metal")))]
mod preset_tests {
    use super::{AdapterOptions, AggregateCompletionMode, MAX_WINDOW_REQUESTS, Placement};
    use crate::{
        AggregateReadbackMode, AggregateReductionMode, Executor, InputUploadMode, InputValidityMode,
    };

    fn check(executor: Executor) {
        let options = AdapterOptions::throughput(executor);
        assert!(options.enabled);
        assert!(options.native_grouped_distinct);
        assert!(options.scalar_subquery_joins);
        assert!(
            !options
                .clone()
                .with_scalar_subquery_joins(false)
                .scalar_subquery_joins
        );
        assert!(
            !options
                .clone()
                .with_native_grouped_distinct(false)
                .native_grouped_distinct
        );
        let rewrites = options.rewrites.clone();
        let engine = options.engine.as_ref().expect("engine");
        let e = &engine.executor;
        assert_eq!(
            e.aggregate_reduction_mode(),
            AggregateReductionMode::MultiRow
        );
        assert_eq!(e.input_validity_mode(), InputValidityMode::Compact);
        assert_eq!(e.aggregate_readback_mode(), AggregateReadbackMode::Batched);
        assert_eq!(e.input_upload_mode(), InputUploadMode::Batched);
        assert_eq!(
            engine.aggregate_completion,
            AggregateCompletionMode::Windowed
        );
        assert_eq!(engine.aggregate_window_requests, MAX_WINDOW_REQUESTS);
        assert_eq!(
            engine.aggregate_request_rows,
            super::THROUGHPUT_AGGREGATE_REQUEST_ROWS
        );
        assert_eq!(engine.row_fragments, Placement::Cpu);
        let placement = if e.client.name() == "metal" {
            Placement::Device
        } else {
            Placement::Cpu
        };
        assert_eq!(engine.group_aggregates, placement);
        assert_eq!(engine.joins, placement);
        assert_eq!(engine.cost_model.is_some(), e.client.name() == "metal");
        let min_rows = if e.client.name() == "metal" {
            super::THROUGHPUT_MIN_DEVICE_ROWS
        } else {
            0
        };
        assert_eq!(engine.min_device_rows, min_rows);
        assert_eq!(
            engine.max_device_groups,
            super::THROUGHPUT_MAX_DEVICE_GROUPS
        );
        assert!(!engine.partitioned_joins);
        assert!(engine.partitioned_semi_joins);
        assert!(!engine.scan_semi_joins);
        assert!(rewrites.magic_sets);
        assert_eq!(rewrites.join_domains, Some(true));
        assert_eq!(
            rewrites.collected_builds,
            super::THROUGHPUT_COLLECTED_BUILD_ROWS
        );
        assert_eq!(
            rewrites.key_filtered_builds,
            super::THROUGHPUT_KEY_FILTERED_BUILD_ROWS
        );
        assert_eq!(
            rewrites.direct_join_density,
            super::THROUGHPUT_DIRECT_JOIN_DENSITY
        );
        assert_eq!(rewrites.key_bitmaps, super::THROUGHPUT_KEY_BITMAP_ROWS);
        assert_eq!(rewrites.late_columns, super::THROUGHPUT_LATE_COLUMN_ROWS);
        assert_eq!(rewrites.early_groups, super::THROUGHPUT_EARLY_GROUP_ROWS);
        assert_eq!(
            rewrites.balanced_scans,
            super::THROUGHPUT_BALANCED_SCAN_ROWS
        );
        assert_eq!(rewrites.radix_sorts, super::THROUGHPUT_RADIX_SORT_ROWS);
        assert!(rewrites.direct_windows);
        assert!(rewrites.direct_recursion);
        assert_eq!(rewrites.filter_order, super::THROUGHPUT_FILTER_ORDER_ROWS);
        assert_eq!(
            rewrites.fused_aggregates,
            super::THROUGHPUT_FUSED_AGGREGATE_ROWS
        );
        assert_eq!(
            rewrites.narrow_payloads,
            super::THROUGHPUT_NARROW_PAYLOAD_ROWS
        );
        assert_eq!(
            engine.filter_order_rows,
            super::THROUGHPUT_FILTER_ORDER_ROWS
        );
        assert_eq!(engine.large_group_rows, super::THROUGHPUT_LARGE_GROUP_ROWS);
        // Later builder calls still override one setting.
        let options = options
            .with_row_fragment_placement(Placement::Device)
            .with_min_device_rows(7)
            .with_max_device_groups(0)
            .with_partitioned_joins(true);
        let engine = options.engine.unwrap();
        assert_eq!(engine.row_fragments, Placement::Device);
        assert_eq!(engine.min_device_rows, 7);
        assert_eq!(engine.max_device_groups, 0);
        assert!(engine.partitioned_joins);
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_throughput_preset_sets_verified_modes() {
        check(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap());
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_throughput_preset_sets_verified_modes() {
        check(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap());
    }
}
