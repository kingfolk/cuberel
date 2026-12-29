//! Placement cost model (`docs/experiments/roadmap-2026-12.md`, 阶段 3 and 阶段 4): estimated
//! device and CPU milliseconds of a GROUP BY, a hash join (inner, or semi or
//! anti without a join filter) or a global aggregate over a streamed input,
//! from estimated rows ([`super::estimate`]). The operator goes to the device when its device
//! estimate is lower by [`CostModel::device_margin`].
//!
//! Coefficients come from `examples/calibrate_cost` through
//! `benchmarks/compare/calibrate.py`, which times synthetic micro queries on
//! this machine with the operator on each side and fits linear functions of
//! the estimated rows (see [`CostModel`]). The measurement includes the GPU as one shared queue: every
//! partition of the operator submits to it while DataFusion runs its
//! partitions in parallel. Two different device operators running at once
//! are not modeled; each is estimated as if it ran alone.
use super::{estimate, global::row_bound};
use ::datafusion::{
    common::JoinType,
    physical_plan::{
        ExecutionPlan, ExecutionPlanProperties,
        coalesce_partitions::CoalescePartitionsExec,
        joins::{HashJoinExec, PartitionMode},
    },
};
use serde_json::{Value, json};
use std::{fmt, ops::RangeInclusive, sync::Arc};

/// Milliseconds as `fixed_ms + Σ per_million[i] × feature[i] / 10⁶`, at
/// least zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Linear {
    pub fixed_ms: f64,
    pub per_million: [f64; 3],
}
impl Linear {
    fn ms(&self, features: [f64; 3]) -> f64 {
        let variable: f64 = self
            .per_million
            .iter()
            .zip(features)
            .map(|(c, f)| c * f / 1e6)
            .sum();
        (self.fixed_ms + variable).max(0.0)
    }
}

/// One operator class's device and CPU cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sides {
    pub device: Linear,
    pub cpu: Linear,
}

/// The cost of an aggregate that may read a table snapshot, whose uploads the
/// input cache keeps across queries: `device` uploads its input, `resident`
/// finds it on the device. `narrow` is the CPU's over a snapshot whose columns
/// are kept in fewer bytes than their types take, for this aggregate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScanSides {
    pub device: Linear,
    pub resident: Linear,
    pub cpu: Linear,
    pub narrow: Linear,
}

impl ScanSides {
    /// The CPU's cost over a snapshot kept `narrow` or not.
    fn on_cpu(&self, narrow: bool) -> &Linear {
        match narrow {
            true => &self.narrow,
            false => &self.cpu,
        }
    }
}

/// GROUP BY cost at one calibrated groups count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupPoint {
    pub groups: u64,
    pub sides: ScanSides,
}

/// What an aggregate computes and reads, beyond its input's rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Workload {
    /// SQL aggregate expressions, which the CPU evaluates.
    pub(crate) sql_aggregates: usize,
    /// Device aggregates: an exact SUM or AVG takes up to three.
    pub(crate) device_aggregates: usize,
    /// Input columns read, which the device uploads and loads.
    pub(crate) columns: usize,
    /// Comparisons and arithmetic in the filters, projections and arguments,
    /// which the CPU evaluates one array at a time.
    pub(crate) operations: usize,
    /// The fraction of the input expected to be resident on the device: what
    /// the input cache can hold of a table snapshot, zero for any other input
    /// or without a cache. The first query over a snapshot uploads it all the
    /// same; placing by the steady state is what lets it become resident.
    pub(crate) resident: f64,
    /// Whether the input's columns are stored in fewer bytes than their types
    /// take ([`super::narrow`]).
    pub(crate) narrow: bool,
    /// The part of the rows that a GROUP BY's filters pass.
    pub(crate) kept: f64,
    /// GROUP BY keys that are strings longer than a view holds itself, on
    /// average over the rows that pass. The CPU follows each to its bytes, the
    /// device reads codes. Before a key's values are known, any string.
    pub(crate) strings: f64,
    /// The alternative CPU filter plan when the throughput preset stages it.
    pub(crate) staged_filter: Option<StagedFilterWork>,
}

/// What a star aggregate ([`super::star`]) computes and reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StarWork {
    /// Rows of the large table.
    pub(crate) rows: f64,
    /// Keys looked up: a row that the filter or one small table drops is not
    /// looked up in the next.
    pub(crate) looked: f64,
    /// Rows left to aggregate.
    pub(crate) kept: f64,
    /// Whether a filter tests the rows of the large table first.
    pub(crate) filtered: bool,
    /// As in [`Workload`].
    pub(crate) columns: usize,
    pub(crate) sql_aggregates: usize,
    pub(crate) device_aggregates: usize,
    pub(crate) resident: f64,
    pub(crate) narrow: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StagedFilterWork {
    pub(crate) ns_per_row: f64,
    pub(crate) kept_fraction: f64,
    /// Comparisons and arithmetic above the filter, performed only on rows
    /// that pass it.
    pub(crate) remaining_operations: usize,
}

/// Calibrated cost functions over estimated rows:
///
/// - `group`: points in increasing groups order. A GROUP BY's per-row cost
///   depends on its groups far from linearly (a few groups contend, and
///   large tables leave the caches), so each point is its own linear
///   function of input rows, the rows its filters pass times aggregates
///   (device aggregates on the device, SQL ones on the CPU) and those rows
///   (device) or those rows times its keys that are long strings (CPU), and an
///   estimate interpolates the two points around its groups in log2 groups
///   (the outermost points apply beyond).
/// - `collect_left_join` and `partitioned_join` (inner joins),
///   `collect_left_outer_join` and `partitioned_outer_join` (left and right
///   ones), and `collect_left_semi_join` and `partitioned_semi_join` (semi and
///   anti joins): probe rows, build rows (after the build side's filters),
///   output rows. For `collect_left_outer_join` the last are probe rows times
///   how often the build rows double beyond 2^18, where their table leaves
///   the caches. A device join runs while the CPU filters its probe rows: the
///   time of that, as a sample tells, is taken off its estimate. Joins
///   [`covers_join`] excludes keep the thresholds.
/// - `streamed_global`: a global aggregate whose input is not a table
///   snapshot (see [`super::global::GlobalPlan::snapshot`]), over input rows
///   and input rows times aggregates.
/// - `snapshot_global`: one that reads a table snapshot, over the same and
///   input rows times columns read (device) or times comparisons and
///   arithmetic operations (CPU): these do most of the work.
/// - `star`: an aggregate over the joins of a table snapshot with small tables
///   ([`super::star`]): the keys looked up, the rows left times aggregates, and
///   input rows times columns read (device) or the input rows that a filter
///   tests first (CPU), whose time depends little on how many comparisons it
///   has. Reading the small tables, which both sides do alike, is left out.
///
/// An aggregate over a table snapshot is estimated between uploading its
/// input and finding it resident, by how much of it the input cache holds.
///
/// `device_margin`: the device gets an operator only when its estimate times
/// this is at most the CPU estimate. The fits are off by about 15% on their
/// own samples, and row estimates through joins and unsampled filters are
/// rougher still.
///
/// `device_gain_ms`: what the device has to save as well. Less is within the
/// error of the estimates, and compiling a new operator's kernels takes longer.
#[derive(Clone, Debug, PartialEq)]
pub struct CostModel {
    pub group: Vec<GroupPoint>,
    pub collect_left_join: Sides,
    pub partitioned_join: Sides,
    pub collect_left_outer_join: Sides,
    pub partitioned_outer_join: Sides,
    pub collect_left_semi_join: Sides,
    pub partitioned_semi_join: Sides,
    pub streamed_global: Sides,
    pub snapshot_global: ScanSides,
    pub star: ScanSides,
    pub device_margin: f64,
    pub device_gain_ms: f64,
    /// Input partitions of the calibration. DataFusion runs an operator's
    /// partitions in parallel: one with fewer input partitions has its CPU
    /// estimate scaled up by this over its partitions.
    pub partitions: usize,
}

impl Default for CostModel {
    /// Apple M1 (4 performance and 4 efficiency cores), Metal, 8 partitions:
    /// `benchmarks/compare/cost-m1.json`.
    // A measured coefficient may happen to be near a constant.
    #[allow(clippy::approx_constant)]
    fn default() -> Self {
        include!("cost_m1.rs")
    }
}

/// The two estimates for one candidate, and the features they used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostEstimate {
    /// See [`CostModel::device_margin`].
    pub device_margin: f64,
    /// See [`CostModel::device_gain_ms`].
    pub device_gain_ms: f64,
    /// What each feature counts; an empty name is unused.
    pub names: [&'static str; 3],
    pub features: [f64; 3],
    pub device_ms: f64,
    pub cpu_ms: f64,
}
impl CostEstimate {
    /// Whether the device estimate wins by the model's margin and least gain.
    pub fn device(&self) -> bool {
        self.device_ms * self.device_margin <= self.cpu_ms
            && self.cpu_ms - self.device_ms >= self.device_gain_ms
    }
    pub(crate) fn json(&self) -> Value {
        let mut v = json!({"device_ms": round(self.device_ms), "cpu_ms": round(self.cpu_ms)});
        for (name, f) in self.names.iter().zip(self.features) {
            if !name.is_empty() {
                v[*name] = json!(f.round() as u64);
            }
        }
        v
    }
}
impl fmt::Display for CostEstimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cost=device {:.1} ms / cpu {:.1} ms",
            self.device_ms, self.cpu_ms
        )?;
        for (name, v) in self.names.iter().zip(self.features) {
            if !name.is_empty() {
                write!(f, " {name}={}", v.round() as u64)?;
            }
        }
        Ok(())
    }
}

fn round(ms: f64) -> f64 {
    (ms * 10.0).round() / 10.0
}

const GROUP_FEATURES: [&str; 3] = ["rows", "resident_percent", "groups"];
const JOIN_FEATURES: [&str; 3] = ["probe_rows", "build_rows", "output_rows"];
const OUTER_FEATURES: [&str; 3] = ["probe_rows", "build_rows", "far_rows"];
/// Build rows whose table still fits the caches.
const NEAR_ROWS: f64 = (1 << 18) as f64;
/// The part of a device join's time that it needs the CPU for: 51 of 121 ms
/// in TPC-H Q13 at scale factor 10.
const JOIN_ON_CPU: f64 = 0.4;
const GLOBAL_FEATURES: [&str; 3] = ["rows", "resident_percent", ""];
const STAR_FEATURES: [&str; 3] = ["looked_up", "resident_percent", "kept_rows"];

/// Probe rows up to which a semi or anti join that outputs build rows has the
/// estimate of one that outputs probe rows: what a device join costs whatever
/// its rows is most of the time of these.
const FEW_PROBES: f64 = (1 << 20) as f64;

/// Whether `join` is a `Partitioned` semi or anti join that outputs its build
/// rows, without a join filter.
fn outputs_build(join: &HashJoinExec) -> bool {
    matches!(join.join_type(), JoinType::LeftSemi | JoinType::LeftAnti)
        && join.partition_mode() == &PartitionMode::Partitioned
        && join.filter().is_none()
}

/// The kinds of joins with cost functions of their own (see [`CostModel`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum JoinKind {
    Inner,
    Outer,
    /// A semi or anti join.
    Semi,
}

/// The kind of `join`; `None` when the model does not cover it.
///
/// A join filter is evaluated per candidate pair on either side, which the
/// estimate leaves out.
///
/// Not covered: full and mark joins, `Partitioned` semi and anti joins with a
/// join filter, and
/// those that output build rows (`LeftSemi`, `LeftAnti`). For the latter the
/// calibration puts the CPU ahead at TPC-H Q22's size (420K build, 15M
/// probe rows), but in Q22 the device join takes about 13 ms less per run
/// (`docs/experiments/roadmap-2026-12.md`, 阶段 4); until that is understood they keep
/// the thresholds, but for those of few probe rows ([`FEW_PROBES`]).
pub(crate) fn covers_join(join: &HashJoinExec) -> Option<JoinKind> {
    match join.join_type() {
        JoinType::Inner => Some(JoinKind::Inner),
        JoinType::Left | JoinType::Right => Some(JoinKind::Outer),
        JoinType::LeftSemi | JoinType::LeftAnti
            if join.partition_mode() == &PartitionMode::Partitioned =>
        {
            None
        }
        _ if join.filter().is_some() && join.partition_mode() == &PartitionMode::Partitioned => {
            None
        }
        JoinType::LeftSemi | JoinType::RightSemi | JoinType::LeftAnti | JoinType::RightAnti => {
            Some(JoinKind::Semi)
        }
        _ => None,
    }
}

/// The estimate that comes nearest to favoring the device, when there are
/// estimates and all of them favor the CPU.
fn nearest_cpu(costs: impl Iterator<Item = Option<CostEstimate>>) -> Option<CostEstimate> {
    let gap = |c: &CostEstimate| c.device_ms * c.device_margin - c.cpu_ms;
    let mut nearest: Option<CostEstimate> = None;
    for cost in costs {
        let cost = cost.filter(|c| !c.device())?;
        if nearest.is_none_or(|n| gap(&cost) < gap(&n)) {
            nearest = Some(cost);
        }
    }
    nearest
}

impl CostModel {
    fn estimate(
        &self,
        sides: &Sides,
        names: [&'static str; 3],
        features: [f64; 3],
    ) -> CostEstimate {
        CostEstimate {
            device_margin: self.device_margin,
            device_gain_ms: self.device_gain_ms,
            names,
            features,
            device_ms: sides.device.ms(features),
            cpu_ms: sides.cpu.ms(features),
        }
    }

    /// See [`Self::partitions`]. A device region merges its input's
    /// partitions itself; the CPU operator reads them as they are.
    /// `fixed_ms`, the part of the CPU estimate that does not depend on rows,
    /// does not scale: else a few rows in one partition would seem slow.
    fn serial(
        &self,
        mut cost: CostEstimate,
        fixed_ms: f64,
        input: &Arc<dyn ExecutionPlan>,
    ) -> CostEstimate {
        let input = match input.downcast_ref::<CoalescePartitionsExec>() {
            Some(merge) => merge.input(),
            None => input,
        };
        let parts = input.output_partitioning().partition_count().max(1);
        if parts < self.partitions {
            let rows_ms = (cost.cpu_ms - fixed_ms).max(0.0);
            cost.cpu_ms = fixed_ms + rows_ms * self.partitions as f64 / parts as f64;
        }
        cost
    }

    /// The device and CPU milliseconds of an aggregate over `rows`.
    fn scan(sides: &ScanSides, rows: f64, work: &Workload) -> (f64, f64) {
        let per_row =
            |aggregates: usize, third: usize| [rows, rows * aggregates as f64, rows * third as f64];
        Self::both(
            sides,
            per_row(work.device_aggregates, work.columns),
            per_row(work.sql_aggregates, work.operations),
            work,
        )
    }

    /// The same of a GROUP BY: what every row read costs, and what only those
    /// that pass the filters do. One without aggregates, such as DISTINCT, is
    /// charged for one: every sample has some, so what finding a row's group
    /// costs is part of theirs.
    fn grouped(sides: &ScanSides, rows: f64, work: &Workload) -> (f64, f64) {
        let kept = rows * work.kept;
        let aggregates = |count: usize| kept * count.max(1) as f64;
        let device = [rows, aggregates(work.device_aggregates), kept];
        let cpu = [rows, aggregates(work.sql_aggregates), kept * work.strings];
        Self::both(sides, device, cpu, work)
    }

    fn both(sides: &ScanSides, device: [f64; 3], cpu: [f64; 3], work: &Workload) -> (f64, f64) {
        let (upload, resident) = (sides.device.ms(device), sides.resident.ms(device));
        (
            upload + work.resident * (resident - upload),
            sides.on_cpu(work.narrow).ms(cpu),
        )
    }

    /// A GROUP BY reading `input` with at most `groups_bound` groups.
    pub(crate) fn group(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        groups_bound: u64,
        work: &Workload,
    ) -> Option<CostEstimate> {
        let rows = estimate::rows(input)?;
        let groups = (rows * work.kept).min(groups_bound as f64).max(1.0);
        self.group_at(input, rows, groups, work)
    }

    fn group_at(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        rows: f64,
        groups: f64,
        work: &Workload,
    ) -> Option<CostEstimate> {
        let first = self.group.first()?;
        let upper = self.group.iter().position(|p| p.groups as f64 >= groups);
        let (low, high) = match upper {
            None => (self.group.last()?, self.group.last()?),
            Some(0) => (first, first),
            Some(i) => (&self.group[i - 1], &self.group[i]),
        };
        let (a, b) = (
            Self::grouped(&low.sides, rows, work),
            Self::grouped(&high.sides, rows, work),
        );
        let span = (high.groups as f64).log2() - (low.groups as f64).log2();
        let t = if span > 0.0 {
            (groups.log2() - (low.groups as f64).log2()) / span
        } else {
            0.0
        };
        let cost = CostEstimate {
            device_margin: self.device_margin,
            device_gain_ms: self.device_gain_ms,
            names: GROUP_FEATURES,
            features: [rows, work.resident * 100.0, groups],
            device_ms: a.0 + t * (b.0 - a.0),
            cpu_ms: a.1 + t * (b.1 - a.1),
        };
        let fixed = |point: &GroupPoint| point.sides.on_cpu(work.narrow).fixed_ms;
        let (low, high) = (fixed(low), fixed(high));
        Some(self.serial(cost, low + t * (high - low), input))
    }

    /// The workloads an aggregate may turn out to have: `aggregates` device
    /// aggregates, up to `work.columns` columns read, and none or all of a
    /// snapshot's input resident (when `work.resident` is not zero). The
    /// estimates are linear in each, so the ends decide for all between.
    fn workloads(
        work: Workload,
        aggregates: RangeInclusive<usize>,
    ) -> impl Iterator<Item = Workload> {
        let most = f64::from(u8::from(work.resident > 0.0));
        aggregates.flat_map(move |device_aggregates| {
            let ends = [
                (1, 0.0),
                (1, most),
                (work.columns, 0.0),
                (work.columns, most),
            ];
            ends.into_iter().map(move |(columns, resident)| Workload {
                device_aggregates,
                columns,
                resident,
                ..work
            })
        })
    }

    /// The estimate nearest to favoring the device when [`Self::group`]
    /// would favor the CPU for every `groups_bound` in `groups`, every
    /// device aggregates count in `aggregates` and, when `work.resident` is
    /// not zero, every resident fraction; `None` when some of them may
    /// favor the device. `rows` is [`estimate::rows`] of `input`.
    ///
    /// These depend on value ranges and dictionaries, whose scans of
    /// whole snapshot columns cost more than most operators they would
    /// place: this answers before them. Between two calibrated points the
    /// estimates are linear in log2 groups, so the points and the two ends
    /// decide for all counts between.
    pub(crate) fn group_on_cpu(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        rows: f64,
        groups: RangeInclusive<f64>,
        aggregates: RangeInclusive<usize>,
        work: Workload,
    ) -> Option<CostEstimate> {
        let clamp = |g: f64| (rows * work.kept).min(g).max(1.0);
        let (min, max) = (clamp(*groups.start()), clamp(*groups.end()));
        let points = self.group.iter().map(|p| p.groups as f64);
        let groups: Vec<f64> = points
            .filter(|g| (min..max).contains(g))
            .chain([min, max])
            .collect();
        let mut nearest = nearest_cpu(Self::workloads(work, aggregates).flat_map(|w| {
            groups
                .iter()
                .map(move |&g| self.group_at(input, rows, g, &w))
        }))?;
        nearest.names[2] = "most_favorable_groups";
        Some(nearest)
    }

    /// A hash join; `None` for one the model does not cover
    /// ([`covers_join`]).
    pub(crate) fn join(&self, plan: &Arc<dyn ExecutionPlan>) -> Option<CostEstimate> {
        let join = plan.downcast_ref::<HashJoinExec>()?;
        let few = || estimate::rows(join.right()).is_some_and(|rows| rows <= FEW_PROBES);
        let kind =
            covers_join(join).or_else(|| (outputs_build(join) && few()).then_some(JoinKind::Semi));
        let (collect_left, partitioned) = match kind? {
            JoinKind::Inner => (&self.collect_left_join, &self.partitioned_join),
            JoinKind::Outer => (&self.collect_left_outer_join, &self.partitioned_outer_join),
            JoinKind::Semi => (&self.collect_left_semi_join, &self.partitioned_semi_join),
        };
        let sides = match join.partition_mode() {
            PartitionMode::CollectLeft => collect_left,
            PartitionMode::Partitioned => partitioned,
            PartitionMode::Auto => return None,
        };
        let build = estimate::rows(join.left())?;
        let probe = estimate::rows(join.right())?;
        let out = estimate::rows(plan).or_else(|| row_bound(plan, 0).ok().map(|b| b as f64))?;
        let (names, last) = if std::ptr::eq(sides, &self.collect_left_outer_join) {
            // It outputs its probe rows and few others. What its time also
            // depends on is how far beyond the caches they look.
            let far = (build / NEAR_ROWS).log2().max(0.0);
            (OUTER_FEATURES, probe * far)
        } else {
            (JOIN_FEATURES, out)
        };
        let cost = self.estimate(sides, names, [probe, build, last]);
        let mut cost = self.serial(cost, sides.cpu.fixed_ms, join.right());
        // The calibration joins rows that cost nothing to read. While the CPU
        // filters them, the device joins those before, where a join on the
        // CPU has to wait for its turn. Timing the filters takes time too, so
        // only if it can change the outcome.
        let least = cost.device_ms * JOIN_ON_CPU;
        if !cost.device() && least * cost.device_margin <= cost.cpu_ms {
            let filters = estimate::filters_ms(join.right()) / self.partitions.max(1) as f64;
            cost.device_ms = (cost.device_ms - filters).max(least);
        }
        Some(cost)
    }

    /// A global aggregate over `input`, a table `snapshot` or a streamed one.
    pub(crate) fn global(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        snapshot: bool,
        work: &Workload,
    ) -> Option<CostEstimate> {
        Some(self.global_at(input, snapshot, estimate::rows(input)?, work))
    }

    fn global_at(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        snapshot: bool,
        rows: f64,
        work: &Workload,
    ) -> CostEstimate {
        let streamed = ScanSides {
            device: self.streamed_global.device,
            resident: self.streamed_global.device,
            cpu: self.streamed_global.cpu,
            narrow: self.streamed_global.cpu,
        };
        let sides = if snapshot {
            &self.snapshot_global
        } else {
            &streamed
        };
        let (device_ms, mut cpu_ms) = Self::scan(sides, rows, work);
        if snapshot && let Some(filter) = work.staged_filter {
            // The calibrated dense expression count charges every filter and
            // aggregate argument on all rows. A staged CPU filter instead
            // measures its selective pipeline; only its output is aggregated.
            let kept = rows * filter.kept_fraction;
            let aggregate_ms = sides.cpu.ms([
                kept,
                kept * work.sql_aggregates as f64,
                kept * filter.remaining_operations as f64,
            ]);
            let staged_ms =
                aggregate_ms + rows * filter.ns_per_row / (self.partitions.max(1) as f64 * 1e6);
            cpu_ms = cpu_ms.min(staged_ms);
        }
        let cost = CostEstimate {
            device_margin: self.device_margin,
            device_gain_ms: self.device_gain_ms,
            names: GLOBAL_FEATURES,
            features: [rows, work.resident * 100.0, 0.0],
            device_ms,
            cpu_ms,
        };
        self.serial(cost, sides.on_cpu(work.narrow).fixed_ms, input)
    }

    /// A star aggregate whose large table is `input`.
    pub(crate) fn star(&self, input: &Arc<dyn ExecutionPlan>, work: &StarWork) -> CostEstimate {
        let sides = &self.star;
        let device = [
            work.looked,
            work.kept * work.device_aggregates as f64,
            work.rows * work.columns as f64,
        ];
        let cpu = [
            work.looked,
            work.kept * work.sql_aggregates as f64,
            work.rows * f64::from(u8::from(work.filtered)),
        ];
        let (upload, resident) = (sides.device.ms(device), sides.resident.ms(device));
        let on_cpu = sides.on_cpu(work.narrow);
        let cost = CostEstimate {
            device_margin: self.device_margin,
            device_gain_ms: self.device_gain_ms,
            names: STAR_FEATURES,
            features: [work.looked, work.resident * 100.0, work.kept],
            device_ms: upload + work.resident * (resident - upload),
            cpu_ms: on_cpu.ms(cpu),
        };
        self.serial(cost, on_cpu.fixed_ms, input)
    }

    /// [`Self::group_on_cpu`] for [`Self::global`].
    pub(crate) fn global_on_cpu(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        snapshot: bool,
        rows: f64,
        aggregates: RangeInclusive<usize>,
        work: Workload,
    ) -> Option<CostEstimate> {
        nearest_cpu(
            Self::workloads(work, aggregates)
                .map(|w| Some(self.global_at(input, snapshot, rows, &w))),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_filter_cost_applies_only_to_snapshot_global() {
        use ::datafusion::physical_plan::empty::EmptyExec;
        let input: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::new(arrow_schema::Schema::empty())));
        let mut model = CostModel {
            partitions: 1,
            ..CostModel::default()
        };
        // The device wins against a CPU that computes everything on every row.
        model.snapshot_global.cpu.per_million = [0.1, 0.2, 0.5];
        let dense = Workload {
            sql_aggregates: 1,
            device_aggregates: 2,
            columns: 4,
            operations: 6,
            resident: 1.0,
            narrow: false,
            kept: 1.0,
            strings: 0.0,
            staged_filter: None,
        };
        let staged = Workload {
            staged_filter: Some(StagedFilterWork {
                ns_per_row: 0.5,
                kept_fraction: 0.02,
                remaining_operations: 1,
            }),
            ..dense
        };
        let rows = 60e6;
        let before = model.global_at(&input, true, rows, &dense);
        let after = model.global_at(&input, true, rows, &staged);
        assert_eq!(before.device_ms, after.device_ms);
        assert!(before.device());
        assert!(!after.device());
        // The device has to save a millisecond, however small its part is.
        let estimate = |device_ms, cpu_ms| CostEstimate {
            device_ms,
            cpu_ms,
            ..before
        };
        assert!(!estimate(0.1, 1.0).device());
        assert!(estimate(0.1, 1.2).device());
        assert_eq!(
            model.global_at(&input, false, rows, &dense),
            model.global_at(&input, false, rows, &staged)
        );
    }
    use ::datafusion::physical_plan::empty::EmptyExec;

    /// The early answer must agree with [`CostModel::group`] at every groups
    /// bound and aggregates count it covers.
    #[test]
    fn early_refusal_matches_every_estimate_it_covers() {
        let input: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::new(arrow_schema::Schema::empty())));
        let model = CostModel {
            partitions: 1,
            ..CostModel::default()
        };
        let (mut refused, mut open) = (0, 0);
        for rows in [0.5, 40.0, 5e4, 1e6, 3e6, 2e7, 6e7] {
            for (least, most) in [
                (1.0, f64::MAX),
                (1.0, 200.0),
                (3000.0, 9000.0),
                (65536.0, 65536.0),
                (1.5e6, 1e30),
            ] {
                for aggregates in [0..=0, 1..=3, 4..=12] {
                    for (resident, kept) in [(0.0, 1.0), (0.4, 1.0), (0.0, 0.05), (0.4, 0.05)] {
                        let work = |device_aggregates, resident| Workload {
                            sql_aggregates: 2,
                            device_aggregates,
                            columns: 3,
                            operations: 2,
                            resident,
                            narrow: false,
                            kept,
                            strings: 1.0,
                            staged_filter: None,
                        };
                        let early = model.group_on_cpu(
                            &input,
                            rows,
                            least..=most,
                            aggregates.clone(),
                            work(0, resident),
                        );
                        let mut device = false;
                        for aggregates in aggregates.clone() {
                            for step in 0..=400 {
                                // Geometric steps between the ends.
                                let (low, high) = (f64::ln(least), f64::ln(most.min(1e9)));
                                let bound = (low + (high - low) * f64::from(step) / 400.0).exp();
                                let groups = (rows * kept).min(bound).max(1.0);
                                let cost = model.group_at(
                                    &input,
                                    rows,
                                    groups,
                                    &work(aggregates, resident),
                                );
                                device |= cost.unwrap().device();
                            }
                        }
                        // Undecided when the device may win, if only at a point
                        // between two steps.
                        assert!(early.is_none() || !device, "{rows} {least} {most}");
                        refused += usize::from(early.is_some());
                        open += usize::from(early.is_none());
                    }
                }
            }
        }
        assert!(refused > 20 && open > 5, "{refused} {open}");
        let work = Workload {
            sql_aggregates: 1,
            device_aggregates: 1,
            columns: 1,
            operations: 2,
            resident: 0.0,
            narrow: false,
            kept: 1.0,
            strings: 0.0,
            staged_filter: None,
        };
        let global = model.global_on_cpu(&input, false, 1e6, 1..=3, work);
        assert!(!global.unwrap().device());
    }
}
