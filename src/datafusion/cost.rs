//! Placement cost model (`docs/roadmap-2026-12.md`, 阶段 3 and 阶段 4): estimated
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

/// GROUP BY cost at one calibrated groups count, over input rows and input
/// rows times aggregates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupPoint {
    pub groups: u64,
    pub sides: Sides,
}

/// Calibrated cost functions over estimated rows:
///
/// - `group`: points in increasing groups order. A GROUP BY's per-row cost
///   depends on its groups far from linearly (a few groups contend, and
///   large tables leave the caches), so each point is its own linear
///   function of input rows and input rows times aggregates, and an estimate
///   interpolates the two points around its groups in log2 groups (the
///   outermost points apply beyond). The third feature, groups, only picks
///   the points.
/// - `collect_left_join` and `partitioned_join` (inner joins), and
///   `collect_left_semi_join` and `partitioned_semi_join` (semi and anti
///   joins): probe rows, build rows (after the build side's filters),
///   output rows. A semi or anti join filter is evaluated per candidate
///   pair, which the calibration does not cover; such joins keep the
///   thresholds, as do the others [`covers_join`] lists.
/// - `streamed_global`: a global aggregate whose input is not a table
///   snapshot (see [`super::global::GlobalPlan::snapshot`]), over input rows
///   and input rows times aggregates. A snapshot's uploads stay in the input
///   cache across queries, which the calibration does not cover; such
///   aggregates keep the thresholds.
///
/// `device_margin`: the device gets an operator only when its estimate times
/// this is at most the CPU estimate. The fits are off by about 15% on their
/// own samples, and row estimates through joins and unsampled filters are
/// rougher still.
#[derive(Clone, Debug, PartialEq)]
pub struct CostModel {
    pub group: Vec<GroupPoint>,
    pub collect_left_join: Sides,
    pub partitioned_join: Sides,
    pub collect_left_semi_join: Sides,
    pub partitioned_semi_join: Sides,
    pub streamed_global: Sides,
    pub device_margin: f64,
    /// Input partitions of the calibration. DataFusion runs an operator's
    /// partitions in parallel: one with fewer input partitions has its CPU
    /// estimate scaled up by this over its partitions.
    pub partitions: usize,
}

impl Default for CostModel {
    /// Apple M1 (4 performance and 4 efficiency cores), Metal, 8 partitions:
    /// `benchmarks/compare/cost-m1.json`.
    fn default() -> Self {
        include!("cost_m1.rs")
    }
}

/// The two estimates for one candidate, and the features they used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostEstimate {
    /// See [`CostModel::device_margin`].
    pub device_margin: f64,
    /// What each feature counts; an empty name is unused.
    pub names: [&'static str; 3],
    pub features: [f64; 3],
    pub device_ms: f64,
    pub cpu_ms: f64,
}
impl CostEstimate {
    /// Whether the device estimate wins by the model's margin.
    pub fn device(&self) -> bool {
        self.device_ms * self.device_margin <= self.cpu_ms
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

const GROUP_FEATURES: [&str; 3] = ["rows", "", "groups"];
const JOIN_FEATURES: [&str; 3] = ["probe_rows", "build_rows", "output_rows"];
const GLOBAL_FEATURES: [&str; 3] = ["rows", "", ""];

/// The cost functions that cover `join` (see [`CostModel`]), by whether it
/// is a semi or anti join; `None` when the model does not cover it.
///
/// Not covered: semi and anti joins with a join filter, and `Partitioned`
/// ones that output build rows (`LeftSemi`, `LeftAnti`). For the latter the
/// calibration puts the CPU ahead at TPC-H Q22's size (420K build, 15M
/// probe rows), but in Q22 the device join takes about 13 ms less per run
/// (`docs/roadmap-2026-12.md`, 阶段 4); until that is understood they keep
/// the thresholds.
pub(crate) fn covers_join(join: &HashJoinExec) -> Option<bool> {
    match join.join_type() {
        JoinType::Inner => Some(false),
        _ if join.filter().is_some() => None,
        JoinType::LeftSemi | JoinType::LeftAnti
            if join.partition_mode() == &PartitionMode::Partitioned =>
        {
            None
        }
        JoinType::LeftSemi | JoinType::RightSemi | JoinType::LeftAnti | JoinType::RightAnti => {
            Some(true)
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
            names,
            features,
            device_ms: sides.device.ms(features),
            cpu_ms: sides.cpu.ms(features),
        }
    }

    /// See [`Self::partitions`]. A device region merges its input's
    /// partitions itself; the CPU operator reads them as they are.
    fn serial(&self, mut cost: CostEstimate, input: &Arc<dyn ExecutionPlan>) -> CostEstimate {
        let input = match input.downcast_ref::<CoalescePartitionsExec>() {
            Some(merge) => merge.input(),
            None => input,
        };
        let parts = input.output_partitioning().partition_count().max(1);
        if parts < self.partitions {
            cost.cpu_ms *= self.partitions as f64 / parts as f64;
        }
        cost
    }

    /// A GROUP BY reading `input` with at most `groups_bound` groups and
    /// `aggregates` aggregate expressions.
    pub(crate) fn group(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        groups_bound: u64,
        aggregates: usize,
    ) -> Option<CostEstimate> {
        let rows = estimate::rows(input)?;
        let groups = rows.min(groups_bound as f64).max(1.0);
        self.group_at(input, rows, groups, aggregates)
    }

    fn group_at(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        rows: f64,
        groups: f64,
        aggregates: usize,
    ) -> Option<CostEstimate> {
        let features = [rows, rows * aggregates as f64, groups];
        let at = |p: &GroupPoint| self.estimate(&p.sides, GROUP_FEATURES, features);
        let first = self.group.first()?;
        let upper = self.group.iter().position(|p| p.groups as f64 >= groups);
        let (low, high) = match upper {
            None => (self.group.last()?, self.group.last()?),
            Some(0) => (first, first),
            Some(i) => (&self.group[i - 1], &self.group[i]),
        };
        let (a, b) = (at(low), at(high));
        let span = (high.groups as f64).log2() - (low.groups as f64).log2();
        let t = if span > 0.0 {
            (groups.log2() - (low.groups as f64).log2()) / span
        } else {
            0.0
        };
        let cost = CostEstimate {
            device_margin: self.device_margin,
            names: GROUP_FEATURES,
            features,
            device_ms: a.device_ms + t * (b.device_ms - a.device_ms),
            cpu_ms: a.cpu_ms + t * (b.cpu_ms - a.cpu_ms),
        };
        Some(self.serial(cost, input))
    }

    /// The estimate nearest to favoring the device when [`Self::group`]
    /// would favor the CPU for every `groups_bound` in `groups` and every
    /// aggregates count in `aggregates`; `None` when some count may
    /// favor the device. `rows` is [`estimate::rows`] of `input`.
    ///
    /// The counts depend on value ranges and dictionaries, whose scans of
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
    ) -> Option<CostEstimate> {
        let by_groups = |p: &GroupPoint| {
            p.sides.device.per_million[2] != 0.0 || p.sides.cpu.per_million[2] != 0.0
        };
        if self.group.iter().any(by_groups) {
            return None;
        }
        let clamp = |g: f64| rows.min(g).max(1.0);
        let (min, max) = (clamp(*groups.start()), clamp(*groups.end()));
        let points = self.group.iter().map(|p| p.groups as f64);
        let groups: Vec<f64> = points
            .filter(|g| (min..max).contains(g))
            .chain([min, max])
            .collect();
        let mut nearest = nearest_cpu(aggregates.flat_map(|a| {
            groups
                .iter()
                .map(move |&g| self.group_at(input, rows, g, a))
        }))?;
        nearest.names[2] = "most_favorable_groups";
        Some(nearest)
    }

    /// A hash join; `None` for one the model does not cover
    /// ([`covers_join`]).
    pub(crate) fn join(&self, plan: &Arc<dyn ExecutionPlan>) -> Option<CostEstimate> {
        let join = plan.downcast_ref::<HashJoinExec>()?;
        let semi = covers_join(join)?;
        let sides = match (join.partition_mode(), semi) {
            (PartitionMode::CollectLeft, false) => &self.collect_left_join,
            (PartitionMode::Partitioned, false) => &self.partitioned_join,
            (PartitionMode::CollectLeft, true) => &self.collect_left_semi_join,
            (PartitionMode::Partitioned, true) => &self.partitioned_semi_join,
            (PartitionMode::Auto, _) => return None,
        };
        let build = estimate::rows(join.left())?;
        let probe = estimate::rows(join.right())?;
        let out = estimate::rows(plan).or_else(|| row_bound(plan, 0).ok().map(|b| b as f64))?;
        let cost = self.estimate(sides, JOIN_FEATURES, [probe, build, out]);
        Some(self.serial(cost, join.right()))
    }

    /// A global aggregate over a streamed `input` (the caller checks that it
    /// is not a snapshot) with `aggregates` aggregate expressions.
    pub(crate) fn global(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        aggregates: usize,
    ) -> Option<CostEstimate> {
        Some(self.global_at(input, estimate::rows(input)?, aggregates))
    }

    fn global_at(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        rows: f64,
        aggregates: usize,
    ) -> CostEstimate {
        let features = [rows, rows * aggregates as f64, 0.0];
        let cost = self.estimate(&self.streamed_global, GLOBAL_FEATURES, features);
        self.serial(cost, input)
    }

    /// [`Self::group_on_cpu`] for [`Self::global`].
    pub(crate) fn global_on_cpu(
        &self,
        input: &Arc<dyn ExecutionPlan>,
        rows: f64,
        aggregates: RangeInclusive<usize>,
    ) -> Option<CostEstimate> {
        nearest_cpu(aggregates.map(|a| Some(self.global_at(input, rows, a))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
                    let early = model.group_on_cpu(&input, rows, least..=most, aggregates.clone());
                    let mut device = false;
                    for aggregates in aggregates {
                        for step in 0..=400 {
                            // Geometric steps between the ends.
                            let (low, high) = (f64::ln(least), f64::ln(most.min(1e9)));
                            let bound = (low + (high - low) * f64::from(step) / 400.0).exp();
                            let groups = rows.min(bound).max(1.0);
                            let cost = model.group_at(&input, rows, groups, aggregates);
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
        assert!(refused > 20 && open > 5, "{refused} {open}");
        let global = model.global_on_cpu(&input, 1e6, 1..=3).unwrap();
        assert!(!global.device());
    }
}
