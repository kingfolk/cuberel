//! Collected hash join builds (`docs/experiments/roadmap-2026-12.md`, CPU 侧).
//!
//! DataFusion hashes both inputs of a join into `target_partitions` unless its
//! build has fewer than 128K rows. With every partition in one process that
//! repartitioning buys nothing but a build on several threads, and costs the
//! probe side a hash, a copy and a lock per output partition: at SF 10 the
//! joins of most TPC-H queries took two to three times longer than with one
//! collected build that every probe partition reads.
//!
//! [`install`] adds a rule after DataFusion's own join selection, before it
//! places any `RepartitionExec`, that collects a build the plan-time estimate
//! ([`estimate::rows`]) finds small next to its probe, and swaps the inputs
//! where the estimate finds the build the larger side. Below an aggregate with
//! many groups the build has, the partitions are worth their cost
//! ([`early_groups::partition_groups`]).
//!
//! A collected build concatenates its input batches into one, and Arrow keeps
//! every batch's list of string data buffers in the result, without noticing
//! that they are the same buffers. Each batch the join emits then holds and
//! counts a reference to all of them: 180 buffers behind 1.5M customer names
//! became 330K behind the 1830 batches of the next join's build, which used
//! 24 GB on Q18. [`share_views`] puts a [`SharedViewsExec`] under such builds,
//! which concatenates them itself and lists every buffer once.
use super::{early_groups, estimate, exec::execution, key_filter, lineage, semijoin};
use ::datafusion::{
    common::{
        JoinType, Result,
        config::ConfigOptions,
        tree_node::{Transformed, TreeNode},
    },
    execution::{
        SendableRecordBatchStream, SessionStateBuilder, TaskContext, memory_pool::MemoryConsumer,
    },
    physical_expr::PhysicalExpr,
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
        ExecutionPlanProperties, PlanProperties, ReplaceChildrenOptions,
        joins::{HashJoinExec, PartitionMode},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{
    Array, ArrayRef, GenericByteViewArray, RecordBatch, RecordBatchOptions,
    builder::make_view,
    cast::AsArray,
    types::{BinaryViewType, ByteViewType, StringViewType},
};
use arrow_buffer::{Buffer, NullBufferBuilder, ScalarBuffer};
use arrow_schema::{DataType, SchemaRef};
use futures::TryStreamExt;
use std::{collections::HashMap, fmt, sync::Arc};

/// Probe rows per build row from which a build is collected. At SF10, 4 took
/// 1.371 times DuckDB's time over TPC-H (geomean) where 1 took 1.324.
const PROBE_PER_BUILD: f64 = 1.0;
/// The same of a join that only puts out rows of its build: one partition does for
/// all when the build is collected, and those after it have to wait.
const PROBE_PER_OUTPUT: f64 = 8.0;
/// How many times larger than the probe a build must be estimated before the
/// inputs are swapped: estimates are rough, and DataFusion chose the order.
const SWAP_FACTOR: f64 = 2.0;
/// How many times cheaper building on the larger input must be estimated.
const LARGER_GAIN: f64 = 1.5;

#[derive(Debug)]
struct CollectBuilds {
    max_rows: u64,
    /// Build rows from which a key set may shrink it; 0: never.
    key_filter_rows: u64,
    /// Filter the joins' inputs by small dimensions' keys first, so that the
    /// estimates know them.
    domains: bool,
    /// Build rows per key value from which a build is addressed directly; 0:
    /// unknown.
    direct_density: f64,
    /// Joined rows from which a build keeps its partitions for the sake of
    /// the groups it has; 0: never.
    group_rows: u64,
}

/// Run [`CollectBuilds`] right after DataFusion's join selection. A caller
/// that removed join selection keeps its joins as they are.
pub(super) fn install(
    mut builder: SessionStateBuilder,
    max_rows: u64,
    key_filter_rows: u64,
    domains: bool,
    direct_density: f64,
    group_rows: u64,
) -> SessionStateBuilder {
    let mut rules = builder
        .physical_optimizers()
        .take()
        .unwrap_or_default()
        .rules;
    if let Some(at) = rules.iter().position(|r| r.name() == "join_selection") {
        rules.insert(
            at + 1,
            Arc::new(CollectBuilds {
                max_rows,
                key_filter_rows,
                domains,
                direct_density,
                group_rows,
            }),
        );
    }
    builder.with_physical_optimizer_rules(rules)
}

impl CollectBuilds {
    /// Estimated nanoseconds of a join collecting `build` rows of one side.
    /// Measured on TPC-H SF 10 (Apple M1, Q7 and Q21): a directly addressed
    /// build took about 6 ns per row on its one thread and 10 ns per probe
    /// row, a hash table 35 and 28; the probe runs on every thread.
    fn cost(&self, join: &HashJoinExec, left: bool, build: f64, probe: f64) -> f64 {
        const PROBE_THREADS: f64 = 5.0;
        let side = if left { join.left() } else { join.right() };
        let direct = self.direct_density > 0.0
            && match lineage::key_columns(join, left).as_deref() {
                Some(&[key]) if side.schema().field(key).data_type().is_integer() => {
                    estimate::key_range(side, key)
                        .is_some_and(|range| build > range * self.direct_density)
                }
                _ => false,
            };
        let (per_build, per_probe) = if direct { (6.0, 10.0) } else { (35.0, 28.0) };
        build * per_build + probe * per_probe / PROBE_THREADS
    }

    fn choose(&self, join: &HashJoinExec, reorder: bool) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        // A null-aware anti join needs its sides and its mode.
        if join.null_aware || *join.partition_mode() == PartitionMode::Auto {
            return Ok(None);
        }
        let (Some(build), Some(probe)) =
            (estimate::rows(join.left()), estimate::rows(join.right()))
        else {
            return Ok(None);
        };
        let outputs_build = |join_type: JoinType| {
            use JoinType::{LeftAnti, LeftMark, LeftSemi};
            matches!(join_type, LeftSemi | LeftAnti | LeftMark)
        };
        let mode = |join_type: JoinType, build: f64, probe: f64| {
            let ratio = match outputs_build(join_type) {
                true => PROBE_PER_OUTPUT,
                false => PROBE_PER_BUILD,
            };
            if build <= self.max_rows as f64 && build * ratio <= probe {
                PartitionMode::CollectLeft
            } else {
                PartitionMode::Partitioned
            }
        };
        // The larger input may be the cheaper build: directly addressed,
        // where the smaller one needs a hash table.
        let cheaper_larger = |left: bool, larger: f64, smaller: f64| {
            larger <= self.max_rows as f64
                && self.cost(join, left, larger, smaller) * LARGER_GAIN
                    < self.cost(join, !left, smaller, larger)
        };
        if reorder && join.join_type().supports_swap() {
            if build > probe * SWAP_FACTOR && !cheaper_larger(true, build, probe) {
                let mode = mode(join.join_type().swap(), probe, build);
                return join.swap_inputs(mode).map(Some);
            }
            if probe > build && cheaper_larger(false, probe, build) {
                return join.swap_inputs(PartitionMode::CollectLeft).map(Some);
            }
        }
        // A build that has its partitions from a join below does not wait for
        // anything as it is.
        let parted = outputs_build(*join.join_type()) && parted(join);
        if *join.partition_mode() == PartitionMode::Partitioned
            && !parted
            && (mode(*join.join_type(), build, probe) == PartitionMode::CollectLeft
                || build > probe
                    && !outputs_build(*join.join_type())
                    && cheaper_larger(true, build, probe))
        {
            return Ok(Some(Arc::new(
                join.builder()
                    .with_partition_mode(PartitionMode::CollectLeft)
                    .build()?,
            )));
        }
        Ok(None)
    }
}

/// Whether the build of `join` is a join with the same keys whose output will
/// have the partitions `join` needs.
fn parted(join: &HashJoinExec) -> bool {
    let Some(below) = join.left().downcast_ref::<HashJoinExec>() else {
        return false;
    };
    let (Some(keys), Some(built)) = (
        lineage::key_columns(join, true),
        lineage::key_columns(below, true),
    ) else {
        return false;
    };
    let origins = lineage::join_origins(below);
    let of_build = |key: &usize| match origins[*key] {
        lineage::Origin::Left(column) => Some(column),
        _ => None,
    };
    *below.partition_mode() == PartitionMode::Partitioned
        && keys.iter().map(of_build).eq(built.into_iter().map(Some))
}

impl PhysicalOptimizerRule for CollectBuilds {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let _span = super::profile::planning_span("collect_builds");
        if config.execution.target_partitions <= 1 {
            return Ok(plan);
        }
        let plan = if self.domains {
            semijoin::rewrite(plan)?
        } else {
            plan
        };
        plan.transform_up(|node| {
            if self.key_filter_rows > 0
                && let Some(join) = key_filter::rebuild(
                    &node,
                    self.key_filter_rows,
                    self.max_rows,
                    config.optimizer.join_reordering,
                )?
            {
                return Ok(Transformed::yes(join));
            }
            let chosen = match node.downcast_ref::<HashJoinExec>() {
                Some(join) => self.choose(join, config.optimizer.join_reordering)?,
                None if self.group_rows > 0 => early_groups::partition_groups(
                    &node,
                    self.group_rows,
                    config.execution.target_partitions,
                )?,
                None => None,
            };
            Ok(match chosen {
                Some(plan) => Transformed::yes(plan),
                None => Transformed::no(node),
            })
        })
        .map(|t| t.data)
    }
    fn name(&self) -> &str {
        "cuberel_collect_builds"
    }
    fn schema_check(&self) -> bool {
        true
    }
}

fn is_view(data_type: &DataType) -> bool {
    matches!(data_type, DataType::Utf8View | DataType::BinaryView)
}

/// Put a [`SharedViewsExec`] under every collected CPU build with a string
/// view column.
pub(super) fn share_views(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    plan.transform_up(|node| {
        let Some(join) = node.downcast_ref::<HashJoinExec>() else {
            return Ok(Transformed::no(node));
        };
        let (build, probe) = (join.left().clone(), join.right().clone());
        if *join.partition_mode() != PartitionMode::CollectLeft
            || build.is::<SharedViewsExec>()
            || build.output_partitioning().partition_count() != 1
            || !build
                .schema()
                .fields()
                .iter()
                .any(|f| is_view(f.data_type()))
        {
            return Ok(Transformed::no(node));
        }
        node.replace_children(
            vec![Arc::new(SharedViewsExec { input: build }), probe],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .map(Transformed::yes)
    })
    .map(|t| t.data)
}

/// Its single input partition as one batch whose string view columns list
/// every data buffer once, in input order.
#[derive(Debug)]
pub struct SharedViewsExec {
    input: Arc<dyn ExecutionPlan>,
}

impl DisplayAs for SharedViewsExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SharedViewsExec")
    }
}

impl ExecutionPlan for SharedViewsExec {
    fn name(&self) -> &'static str {
        "SharedViewsExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn PhysicalExpr>,
        ) -> Result<::datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> Result<::datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(::datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(execution("SharedViewsExec needs one child"));
        }
        Ok(Arc::new(Self {
            input: children.remove(0),
        }))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        let mut input = self.input.execute(partition, context.clone())?;
        let reservation = MemoryConsumer::new("SharedViewsExec").register(context.memory_pool());
        let output = schema.clone();
        let batch = async move {
            let mut batches = Vec::new();
            while let Some(batch) = input.try_next().await? {
                // Shared buffers count once per batch here, as in the join.
                reservation.try_grow(batch.get_array_memory_size())?;
                batches.push(batch);
            }
            // The join reserves the batch it receives.
            concat(&output, &batches)
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::once(batch),
        )))
    }
}

fn concat(schema: &SchemaRef, batches: &[RecordBatch]) -> Result<RecordBatch> {
    let rows = batches.iter().map(RecordBatch::num_rows).sum();
    let columns = (0..schema.fields().len())
        .map(|i| {
            let parts: Vec<&dyn Array> = batches.iter().map(|b| b.column(i).as_ref()).collect();
            Ok(match schema.field(i).data_type() {
                data_type if parts.is_empty() => arrow_array::new_empty_array(data_type),
                DataType::Utf8View => concat_views::<StringViewType>(&parts),
                DataType::BinaryView => concat_views::<BinaryViewType>(&parts),
                _ => ::datafusion::arrow::compute::concat(&parts)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(rows)),
    )?)
}

/// Largest string buffer [`concat_views`] writes; view offsets are 32 bits.
const MAX_BUFFER: usize = 1 << 30;

fn concat_views<T: ByteViewType>(parts: &[&dyn Array]) -> ArrayRef {
    let rows = parts.iter().map(|p| p.len()).sum();
    let mut views: Vec<u128> = Vec::with_capacity(rows);
    let mut nulls = NullBufferBuilder::new(rows);
    let mut buffers: Vec<Buffer> = Vec::new();
    let mut known = HashMap::new();
    let mut used = 0_usize;
    for part in parts {
        let array = part.as_byte_view::<T>();
        match array.nulls() {
            Some(n) => nulls.append_buffer(n),
            None => nulls.append_n_non_nulls(array.len()),
        }
        // This part's buffer indices in `buffers`, found on first use:
        // a filtered batch still lists buffers no row points to.
        let mut index = vec![u32::MAX; array.data_buffers().len()];
        for (row, &view) in array.views().iter().enumerate() {
            let len = view as u32;
            if array.is_null(row) {
                views.push(0);
                continue;
            }
            if len <= 12 {
                views.push(view);
                continue;
            }
            used += len as usize;
            let from = (view >> 64) as u32 as usize;
            if index[from] == u32::MAX {
                let buffer = &array.data_buffers()[from];
                index[from] = *known
                    .entry((buffer.as_ptr() as usize, buffer.len()))
                    .or_insert_with(|| {
                        buffers.push(buffer.clone());
                        buffers.len() as u32 - 1
                    });
            }
            views.push(view & !(0xffff_ffff_u128 << 64) | u128::from(index[from]) << 64);
        }
    }
    // Strings no row repeats fit a copy; repeated ones stay shared.
    if buffers.len() > 1 && used <= buffers.iter().map(Buffer::len).sum() {
        buffers = compact(&mut views, &buffers, used);
    }
    // SAFETY: every long view keeps the offset and length its source array
    // validated, in the same buffer (`index` maps to the buffer's only entry)
    // or in a copy of exactly those bytes; NULL rows hold the empty view.
    Arc::new(unsafe {
        GenericByteViewArray::<T>::new_unchecked(ScalarBuffer::from(views), buffers, nulls.finish())
    })
}

/// Copy the strings the long `views` point to, `used` bytes, next to each other.
fn compact(views: &mut [u128], buffers: &[Buffer], used: usize) -> Vec<Buffer> {
    let mut written = Vec::new();
    let mut left = used;
    let mut current: Vec<u8> = Vec::with_capacity(left.min(MAX_BUFFER));
    for view in views {
        let len = *view as u32 as usize;
        if len <= 12 {
            continue;
        }
        let (from, offset) = ((*view >> 64) as u32 as usize, (*view >> 96) as usize);
        if !current.is_empty() && current.len() + len > MAX_BUFFER {
            left -= current.len();
            written.push(Buffer::from_vec(std::mem::take(&mut current)));
            current.reserve(left.min(MAX_BUFFER));
        }
        let bytes = &buffers[from].as_slice()[offset..offset + len];
        *view = make_view(bytes, written.len() as u32, current.len() as u32);
        current.extend_from_slice(bytes);
    }
    written.push(Buffer::from_vec(current));
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::{
        arrow::util::pretty::pretty_format_batches,
        datasource::MemTable,
        physical_plan::{collect, displayable},
        prelude::{SessionConfig, SessionContext},
    };
    use arrow_array::{BinaryViewArray, Int64Array, StringViewArray};
    use arrow_schema::{Field, Schema};

    fn long(i: usize) -> String {
        format!("a string longer than twelve bytes {i}")
    }

    fn strings(values: &[Option<&str>]) -> StringViewArray {
        values.iter().copied().collect()
    }

    #[test]
    fn repeated_buffers_are_listed_once() {
        let names: Vec<String> = (0..4).map(long).collect();
        let source = strings(&[
            Some(&names[0]),
            None,
            Some("short"),
            Some(&names[1]),
            Some(&names[2]),
            Some(&names[3]),
        ]);
        // As a join emits them: every part points into the same buffer.
        let parts: Vec<StringViewArray> = (0..50).map(|_| source.clone()).collect();
        let parts: Vec<&dyn Array> = parts.iter().map(|p| p as _).collect();
        let joined = concat_views::<StringViewType>(&parts);
        let joined = joined.as_string_view();
        assert_eq!(joined.data_buffers().len(), 1);
        let arrow = ::datafusion::arrow::compute::concat(&parts).unwrap();
        assert_eq!(arrow.as_string_view().data_buffers().len(), 50);
        assert_eq!(joined, arrow.as_string_view());
        joined.to_data().validate_full().unwrap();
    }

    #[test]
    fn distinct_buffers_are_copied_into_one_and_unused_ones_dropped() {
        let names: Vec<String> = (0..60).map(long).collect();
        let parts: Vec<StringViewArray> = names
            .chunks(3)
            .map(|c| strings(&[Some(&c[0]), Some("x"), None, Some(&c[1]), Some(&c[2])]).slice(1, 4))
            .collect();
        let parts: Vec<&dyn Array> = parts.iter().map(|p| p as _).collect();
        let joined = concat_views::<StringViewType>(&parts);
        let arrow = ::datafusion::arrow::compute::concat(&parts).unwrap();
        assert_eq!(joined.as_string_view(), arrow.as_string_view());
        let buffers = joined.as_string_view().data_buffers();
        assert_eq!(buffers.len(), 1);
        // The sliced-off strings are not copied.
        let used: usize = names.chunks(3).map(|c| c[1].len() + c[2].len()).sum();
        assert_eq!(buffers[0].len(), used);
        joined.to_data().validate_full().unwrap();
    }

    #[test]
    fn binary_empty_and_null_only_columns() {
        let bytes: BinaryViewArray = [Some(&b"\xff\xfe longer than twelve bytes"[..]), None]
            .into_iter()
            .collect();
        let joined = concat_views::<BinaryViewType>(&[&bytes, &bytes.slice(1, 1), &bytes]);
        assert_eq!(joined.len(), 5);
        assert_eq!(joined.null_count(), 3);
        assert_eq!(joined.as_binary_view().value(3), bytes.value(0));
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Utf8View, true),
            Field::new("k", DataType::Int64, true),
        ]));
        let empty = concat(&schema, &[]).unwrap();
        assert_eq!((empty.num_rows(), empty.num_columns()), (0, 2));
    }

    /// `rows` rows in 8 partitions of many small batches: k = i % keys.
    fn table(rows: usize, keys: usize) -> Arc<MemTable> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("name", DataType::Utf8View, true),
        ]));
        let mut partitions = vec![Vec::new(); 8];
        for (b, start) in (0..rows).step_by(100).enumerate() {
            let range = start..(start + 100).min(rows);
            let k: Int64Array = range
                .clone()
                .map(|i| (i % 11 != 3).then_some((i % keys) as i64))
                .collect();
            let names: Vec<String> = range.map(|i| long(i % 7)).collect();
            let s: StringViewArray = names.iter().map(|s| Some(s.as_str())).collect();
            partitions[b % 8].push(
                RecordBatch::try_new(schema.clone(), vec![Arc::new(k), Arc::new(s)]).unwrap(),
            );
        }
        Arc::new(MemTable::try_new(schema, partitions).unwrap())
    }

    async fn run(max_rows: Option<u64>, sql: &str) -> (String, String) {
        let mut config = SessionConfig::new().with_target_partitions(8);
        // DataFusion collects nothing by itself here.
        config
            .options_mut()
            .optimizer
            .hash_join_single_partition_threshold = 0;
        config
            .options_mut()
            .optimizer
            .hash_join_single_partition_threshold_rows = 0;
        let mut builder = SessionStateBuilder::new_with_default_features().with_config(config);
        if let Some(max) = max_rows {
            builder = install(builder, max, 0, false, 0.0, 0);
        }
        let ctx = SessionContext::new_with_state(builder.build());
        ctx.register_table("small", table(2_000, 1_000)).unwrap();
        ctx.register_table("large", table(20_000, 1_500)).unwrap();
        let mut plan = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        if max_rows.is_some() {
            plan = share_views(plan).unwrap();
        }
        let shown = displayable(plan.as_ref()).indent(false).to_string();
        let batches = collect(plan, ctx.task_ctx()).await.unwrap();
        let mut lines: Vec<String> = pretty_format_batches(&batches)
            .unwrap()
            .to_string()
            .lines()
            .map(str::to_owned)
            .collect();
        lines.sort();
        (shown, lines.join("\n"))
    }

    #[tokio::test]
    async fn every_join_type_keeps_its_rows() {
        for sql in [
            "SELECT s.k, s.name, l.name FROM small s JOIN large l ON s.k = l.k AND s.name = l.name",
            "SELECT s.k, s.name, l.name FROM large l LEFT JOIN small s ON s.k = l.k AND s.name = l.name",
            "SELECT s.k, s.name, l.name FROM small s LEFT JOIN large l ON s.k = l.k AND s.name = l.name",
            "SELECT s.k, s.name, l.name FROM small s FULL JOIN large l ON s.k = l.k AND s.name = l.name",
            "SELECT k, name FROM small s WHERE EXISTS (SELECT 1 FROM large l WHERE l.k = s.k AND l.name <> s.name)",
            "SELECT k, name FROM large l WHERE NOT EXISTS (SELECT 1 FROM small s WHERE l.k = s.k)",
            "SELECT k, name FROM small s WHERE NOT EXISTS (SELECT 1 FROM large l WHERE l.k = s.k)",
            "SELECT k, name FROM large WHERE k NOT IN (SELECT k FROM small WHERE k IS NOT NULL)",
        ] {
            let (plain, expected) = run(None, sql).await;
            let (shown, rows) = run(Some(1 << 20), sql).await;
            assert!(!shown.contains("mode=Partitioned"), "{sql}\n{shown}");
            assert!(
                plain.contains("mode=Partitioned") || sql.contains("NOT IN"),
                "{sql}\n{plain}"
            );
            assert_eq!(rows, expected, "{sql}\n{shown}");
        }
    }

    #[tokio::test]
    async fn a_build_over_the_limit_stays_partitioned() {
        let sql = "SELECT s.k, l.name FROM small s JOIN large l ON s.k = l.k";
        let (shown, _) = run(Some(1_999), sql).await;
        assert!(shown.contains("mode=Partitioned"), "{shown}");
        let (shown, _) = run(Some(2_000), sql).await;
        assert!(shown.contains("mode=CollectLeft"), "{shown}");
    }

    #[tokio::test]
    async fn only_builds_with_views_share_them() {
        let (shown, _) = run(
            Some(1 << 20),
            "SELECT s.name, l.k FROM small s JOIN large l ON s.k = l.k",
        )
        .await;
        assert_eq!(shown.matches("SharedViewsExec").count(), 1, "{shown}");
        let (shown, _) = run(
            Some(1 << 20),
            "SELECT s.k, l.name FROM small s JOIN large l ON s.k = l.k",
        )
        .await;
        assert!(!shown.contains("SharedViewsExec"), "{shown}");
    }
}
