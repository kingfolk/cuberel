//! Grouped aggregation into a device-resident hash table.
//!
//! A [`DeviceGroupTable`] keeps one open-addressing table on the device for its
//! whole lifetime: every accumulated batch updates it in place with atomics, and
//! nothing is read back until [`DeviceGroupTable::materialize`]. See
//! [`crate::group_kernel`] for the table layout and `docs/design/gpu-group-by.md` for
//! the contract.
use crate::completion::{ExitContext, Overflows, synchronized_with};
use crate::{
    Aggregate, AggregateValue, DataType, DeviceBatch, DeviceProjection, DeviceSelection,
    ExecutionError, Executor, KernelProgram, Parameters, ResourceEstimate,
    abi::{BindingLayout, BufferAccess, PhysicalType},
    cubecl_abi::in_words,
    executor::SubmittedExpression,
    expr::merge_programs,
    group_kernel::{
        CONTROL_GROUPS, CONTROL_OVERFLOW, CONTROL_WORDS, EMPTY, FusedLookup, FusedSource,
        GroupAccumulateKernel, GroupArgument, GroupCompactKernel, GroupInitKernel, GroupLayout,
        GroupOp, GroupRehashKernel, GroupSlotsKernel, GroupSource, KeyLayout, LocalPlan,
        LookupScalars, SIGN, SlotPlane, compact_row_words,
    },
    group_top::{GroupRankKernel, GroupThresholdKernel, RANKS, TopGroups},
    resident::{ExecutionCounters, Plane},
};
use cubecl::{bytes::Bytes, future::block_on, prelude::Client, server::Handle};
use std::{
    collections::{BTreeSet, HashMap},
    ops::Range,
    sync::Arc,
    sync::atomic::Ordering,
};

/// Largest accepted `max_groups`. The table holds `2 * max_groups` rounded up
/// to a power of two; materialization compacts the present groups on the
/// device and reads back only those.
pub const MAX_GROUPS: u32 = 1 << 22;

/// Largest number of input rows one table accepts across all batches. Keeps
/// U32 counts exact and every I64 SUM inside its range, as for global SUM.
pub const MAX_GROUP_INPUT_ROWS: u64 = u32::MAX as u64;

/// Most key columns of one table (each NULL takes one bit of a mask word).
pub const MAX_GROUP_KEYS: usize = 16;

/// Rows to make room for when it is not known how many will be read: some
/// kilobytes more take no longer to read.
const FEW_ROWS: u32 = 4096;
/// Tables for more groups than this have most likely grown for them, so that a
/// look for a few is in vain.
const GUESS_GROUPS: u32 = 1 << 18;

/// Largest fused program (key, arguments and predicates, in expression
/// nodes). On M1 a depth-112 chain (449 nodes, 224 parameters) fused ran in
/// 30 ms per 8M rows against 34 ms unfused, but depth 128 (513 nodes, 256
/// parameters) jumped to 76-690 ms against 41-50 ms: past that size the
/// expression inside the hash kernel's probe and tile loops compiles badly.
/// Larger programs take the planes path. See
/// `docs/experiments/benchmarks/gpu-group-by-e3.md`.
const MAX_FUSED_NODES: usize = 384;

/// Largest local table. On M1, tables of 64 / 128 slots for up to 32 / 64
/// groups cut 1-64 group batches from 13-58 ms to 9-10 ms per 8M rows, while
/// from 128 groups on the global table is as fast (contention is spread) and
/// larger local tables only add per-cube initialization and merge work. See
/// `docs/experiments/benchmarks/gpu-group-by-gb3.md`.
const LOCAL_MAX_SLOTS: u32 = 128;
/// Smallest local table. Every cube initializes and merges all its slots, so
/// with wide states (TPC-H Q1: 16 aggregates) a 64-slot floor cost more than
/// the probes a fuller table adds; see `docs/experiments/gpudb-roadmap.md` (#5).
const LOCAL_MIN_SLOTS: u32 = 16;
/// Shared memory one cube's local table may use.
const LOCAL_BUDGET: u64 = 16 * 1024;
/// Row tiles per cube on the local path (`tiles * cube_dim` rows per cube).
const LOCAL_TILES: u32 = 16;

/// The threadgroup pre-aggregation plan for a table, if it pays off: a GPU
/// client, and a local table that fits [`LOCAL_BUDGET`] with every possible
/// group at most three quarters full, so rows rarely spill to the global
/// table (never past [`LOCAL_PROBES`](crate::group_kernel::LOCAL_PROBES)
/// probes, and a spill only changes where a row is added) and each cube
/// merges at most `max_groups + 2` slots instead of issuing one update per
/// row. The CPU backend emulates shared-memory atomics and barriers
/// orders of magnitude slower than its global atomics, so it never uses it.
fn local_plan(
    client: &Client,
    max_groups: u32,
    (stride, key_words): (u32, u32),
    shared_limit: usize,
) -> Option<LocalPlan> {
    if client.name() == "cpu" {
        return None;
    }
    let slots = (u64::from(max_groups) * 4)
        .div_ceil(3)
        .next_power_of_two()
        .max(u64::from(LOCAL_MIN_SLOTS));
    if slots > u64::from(LOCAL_MAX_SLOTS) {
        return None;
    }
    let plan = LocalPlan {
        slots: slots as u32,
        tiles: LOCAL_TILES,
    };
    (plan.shared_bytes(stride, key_words) <= LOCAL_BUDGET.min(shared_limit as u64)).then_some(plan)
}

/// Completed groups, one row per distinct key, in unspecified order (as SQL
/// GROUP BY). Use [`sorted`](Self::sorted) for a deterministic order.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupedResult {
    /// The first key column.
    pub keys: Vec<Option<i32>>,
    /// The other key columns of a multi-column key, in request order, each
    /// with one value per group (empty for a single key).
    pub extra_keys: Vec<Vec<Option<i32>>>,
    /// One column per aggregate, in request order, each with one value per key.
    pub columns: Vec<(String, Vec<AggregateValue>)>,
}
impl GroupedResult {
    /// Group `row`'s key, column by column.
    pub fn key(&self, row: usize) -> Vec<Option<i32>> {
        std::iter::once(self.keys[row])
            .chain(self.extra_keys.iter().map(|column| column[row]))
            .collect()
    }
    /// Reorder rows by key ascending (column by column), with NULL after
    /// every value of its column.
    pub fn sorted(self) -> Self {
        let mut order: Vec<usize> = (0..self.keys.len()).collect();
        order.sort_unstable_by_key(|&row| {
            self.key(row)
                .into_iter()
                .map(|k| (k.is_none(), k))
                .collect::<Vec<_>>()
        });
        Self {
            keys: order.iter().map(|&row| self.keys[row]).collect(),
            extra_keys: self
                .extra_keys
                .iter()
                .map(|column| order.iter().map(|&row| column[row]).collect())
                .collect(),
            columns: self
                .columns
                .into_iter()
                .map(|(name, values)| {
                    (name, order.iter().map(|&row| values[row].clone()).collect())
                })
                .collect(),
        }
    }
}

/// Logical table geometry and work, excluding argument expression planes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupTableStats {
    pub capacity: u32,
    pub max_groups: u32,
    /// Bytes of every table plane, including the control words.
    pub table_bytes: u64,
    pub batches: u64,
    /// Logical input rows submitted (before any selection).
    pub input_rows: u64,
    /// Hashed slots of each cube's shared-memory pre-aggregation table, or 0
    /// when rows update the global table directly.
    pub local_slots: u32,
    /// Device rehashes into a larger table ([`DeviceGroupTable::grow`]).
    pub grows: u64,
    /// Batches whose key, arguments and predicates were evaluated inside the
    /// accumulate kernel (one launch, no per-row planes).
    pub fused_batches: u64,
}

/// How one aggregate decodes from its slot words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Decode {
    /// COUNT(*) and COUNT(x) read one count word (0 is the row count).
    Count {
        count: u32,
    },
    Sum {
        count: u32,
        low: u32,
    },
    Min {
        count: u32,
        word: u32,
    },
    Max {
        count: u32,
        word: u32,
    },
}

struct Entry {
    name: String,
    decode: Decode,
}

enum Dependency {
    Dense(SubmittedExpression),
    Selected(DeviceProjection),
    /// A fused batch's error words: per predicate, then key/arguments, the
    /// smallest overflowing row or [`EMPTY`].
    Fused(Handle, usize),
    /// A fallback filter chain's final selection (its count check covers
    /// every earlier filter), checked before the batch.
    Filters(DeviceSelection),
}

/// Pending grouped aggregates over any number of resident batches.
///
/// Errors are reported at [`complete`](Self::complete) or
/// [`materialize`](Self::materialize): checked I32 key/argument overflow first
/// (earliest batch, then smallest row), then a group limit violation. After
/// any reported error the table is poisoned and every later call fails.
pub struct DeviceGroupTable {
    executor: Executor,
    client: Client,
    counters: Arc<ExecutionCounters>,
    /// Key column programs, in key order: none with `maps`.
    keys_programs: Vec<KernelProgram>,
    /// Of a [star table](Executor::star_table).
    maps: Vec<ResidentMap>,
    /// Distinct argument programs, parallel to `layout.arguments`.
    arguments: Vec<KernelProgram>,
    layout: GroupLayout,
    entries: Vec<Entry>,
    capacity: u32,
    max_groups: u32,
    local: Option<LocalPlan>,
    control: Handle,
    keys: Handle,
    states: Handle,
    /// Claimed hash slots as of the last completion.
    claimed: u32,
    /// Per batch, its expression dependencies; retained until completion.
    pending: Vec<Vec<Dependency>>,
    retained: Vec<Handle>,
    /// Per fused batch (by its `fused_batches` ordinal), its input planes:
    /// retained until completion or [`Self::release_inputs`].
    fused_inputs: Vec<(u64, Vec<Handle>)>,
    stats: GroupTableStats,
    poisoned: bool,
    /// Evaluate inputs inside the accumulate kernel when possible (default).
    fusion: bool,
    /// The fused programs for the last predicate set (`None` inside when they
    /// cannot be fused), and the source last bound to a batch layout.
    fused: Option<FusedCache>,
}

/// Layout-independent fused programs: the union of every program (its
/// layout binds a batch), the merged key and arguments with their roots, and
/// the predicates, all on the union's schema.
struct FusedPrograms {
    union: KernelProgram,
    values: KernelProgram,
    roots: Vec<crate::ExprId>,
    predicates: Vec<KernelProgram>,
    lookups: Vec<FusedLookup>,
}

/// A small table that every row is looked up in ([`Executor::star_table`]).
pub(crate) struct StarMap {
    /// The row's key, an I32 expression.
    pub(crate) key: KernelProgram,
    /// By `key - low`, a number from 1, or 0 where a key has no row. The last
    /// place, always 0, is that of all other keys and NULL.
    pub(crate) numbers: Numbers,
    pub(crate) low: i32,
    /// What the number less one is multiplied by in the row's group.
    pub(crate) weight: u32,
}

/// Unsigned integers in 8 or 16 bits each.
#[derive(Clone)]
pub(crate) enum Numbers {
    Bytes(Vec<u8>),
    Words(Vec<u16>),
}

impl Numbers {
    /// Whole device words.
    fn bytes(&self) -> Vec<u8> {
        let mut bytes = match self {
            Self::Bytes(numbers) => numbers.clone(),
            Self::Words(numbers) => numbers.iter().flat_map(|n| n.to_ne_bytes()).collect(),
        };
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        bytes
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Bytes(numbers) => numbers.len(),
            Self::Words(numbers) => numbers.len(),
        }
    }
}

/// A [`StarMap`] on the device.
struct ResidentMap {
    lookup: FusedLookup,
    numbers: Handle,
    scalars: LookupScalars,
}

/// Whether a star table can evaluate all of these over a batch with
/// `columns` input columns, whatever the batch: it has no path but the fused
/// kernel, which reads the maps as 8- or 16-bit integers.
pub(crate) fn star_fits(
    executor: &Executor,
    keys: &[KernelProgram],
    predicates: &[KernelProgram],
    aggregates: &[(&str, Aggregate)],
    columns: usize,
) -> bool {
    let arguments = aggregates.iter().filter_map(|(_, a)| a.program());
    let nodes = keys.iter().chain(predicates).chain(arguments);
    let nodes: usize = nodes.map(|p| p.nodes().len()).sum();
    // Values and validity of each, the maps, and the table with its errors.
    let bindings = 2 * columns + keys.len() + 4;
    let most = executor.client.properties().hardware.max_bindings as usize;
    let small = [PhysicalType::U8, PhysicalType::U16];
    let reads = !small.iter().any(|&ty| in_words(&executor.client, ty));
    reads && nodes <= MAX_FUSED_NODES && bindings < most
}

struct FusedCache {
    predicates: Vec<KernelProgram>,
    programs: Option<Arc<FusedPrograms>>,
    source: Option<Arc<FusedSource>>,
}

const POISONED: ExecutionError = ExecutionError::InvalidAggregation {
    reason: "group table already failed",
};

/// Validate key columns and lay out a slot's key.
fn key_layout(keys: &[KernelProgram]) -> Result<KeyLayout, ExecutionError> {
    if keys.is_empty() || keys.len() > MAX_GROUP_KEYS {
        return Err(ExecutionError::InvalidAggregation {
            reason: "a group table needs 1 to MAX_GROUP_KEYS key columns",
        });
    }
    if keys.iter().any(|key| key.output_type() != DataType::I32) {
        return Err(ExecutionError::InvalidAggregation {
            reason: "group key must be an I32 expression",
        });
    }
    Ok(KeyLayout {
        nullable: keys.iter().map(KernelProgram::output_nullable).collect(),
        claim_delay: 0,
    })
}

/// Validate named aggregates and lay out their slot words: distinct argument
/// programs, the state layout, and how each aggregate decodes.
fn group_layout(
    keys: KeyLayout,
    aggregates: &[(&str, Aggregate)],
) -> Result<(Vec<KernelProgram>, GroupLayout, Vec<Entry>), ExecutionError> {
    if aggregates.is_empty() {
        return Err(ExecutionError::InvalidAggregation {
            reason: "at least one named aggregate is required",
        });
    }
    let mut names = BTreeSet::new();
    let mut arguments: Vec<KernelProgram> = Vec::new();
    let mut layout = GroupLayout {
        stride: 1,
        keys,
        arguments: Vec::new(),
    };
    let mut entries = Vec::with_capacity(aggregates.len());
    for (name, aggregate) in aggregates {
        if name.is_empty() || !names.insert(*name) {
            return Err(ExecutionError::InvalidAggregation {
                reason: "aggregate names must be nonempty and unique",
            });
        }
        let Some(program) = aggregate.program() else {
            entries.push(Entry {
                name: (*name).to_string(),
                decode: Decode::Count { count: 0 },
            });
            continue;
        };
        if !matches!(aggregate, Aggregate::Count(_)) && program.output_type() != DataType::I32 {
            return Err(ExecutionError::InvalidAggregation {
                reason: "grouped SUM/MIN/MAX require I32 arguments",
            });
        }
        let index = match arguments.iter().position(|a| a.same_program(program)) {
            Some(index) => index,
            None => {
                arguments.push(program.clone());
                layout.arguments.push(GroupArgument {
                    nullable: program.output_nullable(),
                    count: None,
                    ops: Vec::new(),
                });
                arguments.len() - 1
            }
        };
        let argument = &mut layout.arguments[index];
        let count = if argument.nullable {
            *argument.count.get_or_insert_with(|| {
                layout.stride += 1;
                layout.stride - 1
            })
        } else {
            0
        };
        // The same state of the same argument is kept once: SQL's
        // `sum(x)` and `avg(x)` (or a repeated `max(x)`) share its words.
        let shared = argument.ops.iter().find_map(|&op| match (aggregate, op) {
            (Aggregate::Sum(_), GroupOp::SumI64 { low }) => Some(low),
            (Aggregate::Min(_), GroupOp::MinI32 { word })
            | (Aggregate::Max(_), GroupOp::MaxI32 { word }) => Some(word),
            _ => None,
        });
        let word = shared.unwrap_or(layout.stride);
        let (op, decode) = match aggregate {
            Aggregate::Count(_) => (None, Decode::Count { count }),
            Aggregate::Sum(_) => (
                Some(GroupOp::SumI64 { low: word }),
                Decode::Sum { count, low: word },
            ),
            Aggregate::Min(_) => (Some(GroupOp::MinI32 { word }), Decode::Min { count, word }),
            Aggregate::Max(_) => (Some(GroupOp::MaxI32 { word }), Decode::Max { count, word }),
            Aggregate::CountStar => unreachable!("argument aggregate"),
        };
        if let Some(op) = op.filter(|_| shared.is_none()) {
            layout.stride += op.words();
            argument.ops.push(op);
        }
        entries.push(Entry {
            name: (*name).to_string(),
            decode,
        });
    }
    Ok((arguments, layout, entries))
}

/// One program for everything a table reads per row, unless it gets too long.
fn fused_programs(
    values: &[&KernelProgram],
    predicates: &[KernelProgram],
    lookups: &[&FusedLookup],
) -> Option<FusedPrograms> {
    let mut values = values.to_vec();
    if values.is_empty() {
        // Something to evaluate where only rows are counted.
        values.extend(lookups.first().map(|lookup| &lookup.key));
    }
    let others = predicates.iter().chain(lookups.iter().map(|l| &l.key));
    let all: Vec<_> = values.iter().copied().chain(others.clone()).collect();
    let (union, _) = merge_programs(&all).ok()?;
    let (merged, roots) = merge_programs(&values).ok()?;
    let nodes = merged.nodes().len() + others.map(|p| p.nodes().len()).sum::<usize>();
    if nodes > MAX_FUSED_NODES {
        return None;
    }
    let lookups = lookups.iter().map(|lookup| FusedLookup {
        key: lookup.key.rebind_schema(union.schema()),
        bytes: lookup.bytes,
    });
    Some(FusedPrograms {
        values: merged.rebind_schema(union.schema()),
        roots,
        predicates: predicates
            .iter()
            .map(|p| p.rebind_schema(union.schema()))
            .collect(),
        lookups: lookups.collect(),
        union,
    })
}

/// Whether one kernel can bind the inputs in `layout` and `maps` more next to
/// the control words, the keys, the states and the error words.
fn binds_fused(executor: &Executor, layout: &BindingLayout, maps: usize) -> bool {
    let inputs = layout.buffers().iter();
    let inputs = inputs.filter(|s| s.access() == BufferAccess::ReadOnly);
    inputs.count() + maps + 4 <= executor.client.properties().hardware.max_bindings as usize
}

/// Whether a kernel can bind the planes of keys and arguments that others have
/// computed.
fn binds_planes(executor: &Executor, layout: &GroupLayout) -> bool {
    layout.buffer_count() <= executor.max_buffers()
}

/// Whether a table of these aggregates can take rows on this device, even when
/// every nullable input has a validity plane.
#[cfg(feature = "datafusion")]
pub(crate) fn accumulates_on(
    executor: &Executor,
    keys: &[KernelProgram],
    aggregates: &[(&str, Aggregate)],
    predicates: &[KernelProgram],
) -> bool {
    let layout = key_layout(keys).and_then(|key| group_layout(key, aggregates));
    let Ok((arguments, layout, _)) = layout else {
        return false;
    };
    let values: Vec<_> = keys.iter().chain(&arguments).collect();
    binds_planes(executor, &layout)
        || fused_programs(&values, predicates, &[])
            .is_some_and(|p| binds_fused(executor, &BindingLayout::new(&p.union), 0))
}

/// Plane bytes of a table for `max_groups` groups of these aggregates (the
/// key planes, every slot's state words and the control words), without
/// allocating it: the exact size [`Executor::group_table`] and
/// [`DeviceGroupTable::grow`] charge.
pub(crate) fn group_table_bytes(
    keys: &[KernelProgram],
    aggregates: &[(&str, Aggregate)],
    max_groups: u32,
) -> Result<u64, ExecutionError> {
    layout_bytes(key_layout(keys)?, aggregates, max_groups)
}

/// [`group_table_bytes`] of a [`Executor::star_table`].
pub(crate) fn star_table_bytes(
    aggregates: &[(&str, Aggregate)],
    max_groups: u32,
) -> Result<u64, ExecutionError> {
    layout_bytes(star_key(), aggregates, max_groups)
}

fn layout_bytes(
    keys: KeyLayout,
    aggregates: &[(&str, Aggregate)],
    max_groups: u32,
) -> Result<u64, ExecutionError> {
    let (_, layout, _) = group_layout(keys, aggregates)?;
    let capacity = (u64::from(max_groups.max(1)) * 2).next_power_of_two();
    Ok(table_words(&layout, capacity) * 4)
}

/// The key of a star table: the word its lookups make up.
fn star_key() -> KeyLayout {
    KeyLayout {
        nullable: vec![false],
        claim_delay: 0,
    }
}

/// Words of every plane of a table with `capacity` slots.
fn table_words(layout: &GroupLayout, capacity: u64) -> u64 {
    capacity * u64::from(layout.keys.slot_words())
        + (capacity + 2) * u64::from(layout.stride)
        + CONTROL_WORDS as u64
}

impl Executor {
    /// Create an empty device group table for `key` (an I32 expression, NULL
    /// forming its own group) and named COUNT(*)/COUNT/SUM(I32)/MIN(I32)/MAX(I32)
    /// aggregates. At most `max_groups` distinct keys may be accumulated; more
    /// is reported as [`ExecutionError::GroupLimitExceeded`] at completion.
    pub fn group_table(
        &self,
        key: &KernelProgram,
        aggregates: &[(&str, Aggregate)],
        max_groups: u32,
    ) -> Result<DeviceGroupTable, ExecutionError> {
        self.group_table_keys(std::slice::from_ref(key), aggregates, max_groups)
    }

    /// [`group_table`](Self::group_table) over a multi-column key: up to
    /// [`MAX_GROUP_KEYS`] I32 expressions, each NULL value equal to the
    /// other NULLs of its column. One key column is the single-key table.
    pub fn group_table_keys(
        &self,
        keys: &[KernelProgram],
        aggregates: &[(&str, Aggregate)],
        max_groups: u32,
    ) -> Result<DeviceGroupTable, ExecutionError> {
        self.new_table(
            key_layout(keys)?,
            keys.to_vec(),
            vec![],
            aggregates,
            max_groups,
        )
    }

    /// A table whose one key column is, for each row that every one of `maps`
    /// has a number for, the sum of these numbers less one times the map's
    /// weight. The other rows are dropped. [`star_fits`] must hold.
    pub(crate) fn star_table(
        &self,
        maps: Vec<StarMap>,
        aggregates: &[(&str, Aggregate)],
        max_groups: u32,
    ) -> Result<DeviceGroupTable, ExecutionError> {
        if maps.is_empty() || maps.iter().any(|m| m.key.output_type() != DataType::I32) {
            return Err(ExecutionError::InvalidAggregation {
                reason: "a star table needs maps with I32 keys",
            });
        }
        let maps = (maps.into_iter())
            .map(|map| ResidentMap {
                numbers: self.client.create_from_slice(&map.numbers.bytes()),
                scalars: LookupScalars {
                    low: map.low,
                    last: map.numbers.len() as u32 - 1,
                    weight: map.weight,
                },
                lookup: FusedLookup {
                    key: map.key,
                    bytes: matches!(map.numbers, Numbers::Bytes(_)),
                },
            })
            .collect();
        self.new_table(star_key(), vec![], maps, aggregates, max_groups)
    }

    fn new_table(
        &self,
        key: KeyLayout,
        keys_programs: Vec<KernelProgram>,
        maps: Vec<ResidentMap>,
        aggregates: &[(&str, Aggregate)],
        max_groups: u32,
    ) -> Result<DeviceGroupTable, ExecutionError> {
        if !(1..=MAX_GROUPS).contains(&max_groups) {
            return Err(ExecutionError::InvalidAggregation {
                reason: "max_groups must be between 1 and MAX_GROUPS",
            });
        }
        let (arguments, layout, entries) = group_layout(key, aggregates)?;
        let hw = &self.client.properties().hardware;
        let (capacity, table_bytes) = self.group_table_size(&layout, max_groups)?;
        let (control, key_plane, states) = self.group_planes(&layout, capacity);
        let local = local_plan(
            &self.client,
            max_groups,
            (layout.stride, layout.keys.slot_words()),
            hw.max_shared_memory_size,
        );
        Ok(DeviceGroupTable {
            executor: self.clone(),
            client: self.client.clone(),
            counters: self.counters.clone(),
            keys_programs,
            maps,
            arguments,
            layout,
            entries,
            capacity,
            max_groups,
            local,
            control,
            keys: key_plane,
            states,
            claimed: 0,
            pending: Vec::new(),
            retained: Vec::new(),
            fused_inputs: Vec::new(),
            stats: GroupTableStats {
                capacity,
                max_groups,
                table_bytes,
                local_slots: local.map_or(0, |plan| plan.slots),
                ..GroupTableStats::default()
            },
            poisoned: false,
            fusion: true,
            fused: None,
        })
    }

    /// Capacity and plane bytes of a table for `max_groups`, checked against
    /// the grid and the executor budget.
    fn group_table_size(
        &self,
        layout: &GroupLayout,
        max_groups: u32,
    ) -> Result<(u32, u64), ExecutionError> {
        let hw = &self.client.properties().hardware;
        let capacity = (u64::from(max_groups) * 2).next_power_of_two() as u32;
        let state_words = u64::from(capacity + 2) * u64::from(layout.stride);
        let key_words = u64::from(capacity) * u64::from(layout.keys.slot_words());
        let table_bytes = table_words(layout, u64::from(capacity)) * 4;
        let blocks = state_words
            .max(key_words)
            .div_ceil(u64::from(self.cube_size()));
        let max_blocks = u64::from(hw.max_cube_count.0) * u64::from(hw.max_cube_count.1);
        if blocks > max_blocks
            || state_words > u64::from(u32::MAX)
            || key_words > u64::from(u32::MAX)
        {
            return Err(ExecutionError::GridTooLarge {
                required: blocks.min(u64::from(u32::MAX)) as u32,
                max: max_blocks.min(u64::from(u32::MAX)) as u32,
            });
        }
        self.enforce(ResourceEstimate {
            partial_bytes: table_bytes,
            device_bytes: table_bytes,
            retained_bytes: table_bytes,
            output_rows: u64::from(max_groups),
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        Ok((capacity, table_bytes))
    }

    /// Allocate and initialize (one kernel) the control, key and state planes.
    fn group_planes(&self, layout: &GroupLayout, capacity: u32) -> (Handle, Handle, Handle) {
        let state_words = (capacity + 2) * layout.stride;
        let key_words = capacity * layout.keys.slot_words();
        let control = self.allocate(CONTROL_WORDS * 4);
        let keys = self.allocate(key_words as usize * 4);
        let states = self.allocate(state_words as usize * 4);
        GroupInitKernel::new(
            vec![vec![0], vec![EMPTY], layout.init()],
            self.client.clone(),
            self.settings(),
            self.define_count.clone(),
        )
        .launch(&[
            (control.clone(), CONTROL_WORDS as u32),
            (keys.clone(), key_words),
            (states.clone(), state_words),
        ]);
        self.counters.launches.fetch_add(1, Ordering::Relaxed);
        (control, keys, states)
    }
}

impl DeviceGroupTable {
    pub fn stats(&self) -> GroupTableStats {
        self.stats
    }

    /// Accumulated batches not yet completed.
    pub fn pending_batches(&self) -> usize {
        self.pending.len()
    }

    /// Stop retaining the input planes of fused batches up to `through` (a
    /// [`GroupTableStats::fused_batches`] value read after the submission),
    /// leaving their errors pending. The caller must already have waited
    /// for that work and checked those inputs (for example
    /// `Client::sync_buffers` of them, taken right after the submission):
    /// completion no longer synchronizes or checks them.
    pub(crate) fn release_inputs(&mut self, through: u64) {
        self.fused_inputs.retain(|(batch, _)| *batch > through);
    }

    /// Complete, then bound the groups the table holds: claimed hash slots
    /// plus the two fixed slots. Completion reads the control words once; with
    /// no batch pending since the last completion nothing is read.
    pub fn groups_upper_bound(&mut self) -> Result<u64, ExecutionError> {
        block_on(self.groups_upper_bound_async())
    }
    /// [`Self::groups_upper_bound`] without blocking the thread.
    pub(crate) async fn groups_upper_bound_async(&mut self) -> Result<u64, ExecutionError> {
        if self.poisoned {
            return Err(POISONED);
        }
        if !self.pending.is_empty() {
            self.complete_async().await?;
        }
        Ok(u64::from(self.claimed) + 2)
    }

    /// Re-choose the local pre-aggregation plan from the groups claimed as of
    /// the last completion instead of the limit: a large table that has seen
    /// at most 64 groups pre-aggregates later batches in shared memory, and
    /// stops again once more groups appear. Nothing is read back.
    pub fn adapt_local_plan(&mut self) {
        let seen = (u64::from(self.claimed) + 2).min(u64::from(MAX_GROUPS)) as u32;
        let hw = &self.client.properties().hardware;
        self.local = local_plan(
            &self.client,
            seen.min(self.max_groups),
            (self.layout.stride, self.layout.keys.slot_words()),
            hw.max_shared_memory_size,
        );
        self.stats.local_slots = self.local.map_or(0, |plan| plan.slots);
    }

    /// Complete, then empty the table in place (one init kernel) so it can
    /// accumulate again; input-row accounting restarts. Callers materialize
    /// first to keep the groups.
    pub fn reset(&mut self) -> Result<(), ExecutionError> {
        block_on(self.reset_async())
    }
    /// [`Self::reset`] without blocking the thread.
    pub(crate) async fn reset_async(&mut self) -> Result<(), ExecutionError> {
        self.complete_async().await?;
        let state_words = (self.capacity + 2) * self.layout.stride;
        GroupInitKernel::new(
            vec![vec![0], vec![EMPTY], self.layout.init()],
            self.client.clone(),
            self.executor.settings(),
            self.executor.define_count.clone(),
        )
        .launch(&[
            (self.control.clone(), CONTROL_WORDS as u32),
            (
                self.keys.clone(),
                self.capacity * self.layout.keys.slot_words(),
            ),
            (self.states.clone(), state_words),
        ]);
        self.counters.launches.fetch_add(1, Ordering::Relaxed);
        self.stats.input_rows = 0;
        self.claimed = 0;
        Ok(())
    }

    /// Complete, then raise the group limit to `max_groups` in place. When
    /// the capacity grows, a larger table is allocated and every present slot
    /// is merged into it on the device (one init and one rehash kernel);
    /// nothing is read back. The local pre-aggregation plan is re-chosen for
    /// the new limit. Input-row accounting carries over.
    pub fn grow(&mut self, max_groups: u32) -> Result<(), ExecutionError> {
        block_on(self.grow_async(max_groups))
    }
    /// [`Self::grow`] without blocking the thread.
    pub(crate) async fn grow_async(&mut self, max_groups: u32) -> Result<(), ExecutionError> {
        self.complete_async().await?;
        if !(self.max_groups..=MAX_GROUPS).contains(&max_groups) {
            return Err(ExecutionError::InvalidAggregation {
                reason: "a group table only grows, up to MAX_GROUPS",
            });
        }
        let executor = self.executor.clone();
        let (capacity, table_bytes) = executor.group_table_size(&self.layout, max_groups)?;
        if capacity > self.capacity {
            let (control, keys, states) = executor.group_planes(&self.layout, capacity);
            GroupRehashKernel {
                layout: self.layout.clone(),
                client: self.client.clone(),
                settings: executor.settings(),
                definitions: executor.define_count.clone(),
            }
            .launch(
                self.capacity,
                capacity,
                [
                    self.keys.clone(),
                    self.states.clone(),
                    control.clone(),
                    keys.clone(),
                    states.clone(),
                ],
            );
            self.counters.launches.fetch_add(1, Ordering::Relaxed);
            // The old planes stay alive until the next completion.
            self.retained.extend([
                std::mem::replace(&mut self.control, control),
                std::mem::replace(&mut self.keys, keys),
                std::mem::replace(&mut self.states, states),
            ]);
            self.capacity = capacity;
            self.stats.capacity = capacity;
            self.stats.table_bytes = table_bytes;
            self.stats.grows += 1;
        }
        self.max_groups = max_groups;
        self.stats.max_groups = max_groups;
        let hw = &self.client.properties().hardware;
        self.local = local_plan(
            &self.client,
            max_groups,
            (self.layout.stride, self.layout.keys.slot_words()),
            hw.max_shared_memory_size,
        );
        self.stats.local_slots = self.local.map_or(0, |plan| plan.slots);
        Ok(())
    }

    /// Force (or disable) the local path for tests and benchmarks.
    #[doc(hidden)]
    pub fn set_local_plan(&mut self, slots: u32, tiles: u32) {
        assert!(slots == 0 || (slots.is_power_of_two() && tiles > 0));
        let plan = (slots > 0).then_some(LocalPlan { slots, tiles });
        if let Some(plan) = plan {
            let limit = self.client.properties().hardware.max_shared_memory_size as u64;
            assert!(
                plan.shared_bytes(self.layout.stride, self.layout.keys.slot_words()) <= limit,
                "local table exceeds the device's shared memory"
            );
        }
        self.local = plan;
        self.stats.local_slots = slots;
    }

    /// Evaluate the key, arguments and predicates inside the accumulate
    /// kernel (default), or as separate expression / selection kernels whose
    /// planes the accumulate kernel reads. Results and errors are the same.
    pub fn set_fusion(&mut self, enabled: bool) {
        self.fusion = enabled;
    }

    /// Test hook: see `KeyLayout::claim_delay`.
    #[cfg(test)]
    pub(crate) fn set_claim_delay(&mut self, iterations: u32) {
        self.layout.keys.claim_delay = iterations;
    }

    /// Accumulate every logical row of a resident batch. Nothing is read back.
    pub fn accumulate(
        &mut self,
        batch: &DeviceBatch,
        parameters: &Parameters,
    ) -> Result<(), ExecutionError> {
        self.accumulate_filtered(batch, &[], parameters)
    }

    /// Accumulate the rows for which every Bool predicate is TRUE (a NULL
    /// predicate rejects the row), as a chain of filters would. Fused, this
    /// is one kernel launch; checked overflow is reported per predicate (each
    /// evaluated only on rows the earlier ones accept), then for the key and
    /// arguments of accepted rows, smallest row first. Nothing is read back.
    pub fn accumulate_filtered(
        &mut self,
        batch: &DeviceBatch,
        predicates: &[KernelProgram],
        parameters: &Parameters,
    ) -> Result<(), ExecutionError> {
        if self.poisoned {
            return Err(POISONED);
        }
        if predicates.iter().any(|p| p.output_type() != DataType::Bool) {
            return Err(ExecutionError::OutputType {
                expected: DataType::Bool,
                actual: predicates
                    .iter()
                    .map(KernelProgram::output_type)
                    .find(|&t| t != DataType::Bool)
                    .expect("non-Bool predicate"),
            });
        }
        batch.validate_client(&self.client)?;
        if self.fusion
            && let Some(source) = self.fused_source(batch, predicates, parameters)?
        {
            return self.accumulate_fused(batch, source, parameters);
        }
        if !self.maps.is_empty() {
            return Err(ExecutionError::UnsupportedDevice {
                reason: "a star table's programs do not fit one kernel",
            });
        }
        let mut selection: Option<DeviceSelection> = None;
        for predicate in predicates {
            selection = Some(match &selection {
                None => self
                    .executor
                    .select_resident(predicate, batch, parameters)?,
                Some(selected) => self
                    .executor
                    .filter_selected(predicate, batch, selected, parameters)?,
            });
        }
        let batches = self.stats.batches;
        self.accumulate_impl(batch, selection.as_ref(), parameters)?;
        // Filter errors are reported before the batch's own errors. A batch
        // with no rows launches nothing and pushes no dependencies.
        if let Some(selection) = selection
            && self.stats.batches > batches
        {
            match self.pending.last_mut() {
                Some(dependencies) if batch.row_count() != 0 => {
                    dependencies.insert(0, Dependency::Filters(selection))
                }
                _ => self.pending.push(vec![Dependency::Filters(selection)]),
            }
        }
        Ok(())
    }

    /// Accumulate only the selected original rows. No count is read.
    pub fn accumulate_selected(
        &mut self,
        batch: &DeviceBatch,
        selection: &DeviceSelection,
        parameters: &Parameters,
    ) -> Result<(), ExecutionError> {
        self.accumulate_impl(batch, Some(selection), parameters)
    }

    /// The fused programs for this batch and predicates, or `None` when they
    /// cannot share one kernel (inconsistent input declarations, more than
    /// [`MAX_FUSED_NODES`] nodes, or too many buffer bindings), in which case
    /// the planes path runs. Both outcomes are cached per predicate set.
    fn fused_source(
        &mut self,
        batch: &DeviceBatch,
        predicates: &[KernelProgram],
        parameters: &Parameters,
    ) -> Result<Option<Arc<FusedSource>>, ExecutionError> {
        let cached = self.fused.as_ref().is_some_and(|cache| {
            cache.predicates.len() == predicates.len()
                && cache
                    .predicates
                    .iter()
                    .zip(predicates)
                    .all(|(a, b)| a.same_program(b))
        });
        if !cached {
            let lookups: Vec<_> = self.maps.iter().map(|map| &map.lookup).collect();
            self.fused = Some(FusedCache {
                predicates: predicates.to_vec(),
                programs: fused_programs(&self.programs(), predicates, &lookups).map(Arc::new),
                source: None,
            });
        }
        let cache = self.fused.as_mut().expect("fused cache");
        let Some(programs) = &cache.programs else {
            return Ok(None);
        };
        let layout = batch.layout(&programs.union);
        let source = match &cache.source {
            Some(source) if source.layout == layout => source.clone(),
            _ => {
                let source = Arc::new(FusedSource {
                    layout,
                    values: programs.values.clone(),
                    roots: programs.roots.clone(),
                    predicates: programs.predicates.clone(),
                    lookups: programs.lookups.clone(),
                });
                cache.source = Some(source.clone());
                source
            }
        };
        batch.validate(&self.client, &source.layout, parameters)?;
        self.executor
            .preflight_expression(&source.layout, u64::from(batch.row_count()))?;
        Ok(binds_fused(&self.executor, &source.layout, self.maps.len()).then_some(source))
    }

    /// One fused launch: no expression planes, no selection.
    fn accumulate_fused(
        &mut self,
        batch: &DeviceBatch,
        source: Arc<FusedSource>,
        parameters: &Parameters,
    ) -> Result<(), ExecutionError> {
        let rows = batch.row_count();
        let input_rows = self.stats.input_rows + u64::from(rows);
        if input_rows > MAX_GROUP_INPUT_ROWS {
            return Err(ExecutionError::InvalidAggregation {
                reason: "group table input exceeds 2^32 - 1 rows",
            });
        }
        let executor = &self.executor;
        let words = source.error_words();
        executor.enforce(ResourceEstimate {
            device_bytes: words as u64 * 4,
            retained_bytes: words as u64 * 4,
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let scalars = source
            .layout
            .bind_scalars(source.layout.extent(u64::from(rows))?, parameters)?;
        self.stats.batches += 1;
        self.stats.input_rows = input_rows;
        if rows == 0 {
            return Ok(());
        }
        let mut buffers: Vec<Handle> = source
            .layout
            .buffers()
            .iter()
            .filter(|s| s.access() == BufferAccess::ReadOnly)
            .map(|slot| match slot.source() {
                crate::abi::BufferSource::Column(_) => batch.value_handle(slot.name()),
                crate::abi::BufferSource::ColumnValidity(_) => batch.validity_handle(slot.name()),
                _ => unreachable!("read-only input"),
            })
            .collect();
        let errors = self.client.create_from_slice(&vec![0xff_u8; words * 4]);
        self.fused_inputs
            .push((self.stats.fused_batches + 1, buffers.clone()));
        buffers.extend(self.maps.iter().map(|map| map.numbers.clone()));
        buffers.extend([
            self.control.clone(),
            self.keys.clone(),
            self.states.clone(),
            errors.clone(),
        ]);
        let lookups: Vec<_> = self.maps.iter().map(|map| map.scalars).collect();
        let settings = executor.settings();
        let local = self.local.filter(|plan| {
            u64::from(rows) + u64::from(plan.rows_per_cube(settings.cube_dim.x))
                <= u64::from(u32::MAX)
        });
        GroupAccumulateKernel::new(
            self.layout.clone(),
            GroupSource::Fused(source),
            local,
            self.client.clone(),
            settings,
            executor.define_count.clone(),
        )
        .launch(rows, self.capacity, &buffers, &scalars, &lookups);
        self.counters.launches.fetch_add(1, Ordering::Relaxed);
        self.stats.fused_batches += 1;
        self.pending.push(vec![Dependency::Fused(errors, words)]);
        Ok(())
    }

    fn programs(&self) -> Vec<&KernelProgram> {
        self.keys_programs.iter().chain(&self.arguments).collect()
    }

    fn accumulate_impl(
        &mut self,
        batch: &DeviceBatch,
        selection: Option<&DeviceSelection>,
        parameters: &Parameters,
    ) -> Result<(), ExecutionError> {
        if self.poisoned {
            return Err(POISONED);
        }
        let executor = &self.executor;
        if !binds_planes(executor, &self.layout) {
            return Err(ExecutionError::UnsupportedDevice {
                reason: "grouped aggregates exceed the device buffer binding limit",
            });
        }
        batch.validate_client(&self.client)?;
        if selection.is_some_and(|s| !s.belongs_to(batch)) {
            return Err(ExecutionError::SelectionSourceMismatch);
        }
        let rows = batch.row_count();
        let input_rows = self.stats.input_rows + u64::from(rows);
        if input_rows > MAX_GROUP_INPUT_ROWS {
            return Err(ExecutionError::InvalidAggregation {
                reason: "group table input exceeds 2^32 - 1 rows",
            });
        }
        let owned: Vec<KernelProgram> = self.programs().into_iter().cloned().collect();
        let programs: Vec<&KernelProgram> = owned.iter().collect();
        for program in &programs {
            let layout = batch.layout(program);
            batch.validate(&self.client, &layout, parameters)?;
            executor.preflight_expression(&layout, u64::from(rows))?;
        }
        executor.enforce(executor.expression_estimate(batch, selection, &programs)?)?;
        self.stats.batches += 1;
        self.stats.input_rows = input_rows;
        if rows == 0 {
            return Ok(());
        }
        let engine = executor.without_budget();

        // (values, validity) per evaluated program: key first, then arguments.
        let mut planes = Vec::with_capacity(programs.len());
        let mut dependencies = Vec::new();
        match selection {
            None => {
                for program in &programs {
                    let input = engine.submit_resident_expression(program, batch, parameters)?;
                    self.retained.extend(input.retained.iter().cloned());
                    planes.push((input.values.clone(), input.validity.clone()));
                    dependencies.push(Dependency::Dense(input));
                }
            }
            Some(selection) => {
                let names: Vec<String> = (0..programs.len()).map(|i| format!("p{i}")).collect();
                let named: Vec<(&str, &KernelProgram)> = names
                    .iter()
                    .map(String::as_str)
                    .zip(programs.iter().copied())
                    .collect();
                let projection = engine.project_selected(batch, selection, &named, parameters)?;
                for output in projection.outputs.iter() {
                    self.retained
                        .extend(output.submitted.retained.iter().cloned());
                    planes.push((
                        output.submitted.values.clone(),
                        output.submitted.validity.clone(),
                    ));
                }
                self.retained.extend(selection.handles());
                dependencies.push(Dependency::Selected(projection));
            }
        }
        let missing = || ExecutionError::InvalidAggregation {
            reason: "group input plane missing",
        };
        let key_columns = self.layout.keys.columns();
        let mut buffers = Vec::with_capacity(self.layout.buffer_count());
        for (nullable, (values, validity)) in self.layout.keys.nullable.iter().zip(&planes) {
            let values = values.clone().ok_or_else(missing)?;
            let validity = match (nullable, validity) {
                (true, Some(validity)) => validity.clone(),
                (true, None) => return Err(missing()),
                (false, _) => values.clone(),
            };
            buffers.extend([values, validity]);
        }
        let dummy = buffers[0].clone();
        buffers.extend([
            selection
                .map(DeviceSelection::count_handle)
                .unwrap_or_else(|| dummy.clone()),
            self.control.clone(),
            self.keys.clone(),
            self.states.clone(),
        ]);
        for (argument, (values, validity)) in
            self.layout.arguments.iter().zip(&planes[key_columns..])
        {
            if argument.reads_values() {
                buffers.push(values.clone().ok_or(ExecutionError::InvalidAggregation {
                    reason: "group input plane missing",
                })?);
            }
            if argument.reads_validity() {
                buffers.push(validity.clone().ok_or(ExecutionError::InvalidAggregation {
                    reason: "group input plane missing",
                })?);
            }
        }
        let settings = executor.settings();
        // Row indices of the local path must not wrap past U32.
        let local = self.local.filter(|plan| {
            u64::from(rows) + u64::from(plan.rows_per_cube(settings.cube_dim.x))
                <= u64::from(u32::MAX)
        });
        GroupAccumulateKernel::new(
            self.layout.clone(),
            GroupSource::Planes {
                selected: selection.is_some(),
            },
            local,
            self.client.clone(),
            settings,
            executor.define_count.clone(),
        )
        .launch(rows, self.capacity, &buffers, &[], &[]);
        self.counters.launches.fetch_add(1, Ordering::Relaxed);
        self.pending.push(dependencies);
        Ok(())
    }

    fn table_handles(&self) -> Vec<Handle> {
        vec![self.control.clone(), self.keys.clone(), self.states.clone()]
    }

    /// Block, then check every accumulated batch's key/argument errors and the
    /// group limit. Releases the per-batch expression planes on success.
    pub fn complete(&mut self) -> Result<(), ExecutionError> {
        block_on(self.complete_async())
    }
    /// [`Self::complete`] without blocking the thread.
    pub(crate) async fn complete_async(&mut self) -> Result<(), ExecutionError> {
        if self.poisoned {
            return Err(POISONED);
        }
        self.complete_with(Vec::new()).await.map(|_| ())
    }

    /// [`Self::complete_async`] that also reads `more`, which nothing else has
    /// to be known for, in the same round trip.
    async fn complete_with(
        &mut self,
        more: Vec<(Handle, usize)>,
    ) -> Result<Vec<Bytes>, ExecutionError> {
        let result = self.complete_impl(more).await;
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    async fn complete_impl(
        &mut self,
        more: Vec<(Handle, usize)>,
    ) -> Result<Vec<Bytes>, ExecutionError> {
        let mut handles = self.table_handles();
        handles.extend(self.retained.iter().cloned());
        handles.extend(
            self.fused_inputs
                .iter()
                .flat_map(|(_, h)| h.iter().cloned()),
        );
        // One read for the control words and every fused batch's error words.
        let mut planes = vec![(self.control.clone(), CONTROL_WORDS * 4)];
        for batch in &self.pending {
            for dependency in batch {
                if let Dependency::Fused(errors, words) = dependency {
                    planes.push((errors.clone(), words * 4));
                }
            }
        }
        let own = planes.len();
        planes.extend(more);
        let read = self.counters.read_planes_async(&self.client, planes);
        let mut planes = synchronized_with(&self.client, &handles, read).await?;
        let more = planes.split_off(own);
        let to_words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_ne_bytes(*w))
                .collect()
        };
        let mut fused = planes[1..].iter();
        let mut exit = ExitContext::default();
        for batch in &self.pending {
            let mut overflows = Overflows::default();
            for dependency in batch {
                overflows.check(match dependency {
                    Dependency::Dense(input) => {
                        input.check_errors(&self.client, &self.counters).await
                    }
                    Dependency::Selected(projection) => {
                        projection.complete_in(&mut exit).await.map(|_| ())
                    }
                    Dependency::Filters(selection) => {
                        selection.count_in(&mut exit).await.map(|_| ())
                    }
                    Dependency::Fused(..) => {
                        let words = to_words(fused.next().expect("fused error words"));
                        match words.iter().find(|&&row| row != EMPTY) {
                            Some(&row) => {
                                Err(ExecutionError::IntegerOverflow { row: row as usize })
                            }
                            None => Ok(()),
                        }
                    }
                })?;
            }
            overflows.finish()?;
        }
        let words = to_words(&planes[0]);
        // Claimed hash slots plus the two fixed slots bound the groups seen.
        let claimed = u64::from(words[CONTROL_GROUPS]);
        if words[CONTROL_OVERFLOW] != 0 || claimed > u64::from(self.max_groups) {
            return Err(ExecutionError::GroupLimitExceeded {
                max_groups: self.max_groups,
            });
        }
        self.claimed = words[CONTROL_GROUPS];
        self.pending.clear();
        self.retained.clear();
        self.fused_inputs.clear();
        Ok(more)
    }

    /// A batch with a row for each slot of a range below `capacity + 2`, for
    /// another aggregate over the groups: `columns` of the key, and the column
    /// `present`, which is NULL where the slot holds no group. Only for a
    /// completed table with a one-word key: a longer one can hold a group
    /// twice.
    pub(crate) fn slots(
        &self,
        slots: &Range<u32>,
        present: &str,
        columns: &[SlotColumn],
    ) -> Result<DeviceBatch, ExecutionError> {
        if self.layout.keys.wide() || !self.pending.is_empty() || slots.end > self.capacity + 2 {
            return Err(ExecutionError::InvalidAggregation {
                reason: "the groups are not exact on the device",
            });
        }
        let executor = &self.executor;
        let rows = slots.end - slots.start;
        let plane = |words: usize| executor.allocate(rows as usize * 4 * words);
        let kernel = |plane| GroupSlotsKernel {
            plane,
            stride: self.layout.stride,
            client: self.client.clone(),
            settings: executor.settings(),
            definitions: executor.define_count.clone(),
        };
        let flag = plane(1);
        kernel(SlotPlane::Present).launch(
            self.capacity,
            slots,
            std::slice::from_ref(&self.states),
            std::slice::from_ref(&flag),
            [0; 4],
        );
        let mut planes = vec![Plane {
            name: present.into(),
            ty: DataType::I32,
            nullable: true,
            values: flag.clone(),
            valid: Some(flag),
        }];
        for column in columns {
            let wide = column.wide;
            let (values, valid) = (plane(1 + usize::from(wide)), plane(1));
            let (divisor, radix) = column.digit.unwrap_or((1, 1));
            let packed = column.digit.is_some();
            // The kernel reads a word that is not packed as if it were unsigned.
            let base = column.base.wrapping_sub(if packed { 0 } else { 1 << 31 });
            kernel(SlotPlane::Key { packed, wide }).launch(
                self.capacity,
                slots,
                &[self.keys.clone(), self.states.clone()],
                &[values.clone(), valid.clone()],
                [divisor, radix, base as u32, (base >> 32) as u32],
            );
            planes.push(Plane {
                name: column.name.clone(),
                ty: if wide { DataType::I64 } else { DataType::I32 },
                nullable: column.nullable,
                values,
                valid: Some(valid),
            });
        }
        let launches = planes.len() as u64;
        self.counters
            .launches
            .fetch_add(launches, Ordering::Relaxed);
        DeviceBatch::of_planes(self.client.clone(), rows, planes)
    }

    /// Complete, then compact the present groups on the device (one small
    /// kernel) and read back only those rows, then decode every group.
    pub fn materialize(&mut self) -> Result<GroupedResult, ExecutionError> {
        block_on(self.materialize_async())
    }
    /// [`Self::materialize`] without blocking the thread.
    pub(crate) async fn materialize_async(&mut self) -> Result<GroupedResult, ExecutionError> {
        // How many groups there are is only known when the work is done. Often
        // they are few: then this is the only round trip.
        if !self.poisoned && !self.pending.is_empty() && self.max_groups <= GUESS_GROUPS {
            let limit = self.max_groups.min(FEW_ROWS - 2) + 2;
            let planes = self.compact(limit, None);
            let planes = self.complete_with(planes).await?;
            let present = first_word(&planes[0]);
            if present <= limit.min(self.max_groups) {
                return Ok(self.decode(present as usize, &planes[1]));
            }
        }
        self.groups_upper_bound_async().await?;
        // Claimed hash slots plus the fixed slots bound the present groups.
        let bound = self.claimed + 2;
        let planes = self.compact(bound, None);
        let planes = self
            .counters
            .read_planes_async(&self.client, planes)
            .await?;
        let present = first_word(&planes[0]);
        if present > bound {
            return Err(ExecutionError::InvalidAggregation {
                reason: "group compaction found more groups than claimed",
            });
        }
        if present > self.max_groups {
            return Err(ExecutionError::GroupLimitExceeded {
                max_groups: self.max_groups,
            });
        }
        Ok(self.decode(present as usize, &planes[1]))
    }

    /// The groups that can be among the first of `top`, in no order and with
    /// others, up to all of them. `None` when the table has to read all of
    /// them: few groups, or too many that are close to the last one needed.
    pub(crate) async fn materialize_top_async(
        &mut self,
        top: &TopGroups,
    ) -> Result<Option<GroupedResult>, ExecutionError> {
        self.groups_upper_bound_async().await?;
        let limit = top.groups.saturating_mul(4).max(FEW_ROWS);
        // A longer key can have two slots, each with some of its rows.
        if self.layout.keys.wide() || self.claimed / 4 < limit {
            return Ok(None);
        }
        let ranks = self.rank(top);
        let mut planes = self.compact(limit, Some(ranks.clone()));
        planes.push((ranks[1].clone(), 8));
        let planes = self
            .counters
            .read_planes_async(&self.client, planes)
            .await?;
        let groups = u32::from_ne_bytes(planes[2][4..8].try_into().expect("group count"));
        if groups > self.max_groups {
            return Err(ExecutionError::GroupLimitExceeded {
                max_groups: self.max_groups,
            });
        }
        let present = first_word(&planes[0]);
        Ok((present <= limit).then(|| self.decode(present as usize, &planes[1])))
    }

    /// The rank of every slot, and the lowest one that `top` needs: the two
    /// last buffers of a ranked [`GroupCompactKernel`].
    fn rank(&self, top: &TopGroups) -> [Handle; 2] {
        let executor = &self.executor;
        let slots = self.capacity as usize + 2;
        let ranks = executor.allocate(slots * 4);
        let counts = executor.allocate(RANKS as usize * 4);
        let found = executor.allocate(8);
        GroupInitKernel::new(
            vec![vec![0]],
            self.client.clone(),
            executor.settings(),
            executor.define_count.clone(),
        )
        .launch(&[(counts.clone(), RANKS)]);
        GroupRankKernel {
            stride: self.layout.stride,
            order: self.entries[top.aggregate].decode,
            descending: top.descending,
            nulls_first: top.nulls_first,
            client: self.client.clone(),
            settings: executor.settings(),
            definitions: executor.define_count.clone(),
        }
        .launch(
            self.capacity,
            top.base,
            [self.states.clone(), ranks.clone(), counts.clone()],
        );
        GroupThresholdKernel {
            client: self.client.clone(),
            settings: executor.settings(),
            definitions: executor.define_count.clone(),
        }
        .launch(top.groups, counts, found.clone());
        self.counters.launches.fetch_add(3, Ordering::Relaxed);
        [ranks, found]
    }

    /// Writes the present groups, or the ones of `ranks`, next to each other:
    /// their number, and up to `limit` rows of [`compact_row_words`].
    fn compact(&self, limit: u32, ranks: Option<[Handle; 2]>) -> Vec<(Handle, usize)> {
        let executor = &self.executor;
        let bytes = limit as usize * compact_row_words(&self.layout) as usize * 4;
        let count = executor.allocate(4);
        let rows = executor.allocate(bytes);
        GroupInitKernel::new(
            vec![vec![0]],
            self.client.clone(),
            executor.settings(),
            executor.define_count.clone(),
        )
        .launch(&[(count.clone(), 1)]);
        GroupCompactKernel {
            layout: self.layout.clone(),
            ranked: ranks.is_some(),
            client: self.client.clone(),
            settings: executor.settings(),
            definitions: executor.define_count.clone(),
        }
        .launch(
            self.capacity,
            limit,
            [
                self.keys.clone(),
                self.states.clone(),
                count.clone(),
                rows.clone(),
            ],
            ranks,
        );
        self.counters.launches.fetch_add(2, Ordering::Relaxed);
        vec![(count, 4), (rows, bytes)]
    }

    /// `present` rows that [`Self::compact`] wrote.
    fn decode(&self, present: usize, data: &[u8]) -> GroupedResult {
        let _decode = crate::profiling::scope!(crate::profiling::Metric::ScalarDecodeNs);
        let capacity = self.capacity as usize;
        let width = compact_row_words(&self.layout) as usize;
        let word = |index: usize| {
            u32::from_ne_bytes(data[index * 4..index * 4 + 4].try_into().expect("word"))
        };
        let slots = 0..present;
        let key_columns = self.layout.keys.columns();
        let key_words = self.layout.keys.words() as usize;
        let mut out_keys: Vec<Vec<Option<i32>>> = (0..key_columns)
            .map(|_| Vec::with_capacity(slots.len()))
            .collect();
        let mut columns: Vec<Vec<AggregateValue>> = self
            .entries
            .iter()
            .map(|_| Vec::with_capacity(slots.len()))
            .collect();
        for row in slots.clone() {
            let base = row * width;
            let slot = word(base) as usize;
            if self.layout.keys.wide() {
                let mask = if self.layout.keys.null_word() {
                    word(base + key_words)
                } else {
                    0
                };
                for (i, column) in out_keys.iter_mut().enumerate() {
                    column.push((mask & (1 << i) == 0).then(|| word(base + 1 + i) as i32));
                }
            } else {
                out_keys[0].push(match slot {
                    s if s == capacity + 1 => None,
                    s if s == capacity => Some(EMPTY as i32),
                    _ => Some(word(base + 1) as i32),
                });
            }
            // Every aggregate of this group reads the same slot words.
            let w = |offset: u32| word(base + 1 + key_words + offset as usize);
            for (entry, column) in self.entries.iter().zip(&mut columns) {
                column.push(match entry.decode {
                    Decode::Count { count } => AggregateValue::Count(u64::from(w(count))),
                    Decode::Sum { count, low } => AggregateValue::I64(
                        (w(count) != 0)
                            .then(|| ((u64::from(w(low + 1)) << 32) | u64::from(w(low))) as i64),
                    ),
                    Decode::Min { count, word } | Decode::Max { count, word } => {
                        AggregateValue::I32((w(count) != 0).then(|| (w(word) ^ SIGN) as i32))
                    }
                });
            }
        }
        if self.layout.keys.wide() {
            merge_repeated_keys(&self.entries, &mut out_keys, &mut columns);
        }
        let columns = self
            .entries
            .iter()
            .map(|entry| entry.name.clone())
            .zip(columns)
            .collect();
        let mut out_keys = out_keys.into_iter();
        GroupedResult {
            keys: out_keys.next().expect("one key column"),
            extra_keys: out_keys.collect(),
            columns,
        }
    }
}

fn first_word(bytes: &[u8]) -> u32 {
    u32::from_ne_bytes(bytes[..4].try_into().expect("one word"))
}

/// A column of [`DeviceGroupTable::slots`].
#[derive(Clone, Debug)]
pub(crate) struct SlotColumn {
    pub(crate) name: String,
    /// The divisor and radix of its digit, when the key word packs several
    /// columns. Digit 0 is NULL.
    pub(crate) digit: Option<(u32, u32)>,
    /// What to add to the word or the digit.
    pub(crate) base: i64,
    /// An I64 column, else I32.
    pub(crate) wide: bool,
    pub(crate) nullable: bool,
}

/// Folds rows of a repeated wide key into the first one (see the
/// `group_kernel` module docs: a relaxed read of a key word written by
/// another lane can split a group across two slots). Normally nothing
/// repeats and nothing moves.
fn merge_repeated_keys(
    entries: &[Entry],
    keys: &mut [Vec<Option<i32>>],
    columns: &mut [Vec<AggregateValue>],
) {
    let rows = keys.first().map_or(0, Vec::len);
    let mut first: HashMap<Vec<Option<i32>>, usize> = HashMap::with_capacity(rows);
    let mut repeated = Vec::new();
    for row in 0..rows {
        let key: Vec<_> = keys.iter().map(|column| column[row]).collect();
        match first.get(&key) {
            Some(&into) => repeated.push((row, into)),
            None => {
                first.insert(key, row);
            }
        }
    }
    if repeated.is_empty() {
        return;
    }
    for &(row, into) in &repeated {
        for (entry, column) in entries.iter().zip(columns.iter_mut()) {
            let value = column[row].clone();
            column[into] = merge_value(entry.decode, &column[into], &value);
        }
    }
    let drop: BTreeSet<usize> = repeated.iter().map(|&(row, _)| row).collect();
    fn keep<T>(column: &mut Vec<T>, drop: &BTreeSet<usize>) {
        let mut row = 0;
        column.retain(|_| {
            row += 1;
            !drop.contains(&(row - 1))
        });
    }
    keys.iter_mut().for_each(|column| keep(column, &drop));
    columns.iter_mut().for_each(|column| keep(column, &drop));
}

fn merge_value(decode: Decode, a: &AggregateValue, b: &AggregateValue) -> AggregateValue {
    match (decode, a, b) {
        (Decode::Count { .. }, AggregateValue::Count(a), AggregateValue::Count(b)) => {
            AggregateValue::Count(a + b)
        }
        (Decode::Sum { .. }, AggregateValue::I64(a), AggregateValue::I64(b)) => {
            AggregateValue::I64(match (a, b) {
                (Some(a), Some(b)) => Some(a.wrapping_add(*b)),
                (a, b) => a.or(*b),
            })
        }
        (Decode::Min { .. }, AggregateValue::I32(a), AggregateValue::I32(b)) => {
            AggregateValue::I32(match (a, b) {
                (Some(a), Some(b)) => Some(*a.min(b)),
                (a, b) => a.or(*b),
            })
        }
        (Decode::Max { .. }, AggregateValue::I32(a), AggregateValue::I32(b)) => {
            AggregateValue::I32(match (a, b) {
                (Some(a), Some(b)) => Some(*a.max(b)),
                (a, b) => a.or(*b),
            })
        }
        _ => unreachable!("one decode per aggregate column"),
    }
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
#[path = "group_tests.rs"]
mod tests;
