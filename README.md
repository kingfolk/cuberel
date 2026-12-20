# Cuberel

An embedded analytical SQL database in Rust, with a query compiler that targets
portable compute kernels through CubeCL.

```rust,no_run
let db = cuberel::connect()?;
println!("{}", db.sql("SELECT count(*) FROM 'hits.parquet'")?.table()?);
```

It reads Parquet, CSV and JSON files, uses every processor and, on a Mac, the
GPU, and stays under one memory limit. See [the connection](docs/database.md)
and [the command line](docs/cli.md).
The rest of this page is about the layers below it.

The library builds and validates runtime expressions, lowers nullable `f32`
arithmetic, checked I32 arithmetic and nullable boolean predicates to CubeCL IR, and executes on a selected CPU or native
Metal client. No `#[cube]`, Rust source generation or runtime rustc invocation is
used by this query path. Optional Arrow host adapters and opt-in DataFusion SQL
registration and explicitly selected filter/project/global-aggregate device fragments are available.
The backend smoke example separately initializes a real device and round-trips
a buffer; it does **not** compile or launch a compute kernel.

## Optional SQL integration

The `datafusion` feature pins DataFusion 55.2.0 and Arrow 59.2.0. Register the
adapter on a default `SessionStateBuilder`. `AdapterOptions::planning_only()`
keeps DataFusion's CPU plan; `AdapterOptions::with_executor(executor)` opts into
supported filter/project `CubeExec` fragments. Registration preserves the
standard optimizer rules and appends a final property check. CPU planning works
without a CubeCL runtime. See the [registration contract](docs/datafusion-integration.md),
[semantic allow-list](docs/sql-semantics.md) and [execution limits](docs/sql-execution.md).
The `parquet` feature reads [Parquet files as tables](docs/parquet.md), decoding
each column once into a bounded cache. `QueryPool` puts queries and caches
under [one memory limit](docs/memory.md), with spilling, queueing and timeouts.
Bounded global COUNT, Int32 MIN/MAX and widening Int32 SUM are described in
[SQL aggregation](docs/sql-global-aggregates.md), including cross-batch and
partition merge contracts.
The [SQL lifecycle contract](docs/sql-lifecycle.md) specifies shared resource
limits, consumer-owned output reservations, backpressure and cancellation drain.
See [opt-in batched aggregate readback](docs/aggregate-readback.md) for the host scalar scheduling option and its measured limits.
Saved [SQL workload profiles](docs/sql-acceptance-profiles.md) make source layouts and logical memory budgets reproducible.
The [M4 evaluation](docs/benchmarks/sql-m4-acceptance.md) reports local improvements and the still-unmet CPU performance gate.
See the [explicit bounded batch policy](docs/sql-batch-policy.md) for source-size tuning and pre-upload request-row limits.
See the [SQL capability matrix](docs/sql-capabilities.md) for tested statements,
CPU fallback reasons and device execution boundaries.
Use [query profiles](docs/query-profile.md) to explain actual join and resource
decisions, collect per-operator metrics and compare runs in offline HTML.
See [SQL diagnostics](docs/sql-diagnostics.md) for placement reports, CPU-only and
required-candidate modes, EXPLAIN fields and measured fragment counters/timings.
The [SQL acceptance harness](docs/sql-acceptance.md) compares complete SQL and
DSL host-input paths against DataFusion CPU, with raw samples, actual plans and
[measured support boundaries](docs/benchmarks/sql-m3-acceptance.md).

Supported contiguous filter/project chains share one device upload and retain
selection state until the fragment exports Arrow. Pure rename/reorder projections
are composed by field position; CPU computations, exchanges and fetch keep their
evaluation boundaries. Run `cargo run --locked --all-features --example
datafusion_walkthrough -- cpu` (or `metal`) to inspect actual plans, normalized
programs, binding layouts, results and warm kernel reuse.

## Runtime expression execution

```rust
use cubecl::Device;
use cuberel::{Batch, ColumnData, DataType, Executor, Parameters, Schema, col, param, prepare};

let executor = Executor::new(Device::cpu()?.client())?;

let schema = Schema::new(
    &[("a", DataType::F32), ("b", DataType::F32)],
    &[("scale", DataType::F32), ("bias", DataType::F32)],
)?;
let expression = col("a") * param("scale") + col("b") + param("bias");
let program = prepare(&expression, &schema)?;
let a = [1.0_f32, 2.0, 3.0];
let b = [10.0_f32, 20.0, 30.0];
let batch = Batch::new(a.len())
    .with_column("a", ColumnData::F32(&a))?
    .with_column("b", ColumnData::F32(&b))?;
let parameters = Parameters::new()
    .with("scale", 2.0_f32)?
    .with("bias", 1.0_f32)?;
let result = executor.execute(&program, &batch, &parameters)?;
assert_eq!(result, [13.0, 25.0, 37.0]);
```

A prepared program can execute again with new named parameters or columns. Backend
selection is explicit; execution checks the output read before returning a result.
Empty batches validate inputs but allocate and launch nothing. The temporary host
interpreter has been removed; numerical tests assert independent expected results.

```sh
cargo run --locked --features cpu --example runtime_expr -- cpu
cargo run --locked --no-default-features --features metal --example runtime_expr -- metal
cargo test --locked --features metal --test all runtime_expr::
# Frontend construction/validation still works without a linked runtime.
cargo test --locked --no-default-features --test all expressions::
```

See [the expression API and semantics](docs/typed-expressions.md) for preparation
limits and raw node graphs. See [device execution and its limits](docs/runtime-emitter.md)
for IR construction, floating-point policy and the verification report.

## Checked I32 expressions

I32 supports same-type add/sub/mul and signed comparisons, including nullable columns
and parameters. Use `execute_i32` or `execute_nullable_i32`. Valid arithmetic that
overflows returns `IntegerOverflow { row }`; NULL operands suppress that operation's
overflow. There are no implicit F32/I32 casts. The optional Arrow adapter accepts
Int32Array too. See [checked integer semantics and ABI](docs/checked-i32.md).

I64 columns and parameters support wrapping add/sub/mul, signed comparisons,
`cast(DataType::I64)` from I32 and exact `high_word`/`low_word_biased` I32 splits;
I64 is not an output plane. The Arrow adapter binds Int64, Date32 (as I32 days) and
Decimal128 (unscaled, narrowed to I64). With range proofs and exact wide SUM this
places TPC-H Q6 on the device; see [TPC-H B1/B2/C1](docs/tpch-b1-b2-c1.md).

```sh
cargo run --locked --features cpu --example checked_i32 -- cpu
cargo run --locked --no-default-features --features metal --example checked_i32 -- metal
```

## Stable device selection

`executor.select(&predicate, &batch, &parameters)` submits a WHERE predicate and
stable compaction without reading its mask or count to the host. The returned
`DeviceSelection` owns pending device indices and count. Call `selected_count()`
for an explicit blocking count boundary, or `materialize()` for completed indices.
For `[10, NULL, 30, 40] WHERE x >= 30`, indices are `[2, 3]` in original row order.
`executor.compact_mask(&[0, 1, 0, 1])` provides the same path from a checked mask.

This API returns row IDs. Use the resident DeviceBatch and selected projection
APIs below to reuse uploads and export compacted data columns. See [selection semantics,
algorithm and costs](docs/stable-selection.md).

```sh
cargo run --locked --features cpu --example stable_selection -- cpu
cargo run --locked --no-default-features --features metal --example stable_selection -- metal
```

## Nullable F32 projection

Declare nullable fields through `Schema::from_fields` and
`Field::new("a", DataType::F32).with_nullable(true)`. Bind columns with
`ColumnData::NullableF32 { values, validity }` (dense U32 0/1 flags), and nullable
F32 parameters with `Some(value)` or `None::<f32>`. `execute_nullable` returns
owned value/validity slices plus an iterator of `Option<f32>`.

For `a * scale + bias`, `a=[1, NULL, 3]`, `scale=2`, `bias=1`, the result is
`[3, NULL, 7]`. Rebinding scale to NULL produces all NULLs using the same kernel.
See [nullable projection semantics and ABI](docs/nullable-projection.md).

```sh
cargo run --locked --features cpu --example nullable_projection -- cpu
cargo run --locked --no-default-features --features metal --example nullable_projection -- metal
```

## Predicate masks

Compare F32 expressions with `eq_expr`, `ne_expr`, `lt`, `le`, `gt`, `ge`;
compose predicates with `and`, `or` and `!`. Execute a Bool program with
`executor.execute_mask(&program, &batch, &parameters)` to obtain one U32 flag
per input row (0 or 1), retaining row positions. True keeps a row; false and NULL
produce 0. `execute_predicate` preserves three-valued Bool results through
`NullableBool::iter()`. `.is_null()` tests either numeric or boolean expressions.
F32 programs use `execute` or `execute_nullable`.

For `(a * scale) > limit AND a < upper`, input `[1, 3, 5]` with parameters
`scale=2`, `limit=4`, `upper=5` produces `[0, 1, 0]`. See
[predicate types, semantics and ABI](docs/predicates.md).

```sh
cargo run --locked --features cpu --example predicate_mask -- cpu
cargo run --locked --no-default-features --features metal --example predicate_mask -- metal
```

For nullable `a=[1, NULL, 3]`, `a > 2` projects `[false, NULL, true]`, while its
WHERE mask is `[0, 0, 1]`. `false AND NULL` is false, `true OR NULL` is true, and
NOT preserves NULL. See [three-valued predicate rules and APIs](docs/three-valued-predicates.md).

```sh
cargo run --locked --features cpu --example nullable_predicate -- cpu
cargo run --locked --no-default-features --features metal --example nullable_predicate -- metal
```

## Arrow arrays and RecordBatch

Enable `arrow` for pinned Arrow 59.2.0 host adapters. Convert a Float32/Int32 schema with
`cuberel::arrow::schema_from_arrow`, then call `executor.execute_arrow` on a
RecordBatch to obtain Float32Array, Int32Array or BooleanArray output. `execute_arrow_mask`
returns an all-valid bit-packed WHERE mask. `ArrowBatch::from_columns` also accepts
named numeric arrays directly through a borrowed Batch view.

Sliced values and validity bitmaps are handled independently, including non-byte
bit offsets. The adapter borrows F32 values and expands input validity to the current
U32 ABI; execution still uploads and reads back. See [Arrow API and memory costs](docs/arrow-adapter.md).

```sh
cargo run --locked --features cpu --example arrow_expr -- cpu
cargo run --locked --no-default-features --features arrow,metal --example arrow_expr -- metal
```

## Kernel binding ABI

`cuberel::abi::BindingLayout::new(&program)` determines input/output buffer order,
physical scalar types and per-type scalar ordinals. The same layout declares
CubeCL IR arguments and validates/registers runtime arguments through
`cuberel::cubecl_abi`. It checks lengths, capacity, alignment, U32 address bounds,
device ownership and output aliasing before launcher registration. Empty batches
skip submission. The device adapter is a low-level interface; an arbitrary kernel
body still requires an unsafe caller contract.

```sh
cargo run --locked --no-default-features --example binding_layout
cargo test --locked --no-default-features --test all binding_layout::
cargo test --locked --features metal --test all binding_device::
```

See [the binding ABI and validation report](docs/binding-layout.md). Its device
tests build a small probe kernel directly with CubeCL IR APIs, without `#[cube]`.
They verify argument transport separately from the query emitter in `Executor`.

## Kernel identity and reuse

`executor.kernel_identity(&program)` exposes the normalized typed structure,
binding ABI, codegen policy, settings and target description;
`executor.kernel_id(&program)` returns the actual CubeCL cache identity.
Parameters, row counts and buffer addresses do not specialize the key. Repeated
pure nodes and shared DAG references normalize to the same structure, while
operand order and floating-point grouping remain significant.

`executor.define_count()` counts IR definition attempts submitted by that executor
and its clones. It does not count driver compilations or disk-cache hits. Tests
verify real CPU/Metal reuse and that definition/compiler failures are reported
when reading output, followed by successful valid execution on the same client.
See [identity, observation and failure guarantees](docs/kernel-identity.md).

## Dependency baseline

- Rust edition 2024; declared minimum Rust version: 1.95 (not yet tested at the minimum).
- Development toolchain: `rustc 1.99.0 (b940084d7 2026-09-28)` and Cargo 1.99.0.
- CubeCL: [kingfolk/cubecl](https://github.com/kingfolk/cubecl), pinned to
  `60096bcc6fbf2808047b4c449d15b8749d0234e6` (workspace version 0.12.0-pre.3).
  The revision is on the fork's `main-rel` branch, which carries changes that
  are not in an upstream release; `Cargo.toml` lists them.
- `Cargo.lock` is part of the project and should be committed. Use `--locked`
  for repeatable dependency resolution. No absolute local dependency paths or
  prebuilt cubeql artifacts are required.

## Backends

| Cargo feature | Runtime | Requirements |
|---|---|---|
| `cpu` (default) | CubeCL CPU / LLVM | Supported native toolchain, C/C++ linker and CubeCL's LLVM bundle |
| `metal` | Native Metal | macOS, a Metal-capable device and Xcode Command Line Tools |
| none | No runtime linked | Compile-time library check only; no execution backend |

`metal` forwards to CubeCL's `metal-native`, not its wgpu-based `metal` alias.
Features are additive; use `--no-default-features --features metal` for a
Metal-only build. The example names the requested backend explicitly and does
not silently fall back to another device.

The first build needs network access to fetch the pinned git revision and
registry dependencies. The CPU build uses `tracel-llvm-bundler` to locate or
download LLVM; a manual system LLVM installation is not the default setup.
On macOS, install the Apple command-line tools (`xcode-select --install`) if
the linker/SDK is missing. Native LLVM linking may also require `zstd` and
other platform libraries; preserve the build diagnostics when investigating
missing native libraries rather than replacing the pinned dependencies.

## Build and check

```sh
cargo build --locked
cargo test --locked --features cpu
cargo run --locked --features cpu --example backend_smoke -- cpu

# macOS / native Metal, with no CPU runtime
cargo build --locked --no-default-features --features metal
cargo test --locked --no-default-features --features metal
cargo run --locked --no-default-features --features metal --example backend_smoke -- metal

# Both backends, and compile-only with neither runtime
cargo test --locked --features cpu,metal
cargo check --locked --no-default-features --all-targets
cargo fmt --all -- --check
```

All integration tests are one binary, so that a change links once. List a new
file of `tests/` in `tests/all.rs`. While developing, use the `ci` profile, which
optimizes dependencies and rebuilds this crate incrementally, and skip the examples:

```sh
# One file, then everything
cargo test --locked --profile ci --features cpu,metal --test all datafusion_join::
cargo test --locked --profile ci --features cpu,metal --lib --tests
```

Older documents name one target per file: read `--test NAME` as `--test all NAME::`.

`--features metal` on a non-Apple host does not establish Metal runtime support.
The Metal tests run only on Apple targets; a skipped test is not GPU validation.

## Clean build verification

Use a fresh target directory instead of deleting an existing build:

```sh
validation_target=$(mktemp -d /private/tmp/cuberel-build.XXXXXX)
cargo build --locked --target-dir "$validation_target"
cargo test --locked --features cpu --target-dir "$validation_target"
cargo run --locked --features cpu --target-dir "$validation_target" --example backend_smoke -- cpu
```

Sharing downloaded source packages or an LLVM toolchain cache is fine. This
check must compile Rust dependencies from source into the fresh target; it
must not link old cubeql `.rlib` files. The temporary target can be retained
for follow-up validation.

The verified environment, feature matrix and reproduction commands are recorded
in [the build baseline report](docs/build-baseline.md). In a restricted macOS
sandbox, Metal can compile successfully while device initialization fails with
`No Metal device found`. The Metal tests must also run in an environment that
allows GPU access; do not replace them with a CPU fallback or a passing skip.

## Local planning documents

`DESIGN.md`, `MILESTONE-01.md`, `MILESTONE-02.md`, `TODO.md` and `AGENTS.md` are local
planning documents and agent instructions intentionally excluded by exact `.gitignore` entries.
Product source, tests, this README and
`Cargo.lock` remain eligible for version control.

## Resident device batches

Upload an immutable snapshot once with `Executor::upload`, reuse it through
`execute_resident`, `execute_many_resident` and `select_resident`, then explicitly
complete/materialize. See [device batch contracts and costs](docs/device-batch.md)
and `cargo run --all-features --example resident_batch -- cpu` (or `metal`).

## Selected projections and compact export

Use `filter_selected` to refine a resident selection and `project_selected` to
compute named expressions only for selected original rows. Export compact owned
columns with `materialize`, or an Arrow RecordBatch with `materialize_arrow`.
See [selected execution contracts](docs/selected-projection.md) and run
`cargo run --all-features --example selected_projection -- cpu` (or `metal`).

## Global COUNT / MIN / MAX

`aggregate_resident` and `aggregate_selected` compute named single-batch global
scalars using device partial states and recursive merges. COUNT returns host U64;
MIN/MAX ignore NULLs and return nullable I32/F32. With Arrow, export one row with
UInt64 COUNT columns. See [aggregate semantics and limits](docs/global-aggregates.md)
and `cargo run --all-features --example global_aggregates -- cpu` (or `metal`).

## Global SUM

`Aggregate::Sum(program)` adds nullable F32 SUM and exact widening I32→I64 SUM
to both aggregate entry points. Wide accumulation uses two U32 words on device;
Arrow export adds Int64 output without extending input types. See the
[SUM tree, precision and error contract](docs/global-sum.md) and run
`cargo run --all-features --example global_sum -- cpu` (or `metal`).

## Device hash GROUP BY

`executor.group_table(&key, &aggregates, max_groups)` creates a device-resident
hash table for one nullable I32 key and COUNT(*)/COUNT/SUM(I32→I64)/MIN/MAX(I32).
`accumulate` / `accumulate_filtered` / `accumulate_selected` update it in place
across any number of resident batches with device atomics. The key, the
aggregate arguments and the filter predicates are evaluated inside the hash
kernel itself (one launch per batch, no intermediate planes); `grow` rehashes it into a larger table on
the device; `materialize` checks errors and the group limit, compacts the
present groups on the device and reads back only those. On GPUs, tables limited
to (or, after `adapt_local_plan`, that have so far seen) at most 64 groups
pre-aggregate each threadgroup's rows in shared
memory before touching the global table. With the DataFusion adapter, single-key Int32 `GROUP BY` regions
can run as one `CubeGroupAggregateExec` (opt-in via
`with_group_aggregate_placement`; see [SQL GROUP BY](docs/sql-group-by.md)). See the [GROUP BY contract](docs/gpu-group-by.md),
the [compute-operator plan](docs/compute-operators-plan.md) and
`cargo run --release --all-features --example bench_group_by -- metal`.

## Resident pipelines

`Pipeline` combines ordered filters, projections and global aggregates over one
`DeviceBatch`, with an inspectable stage graph and unified completion. Eligible
aggregate fragments fuse their first stage; `FusionMode::Unfused` keeps an
executable reference path. See [stage graphs, fusion and completion](docs/device-pipeline.md)
and run `cargo run --locked --features cpu --example device_pipeline -- cpu` (or native `metal`).

Selections retire private masks and scan workspace after their final consumers
are queued, while retaining count/error checks. See [selection-only residency](docs/selection-residency.md)
for ownership guarantees, diagnostics and the before/after measurement.

## Request budgets and M2 acceptance

`ResourceBudget` bounds logical device bytes, output rows and stages before
submission. `estimate_pipeline` reports the selected plan; `execute_pipeline_host`
validates upload and execution atomically. See [resource accounting and limits](docs/resource-budgets.md)
and [the reproducible M2 acceptance report](docs/benchmarks/milestone-03-acceptance.md).

The [offline SQL execution viewer](docs/execution-visualization.md) links actual
physical fragments to captured submission DAGs, fusion and node metrics.
Use `datafusion::execution_snapshot` to export an application plan; the viewer
provides stage inspection and fit/zoom controls.

The [detailed SQL profiler](docs/sql-detailed-profiling.md) separates host encoding, runtime calls and explicit device-window diagnostics.

See the [profiling attribution and overhead report](docs/benchmarks/sql-profile-attribution.md) for measured host components, device spans and limitations.
The [pinned runtime baseline](docs/benchmarks/sql-runtime-attribution.md) records repeated stock CPU/Metal comparisons, input-copy and completion attribution, and raw per-query evidence.
[Future workload candidates](docs/sql-workload-validation.md) record real GPU analytics cases, CPU-favorable controls, and validation requirements for joins and strings.

The [owned-input evaluation](docs/benchmarks/sql-owned-input.md) measures the
first input-copy optimization against immutable baseline binaries.

The [bitmap expansion evaluation](docs/benchmarks/sql-bitmap-validity.md) measures
the next nullable-input improvement against the owned-input baseline, preserving
the no-NULL control, its independent follow-up and the remaining CPU gap.

The [current completion attribution](docs/benchmarks/sql-completion-attribution.md)
compares host queue/wait scopes with native Metal command-buffer execution and
records perturbation, raw traces and the remaining CPU gap.

## License

Licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or
the [MIT license](LICENSE-MIT), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
