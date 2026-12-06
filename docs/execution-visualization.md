# SQL execution visualization

Updated 2026-12-06: independent [query host flamechart](query-flamechart.md) adds real timestamp capture; existing graph format remains unchanged.

Evaluated 2026-12-01, initially at Cuberel `96e7f9e`; integrated and revalidated
on the subsequently merged main `f854efb` (PRs #58–#61),
CubeCL `5037c0639ce3b1205392bdbe43dcf25e2ea09e29`, DataFusion 55.2.0.
PR preparation rebased this feature onto `main` at `7c64dc0` (through PR #65)
and repeated the focused Rust, Python, Clippy and runtime-free checks. Both
input-validity diagnostics and stage-capture-limit reporting are preserved.

Development is isolated on `feat/execution-visualization`. The user's primary
checkout and its uncommitted work were never modified; only committed main
changes were incorporated in this worktree.

## Decision

A small execution-structure viewer is useful now. Cuberel already has true
submission graphs, SQL placement decisions and host profiling. Connecting these
makes a fused SQL aggregate, an unfused filter/project and a mixed CPU/device
plan understandable without reading Rust or manually matching EXPLAIN counters.
This is useful for reviewing fusion/fallback and extra scan/reduction launches.
It does not establish a performance gain or replace the existing matched
whole-query benchmark protocol.

A complete LingoDB-CT equivalent is a separate compiler-observability project.
Cuberel currently lacks persistent provenance linking each SQL expression through
all CubeCL passes to final native instructions. Implementing those IDs and
backend tracing first would unnecessarily widen this initial change.

## What LingoDB CT actually does

CT uses a computer-tomography analogy: correlate observations from several
angles to see inside a compiling query engine. It is broader than an operator
timer. The [SIGMOD 2025 demonstration paper](https://db.cs.tum.edu/people/sites/jungmair/papers/lingodb-ct.pdf)
describes correlated compiler snapshots, cardinalities, execution traces and
sampled profiles. The [official profiling guide](https://www.lingo-db.com/docs/ForDevelopers/Debugging/)
uses `tools/ct/ct.py QUERY DATASET` followed by opening `ct.json` in the
[CT Viewer](https://ct.lingo-db.com/).

Source checked at LingoDB `7c0c15314092632fc6ef8edf49c9cdec8ab17f67`:

- [ct.py](https://github.com/lingo-db/lingo-db/blob/7c0c15314092632fc6ef8edf49c9cdec8ab17f67/tools/ct/ct.py)
  runs SQL with pass snapshots, analyzes snapshot layers, extracts relational
  and suboperator plans, runs the LLVM snapshot in PERF mode, extracts generated
  code and symbol samples through `perf annotate/report`, and assembles SQL,
  layers, trace, plans and perf into `ct.json`. Debug mode retains snapshots and
  errors and skips profiling. This is an offline collector with additional runs,
  not a claim that every metric came from the same execution.
- [analyze-snapshots.cpp](https://github.com/lingo-db/lingo-db/blob/7c0c15314092632fc6ef8edf49c9cdec8ab17f67/tools/ct/analyze-snapshots.cpp)
  preserves parsed operations and location references between layer snapshots.
  The guide explains rewriting locations to snapshot file/line coordinates and
  following those references back to origin operations.
- [runtime/Tracing.cpp](https://github.com/lingo-db/lingo-db/blob/7c0c15314092632fc6ef8edf49c9cdec8ab17f67/src/runtime/Tracing.cpp)
  emits `Execution/Step` spans with a `location` metadata field when TRACER is
  enabled. It supplies the bridge between an execution interval and suboperators;
  it does not imply one independently measured span for every SQL operator.
- [ProfilingView.js](https://github.com/lingo-db/webinterface/blob/e72bb8b97b6ba3401c98e801a25e13b5cec07ded/frontend/packages/insights/src/ProfilingView.js)
  links relational, suboperator, imperative and LLVM operation selections using
  layer references. Selecting an Execution/Step trace selects its suboperator
  location; assembly selections can select LLVM locations. The
  [TraceViewer](https://github.com/lingo-db/webinterface/blob/e72bb8b97b6ba3401c98e801a25e13b5cec07ded/frontend/packages/common/TraceViewer.js)
  displays thread events in time. The live TPC-H Q6 demo was inspected: trace
  above, query/suboperator/perf views on the left, layer source/ASM on the right.

Cuberel's GPU scan is a compaction prefix-sum primitive, not a SQL table scan.
SQL operators can fuse into one kernel or expand into several kernels; assigning
equal time slices or a single kernel per SQL operator would be misleading.

## Implemented feature

`AdapterOptions::with_stage_graph_capture(limit)` enables bounded copies of
actual `DevicePipeline::graph()` values at the existing SQL submission point.
It is independent of ProfilingMode and defaults to disabled. No GPU allocation,
read, wait, launch, backend patch, kernel identity or ABI change is introduced.
There is a small host allocation/copy cost when capture is enabled; existing
Host profiling also has diagnostic overhead.

`CubeExec` and `CubeAggregateExec` expose `captured_stage_graphs()` and
`source_plan()`. Each physical node/partition keeps its first `min(limit,64)`
requests and counts omitted submissions. Zero disables retention. A graph over
4096 stages is omitted whole and counted, preserving graph integrity. Limits
are per node/partition, not a global memory budget; snapshots clone retained
metadata. Records accumulate if the same physical plan executes repeatedly.
Create a fresh plan for one query's observations. No device buffers are retained.

The example `execution_snapshot` runs a real SQL query, checks values and schema
against a separate DataFusion CPU plan, then exports a versioned JSON snapshot.
It exports the actual physical tree, node/partition metrics, source region text,
per-request DAGs, actual fusion and fallback reason. A complete untruncated capture
must reconcile graph launch counts with executor observations. The example uses
four explicit 1024-row batches, nullable Int32 inputs and one partition. Its
queries cover global COUNT/SUM/MIN/MAX and filter/project with a CPU ORDER BY.
`cpu-only` demonstrates a plan without any captured device fragment.

`scripts/execution_viewer.py` produces one offline HTML file from that JSON using
only Python's standard library. No server, package install, CDN or network is
needed to view it. Select a physical node, partition and request to inspect the
submission DAG; boundaries differ visually from compute stages. Select a stage
with the mouse, Enter or Space to inspect its role, predecessors and successors.
Fit, zoom and 100% controls keep long graphs navigable. Changing partition/request
resets the selection; empty and omitted-only captures disable graph controls.
Original plans,
fragment source regions, logical plan and the checked result remain inspectable.
The viewer validates structure, references, counts and size limits and safely
escapes embedded data. Its readable source template is
`scripts/execution_viewer.html`; keep that file beside the Python renderer when
copying the tool. Generated HTML embeds everything and needs no template at view
time. Both CLIs refuse to overwrite an existing output file. A missing template
does not create an empty output.

### Reproduce

Run in the isolated worktree (all output paths below are relative to it):

```sh
mkdir -p artifacts/execution-viewer
CARGO_PROFILE_DEV_DEBUG=0 cargo build --locked --all-features \
  --example execution_snapshot --target-dir target/visualization

target/visualization/debug/examples/execution_snapshot \
  metal aggregate artifacts/execution-viewer/metal-aggregate.json
python3 -B scripts/execution_viewer.py \
  artifacts/execution-viewer/metal-aggregate.json \
  --out artifacts/execution-viewer/metal-aggregate.html
```

Open the resulting HTML directly. Replace `metal aggregate` with `cpu aggregate`,
`metal projection` or `metal cpu-only` for the other views. The backend name
`cpu` selects the CubeCL CPU executor; `cpu-only` is the DataFusion placement
policy. A fifth example argument sets the graph retention count, e.g. `1` to
show omitted requests or `0` to disable capture. Re-run with a new output path.
Use `--features datafusion` for CPU alone or
`--no-default-features --features metal,datafusion` for Metal alone.

### Reusable export API

The runtime-independent `datafusion` feature now exports `execution_snapshot`,
`SnapshotMetadata` and `ExecutionSnapshot`. The example uses the same public API;
applications can capture their own physical plans and registered data sources:

```rust,ignore
use cuberel::datafusion::{SnapshotMetadata, execution_snapshot};
// Capture a fresh plan with with_stage_graph_capture(8), execute it normally,
// and measure collect with an Instant in the caller.
let snapshot = execution_snapshot(&plan, SnapshotMetadata {
    backend: "metal",
    sql,
    logical_plan: &logical_plan_text,
    original_plan: &original_plan_text,
    result: "success: result validated",
    query_wall: collect_elapsed,
})?;
snapshot.write_new("execution.json")?;
```

Export is read-only: it does not poll streams, launch kernels, read device
buffers, synchronize a device or start any timer. The result document owns no
plan or device references. `snapshot.json()` provides the serialized v1 document
for another sink; `write_new` refuses to overwrite a file. The optional
`serde_json` dependency is enabled with `datafusion`; non-SQL builds do not gain
it through this feature.

Caller-supplied context must describe the actual run. Unexecuted and failed plans
can also be exported; provide an explicit `result` summary such as `not executed`
or `failed: ...`. Retained graphs still mean successful submission, not successful
completion. Captures and metrics accumulate on reused physical plans. The export
must happen after collection/drain when a consistent completed-run view is needed.
Concurrent live export is not an atomic, whole-query snapshot. Use `Duration::ZERO`
when query wall time was not collected; its v1 zero sentinel displays as
`Not timed`, rather than suggesting an observed zero-duration query.

The exporter preserves node/partition metric identity and memory/time units. It
rejects tree depth over 128, more than 2000 physical nodes, more than 20000 metrics,
more than 10000 captured partitions, more than 262144 total stages, text fields
over 2 MiB and documents over 12 MiB. Integers beyond JavaScript's exact range
are rejected, including duration/counter overflow; they are never rounded into
misleading values. Standard timestamp/ratio/custom metrics without a scalar unit
are excluded. The v1 JSON format remains compatible with earlier snapshots.

### Measurement and mapping limits

- The DAG records successful **submission**, before checked completion/export.
  A later query failure does not turn submitted graphs into successful results.
  The example exports only after the whole query and oracle check succeed.
- Edges are the existing StageGraph's submission dependencies, not a GPU
  timeline, buffer-liveness diagram, observed parallelism or cross-request DAG.
  Upload/ResidentInput/Materialize are boundaries, not kernel launches.
- SQL-to-stage linkage is **fragment-level**. The original region explains which
  SQL physical operators were replaced. Individual expression/source offsets,
  CubeCL pass snapshots, generated IR/Metal source and stable kernel identities
  are not yet correlated. Kernel stages therefore cannot highlight an exact SQL
  expression as LingoDB's MLIR location chain can.
- Host profile metrics are aggregate scopes; nested scopes overlap. They cannot
  be added to reconstruct a query timeline or attributed to individual requests
  or stages. Query wall time covers `collect`, excluding planning/oracle/output.
  It is one diagnostic execution, not a calibrated cold/warm benchmark.
- Per-kernel GPU timestamps are unavailable. Existing Device profiling supplies
  coarse windows with extra synchronization, and the separate completion study
  supplies command-buffer timestamps in another clock domain. Neither is
  converted into invented per-stage GPU times here. Missing timing stays absent.
- CPU nodes have no Cuberel stage graph. Rejected/CPU-only placement and failures
  before successful submission produce no request record. Use the existing
  placement report for eligibility/rejection reasoning.

Future work should start with stable fragment/program IDs through lowering,
then capture optional pass snapshots and read-only source links. The optional [query host flamechart](query-flamechart.md) now captures bounded
event timestamps on a common monotonic host clock. Per-kernel GPU timing still
requires backend support, correlation and separate validation.

## Validation

The 2026-12-05 completion checks are archived under ignored
`artifacts/execution-viewer/continuation/`. The original December 1 evidence
remains available in its existing artifact paths. This continuation stays on the
same isolated worktree. Its original completion baseline was `f854efb`;
PR integration checks against `7c64dc0` are archived separately in
`artifacts/execution-viewer/pr-validation/`. It does not modify or switch the
user's primary checkout.

- Thirteen focused Rust integration tests passed, including CPU and native Metal
  capture, export, ordinary execution, diagnostics and profiling. Two new unit
  tests cover scalar metric units and rejection of inexact omitted counters.
- Export tests cover unexecuted plans, independent partition records, checked
  overflow after submission, resource drain and identical executor work before
  and after export. Planning-only tests need no CubeCL runtime. File overwrite,
  text size, exact integer range and excessive plan depth are rejected.
- Seven Python checks passed, including JSON injection/malformed input checks,
  non-overwrite and missing-template behavior. Optional jsdom interaction checks
  cover mouse/keyboard stage inspection, zoom/fit at the 4096-stage cap,
  partition/request selection reset, unknown timing and omitted-only states.
- Six fresh real-query snapshots matched a separate DataFusion CPU oracle and
  passed DOM node/partition/request/stage checks: CubeCL CPU aggregate, Metal
  aggregate, Metal projection with CPU sort, CPU-only placement, truncated
  capture and disabled capture. Full Metal aggregate and projection graphs
  reconcile 24 and 28 total launches respectively for four 1024-row requests.
- All-feature example build, runtime-free DataFusion library check, scoped
  Clippy with warnings denied, rustfmt and diff whitespace checks passed.

Current sandbox permissions do not permit native Metal access: the initial
sandboxed device test lost its runtime connection. The required Metal tests and
fixture generation then passed through the permission system's approved
execution outside the sandbox. No CPU replacement was used for Metal checks.

The prior browser-tool file-URL denial remains respected. No alternate browser
route was used. Inline JavaScript and interaction behavior are verified with
jsdom; the browser layout itself has not been visually verified. The static
PNG overview is generated from the same real captured JSON and is not an HTML
screenshot. Per-kernel GPU timing and per-expression compiler provenance remain
outside this feature's supported scope.

### Verification commands

```sh
cargo test --locked --all-features --test datafusion_snapshot \
  --test datafusion_stage_capture --test datafusion_diagnostics \
  --test datafusion_execution --test datafusion_profiling -- --test-threads=1
cargo test --locked --all-features --lib datafusion::snapshot
cargo check --locked --no-default-features --features datafusion --lib
cargo clippy --locked --all-features --example execution_snapshot \
  --test datafusion_snapshot --test datafusion_stage_capture -- -D warnings
python3 -B -m unittest scripts/test_execution_viewer.py -v
```

The Python validation/CLI checks need only the standard library. Their optional
DOM case uses Node (on PATH, with the bundled desktop runtime as a fallback) and
jsdom, resolved through `NODE_PATH` or `target/viewer-dom/node_modules`; missing
optional dependencies produce an explicit skip. jsdom is not used by the viewer,
renderer or Rust library. With generated real snapshots, run:

```sh
NODE_PATH=target/viewer-dom/node_modules node scripts/test_execution_viewer_dom.cjs \
  --real artifacts/execution-viewer/continuation
```

The retained validation record lists the exact target-directory/profile flags,
results, baseline and generated artifact hashes from this worktree.
