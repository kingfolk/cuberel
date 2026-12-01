# SQL execution visualization: assessment and first version

Evaluated 2026-12-01, initially at Cuberel `96e7f9e`; integrated and revalidated
on the subsequently merged main `f854efb` (PRs #58–#61),
CubeCL `5037c0639ce3b1205392bdbe43dcf25e2ea09e29`, DataFusion 55.2.0.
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

## First version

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
submission DAG; boundaries differ visually from compute stages. Original plans,
fragment source regions, logical plan and the checked result remain inspectable.
The viewer validates structure, references, counts and size limits and safely
escapes embedded data. Both CLIs refuse to overwrite an existing output file.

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
then capture optional pass snapshots and read-only source links. A genuine
execution timeline needs bounded event timestamps and a documented common clock;
per-kernel GPU timing must be supported and measured by the backend. Those
features need separate correctness, concurrency and perturbation validation.

## Validation

The generated CPU/Metal demonstrations and focused verification logs live under
ignored `artifacts/execution-viewer/`. The Rust integration test compares capture
off, truncated and complete modes for identical SQL results and device work,
checks graph/launch reconciliation and resource drain. The Python tests reject
malformed graphs and embedded-script payloads. An optional jsdom test executes
the generated inline JavaScript against six real snapshots, selects nodes and
requests, and verifies stage/edge counts. A static PNG from the same captured
Metal data was visually inspected. Browser preview of the local HTML was blocked
by the browser tool's file-URL policy; actual browser layout was not verified.
The static preview is not a screenshot of that HTML. See `validation.txt` in that
artifact directory for the commands and observed results from this worktree.

On the integrated `f854efb` baseline, 11 focused Rust tests passed (including
CPU and native Metal), five Python validation/security tests passed, and six
real-query snapshots passed the optional DOM interaction checks. The runtime-free
DataFusion library check, all-feature example build, scoped Clippy with warnings
denied, rustfmt and diff whitespace checks passed. Native Metal aggregate capture
retained four requests and 24 launches; projection retained four requests and
28 launches. Truncation retained one request and reported three omitted requests.
These counts describe the 4096-row example, not a performance improvement.

The optional DOM check requires jsdom only in a disposable test environment:

```sh
# After generating the six documented snapshot variants (including limit 0):
NODE_PATH=target/viewer-dom/node_modules node scripts/test_execution_viewer_dom.cjs \
  artifacts/execution-viewer
```

jsdom is not used by the generated viewer, the Python renderer or the Rust library.
