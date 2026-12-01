# Input backing ownership and view retirement

P1-F3a separates source identity, retained allocation charge and dataflow view
identity. It does not enable batched transport by itself.

An immutable BatchSource is private per uploaded snapshot. It records the total
input charge and, for a grouped upload, its managed allocation ID. It stores no
Handle, raw pointer, global registry or reusable device buffer. Cloned results
may keep this metadata after input retirement without pinning device memory.
Separate snapshots preserve their historical logical payload-byte accounting.

A known shared input backing is charged once in full whenever any of its views
is still retained. Dropping all but one sibling cannot lower its residency to
one plane. This charge includes the explicitly requested batched layout/padding;
ordinary runtime cache/pool capacity remains outside the logical budget.
Descriptors used for preflight carry the same input charge as real uploads.

Selection/pipeline residency uses the source's backing charge. Existing input
estimates include the complete snapshot; additional selected dependencies still
exclude allocation IDs already charged by the batch. Grouped source inputs are
read-only; no shared allocation for intermediate/output buffers is introduced.

Dataflow retirement compares the exact pinned runtime claim key (allocation ID,
start, end). Removing a mask/index/count view must not remove another range of
the same backing. Output alias rejection intentionally remains allocation-wide,
including disjoint views; this change grants no in-place writes or aliases.
Completion still checks all retained resources and existing error witnesses.

The following F3b layer may use the pinned create_tensors API only after checking
its Contiguous layout against device alignment/capacity before host encoding or
device allocation. It must preserve independent field bindings, initialize every
plane and keep inputs owned through the existing worker/drain contract. No
native Metal shortcut or dependency change is required.

Foundation validation: 45 all-feature release library tests on CPU/native Metal
and strict all-target Clippy pass. Dedicated shared-range tests verify independent
plane reads, full-backing charges, no metadata pin, and retention of a sibling
error witness while a rejected write leaves disjoint planes readable. Full SQL
and batched-mode acceptance is supplied by the following implementation layers.
