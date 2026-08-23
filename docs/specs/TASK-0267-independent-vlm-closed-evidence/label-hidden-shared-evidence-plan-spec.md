# Spec: `label-hidden-shared-evidence-plan`

Status: **DRAFT FOR REVIEW — specification only**

This specification is authorized by the sealed TASK-0267 Phase-0 approval
record at
`analysis_outputs/public_research/task0267_capability_map_approval/capability_map_approval.json`.
The approval is bound to the immutable capability-map SHA-256
`23580768847694fc0fc9b891c133c03eb58ef6c14b3a24ab9025be955d380c73` and
authorizes this first module's specification only. It does not authorize
implementation, model/VLM execution, truth reveal, fusion, runtime adoption,
promotion, readiness changes, or blind inference.

## Approval authority and immutable map status

The capability-map file is an immutable, SHA-bound Phase-0 input. Its original
`PROPOSED — AWAITING USER APPROVAL` header and `Pending` Phase-0 text are not
rewritten after sealing. The current workflow authority for Phase-0 scope is
the separately sealed approval artifact, whose `approved_files[]` entry must
match the capability-map SHA above and whose fields must remain
`approval_scope=capability_map_phase0_only`,
`first_module_spec_authorized=label-hidden-shared-evidence-plan`, and
`model_execution_authorized=false`.

Thus the map's pending wording is preserved historical source text, while the
sealed approval artifact is the current scope receipt. If the artifact is
missing, malformed, or SHA-mismatched, the effective status returns to
planning-only and this specification cannot authorize any action. Neither
record supplies Apple platform authority or authorizes implementation, model
execution, truth reveal, fusion, runtime adoption, promotion, or readiness.

## Objective

Define an exact, provider-visible shared evidence plan for TASK-0267. The plan is
projected from one externally receipt-bound parent plan and contains only the
ordered three-part event keys, frame geometry, fixed sampling/input policy,
and explicit non-runtime declarations needed by the independent VLM and base
evidence providers.

The module must make it mechanically impossible for labels, review notes,
selection-class quotas, annotation hashes, training-manifest identity,
evaluation metrics, or Codex runtime answers to cross either the provider
boundary or the actual model-input boundary. It must also preserve exact
ordered coverage: no missing, duplicate, extra, reordered, or silently
re-bound examples.

Success here means a verified shared-plan contract exists. It does not mean
that a VLM has run, that base evidence exists, or that any metric or readiness
gate has passed.

## Existing inputs and assumptions

1. The parent plan is loaded through the existing closed nested-plan verifier
   (`verify_nested_fusion_shot_vlm_plan`) and is read through bounded,
   no-follow, exact file/internal receipt checks.
2. The parent plan's `examples` are the only source of event identity and
   geometry. Its `training_manifest_sha256`, annotation bindings, class
   quotas, selection metadata, fusion metrics, and review material are never
   copied into the provider-visible payload or actual model input.
3. The fixed three-part key is exactly:
   `source_video_sha256`, `candidate_bundle_sha256`, `event_id`.
4. Parent example order is authoritative and must be preserved byte-for-byte
   at the logical row level. The projection must not sort, resample, balance,
   truncate, or create new examples.
5. This is an additive TASK-0267 contract. Generic independent-shot v1 and
   existing nested v4 artifacts remain development-only and permanently
   non-promotable.
6. Any external receipt or authorization is caller-supplied and independently
   frozen. A self-resealed JSON file is integrity evidence only and cannot
   establish provenance.

## Provider-visible shared-plan contract

The canonical provider payload is a closed JSON object with schema version
`agu.task0267-label-hidden-shared-evidence-plan.v2` and exactly these fields:

```text
schema_version
module_id = label-hidden-shared-evidence-plan
purpose = independent_vlm_and_base_evidence_only
runtime_consumable = false
codex_runtime_answer_used = false
ordered_key_fields = [source_video_sha256,candidate_bundle_sha256,event_id]
input_contract
examples
example_count
ordered_key_projection_sha256
artifact_sha256
```

`input_contract` is provider orchestration metadata and is closed, containing
exactly:

```text
raw_frames_only = true
chronological_even_sampling = true
labels_or_review_notes_exposed_to_model = false
max_frames: positive integer
image_width: positive integer
```

Each `examples` row is closed and contains exactly:

```text
source_video_sha256: lowercase SHA-256
candidate_bundle_sha256: lowercase SHA-256
event_id: non-empty safe identifier
start_frame: non-negative integer
end_frame: integer greater than start_frame
source_fps: finite positive number
```

The projection must not include source filenames, absolute paths, training or
annotation references, class/positive-negative fields, labels, review text,
metrics, thresholds selected from held data, arbitrary extension fields, or
any model response. `event_id` is treated as opaque and is validated only for
safe syntax; it must not be interpreted as a label-bearing field.

The provider-visible plan is not serialized into the VLM prompt or model
input. For each example, the actual model-input boundary contains only the
chronologically sampled raw frame bytes, the fixed prompt, and the fixed
`max_frames`/`image_width` sampling contract. It contains none of the
`source_video_sha256`, `candidate_bundle_sha256`, `event_id`, frame numbers,
source FPS, paths, labels, review material, metrics, or receipt sidecar
fields. The provider retains the ordered key as out-of-band invocation
context and binds it to the returned prediction artifact only after the model
call. A future base provider must apply the same separation: pixels/features
and its independently frozen policy may cross its model boundary, but this
JSON plan and its receipt metadata do not.

`ordered_key_projection_sha256` is the SHA-256 of compact canonical UTF-8
JSON containing the ordered three-part keys and their order only. The
`artifact_sha256` excludes itself and is followed by one LF in the stored
file. Canonical JSON uses sorted object keys, `(',', ':')` separators,
UTF-8, no NaN/Infinity, and no duplicate keys.

## External receipt sidecar

The provider-visible payload is intentionally separate from the provenance
sidecar. The sidecar schema is
`agu.task0267-label-hidden-shared-evidence-plan-receipt.v1` and contains:

```text
schema_version
module_id
parent_plan_receipt = {artifact_sha256,file_sha256}
shared_plan_receipt = {artifact_sha256,file_sha256}
ordered_key_projection_sha256
parent_repository_or_registry_identity
approved_input_receipts
approved_at_utc
artifact_sha256
```

`approved_input_receipts` is an externally frozen, ordered list of the
specific source-video and candidate-bundle receipts needed by the parent
verifier. It is not passed to the VLM as an instruction or evidence row. The
sidecar loader must require caller-frozen expected hashes and reject a
self-consistent but unbound sidecar.

The sidecar may identify the immutable media/checkpoint registry needed by a
future provider, but it must not expose local filesystem paths to the
provider-visible plan. A later provider may use the sidecar only after reopening
and verifying the exact shared-plan and parent receipts.

## Projection and verification behavior

The future builder/verifier must perform the following ordered operations:

1. Open the parent plan and its receipt paths with bounded no-follow reads;
   verify file size, file SHA, internal artifact SHA, schema, and physical
   identity before reading project inputs.
2. Run the existing parent closed-plan verifier and reject any parent field
   drift, duplicate key, invalid geometry, inconsistent source count, or
   missing source receipt.
3. Project only the fixed fields above, preserving parent example order.
4. Recursively reject forbidden label/review fields and unknown fields in both
   the parent projection boundary and the output payload.
5. Verify exact key coverage, key uniqueness, geometry equality, and the
   declared `example_count`/projection digest.
6. Seal canonical bytes atomically into an absent output path and reopen the
   published bytes no-follow to verify file and internal hashes.
7. Seal or accept the separate receipt sidecar only when its caller-supplied
   expected parent and shared-plan hashes match the reopened bytes.

No step may open truth, labels, review annotations, target metrics, model
weights, or a runtime output path. Any failure before publication is a
no-write refusal. The module has no production capability field that can be
set to true; downstream prediction modules must require the exact verified
provider plan capability and independently frozen receipts. They must also
enforce the actual model-input boundary above rather than forwarding provider
metadata to a model.

## Project structure and future commands

The implementation slice is expected to touch no more than five files:

```text
app/analysis/task0267_shared_evidence_plan.py
scripts/build_task0267_shared_evidence_plan.py
scripts/verify_task0267_shared_evidence_plan.py
tests/test_task0267_shared_evidence_plan.py
docs/specs/TASK-0267-independent-vlm-closed-evidence/label-hidden-shared-evidence-plan-spec.md
```

Planned commands after this specification is reviewed:

```bash
./.venv/bin/python -m pytest -q tests/test_task0267_shared_evidence_plan.py
./.venv/bin/python scripts/build_task0267_shared_evidence_plan.py --help
./.venv/bin/python scripts/verify_task0267_shared_evidence_plan.py --help
./.venv/bin/python scripts/verify_harness.py --test-command \
  "./.venv/bin/python -m pytest -q tests/test_task0267_shared_evidence_plan.py"
```

No command above is authorized to run a VLM or reveal truth. The future CLI
must require explicit input/output paths and expected parent receipt hashes;
it must never discover a plan from the current working directory or download
weights/network data.

## Code style

Use Python 3.11, typed small functions, `Mapping`/`Sequence` inputs, immutable
canonical projections, explicit SHA-256 validation, and existing AGU atomic
write/no-follow helpers. Keep schema constants and field sets near the
verifier. Do not modify the v1 preprocessing or inference contract, add a
second language stack, or place policy in a CLI-only code path.

## Testing strategy

The focused test module must cover:

- valid projection preserves exact ordered keys and geometry;
- parent artifact/file SHA mismatch and physical-identity drift fail closed;
- missing, duplicate, extra, reordered, or mutated examples are rejected;
- labels, review notes, quotas, annotations, metrics, paths, and unknown
  extension fields are rejected recursively;
- non-finite/invalid frame geometry, FPS, SHA strings, and unsafe event IDs are
  rejected;
- canonical artifact/file SHA mismatch and sidecar expected-hash mismatch
  produce no output or receipt residue;
- a self-resealed sidecar without an external expected receipt is rejected;
- published plan bytes reopen and verify exactly;
- the plan remains `runtime_consumable=false` and cannot be consumed by the v1
  prediction/evaluation/runtime paths.

Use temporary directories and lightweight JSON fixtures only. No model weights,
video payloads, truth labels, network service, or Apple entitlement is needed
for this module's tests.

## Boundaries

- **Always:** preserve the immutable approved capability-map SHA; use the
  canonical `.venv`; validate parent receipts before projection; keep output
  label-free, non-runtime, and no-write on failure; update the matching task
  docs after implementation.
- **Ask first:** changing the three-part key, adding a provider-visible or
  model-input field, changing canonical bytes, changing parent-plan semantics,
  adding a dependency, or allowing a downstream prediction/model execution.
- **Never:** copy labels/review notes/metrics into the shared plan, rebind
  legacy predictions, self-authorize external receipts, download weights,
  reveal truth, modify v1 behavior, or promote this module to runtime.

## Success criteria

The module specification is complete when a reviewer can determine:

1. The exact provider-visible, model-input, and receipt-only schemas;
2. The projection algorithm and no-write failure boundary;
3. The immutable parent/input receipt requirements;
4. The test cases proving label hiding, exact ordered coverage, and hash/path
   integrity; and
5. That the module alone cannot authorize model execution, evaluation,
   promotion, or runtime adoption.

Implementation is a separate later gate and requires explicit review of this
specification. TASK-0267 remains non-runtime and readiness remains unchanged.

## Open questions for spec review

1. Confirm whether the future provider should receive the full SHA strings in
   each provider-side key or an opaque key projection while retaining the same
   receipt-bound digest. The default in this draft is full SHA strings for
   provider-side auditability; neither form may enter the actual model input.
2. Confirm the fixed `max_frames` and `image_width` values from the eventual
   parent plan at implementation time; this draft requires them to be copied,
   not selected or tuned by the builder.
