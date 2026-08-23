# TASK-0267 first-module specification review — 2026-08-23

## Review status

`REMEDIATED — second independent review passed; not an implementation authorization`

An independent fresh-context read-only review checked the first-module draft,
the immutable capability map, and the sealed Phase-0 approval artifact. The
reviewer did not edit files, run a model, open truth, or create runtime
evidence.

## Inputs

- Capability map:
  `docs/specs/TASK-0267-independent-vlm-closed-evidence/capability-map.md`
- Approval artifact:
  `analysis_outputs/public_research/task0267_capability_map_approval/capability_map_approval.json`
- Draft under review:
  `label-hidden-shared-evidence-plan-spec.md`
- Capability-map SHA verified before remediation:
  `23580768847694fc0fc9b891c133c03eb58ef6c14b3a24ab9025be955d380c73`
- Approval fields verified:
  `approval_scope=capability_map_phase0_only`,
  `first_module_spec_authorized=label-hidden-shared-evidence-plan`,
  `model_execution_authorized=false`.

## Findings

### Critical — approval-state authority was ambiguous

The immutable map retains `AWAITING USER APPROVAL` and `Pending` text, while
the sealed approval artifact authorizes the first-module specification. A
reader could not determine which record controlled the current scope.

Disposition: the capability-map bytes remain unchanged. The specification now
states that the sealed, exact-SHA approval artifact is the current Phase-0
scope receipt, while the map's pending wording is preserved historical source
text. A missing, malformed, or mismatched approval artifact fails closed.

### Required — provider plan was conflated with model input

The map limits the independent VLM to pixels, a fixed prompt, and the sampling
contract, but the draft called a JSON plan containing SHA keys, event IDs, and
geometry “model-visible.”

Disposition: the draft now calls the JSON artifact provider-visible. It defines
an explicit model-input boundary containing only ordered raw frames, fixed
prompt, and fixed sampling dimensions. Keys, geometry, hashes, paths, labels,
review material, metrics, and sidecar receipts remain out-of-band and are
bound only after the model call.

## Remaining gate

## Second independent review

`PASS — scope_complete=true; Critical=0; Required=0; Optional=1`

A second fresh-context read-only reviewer rechecked the updated specification,
immutable capability map, and sealed approval artifact. It confirmed that the
sealed exact-SHA approval artifact is the current Phase-0 scope receipt, that
the map's `Pending` text remains unchanged historical source text, and that the
provider-visible plan is strictly separated from the actual VLM input. The
reviewer did not edit files, run a model, open truth, run fusion, or create
production evidence.

Evidence checked:

- capability-map SHA remained
  `23580768847694fc0fc9b891c133c03eb58ef6c14b3a24ab9025be955d380c73`;
- approval artifact retained `approval_scope=capability_map_phase0_only`,
  `first_module_spec_authorized=label-hidden-shared-evidence-plan`, and
  `model_execution_authorized=false`;
- reviewed specification SHA was
  `c79647c44aa57e2a23c2e3c643f5b62fe2a58f28daa303d4f1a29f11f33b77e4`;
- no Critical or Required issue remained. The only Optional note is that the
  immutable capability map retains historical `model-visible` terminology;
  changing it would require a new SHA and a new approval.

The specification remains planning-only pending explicit implementation
authorization. No model execution, truth reveal, fusion, runtime adoption,
promotion, readiness change, or P2/P3/P4 external status change is authorized
by this receipt.
