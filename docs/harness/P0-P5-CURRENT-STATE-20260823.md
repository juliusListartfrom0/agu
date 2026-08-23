# AGU P0–P5 current-state audit — 2026-08-23

This is a bounded current-state audit for the TASK-0258 and AGU readiness
plan. It is not a P2/P3/P4/P5 completion receipt. Historical run counts remain
in their dated receipts; this file records the latest checked evidence and the
boundary between local diagnostics and externally authenticated proof.

## Fresh local recheck — 2026-08-23

- Current canonical full suite: `2270 passed, 5 skipped, 15 warnings`.
- TASK-0258 focused selection: `338 passed`.
- P3 review-only replay: `7 passed, 43 deselected`.
- P4 guarded pipeline: `1 passed`.
- Harness: passed.
- Unified local acceptance report: `local_acceptance_passed=true`,
  `evidence_class=local_acceptance_only`, command-set SHA
  `7110fc188083d3c173b36ada18c180f427ccfcd25b83ad61a09a5f244981ee21`.
- FastAPI hook: `/health=200`, `/ready=200`; latest post-commit task
  `06fac93eb5a5431bbd6fe1cef05dcf7b` completed with `progress=100` and
  `error=null`.
- CLI status now exposes bounded `players[]` and `merged_players[]` summaries,
  including identity candidates, action counts, and explicit statistic audit
  markers; raw records and VLM responses remain excluded. This is local
  inspection support and does not alter any platform or readiness gate.
- CLI status now also maps top-level event candidates onto rank-1 owners as
  bounded `statistics.event_candidate_details` (12 candidates per player and
  6 evidence items per candidate). This is an audit projection only; it does
  not alter inference or official statistics.
- `statistics.event_candidate_counts` now carries rank-1 owner-matched local
  track block/rebound/steal candidates through the API result, confirmed merge
  view, offline reports, and CLI summary. It is explicitly candidate-only
  evidence and may overlap across local tracks; official statistic fields
  remain confirmation-gated.
- Long-video player statistics and offline reports now retain
  `statistics.event_candidate_details` with candidate frame ranges, segment IDs,
  event confidence, rank-1 owner scores, and evidence; confirmed merged-player
  summaries aggregate the same bounded details. The CLI keeps a compatibility
  fallback for older payloads. This improves local auditability only and does
  not alter API inference or official statistics.
- Capability probe remains `blocked_external_authorization`; no platform or
  production authority changed.
- The acceptance report now emits a non-authorizing `real_validation_preflight`:
  P3 still lacks the platform evidence (including OS-enforced review sandbox)
  and exact-SHA rerun authorization; P4 additionally lacks an authorized
  Module-A run.

## Supplied target-video local VLM replay — 2026-08-23

The full local task `06305e48de8b4a458f5b75e0c2fb120a` completed against
`/Users/ppt/Movies/2026-07-04 150151.mov` using the installed Ollama
`qwen3-vl:2b` model. It processed `30` overlapped segments covering `805.3s`
in `1966.4s`, returned `540` segment-level player tracks, and emitted `15`
rank-1 owner-matched event candidates: `5` block, `5` rebound, and `5` steal.
No confirmed cross-segment identity merge was produced
(`merged_players=0`), so the players remain anonymous local tracks rather than
named roster members.

The segment VLM audit returned `28` passes, `2` low-confidence warnings, and
`0` failures. The scoreboard audit ended at `8-9` (`17` total points). A
bounded offline report was generated for the top `18` tracks; its official
box-score fields remain confirmation-gated and its assist/action values are
explicitly marked as estimates or candidates. The report is not a player
identity or accuracy result.

Artifacts:

- `analysis_outputs/local_vlm_qwen3vl2b_event_audit_latest.json` — task
  response envelope.
- `analysis_outputs/local_vlm_qwen3vl2b_event_audit_analysis.json` — extracted
  analysis result used by the report builder.
- `analysis_outputs/local_vlm_qwen3vl2b_event_audit_report_v1/` — Markdown,
  roster JSON, screenshots, contact sheets, and evidence clips for the bounded
  top-18 report.
- `analysis_outputs/local_vlm_qwen3vl2b_event_audit_report_candidate_coverage/`
  — bounded top-18 report generated with event-candidate coverage enabled; all
  `15` event-candidate owners were retained and none were omitted.
- `analysis_outputs/local_vlm_qwen3vl2b_full_summary_report_v2/` —
  `--summary-only` full anonymous-track report: `504` unique global IDs,
  `504` Markdown/statistics entries, no media asset directory, and all `15`
  event-candidate owners retained.
- `analysis_outputs/local_vlm_qwen3vl2b_full_summary_report_v3/` — refreshed
  `--summary-only` report with the same `504` anonymous global IDs and no media
  asset directory; `13` reports contain `15` event-candidate detail rows, each
  carrying frame range, segment, confidence, owner score, status, and evidence.

This run is useful for local pipeline and auditability validation only. It does
not satisfy the independent held-out accuracy gate, does not create Endpoint
Security or kernel evidence, and does not change P2
`blocked_external_authorization`, P3 `review_only_only`, P4 `synthetic_only`,
or P5 `not_ready`.

The report builder now exposes the explicit
`--include-event-candidate-players` option. In the target-video report it
retained all `15` candidate-owner tracks within the `18`-player cap and wrote
an empty `event_candidate_players_omitted` list. This changes only report
selection/audit visibility; it does not change inference or official stats.
The full summary-only rerun additionally exposes the candidate detail rows in
each affected player report and roster JSON. They remain anonymous local-track
evidence and do not establish player names, accuracy, or production authority.

## Local VLM identity-merge audit — 2026-08-23

The completed video result contained `100` review-only duplicate identity
candidates. A bounded offline post-process reviewed the top `8` candidates
with local `qwen3-vl:2b`: `8` responses were returned, `7` were usable, `1`
was non-JSON, and `0` met the `is_same_player=true` plus `0.78` confidence
confirmation gate. Consequently `confirmed_identity_merges=0` and
`merged_players=0` remain correct; no name or cross-segment identity was
inferred.

The non-JSON response exposed a reporting bug in the identity VLM adapter:
unparseable output was previously marked `available=true`. It now records
`available=false` while preserving the raw response and reason. This is an
audit-boundary correction, not an identity-accuracy gain. The post-process
artifact is
`analysis_outputs/local_vlm_qwen3vl2b_identity_merge_postprocess.json`.

## Gate matrix

| Phase | Current result | Evidence | What remains open |
| --- | --- | --- | --- |
| P0 | Complete | Repository state, Harness, focused checks, and documentation are synchronized on the current worktree | None within P0 scope |
| P1 | Complete | Sealed independent fresh-context receipt at `46c35e6`: `Critical=0`, `Required=0`, `Optional=0` | Does not authorize P2 or production execution |
| P2 | Local diagnostics pass; platform gate blocked | `338` focused TASK-0258 tests; bounded local P2 control selection `77 passed` (including the `49` FD/worker subset); unified local acceptance report passes; probe compiles but is ad-hoc; layout-only bundle preflight is covered; `security find-identity` reports `0 valid identities found`; `systemextensionsctl list` reports `0 extension(s)` | Apple-authorized Endpoint Security entitlement, real signed System Extension, user approval, authenticated Endpoint Security/kernel read-isolation evidence |
| P3 | Review-only replay pass; local binding rechecked | Rechecked `7 passed, 43 deselected`; static authorization graph replay returns `production_capability=false` | Separate exact-SHA production rerun authorization |
| P4 | Admission guard and synthetic-only orchestration pass | Unauthorized production invocation fails before writes; temporary synthetic path completes candidate/bundle/result assertions | One externally authorized Module-A run and terminal/publication receipts |
| P5 | Not ready | Dated readiness audit; source and causal/VLM gates remain open | Rights-cleared production-distinct source, independent label-hidden causal evidence, per-source held-production P/R ≥ `0.85`, independent-VLM evidence |

## Current P2 platform projection

The latest local capability probe returns:

```text
compile_ok=true
signature_kind=adhoc
endpoint_security_entitlement_present=false
external_user_approval_observed=false
kernel_read_isolation_attestation_observed=false
status=blocked_external_authorization
```

The local simulation returns `evidence_class=review_only_synthetic`,
`production_capability=false`, and `p5_ready=false`. Its diagnostic events and
manifest hashes are synthetic identifiers only. The local FD/worker recheck
proves descriptor/bootstrap/cleanup behavior but cannot mint OS-enforced
sandbox or kernel evidence. The new System Extension validator only checks
future bundle topology, including optional host-app nesting, and returns
`evidence_class=layout_only` with `production_capability=false`; it cannot mint
signing, entitlement, approval, or kernel evidence.

The unified local acceptance command is
`./.venv/bin/python scripts/task0258_local_acceptance.py --json`. It combines
the capability probe, synthetic simulation, P3 review-only replay, and P4
admission-guard test. A passing report is intentionally non-authorizing and
keeps P2 blocked, P3 review-only, P4 synthetic-only, and P5 not ready.

## Face identity readiness boundary

The optional FaceNet/VGGFace2 screen remains diagnostic. Development data
reached `20/20` known recall and `0/20` false accepts, while the separately
re-embedded formal held-out artifact reached at most `18/28` (`64.3%`) after
relaxing the gallery-entry quality gate. The runtime backend and thresholds
were not promoted. The supplied target video has anonymous review clusters,
not independently labeled player identities; target-video self-enrollment is
therefore not an accuracy or roster proof.

The latest reproducible development evaluator run accepted the sealed
development artifact at `20/20` known recall, `0/20` false accepts, and `8/8`
gallery-person coverage with similarity/margin `0.70/0.24`. This remains
development-only. The formal held-out path fails closed without the required
rights-ledger readiness report, so no formal 80% or production identity claim
is made.

The local long-video identity stitcher now permits a registered gallery anchor
to continue into only an adjacent segment when the next segment supplies at
least two same-model face samples, meets the enrolled-quality floor, reaches
face similarity `0.72`, and does not conflict with jersey-tone or a direct
same-segment gallery claim. Body-only continuity remains anonymous. This is a
local continuity hardening change; it has not been measured as an accuracy gain
on the supplied MOV and does not promote the gallery or change P5 readiness.
The identity graph summary now separately reports direct gallery matches and
`face_gallery_anchor_propagation_v1` summary counts; propagation is not counted
as a direct gallery match.

## Memory guard

The current read-only memory check reports aggregate Codex RSS of about `1.9
GiB`, below the `8 GiB` intervention threshold. Continue using bounded command
outputs and avoid duplicate sessions. If the aggregate crosses `8 GiB`, pause
development, reduce/archive oversized sessions or restart Codex, then rerun the
memory check before continuing.

## Local API smoke — 2026-08-23

The canonical local FastAPI hook was rerun with the documented `vlm_mode=off`
field and a two-frame `examples/adam.mp4` request. An invalid
`vlm_mode=disabled` request returned HTTP 422 before task creation:

```text
/health -> 200 {"status":"ok"}
/ready  -> 200 {"status":"ready"}
invalid_vlm_mode -> 422
task_id=5d7195be970d430fa3b73883d0a98662
final status=completed progress=100 error=null
```

The service was stopped after the poll. This validates the existing API task
contract only; it does not create player identity, VLM, P2, or P5 evidence.

The subsequent local service hook also verified the same health/ready contract,
rejected an unknown `vlm_enabled` field with HTTP 422, and completed task
`890b3efcc5264617a06a0d1cf2f0c0e1` with the canonical VLM-off request. The
subsequent service hook task `07747b2cfd1b4ee7be72553ec0477e27` also completed;
its result exposed `event_candidate_counts` for every serialized player
summary (empty maps are retained when no candidate is attributable).

## API contract boundary — 2026-08-23

`AnalysisRequest` now rejects unknown fields and unsupported `vlm_mode` values
before task creation. This closes the silent-ignore path where a stale
`vlm_enabled` field could be discarded and the default
`vlm_mode=low-confidence` could unexpectedly run. The documented contract uses
`vlm_mode`; the schema/API regression tests require HTTP 422 for unknown fields
and invalid enum values. This is a local API safety improvement and does not
change the P2 external-authorization or P5 readiness gates.

## Next actions

1. Treat the local P2 implementation/control work as complete for the current
   machine, while retaining the P2 platform projection as externally blocked.
2. Continue local tests, the supplied-video report/review loop, review-only
   simulation, and fail-closed boundary work.
3. The local P2/P3/P4 continuation receipt is
   `docs/specs/TASK-0258-temporal-canary/local-p2-p3-p4-verification-2026-08-23.md`;
   its synthetic P4 output is temporary diagnostic evidence only.
4. Do not issue P3/P4 authority or promote P5 evidence from local artifacts.
5. If the external gate is later pursued, obtain the authorized Team,
   Endpoint Security entitlement, signed System Extension, user approval, and
   authenticated read-isolation evidence listed in
   `TASK-0258-EXTERNAL-UNBLOCK-CHECKLIST.md`.
6. For face identity, obtain rights-cleared, hash-disjoint enrollment media
   and independently labeled held-out queries before making an accuracy claim.

## Source receipts

- [`P0-P5-EXECUTION-PLAN.md`](P0-P5-EXECUTION-PLAN.md)
- [`p2-local-verification-2026-08-23.md`](../specs/TASK-0258-temporal-canary/p2-local-verification-2026-08-23.md)
- [`local-p2-p3-p4-verification-2026-08-23.md`](../specs/TASK-0258-temporal-canary/local-p2-p3-p4-verification-2026-08-23.md)
- [`p3-review-only-validation-2026-08-22.md`](../specs/TASK-0258-temporal-canary/p3-review-only-validation-2026-08-22.md)
- [`p4-admission-guard-validation-2026-08-22.md`](../specs/TASK-0258-temporal-canary/p4-admission-guard-validation-2026-08-22.md)
- [`p5-readiness-audit-2026-08-22.md`](../specs/TASK-0258-temporal-canary/p5-readiness-audit-2026-08-22.md)
- [`TASK-0258-EXTERNAL-UNBLOCK-CHECKLIST.md`](TASK-0258-EXTERNAL-UNBLOCK-CHECKLIST.md)
- [`FACE-NET-LOCAL-SCREEN-20260823.md`](FACE-NET-LOCAL-SCREEN-20260823.md)
- Repository-local CLI summary receipt: commit `24e5895`.
- Repository-local event-candidate audit receipt: commit `8970584`.
