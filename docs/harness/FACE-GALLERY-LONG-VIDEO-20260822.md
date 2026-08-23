# Face-gallery long-video integration (2026-08-22)

## Scope

The normal segmented long-video path now consumes the existing sealed
`agu.face-gallery.v1` artifact when `BASKETBALL_FACE_GALLERY_PATH` is configured.
The implementation remains local-only and does not require Apple Developer
Program membership, Endpoint Security, or a system extension.

## Decisions

- YuNet/SFace remains the local face detector/embedding baseline.
- An explicit opt-in `facenet_pytorch`/VGGFace2 adapter now reuses YuNet
  detection and local FaceNet embeddings; it is experimental only, with no AGU
  auto-download or redistribution of package/weights.
- Per-track face identity sampling is configurable through
  `BASKETBALL_FACE_IDENTITY_MAX_SAMPLES` (default `24`, bounded to `1..64`),
  using deterministic evenly spaced frames.
- A registered identity is created only from a direct, high-quality SFace
  gallery match with the configured threshold and runner-up margin.
- The gallery is loaded fail-closed and cached by path plus file metadata.
- Two tracks in one segment cannot claim the same gallery person.
- Body appearance, action similarity, tracker continuity, and anonymous ReID
  cannot propagate a registered identity to an unmatched track.
- Unmatched or rejected tracks retain anonymous global IDs and explainable
  rejection status in `player_identity_features[]`.

## Output additions

`player_identity_features[]` now reports the direct gallery person/team/jersey,
best and runner-up similarity, gallery hash, match status, and reason.
`long_video.identity_graph_summary` reports gallery enabled/model/hash, direct
match count, adjacent-anchor propagation count, and rejected-match count.
`direct_face_gallery_match_count` counts only direct feature matches;
`face_gallery_anchor_propagation_count` counts summaries labeled
`face_gallery_anchor_propagation_v1`. Directly matched summaries use
`identity_method=face_gallery_direct_v1`.

## Acceptance status

The code-level gate covers direct matching, quality rejection, same-segment
collision rejection, and no body-only registered-ID propagation. A real-video
accuracy claim is still open: the enrollment gallery must be authorization-safe,
benchmark-disjoint, roster-complete, and evaluated against held-out labels. The
existing local gallery is not promoted to a production roster by this change.

## Verification record

- Focused identity suite: 139 passed, 1 existing Starlette/httpx deprecation
  warning.
- Full repository suite: 2,196 passed, 5 skipped, 15 warnings.
- Harness structural verification with face-gallery and hybrid-analysis tests:
  passed.
- Local FastAPI `/health` and `/ready`: passed. A VLM-off segmented task also
  completed with the expected async result shape.
- Controlled user-video smoke with the local gallery: the 0–60 second window
  completed with no usable face features; the 240–300 second window completed
  with the 12-sample baseline at one face feature/zero quality-passing SFace
  features, while the 24-sample configuration produced three face features and
  one quality-passing SFace feature. Both produced zero direct gallery matches.
  This confirms improved evidence coverage and the fail-closed path, not an
  accuracy result.

- Focused identity suite after the sampling change: 147 passed. Full repository
  suite: 2,197 passed, 5 skipped, 15 warnings. Harness and local FastAPI
  health/ready/task smoke passed.

- Held-out evaluator tests, including the CLI fixture, tiny-fixture gate, the
  complete default 20/20 synthetic gate, and development-only calibration: 12
  passed. Full repository suite after adding calibration: 2,209 passed, 5
  skipped,
  15 warnings. The local service smoke again returned `/health=ok`,
  `/ready=ready`, and a bounded VLM-off analysis task reached
  `status=completed`, `progress=100`, `error=null`.

- After the per-gallery-person coverage gate, the evaluator regression suite
  has 13 passed and the full repository suite has 2,210 passed, 5 skipped, and
  15 warnings. Harness verification passed. A fresh 30-second, single-segment
  smoke on the user-provided video used local Ollama `qwen3-vl:2b` for the
  segment audit and completed in 23.8 seconds: AGU emitted 12 anonymous tracks,
  35 action windows, and 6 event candidates; the VLM audit was available at
  confidence 0.80. No gallery identity matched and every player statistic
  remained `estimate_requires_event_confirmation`. This validates the local
  AGU/VLM wiring only; it is not a full-video or accuracy result.

- A complete diagnostic run covered the 805.29-second source in 29 overlapped
  30-second segments and completed in 584.9 seconds with local Ollama
  `qwen3-vl:2b`. All 29 VLM audits returned; 27 segment audits passed, one
  warned on low confidence, and one reported an action mismatch. AGU produced
  1,019 action windows, 202 review-required windows, and 44 event candidates
  (43 steal candidates and one rebound candidate), all still confirmation
  candidates. The run contained 348 segment-player summaries but only 324
  anonymous global IDs; the face gallery was disabled, so direct named matches
  were zero and no official player box score was emitted. A sanitized,
  VLM-raw-response-free report is retained at
  `analysis_outputs/local_vlm_full_video_report_bed2aa0a.json`.

- A bounded 0–30 second VLM-off smoke configured
  `analysis_outputs/face_enrollment_candidates_july04_full/face_gallery.json`
  and completed with `/health=ok`, `/ready=ready`, and task
  `status=completed`, `progress=100`, `error=null`. The sealed gallery loaded
  successfully. AGU emitted 12 identity-feature records: 11 were not evaluated
  because the clip did not contain enough usable face evidence, and one was
  rejected with `rejected_quality` because its SFace quality was `0.5163`, below
  the runtime `0.65` gate. Direct gallery matches remained zero and no named
  identity was propagated. The gallery manifest's `enrollment_001` has the
  exact SHA-256 of the supplied July04 video, so this run is functional wiring
  evidence only and is excluded from independent accuracy or held-out claims.

- A complete 805.29-second run with the same local gallery enabled completed in
  593.4 seconds. It covered 29 overlapped segments and returned all 29 VLM
  audits (27 pass, one low-confidence warning, one action-mismatch failure).
  The identity graph contained 348 segment-player summaries, 100 duplicate
  candidates, 110 rejected gallery matches, and two direct matches. Both direct
  matches resolved to the same registered gallery person
  `july04-full-person-001` (segment 1 confidence `0.9264`; segment 15
  confidence `0.8072`); no VLM merge or confirmed cross-segment merge was
  produced. All 348 player statistics retained
  `estimate_requires_event_confirmation`; the aggregate action proxy contained
  one shot-attempt candidate and 26 estimated assists, while points, rebounds,
  blocks, and steals remained zero. A sanitized summary is retained at
  `analysis_outputs/local_vlm_full_video_gallery_summary_667862a3.json`.
  Because the gallery enrollment manifest contains the exact source-video hash,
  this is end-to-end wiring evidence only, not a player-identity accuracy or
  official box-score result.

## Held-out evaluation contract

`app/analysis/face_gallery_evaluation.py` and
`scripts/evaluate_face_gallery.py` provide an offline-only evaluation path for
the next acceptance phase. A query artifact uses
`agu.face-gallery-query.v1`, carries `benchmark_disjoint=true`, binds the exact
gallery hash and model ID, and is sealed with a query-manifest hash plus its
own canonical SHA-256. It must contain both known-person queries with expected
IDs and unknown-person queries with `expected_person_id=null`.

`scripts/build_face_gallery_queries.py` now builds the query artifact from a
sealed `agu.face-gallery-query-manifest.v1` crop manifest. Each crop is
content-hash checked, the manifest binds the exact gallery and an independent
source manifest, and YuNet/SFace model mismatch fails closed. This provides a
repeatable preparation path once independently labeled held-out crops exist;
it does not create labels or make the current user video a benchmark.

The manifest parser also rejects any query crop whose SHA-256 already appears
in a gallery enrollment entry. This is a fail-closed provenance guard against
query/gallery sample leakage; a query set that reuses enrollment material is
not eligible for development calibration or held-out accuracy evaluation.
It also rejects a query manifest whose valid source-manifest SHA-256 is equal to
the gallery enrollment source-manifest SHA-256. This prevents a same-source split
from being silently described as an independent source; sample-level hash checks
remain in force as a second boundary.
Samples may carry an optional `[x1, y1, x2, y2]` bounding box. The builder clips
that box before YuNet/SFace embedding while hashing the complete source image,
so small-face reference images can be evaluated without changing their source
files. Commit `caee1c1` adds this path; the focused evaluator suite has 15
passing tests and the full repository suite has 2,212 passed, 5 skipped, and
15 warnings.

The manifest declares `evaluation_split=development` or `heldout`; missing
values retain the backward-compatible `heldout` default. The calibration CLI
rejects anything other than an explicit `development` artifact, so a legacy or
held-out artifact cannot silently enter threshold selection.
The underlying library calibration function also requires the explicit
`evaluation_split="development"` argument.

`scripts/calibrate_face_gallery.py` searches similarity/margin grids only on a
development artifact. Its result is marked `calibration_only=true` and
`runtime_promotion_allowed=false`; the selected values must be frozen before
the separate held-out artifact is evaluated.

The evaluator reports known recall, known precision, false-accept rate,
rejection rate, per-query decisions, and per-gallery-person query coverage and
recall. It also emits aggregate `match_status_counts` for matched, quality,
threshold, and model-mismatch outcomes, which makes a failed probe diagnosable.
Its default acceptance gate requires
known recall >= 0.80 and false-accept rate <= 0.05, with at least 20 known and
20 unknown queries, plus at least two known queries for every gallery person;
the count and metric thresholds are configurable. Lower
counts are reserved for fixtures or explicitly labeled exploratory runs. Exit code `0` means the
gate passed and exit code `2` means it did not. Query embeddings and labels are
never loaded by the runtime API. Until a separately labeled held-out bundle is
available, this remains a measurement mechanism rather than an accuracy claim.

## Public gallery source audit

Existing public-research face galleries were checked as possible independent
enrollment sources using temporary, hash-sealed roster wrappers only; the
source artifacts were not modified. Base galleries cover LAL–BOS `9/19`,
ATL–CHI `11/23`, and CHI–UTA `6/20`. Complete variants improve this to
LAL–BOS `19/19` (`face_gallery_complete`) and CHI–UTA `19/20`
(`merged_face_gallery_v4`), which pass the 0.95 roster gate; ATL–CHI
`combined_multiproto` reaches `21/23` and remains below the gate. The repository
still has no corresponding sealed query-crop manifest or held-out query
artifact, and the reserved source videos are not present locally. The passing
variants are therefore candidate enrollment material, not an
accuracy-ready held-out evaluation set.

The apparent CHI–UTA `external_reference_annotated_faces_v2` material was also
checked by content hash: its crop hashes are already present in
`merged_face_gallery_v4` enrollment entries. It is therefore not an independent
query set and must not be reused for held-out evaluation.

The 2026-08-23 ATL–CHI reference-image probe found the same boundary in a
second source: one annotated person had a duplicate path, and several Wikimedia
samples overlapped the target gallery by SHA-256. The new parser rejected these
records; no query artifact or accuracy claim was created from them.

The gallery parser now applies the same fail-closed rule to enrollment data: supplied
sample SHA-256 values must be valid and globally unique across gallery people. The
audited CHI–UTA `merged_face_gallery_v4` contains 249 listed sample hashes but only
245 unique hashes, so it is rejected by the loader and must be regenerated before it
can support any development or held-out accuracy claim.
Commit `8a203dd` adds regression coverage for malformed and cross-person
duplicate enrollment hashes; after that change the focused gallery suite has
29 passing tests and the full repository suite has 2,214 passed, 5 skipped,
and 15 warnings.

## Cross-source exploratory face evaluation

The first genuinely cross-source local probe uses a regenerated four-person gallery
from the reviewed CHI–UTA enrollment crops and six separately reviewed Wikimedia
reference identities: four known queries and two identities deliberately absent from
the gallery. The gallery and query source manifests have different hashes
(`2744a8b5…a5127` versus `2e751f7b…2f07`), and the query artifact is bound to gallery
`f774f829…7dd2` and query artifact `45c9be9e…f031e`.

With the production query-quality gate (`minimum_query_quality=0.65`), the probe
returned known recall `1/4 = 0.25`, false-accept rate `0/2 = 0.00`, and was rejected.
With the quality gate lowered to `0.0` for diagnosis only, it returned known recall
`4/4 = 1.00` and false-accept rate `0/2 = 0.00`; this is not a production result.
The six reference-image queries are below the formal 20-known/20-unknown gate and
are not video frames, so they do not establish the 80% long-video target. They do
identify low face-quality rejection as the immediate local bottleneck.

A larger cross-source probe then met the sample cardinality requirement with 28
known queries, 20 unknown queries, and at least two known queries for every one of
the six gallery people. The gallery source is the separately reviewed Wikimedia
manifest (`2e751f7b…2f07`), while the query source is the reviewed crop manifest
(`7ae6dfe8…faf0`); query artifact `172d7df5…f1dc` is bound to gallery
`39642b89…4751`. The default gate still failed badly: 3/28 known recall
(`0.1071`), 0/20 false accepts, and 93.75% rejection. Lowering only the query
quality threshold to `0.0` for diagnosis raised recall to 4/28 (`0.1429`), so
quality filtering is not the only problem; the cross-source similarity/domain gap
is also large. This is a reference-crop benchmark, not video evidence or an 80%
result.

The diagnostic `match_status_counts` for the unscaled run is `matched=3`,
`rejected_quality=15`, and `rejected_threshold=30`. Five of the six Wikimedia
gallery entries are themselves below the runtime `minimum_entry_quality=0.65`
gate. In-memory query upscaling at `1.1x`, `1.25x`, `1.5x`, `2x`, and `3x` could
not build a complete artifact because different query groups lost consistent
face evidence; no scaling change was promoted to the default adapter.

The real-video accuracy gate remains open: the enrollment gallery must be
authorization-safe, benchmark-disjoint, roster-complete, and evaluated against
held-out labels. The existing local gallery is not promoted to a production
roster by this change.

## FaceNet local follow-up (2026-08-23)

The optional FaceNet/VGGFace2 screen is recorded in
[`FACE-NET-LOCAL-SCREEN-20260823.md`](FACE-NET-LOCAL-SCREEN-20260823.md). The
AGU adapter produced `27/28` known recall with quality gates disabled for
diagnosis and `17/28` under the current `.65` quality gate, with `0/20` false
accepts in both cases. This is diagnostic reference-crop evidence, not a
production or real-video accuracy result. The default YuNet/SFace backend,
quality thresholds, and P2/P5 status are unchanged.

## Adjacent gallery-anchor continuity hardening — 2026-08-23

The long-video identity stitcher now supports a narrowly bounded continuation
of a registered gallery identity into the next adjacent segment. Propagation
requires fresh same-model face evidence with at least two samples, the enrolled
quality floor, SFace cosine similarity `>=0.72`, jersey-tone agreement, and no
direct gallery claim for the same person in the current segment. A body-only
track remains anonymous, and a propagated claim cannot take a current-segment
direct claim. The response labels this evidence as
`face_gallery_anchor_propagation_v1`, distinct from a direct gallery match.

Regression coverage includes successful adjacent propagation, body-only
rejection, and direct-claim collision rejection. The focused hybrid-analysis
suite is `106 passed` and the full AGU suite is `2262 passed, 5 skipped, 15
warnings`; the local FastAPI VLM-off smoke completed successfully. This is a
continuity hardening result only: no target-video accuracy gain was measured,
no gallery was promoted, and the independent rights-ledger/held-out gate
remains open.

## Identity graph auditability — 2026-08-23

`long_video.identity_graph_summary` now reports
`face_gallery_anchor_propagation_count` separately from
`direct_face_gallery_match_count`. The direct count is computed from feature
records with a gallery person ID; the propagation count is computed from
summaries whose identity method is `face_gallery_anchor_propagation_v1`.
This prevents a continuity aid from being misread as an additional direct
enrollment or face-recognition match. It does not change identity assignment,
gallery thresholds, accuracy, or readiness.
