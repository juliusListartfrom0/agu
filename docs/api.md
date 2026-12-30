# AGU API Contract

The optional [Codex workflow](codex-workflow.md) runs over stdio. See the [28 local MCP examples](workflow-tools.md) and [setup guide](workflow-install.md). Start a private review with `review_summary`, page with `review_delta` and keep unsubmitted observations in `save_checkpoint`. Resolve uncertain writes with `review_receipt` before replaying. `export_review` returns a private local path and manifest digest. These tools and the separate operator integration do not add HTTP routes to FastAPI. The local `box_score` view uses revision-scoped player aliases. Background jobs return `failed` for terminal errors. Assisted exports cannot satisfy autonomous evaluation.

The AGU HTTP service exposes a minimal FastAPI surface for basketball video action analysis. It does not implement authentication, RBAC, API gateway behavior, grouping, player profile management, or business database writes.

## Health

```http
GET /health
GET /ready
```

Expected response:

```json
{"status": "ok"}
```

`/ready` returns:

```json
{"status": "ready"}
```

## Submit Analysis

```http
POST /api/v1/analysis/run
```

Alias for external BFF integration:

```http
POST /api/v1/analysis/tasks
```

Request body:

```json
{
  "video_path": "examples/lebron_shoots.mp4",
  "vlm_mode": "off",
  "max_frames": 120,
  "generate_video": false,
  "tracker_conf_thres": 0.3,
  "tracker_iou_thres": 0.6,
  "tracker_min_appear_ratio": 0.02,
  "tracker_min_appear_abs": 5,
  "segmented_analysis": true,
  "action_vid_stride": 24,
  "tracking_fps": 8.0,
  "yolo_imgsz": 320,
  "max_players_per_segment": 12,
  "yolo_device": "cpu",
  "tracker_backend": "botsort",
  "yolo_tracker_config": "botsort.yaml",
  "yolo_reid_enabled": false,
  "yolo_reid_model": "auto",
  "r2plus1d_device": "mps_if_available",
  "long_video_mode": false,
  "segment_duration_sec": 15.0,
  "segment_overlap_sec": 2.0,
  "segment_start_sec": 0.0,
  "segment_end_sec": null,
  "max_segments": null,
  "vlm_audit": true,
  "vlm_audit_frames": 6,
  "enable_box_score": false,
  "box_score_ruleset": "conservative-amateur-v1",
  "box_score_min_confidence": 0.75
}
```

The request schema rejects unknown fields and unsupported enum values with HTTP
`422` before a task is created. Use `vlm_mode` (`off`, `low-confidence`, or
`always`) to control VLM behavior; the legacy-looking `vlm_enabled` field is
not accepted and must not be used as a substitute.

Response body:

```json
{
  "task_id": "b1f8...",
  "status": "pending",
  "message": "Analysis started asynchronously. Please poll the status endpoint to query progress."
}
```

## Query Analysis

```http
GET /api/v1/analysis/status/{task_id}
```

Aliases:

```http
GET /api/v1/analysis/tasks/{task_id}
GET /api/v1/analysis/tasks/{task_id}/result
POST /api/v1/analysis/tasks/{task_id}/cancel
POST /api/v1/analysis/tasks/{task_id}/retry
```

Response body:

```json
{
  "task_id": "b1f8...",
  "status": "completed",
  "progress": 100,
  "error": null,
  "result": {
    "schema_version": "1.0",
    "pipeline_manifest": {
      "pipeline_version": "1",
      "stages": [
        {"stage": "analysis.validate", "status": "completed", "duration_ms": 0.01},
        {"stage": "analysis.dispatch", "status": "completed", "duration_ms": 12.3},
        {"stage": "analysis.finalize", "status": "completed", "duration_ms": 0.01}
      ],
      "metadata": {"schema_version": "1.0", "segmented_analysis": false}
    },
    "video": "examples/lebron_shoots.mp4",
    "created_at_unix": 1765890000.0,
    "runtime_seconds": 12.34,
    "frame_size": {"width": 1280, "height": 720},
    "seq_length": 16,
    "vid_stride": 8,
    "tracker_backend": "bytetrack",
    "tracker_config": "bytetrack.yaml",
    "reid_enabled": false,
    "vlm_mode": "off",
    "ollama_model": null,
    "records": [],
    "summary": {
      "clip_count": 0,
      "action_counts": {},
      "needs_review_count": 0,
      "source_counts": {}
    },
    "long_video": null
  }
}
```

Task status also includes `request_id`, `created_at_unix`, and
`updated_at_unix`. Cancellation is cooperative: AGU stops at the next pipeline
progress boundary and preserves `status=cancelled`; a completed/failed task is
not rewritten. `retry` creates a new task from the stored request and is allowed
only for failed or cancelled in-memory tasks. Task requests/results remain
in-memory and are lost after process restart.

`max_runtime_sec` sets a per-request cooperative deadline. When omitted,
`BASKETBALL_ANALYSIS_TIMEOUT_SEC` is used; `0` disables it. `max_frames`,
`max_segments`, segment bounds, and this deadline form the current resource
budget controls. Long detector/model calls can finish before cancellation or a
deadline is observed.

For running tasks, `progress` is a best-effort integer from 0 to 100. AGU now
updates it at major pipeline stages such as tracker setup, window cropping,
R(2+1)D inference, fusion/VLM verification, identity extraction, segment audit,
and post-processing. It is intended for CLI/UI polling feedback, not as a
durable timing contract; completed and failed tasks still finish at `100`.

## Stable Output Fields

`result.schema_version` versions the stable JSON contract. Additive fields do
not change this value; an incompatible removal or semantic change requires a
new major schema version. `result.pipeline_manifest` records the stage names,
status, elapsed milliseconds, and non-secret execution metadata. Durations are
diagnostic and are not a performance SLA.

`result.records[]` contains one row per player clip.

| Field | Type | Meaning |
| --- | --- | --- |
| `player` | integer | Player index in the tracked video |
| `clip_index` | integer | Clip sequence index for that player |
| `start_frame` | integer | First frame covered by the clip |
| `end_frame` | integer | Last frame covered by the clip |
| `r2plus1d` | object | Raw model prediction |
| `motion` | object | Motion feature summary |
| `vlm` | object or null | Optional VLM review result |
| `final` | object | Fused final action decision |

`result.summary` provides aggregate counts:

| Field | Type | Meaning |
| --- | --- | --- |
| `clip_count` | integer | Total analyzed clips |
| `action_counts` | object | Final action histogram |
| `needs_review_count` | integer | Number of clips marked for review |
| `source_counts` | object | Decision source histogram |

`result.player_identity_features[]` contains local-track identity evidence used
by long-video stitching. `appearance_embedding` is generated by the configured
identity embedding backend. The default backend is
`torchvision_mobilenet_v3_small`; `torchreid_osnet_x0_25` can be enabled when
the optional local `torchreid` package and weights are available, with
`sidecar_hsv_hist` retained as an explicit lightweight fallback.

| Field | Type | Meaning |
| --- | --- | --- |
| `player` | integer | Segment-local player index |
| `segment_id` | integer or null | Segment ID when available |
| `local_player_id` | string or null | Segment-local player key |
| `start_frame` / `end_frame` | integer | Feature frame range |
| `first_center` / `last_center` | array | First/last observed bbox centers |
| `appearance_signature` | object | Mean HSV/RGB plus torso luminance and jersey-dark-ratio signature retained for explainability/fallback |
| `appearance_embedding` | array | Model/fallback appearance embedding used for cosine similarity |
| `embedding_model` | string | Embedding source/model identifier |
| `embedding_dim` | integer | Embedding vector length |
| `face_embedding` | array | Optional embedding of OpenCV-detected frontal-face crops; empty when no usable face is visible |
| `face_embedding_model` | string or null | Face detector plus configured embedding backend identifier |
| `face_sample_count` | integer | Number of sampled player crops with a usable frontal face |
| `face_embedding_quality` | number | Quality score for the retained face cluster; low-quality tracks remain anonymous |
| `gallery_person_id` | string or null | Registered person ID from a direct hash-sealed face-gallery match; never inferred from body appearance |
| `gallery_display_name` | string or null | Local display name resolved from the separately hash-sealed face roster; absent when no roster is configured |
| `gallery_team_id` / `gallery_jersey_number` | string or null | Optional roster metadata carried from the matched gallery entry |
| `gallery_confidence` / `gallery_runner_up_confidence` | number | Best and runner-up gallery cosine scores |
| `gallery_sha256` | string or null | Hash of the gallery artifact used for a direct match |
| `gallery_match_status` | string | `matched`, `rejected_quality`, `rejected_threshold`, `rejected_model_mismatch`, `rejected_collision`, `rejected_bootstrap_disabled`, `rejected_review_only`, or `not_evaluated` |
| `gallery_match_reason` | string | Fail-closed explanation for the gallery decision |
| `track_coverage` | number | Fraction of sampled frames with usable boxes |
| `method` | string | Feature extraction method |
| `sampled_boxes` | array | Sampled frame-level boxes used for duplicate-ID conflict and overlap checks |
| `jersey_number_candidates` | array | Optional VLM/OCR jersey-number candidates for this local track |

## Long Video Mode

AGU analyzes videos through overlapped segments by default
(`segmented_analysis=true`). The overlap prevents actions near a segment boundary
from being missed, and global summaries count only the owned time range for each
segment so overlap does not double-count clips. The standard async task envelope
is unchanged, but completed task results include `result.long_video`.

Important request fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `segmented_analysis` | boolean | Enables unified overlapped segment analysis for any video |
| `long_video_mode` | boolean | Backward-compatible alias that also enables segmented analysis |
| `segment_duration_sec` | number | Segment length in seconds |
| `segment_overlap_sec` | number | Overlap between adjacent segments |
| `segment_start_sec` | number | Optional start offset for targeted smoke checks |
| `segment_end_sec` | number or null | Optional end offset |
| `max_segments` | integer or null | Optional segment cap for validation |
| `vlm_audit` | boolean | Enables VLM contact-sheet audit per segment |
| `vlm_audit_frames` | integer | Frames sampled into each segment contact sheet |
| `action_vid_stride` | integer or null | Optional accelerated action clip stride used when `vid_stride` is not set |
| `tracking_fps` | number or null | Optional YOLO tracking frame-rate cap |
| `yolo_imgsz` | integer or null | Optional YOLO inference image size |
| `max_players_per_segment` | integer or null | Optional cap for strongest active YOLO player tracks |
| `yolo_device` | string or null | Optional YOLO device override; current Mac default is `cpu` |
| `tracker_backend` | string or null | Optional open-source tracker adapter: `bytetrack`, `botsort`, or `custom` |
| `yolo_tracker_config` | string or null | Optional Ultralytics tracker YAML, for example `bytetrack.yaml`, `botsort.yaml`, or a custom YAML path |
| `yolo_reid_enabled` | boolean or null | Enables generated BoT-SORT ReID config when supported |
| `yolo_reid_model` | string or null | ReID model value for BoT-SORT, for example `auto` or a classifier model path |
| `identity_embedding_backend` | string or null | Optional identity embedding backend: `torchvision_mobilenet_v3_small`, `torchreid_osnet_x0_25`, or `sidecar_hsv_hist` |
| `identity_embedding_weights` | string or null | Optional identity embedding weights: `default`, `imagenet1k_v1`, `none`, or a hash-bound AGU MobileNetV3 ReID checkpoint path |
| `identity_embedding_device` | string or null | Optional identity embedding device: `auto`, `cpu`, `cuda`, `mps`, or `mps_if_available` |
| `jersey_number_vlm_enabled` | boolean or null | Enables optional VLM jersey-number reading from sampled player crops |
| `jersey_number_vlm_frames` | integer or null | Number of player crops sent to VLM for jersey-number reading |
| `confirmed_identity_merges` | array | Optional confirmed global-player merge instructions used to emit `long_video.merged_players[]` |
| `vlm_identity_merge_enabled` | boolean or null | Enables optional VLM post-processing over duplicate identity candidates |
| `vlm_identity_merge_max_candidates` | integer or null | Maximum duplicate candidates sent to VLM for merge review |
| `vlm_identity_merge_confidence` | number or null | Minimum VLM same-player confidence required to emit a confirmed merge |
| `r2plus1d_device` | string or null | Optional R(2+1)D device override: `auto`, `cpu`, `cuda`, `mps`, or `mps_if_available` |

Face identity is configured at service level with `BASKETBALL_FACE_IDENTITY_BACKEND`, `BASKETBALL_FACE_DETECTION_MODEL_PATH`, `BASKETBALL_FACE_RECOGNITION_MODEL_PATH`, and `BASKETBALL_FACE_DETECTION_SCORE_THRESHOLD`. The default `opencv_sface_if_available` backend uses local OpenCV YuNet and SFace ONNX models and falls back to Haar sampling when either model is unavailable. The opt-in `facenet_pytorch` backend uses YuNet for detection and a local FaceNet/InceptionResnet-V1 VGGFace2 state-dict path for recognition; it is not a base dependency, does not download weights through AGU, and must only be enabled after reviewing the external package and weight licenses. `BASKETBALL_FACE_IDENTITY_DEVICE` and `BASKETBALL_FACE_IDENTITY_BATCH_SIZE` control that optional backend's local execution. `BASKETBALL_FACE_IDENTITY_MAX_SAMPLES` controls the per-track identity sampling budget (default `24`, bounded to `1..64`); increasing it can improve face evidence coverage at additional local compute cost without relaxing face-quality gates.

The segmented long-video `/analysis/run` route and the offline official
identity path can load a sealed `agu.face-gallery.v1` asset configured by
`BASKETBALL_FACE_GALLERY_PATH`.
The optional `BASKETBALL_FACE_GALLERY_ROSTER_PATH` points to a separate
hash-sealed `agu.face-display-roster.v1` mapping; its source manifest hash must
match the gallery before display names are returned. A gallery built from one
annotated group photo must declare `enrollment_mode=single_image_bootstrap` and
is rejected at runtime unless `BASKETBALL_FACE_GALLERY_ALLOW_SINGLE_IMAGE_BOOTSTRAP=true`
is explicitly enabled. Bootstrap entries have no multi-view quality evidence;
the video query track still needs at least two consistent face samples and the
normal query quality gate. Such runs are review-only until independent
multi-view enrollment and held-out evaluation pass.
More generally, a multi-sample gallery with `review_only=true` is rejected for
runtime identity assignment. The single-image bootstrap remains an explicit
diagnostic opt-in only; neither mode can be promoted through configuration
alone. Rejected multi-sample review galleries receive
`gallery_match_status=rejected_review_only`.

For manual follow-up after a strict run, the offline
`scripts.build_face_gallery_candidate_review` command can rank candidate
gallery people for tracks that were rejected by the runtime quality or
similarity gates. Its output contains only review metadata (candidate scores,
time ranges, sampled boxes, and rejection reasons), is marked
`review_only=true`, and is not consumed by the runtime API.
Human decisions for that queue can be sealed with
`scripts.seal_face_gallery_candidate_decisions`. The command requires an
exhaustive decision for every diagnostic observation and a valid local roster;
confirmed person IDs are still emitted as `target_video_review_only` with
`runtime_consumable=false`, so they cannot silently become a production gallery
or a held-out benchmark.
To inspect the corresponding target-video frames locally, run
`scripts.build_face_gallery_review_pack`. It writes a static `index.html` and
bounded context/player crops, with no external network request and no runtime gallery
mutation. The pack also writes a web manifest and service worker for offline
PWA review after local serving. `scripts.serve_face_gallery_review_pack` binds
to `127.0.0.1` by default; a non-loopback bind requires explicit
`--allow-lan`, and the unauthenticated server is only appropriate for a trusted
private network. For long-video downsampled tracking, it resolves each evidence frame
from the persisted global `time_sec` rather than treating a sampled-stream
index as a source frame. The downloaded decisions must still pass the
hash-bound sealing command; the page never assigns an identity by itself.
After an exhaustive decision manifest is sealed, use
`scripts.build_face_gallery_from_review_decisions` to build a versioned
target-video review gallery. The command binds the base gallery, candidate
review, decision manifest, roster, video hash, and face model; it consumes only
`confirmed` observations and requires at least two reliable samples per output
person. The resulting `agu.face-gallery.v1` is explicitly
`benchmark_disjoint=false`, `source_role=target_video_review_only`,
`runtime_consumable=false`, and `review_only=true`. It can be loaded as an
offline diagnostic artifact, but the service rejects it for runtime identity
assignment; it cannot replace independent enrollment or held-out evaluation.
After that gallery exists, `scripts.run_face_gallery_review_second_pass` can
re-match the cached first-pass face embeddings and emit a bounded report of
display names, time intervals, confidence, and rejection reasons. It binds the
first-pass base-gallery hash and exact review-video SHA, strips embeddings from
the report, and remains `diagnostic_only=true`, `review_only=true`, and
`runtime_consumable=false`; it does not rerun or mutate the runtime service.
Matching uses `BASKETBALL_FACE_GALLERY_SIMILARITY_THRESHOLD` (default `0.45`)
and `BASKETBALL_FACE_GALLERY_MINIMUM_MARGIN` (default `0.08`). Registered identity
assignment also requires `BASKETBALL_FACE_ENROLLED_MINIMUM_QUALITY` (default
`0.65`); lower-quality track faces remain anonymous even when their centroid
cosine passes. The gallery and
query must use the same configured face model; the best same-team match must clear both
gates and the track samples must pass the existing face-quality gate. A shared
gallery person anchors a canonical ID, different gallery people form a hard
no-merge constraint, and unmatched tracks retain traditional ReID plus an
anonymous ID. Gallery enrollment must be benchmark-disjoint and cannot come
from the same acceptance game's reference highlights or statistics.

When enabled for long-video analysis, direct gallery matches are applied after
all segment features are collected and before cross-segment stitching. A direct
match receives the registered `global_player_id` and
`identity_method=face_gallery_direct_v1`. Same-segment duplicate claims,
low-quality faces, model mismatches, and threshold/margin failures remain
anonymous. Unmatched segment tracks cannot inherit a registered ID through body
appearance, action similarity, or tracker continuity; they retain the existing
anonymous stitching behavior.

The offline official-event VLM also applies a live-broadcast gate. Automatic
confirmation requires the current continuous live possession. A semantic result
marked as replay/highlight, halftime/studio, commercial, or game break is rejected
even when the action and enrolled face are visible; conflicting `live_game_action`
and replay flags fail closed as non-live. This gate affects the experimental
raw-only scripts and does not change the compatibility API response schema.

Face output is quality-gated per local track: at least two face samples must form a majority cluster with internal cosine similarity of at least `0.50`. Unstable detections from track-ID switches, back-facing heads, or background people are omitted instead of being averaged into identity evidence. The resulting quality is exposed as `player_identity_features[].face_embedding_quality`; quality scales still require backend-specific development calibration before a non-default backend can be promoted.

For an actual accuracy gate, use the offline `scripts.evaluate_face_gallery` command with a sealed
`agu.face-gallery-query.v1` artifact. The query artifact must be benchmark-disjoint, bind the exact
gallery hash and face model, and contain both labeled known-person queries and labeled unknown-person
queries. The evaluator reports known recall, known precision, false-accept rate, rejection rate, and
per-query correct/missed/wrong/false-accept decisions, plus per-gallery-person query coverage and
recall. It also reports aggregate `match_status_counts` so quality, threshold, model-mismatch, and
successful-match rejection causes can be separated without re-parsing every query row. This artifact
is intentionally not consumed by
the runtime API, so held-out labels cannot become runtime identity evidence. Its default gate requires
at least 20 known-person and 20 unknown-person queries; lower counts are suitable only for unit
fixtures or explicitly documented exploratory runs.
It also requires every gallery person to have at least two known queries by default; the
`--minimum-known-queries-per-person` option is available for explicitly documented fixtures.

Use `scripts.build_face_gallery_queries` to construct that artifact from a sealed
`agu.face-gallery-query-manifest.v1` crop manifest. The builder checks every crop SHA-256, reuses the
configured local face adapter, rejects any crop SHA-256 already present in the gallery
enrollment samples, and binds the output to both the source manifest and the exact gallery hash.
When both source hashes are available, it also rejects a query manifest that uses the same source
manifest as gallery enrollment; query source provenance must be independent.
Each manifest sample may also carry an integer or finite numeric `bbox` in
`[x1, y1, x2, y2]` coordinates; the builder clips and applies that box before face embedding while
retaining the full source-image SHA. This supports small faces in independently reviewed reference
images without rewriting the source files.
The gallery loader validates supplied enrollment sample SHA-256 values and rejects duplicate sample
hashes across people, so stale galleries with cross-identity enrollment reuse fail closed.
It is an offline preparation command and is not part of the runtime API. The input labels must still
come from an independently reviewed source; Wikimedia candidate manifests marked
`identity_verified=false` are not held-out ground truth.

`scripts.calibrate_face_gallery` may search similarity and margin grids on a labeled development
artifact whose `evaluation_split` is explicitly `development`; held-out or legacy artifacts are
rejected. Its output is explicitly `calibration_only=true` and
`runtime_promotion_allowed=false`; it must not be run on the final held-out artifact or applied to
runtime defaults automatically. The final held-out evaluation must freeze the selected development
parameters before labels are opened. The underlying calibration function also requires an explicit
`evaluation_split="development"` argument, so direct library callers cannot omit the split boundary.

Before production promotion, run
`scripts.audit_face_gallery_release_gate` with the multi-sample gallery, the
hash-bound display roster, the passing data-readiness report, and the accepted
held-out evaluation report. The command checks review-only state, source and
roster binding, complete quality coverage, rights/readiness binding, and the
20-known/20-unknown evaluation thresholds. It emits
`agu.face-gallery-release-gate.v1`; the receipt is audit-only and does not
mutate or enable a service. Until it reports `release_eligible=true`, the
runtime boundary remains review-only.

Face-data retention and operational log redaction use the separate
`agu.face-identity-retention-policy.v1` contract. It covers source media, crops,
galleries, review packs, results, and logs with bounded retention days, safe
relative deletion paths, deletion receipts, and forbidden raw face/name/path
fields. The repository template is `proposed` until an owner activates it;
policy validation does not delete files or certify consent.

`result.long_video.segments[]` contains segment-level summary and VLM audit status:

| Field | Type | Meaning |
| --- | --- | --- |
| `segment_id` | integer | Segment sequence index |
| `start_sec` / `end_sec` | number | Segment time range |
| `start_frame` / `end_frame` | integer | Segment frame range |
| `player_count` | integer | AGU tracked player count in the segment |
| `summary` | object | Segment-level action/source/review counts |
| `vlm_audit` | object or null | VLM estimate of visible player count and actions |
| `audit_status` | string | `pass`, warning, or failure status |
| `audit_notes` | array | Human-readable mismatch notes |

`result.long_video.players[]` contains segment-local player summaries:

| Field | Type | Meaning |
| --- | --- | --- |
| `player_id` | string | Segment-local player key, for example `segment_0:player_3` |
| `global_player_id` | string or null | Conservative cross-segment identity candidate |
| `identity_confidence` | number | Confidence for the global identity candidate |
| `identity_method` | string | Identity stitching method, currently `appearance_continuity_stitch_v2` |
| `identity_evidence` | array | Evidence used for the identity stitch |
| `segments_seen` | integer | Number of segments in which this local track appears |
| `clip_count` | integer | Owned clips counted for this player |
| `action_counts` | object | Final action histogram for this player |
| `needs_review_count` | integer | Player clips marked for review |
| `average_confidence` | number | Average final action confidence |
| `statistics` | object | Estimated points, assists, rebounds, blocks, and steals |

`statistics` includes `status`, `estimated_fields`, and `candidate_fields`.
The current `action_proxy_v1` implementation marks assists as an estimated
field. `shoot` clips are exposed as `shot_attempts` and
`point_candidate_count`; points remain candidate evidence until a made-shot,
free-throw, or scoreboard-linked scoring event is confirmed. Blocks, rebounds,
and steals remain candidate fields until event confirmation is available.
`statistics.event_candidate_counts` separately records event-owner candidates
such as `block_candidate`, `rebound_candidate`, and `steal_candidate`. These
counts are attribution evidence only, may overlap across local tracks, and do
not change the official statistic fields.

`statistics.event_candidate_details` records rank-1 owner attribution for each
candidate, including event type, segment, frame range, confidence, status,
owner score, and evidence. The default CLI `status` summary preserves this
field and falls back to projecting top-level `long_video.event_candidates[]`
for older result payloads; its view is capped at 12 candidates per player and 6
evidence items per candidate. This is local auditability evidence and does not
change the API's official statistics.

`result.long_video.scoreboard_summary` is populated when
`scoreboard_audit=true` (enabled by CLI `accurate` and `vlm-full` presets). It
contains sampled scoreboard checkpoints plus the latest readable final score:

| Field | Type | Meaning |
| --- | --- | --- |
| `enabled` | boolean | Whether scoreboard audit was requested |
| `status` | string | `ok`, `disabled`, `no_readable_scoreboard`, `inconsistent_scoreboard`, or VLM/error status |
| `final_left_score` / `final_right_score` | integer or null | Latest readable left/right score |
| `final_total_points` | integer or null | Sum of latest readable left/right score |
| `final_time_sec` | number or null | Timestamp of the checkpoint used as final score |
| `checkpoints[]` | array | Independent VLM reads from OpenCV-ranked burst frames and temporal LED fusion crops |

`result.long_video.identity_duplicate_candidates[]` contains conservative
post-stitch duplicate-ID review candidates. These candidates do not rewrite
statistics automatically; they expose evidence for VLM or human confirmation.

| Field | Type | Meaning |
| --- | --- | --- |
| `left_global_player_id` / `right_global_player_id` | string | Possible duplicate global IDs |
| `confidence` | number | Merge-review confidence from appearance, color, action, and temporal evidence |
| `status` | string | Candidate status, currently requires VLM or human confirmation |
| `recommended_action` | string | Suggested action, for example `review_merge` |
| `left_local_player_ids` / `right_local_player_ids` | array | Segment-local tracks behind each global ID |
| `evidence` | array | Positive duplicate evidence |
| `conflict_evidence` | array | Hard or soft conflict evidence |

`result.long_video.confirmed_identity_merges[]` echoes confirmed merge
instructions supplied in the request. `result.long_video.merged_players[]`
contains the aggregate player summaries produced from those confirmed merges.
This is a separate audit-safe view: original `players[]` and `records[]` remain
unchanged.

`result.long_video.identity_graph_summary` provides an overview of the review
graph: node count, duplicate candidate count, confirmed merge count, VLM merge
decision count, plus face-gallery enabled/model/hash/direct-match,
anchor-propagation, and rejection counts. `direct_face_gallery_match_count`
counts only high-quality gallery matches on the feature records;
`face_gallery_anchor_propagation_count` counts adjacent summaries labeled
`face_gallery_anchor_propagation_v1` and must not be interpreted as an
independent gallery match. It is informational and does not mutate player
summaries.

When `vlm_identity_merge_enabled=true`, AGU sends the top
`identity_duplicate_candidates[]` to the configured VLM using labeled LEFT/RIGHT
player crop contact sheets. Each VLM response is recorded in
`result.long_video.identity_merge_decisions[]`. Only available decisions with
`is_same_player=true` and confidence above `vlm_identity_merge_confidence` are
converted into additional `confirmed_identity_merges[]`.
If the provider response cannot be parsed as JSON, the decision is retained for
audit with `available=false`; it cannot be treated as a negative identity
decision or create a merge.

| Field | Type | Meaning |
| --- | --- | --- |
| `left_global_player_id` / `right_global_player_id` | string | Reviewed duplicate candidate pair |
| `is_same_player` | boolean | VLM same-player decision |
| `confidence` | number | VLM confidence for the decision |
| `canonical_global_player_id` | string or null | Canonical ID chosen by VLM, constrained to the reviewed pair |
| `merged_global_player_ids` | array | IDs to merge into the canonical ID |
| `reason` | string | VLM rationale |
| `evidence` | array | VLM visual evidence |
| `available` | boolean | Whether VLM returned a usable decision |

| Field | Type | Meaning |
| --- | --- | --- |
| `player_id` | string | Synthetic merged player key, for example `merged:player_004` |
| `global_player_id` | string | Canonical confirmed global player ID |
| `merged_from_global_player_ids` | array | Canonical plus merged global IDs included in the aggregate |
| `merge_confidence` | number | Confidence supplied by the confirmed merge source |
| `merge_evidence` | array | Confirmation and identity evidence retained for audit |
| `action_counts` | object | Aggregated final action histogram |
| `statistics` | object | Aggregated estimated points, assists, rebounds, blocks, and steals |

`statistics` is an action-proxy estimate, not official box-score truth. In the
current model, `shoot` actions are shot-attempt/point candidates rather than
made scores; assists are estimated from `pass` actions. Points, blocks,
rebounds, and steals require event confirmation and should be read from
`result.long_video.event_candidates` or `result.long_video.scoreboard_summary`
until ball/rim/possession/scoreboard confirmation is available.

`result.long_video.event_candidates[]` contains low/medium-confidence event
evidence:

| Field | Type | Meaning |
| --- | --- | --- |
| `event_type` | string | `block_candidate`, `rebound_candidate`, or `steal_candidate` |
| `player_id` | string or null | Candidate global player ID when available |
| `segment_id` | integer or null | Segment where the candidate was observed |
| `start_frame` / `end_frame` | integer | Candidate frame range |
| `confidence` | number | Candidate confidence, not official-stat certainty |
| `method` | string | Candidate generation method |
| `status` | string | Confirmation requirement |
| `evidence` | array | Human-readable evidence notes |
| `owner_candidates` | array | Ranked nearby player candidates for actor selection or review |

### Experimental official-stat contracts

`GameEventResponse`, `ReviewDecisionResponse`, `OfficialBoxScoreResponse`, and
`RawOnlyPredictionBundleResponse` are internal experimental contracts and are
not yet added to the public analysis response. They enforce append-only event
revisions, causal relations, accepted-status-only aggregation, score
reconciliation, and a sealed raw-video-only evaluation boundary. The feature is
off by default. Configuring a detector does not by itself make the output
official; ball/rim/court/identity evidence and reconciliation gates must pass.
Fine review decisions support `add` in addition to confirm/revise/reject when
raw evidence contains an extra event absent from the coarse candidates (for
example, a miss, offensive rebound and putback in one coarse window). Added
events are hash-bound to the source bundle, begin at immutable revision 1 and
must provide a complete valid `GameEventResponse` payload in `labels`.

Codex/human-reviewed bundles are annotation artifacts, not AGU predictions.
Autonomous acceptance requires provenance `producer=agu` and
`inference_mode=traditional_cv+vlm`, permits only `vision_confirmed` and
`edge_vlm_confirmed` automatic events, and rejects Codex/human/reference markers
mechanically. The official VLM is bounded to traditional tracking/team
candidates; incomplete labels remain `needs_review`.

Official autonomous configuration uses
`BASKETBALL_OFFICIAL_PLAYER_TRACKING_ENABLED`,
`BASKETBALL_OFFICIAL_PLAYER_TRACKER_CONFIG`, `BASKETBALL_OFFICIAL_VLM_ENABLED`,
`BASKETBALL_OFFICIAL_VLM_CONFIDENCE`, `BASKETBALL_OFFICIAL_VLM_FRAMES`, and
`BASKETBALL_OFFICIAL_VLM_IMAGE_WIDTH`, and
`BASKETBALL_OFFICIAL_VLM_CONTEXT_LENGTH`; use
`BASKETBALL_OFFICIAL_VLM_TIMEOUT` for dense official-event windows.
`BASKETBALL_OFFICIAL_VLM_CONTACT_SHEET` remains an opt-in experiment; the
default sends chronological frames separately.
`BASKETBALL_OFFICIAL_ACTION_OWNER_MODEL_PATH` optionally enables an experimental hash-sealed
traditional action-owner ranker in the two-pass path. Its scores prioritize
which AGU-generated track candidates are overlaid for the actor VLM; they do
not populate `primary_player_id` without VLM confirmation. Model provenance
includes the training-manifest hash, annotation producer, and benchmark-overlap
gate so Codex training annotation cannot be confused with runtime review.
The default is empty; leave-one-video-out training performance alone is not an
integration gate, and an independently sealed raw-video evaluation is required.

Optional raw-commentary evidence uses `BASKETBALL_OFFICIAL_AUDIO_ASR_ENABLED`,
`BASKETBALL_OFFICIAL_AUDIO_ASR_MODEL`, and `BASKETBALL_OFFICIAL_AUDIO_ASR_LANGUAGE`.
The CLI adapter accepts a hash-sealed `agu.audio-roster.v1` registration asset and
a raw-video/model/roster-bound transcript cache. Speech action and player-name
mentions remain `needs_review` evidence: they never populate `primary_player_id`
or enter official aggregation without independent face-roster, visual, and causal
confirmation. `mlx-whisper` is an optional local dependency rather than a base
service requirement. `scripts.build_audio_roster` deterministically converts a
registration manifest only when `benchmark_answers_included` is false.
`scripts.run_official_audio_evidence --candidate-action ACTION` is repeatable and
limits speech-only candidates that do not overlap a same-action visual candidate;
it does not suppress speech evidence attached to an existing candidate. Each
speech mention is assigned to only the best same-action overlap, ranked by
temporal overlap, midpoint distance, window length, confidence, and stable event
ID; this prevents one commentary phrase from attaching to every duplicate
candidate in a broad time window. Common live shot-result inflections are retained
as `speech_shot_outcome_candidate` evidence, but never change event `outcome`,
`status`, or `primary_player_id`. Supported actions include assist, block,
field-goal attempt, foul, free-throw attempt, rebound, steal, and turnover.
`scripts.seal_audio_action_review` can hash-bind a complete offline review for
development evaluation, but requires
`runtime_consumable=false` and `codex_runtime_answer_used=false`; such a review is
not accepted as an AGU runtime answer.

Autonomous fusion is fail-closed: a traditional made/missed trajectory cannot
be overwritten by the semantic reviewer, a confirmed make rejects a dependent
rebound, and a VLM three-point label is accepted only with explicit visible
line/feet/beyond-arc evidence. `scripts/build_official_event_candidates.py`
exposes `--shooter-lookback-sec` for temporal actor-candidate bounding.
For official per-player output, pass a sealed face-gallery identity graph and
`--require-face-gallery-identity`. The candidate builder then removes anonymous
player tracks before actor ranking. Jersey OCR and body ReID may propagate an
already enrolled canonical identity, but cannot promote an unregistered track
to an official player. Missing/empty gallery anchors fail closed. The two-pass
actor reviewer also requests a player/referee/non-player role label; a selected
referee is withheld from confirmation, but this VLM role check is only a
secondary precision guard and does not replace enrollment.

`block_candidate` is intentionally conservative: a single block-classified clip
is promoted only when its average confidence is high enough; otherwise AGU keeps
the action record but does not expose it as an event candidate. This avoids
turning isolated R(2+1)D block noise into a box-score event.

When segment VLM audit is available with confident action evidence, AGU also uses
it as negative evidence for `block_candidate`: if the audit does not include a
visible block, block candidates from that segment are suppressed. The underlying
clip-level `records[]` and `summary.action_counts` remain unchanged so reviewers
can still inspect model disagreements.

Each `owner_candidates[]` item contains:

| Field | Type | Meaning |
| --- | --- | --- |
| `global_player_id` | string | Candidate event-owner player ID |
| `local_player_ids` | array | Segment-local tracks supporting the candidate |
| `rank` | integer | Rank within the event candidate |
| `score` | number | Deterministic owner score from confidence, temporal proximity, action hints, identity confidence, and support |
| `clip_count` | integer | Nearby clips for the candidate |
| `action_match_count` | integer | Nearby clips whose action matches the event hint set |
| `avg_confidence` | number | Average final action confidence for relevant clips |
| `nearest_frame_gap` | integer | Nearest supporting clip distance from the event center |
| `evidence` | array | Human-readable owner-scoring evidence |

Known MVP boundary: `global_player_id` is a conservative candidate generated
from adjacent segment action, body appearance, torso/jersey luminance, optional
frontal-face evidence, and track continuity. OpenCV Haar face detection is a
local optional sidecar: profiles, occluded faces, and small crops fall back to
clothing/body evidence instead of fabricating face evidence. Duplicate identity
candidates remain review-only until jersey number, VLM, or human confirmation.

Scoreboard audit uses the optional `rapidocr_if_available` backend before VLM
fallback. Install `requirements-ocr.txt` for local offline OCR. Configure
`BASKETBALL_SCOREBOARD_OCR_BACKEND=off|rapidocr|rapidocr_if_available` and
`BASKETBALL_SCOREBOARD_OCR_CONFIDENCE`; OCR candidates still pass the same
burst, cross-anchor, monotonic-score, and clock consistency reconciliation.

## Error Behavior

- Invalid or missing `video_path`: `400`.
- Missing task: `404`.
- Background analysis failure: task status becomes `failed`, with `error` populated.

## Reproducibility Notes

- Task state is in memory and is lost when the process restarts.
- `video_path` must be visible to the AGU process/container.
- By default `video_path` must be under the AGU working directory. Set `BASKETBALL_ALLOWED_VIDEO_ROOTS` to a comma-separated list of additional trusted video directories.
- AGU writes JSON output to `BASKETBALL_OUTPUT_DIR`.
- Offline `scripts.probe_noapple_runner` uses `BASKETBALL_EVAL_PROBE_PODMAN_EXECUTABLE`,
  `BASKETBALL_EVAL_PROBE_IMAGE_ID` and optional `BASKETBALL_EVAL_PROBE_REPORT_PATH`.
  These disabled-by-default settings are not analysis request fields and do not
  authorize inference; the synthetic resource report is not an admission receipt.
- Offline `scripts.probe_noapple_isolation` additionally requires an explicit
  `BASKETBALL_EVAL_PROBE_MACHINE_NAME` and existing canonical absolute
  `BASKETBALL_EVAL_PROBE_SCRATCH_ROOT`. Both default to empty. It generates only
  synthetic VM/input canaries, never consumes truth or issues run authority.
  Unacknowledged creation and unverified cleanup require operator reconciliation;
  full isolation, crash recovery and independent personnel/data gates remain open.
- Offline `scripts.probe_noapple_network` additionally requires
  `BASKETBALL_EVAL_NETWORK_PROBE_ENABLED=true` (default false),
  `BASKETBALL_EVAL_NETWORK_CURL_IMAGE_ID` and `BASKETBALL_EVAL_NETWORK_SOCAT_IMAGE_ID`
  (default empty, preloaded immutable image IDs), plus the existing executable,
  machine and a required new absolute report path under a trusted canonical parent.
  It compares fixed synthetic loopback TCP4/TCP6 and VM-address TCP4/UDP4 endpoints;
  only trusted controls share networks, negative workers remain unchanged.
  Reports retain object inspections, fixed payloads, responses, states, logs and
  cleanup uncertainty, and cannot authorize production. No arbitrary endpoints,
  inference, automatic image pull, complete network proof or crash-durable ledger.
- AGU writes annotated video output to `BASKETBALL_VIDEO_OUTPUT_DIR` when `generate_video=true`.
