# FaceNet/VGGFace2 local screen (2026-08-23)

## Purpose

This is a local feasibility screen for improving AGU face identity recall. It
does not promote a backend, change the default SFace path, or establish the
80% basketball-video accuracy target.

## Implementation boundary

- `FaceNetPytorchIdentityAdapter` uses the existing local YuNet detector and a
  local `facenet-pytorch` InceptionResnet-V1 VGGFace2 state dict.
- The adapter is selected only with `BASKETBALL_FACE_IDENTITY_BACKEND=facenet_pytorch`.
  It requires explicit local detector/recognizer paths and does not download
  weights through AGU.
- `BASKETBALL_FACE_IDENTITY_DEVICE` and
  `BASKETBALL_FACE_IDENTITY_BATCH_SIZE` control local execution.
- The default remains `opencv_sface_if_available`; gallery and query artifacts
  must use the same backend/model ID and are still protected by the existing
  quality, threshold, margin, provenance, and collision gates.
- `scripts.build_face_enrollment_candidates` now has an explicit
  `--target-video-review-only` mode. It emits the same hash-bound anonymous
  clusters but marks them `source_role=target_video_review_only`,
  `benchmark_disjoint=false`, `runtime_consumable=false`, and
  `identity_verified=false`; the enrollment approval path rejects this mode.
  This prevents target-video self-enrollment from being presented as an
  independent accuracy or roster artifact.
- `scripts.select_face_enrollment_candidates` preserves this boundary when
  selecting an explicit target-video review subset; it does not convert the
  subset into a benchmark-disjoint enrollment manifest.
- `scripts/record_target_face_review.py` seals exhaustive anonymous group
  decisions. It permits a review-only `candidate_same_person` grouping, but
  rejects identity fields and always emits `identity_verified=false` and
  `runtime_consumable=false`.
- The optional package was installed into the canonical `.venv` only for the
  local screen and was not added to AGU base requirements. The current local
  torch/package metadata combination is not a release dependency contract.

## Evidence

| Check | Result |
| --- | --- |
| Real adapter load | Passed with local VGGFace2 state dict; 512-dimensional normalized embeddings |
| Small forward smoke | 6 face crops on CPU; `sample_count=6`, quality `0.7899` |
| Formal-sized cross-source screen | 28 known queries and 20 unknown queries |
| FaceNet adapter, quality gates disabled for diagnosis | Known recall `27/28 = 0.9643`; false-accept rate `0/20 = 0` |
| FaceNet adapter, current enrolled-quality gate `.65` | Known recall `17/28 = 0.6071`; false-accept rate `0/20 = 0` |
| Default SFace | Unchanged; still the production/default backend |

The quality-disabled row is diagnostic only. The gap between the two rows
shows that the shared quality scale is not calibrated for FaceNet. Lowering the
shared threshold based on this screen would be overfitting, so no threshold was
changed.

## Quality-threshold sensitivity recheck — 2026-08-23

The current 48-entry formal held-out diagnostic artifact was replayed in
memory with the already selected similarity/margin values (`0.70`/`0.24`)
while varying only `minimum_query_quality`. This does not rewrite or reseal
the artifact and is not a new promotion evaluation:

| Minimum query quality | Known recall | False-accept rate | Rejected for quality |
| ---: | ---: | ---: | ---: |
| `0.00`–`0.50` | `11/28 = 0.3929` | `0/20 = 0.0000` | `0` |
| `0.60` | `11/28 = 0.3929` | `0/20 = 0.0000` | `1` |
| `0.65` | `10/28 = 0.3571` | `0/20 = 0.0000` | `4` |

Removing the shared quality gate therefore recovers only one known query. The
dominant gap is cross-domain appearance/enrollment coverage, not the quality
threshold alone. The default SFace path and FaceNet calibration values remain
unchanged; new rights-cleared, hash-disjoint enrollment media and independently
sealed held-out labels are still required.

## Entry-quality sensitivity recheck — 2026-08-23

The same fixed FaceNet similarity/margin values (`0.70`/`0.24`) were replayed
with query quality disabled for diagnosis while varying only the gallery-entry
quality gate. The development split stayed stable at every tested value:
`20/20` known recall, `0/20` false accepts, and `8/8` gallery-person coverage
for entry quality `0.00`, `0.25`, `0.40`, `0.50`, `0.60`, and `0.65`.

The separately re-embedded formal held-out artifact behaved differently:

| Minimum entry quality | Known recall | False-accept rate | Gate result |
| ---: | ---: | ---: | --- |
| `0.00`–`0.50` | `18/28 = 0.6429` | `0/20 = 0.0000` | Rejected (< `0.80`) |
| `0.60`–`0.65` | `11/28 = 0.3929` | `0/20 = 0.0000` | Rejected (< `0.80`) |

This isolates a real cost from the `.65` entry gate, but relaxing that gate
still leaves the held-out result below the 80% target. The result is therefore
diagnostic evidence for collecting better, rights-cleared, hash-disjoint
enrollment data; it is not grounds for changing the production threshold or
promoting FaceNet.

## Backend-specific development calibration and held-out rerun

The new `scripts/build_face_gallery_development_split.py` utility creates a
deterministic, sample-hash-disjoint development role. It used the ATL–CHI
annotated source for enrollment and known queries, and ATL–CHI supplemental plus
LAL–BOS annotated sources for unknown queries. The split contains 8 gallery
people, 20 known queries, and 20 unknown queries. Two known IDs and five
unknown candidates were excluded after the FaceNet preflight could not produce
stable two-crop evidence; those exclusions are recorded in the generated source
metadata rather than silently treated as recognition successes.

Development calibration accepted `similarity_threshold=0.70` and
`minimum_margin=0.24` at the existing `.65` entry/query quality gates:

| Development metric | Result |
| --- | --- |
| Known recall | `20/20 = 1.00` |
| False-accept rate | `0/20 = 0.00` |
| Gallery-person coverage | `8/8` |
| Runtime promotion | `false` (`calibration_only`) |

The selected values were then applied unchanged to a separately re-embedded
48-entry formal held-out artifact. The gallery came from six Wikimedia-verified
identities and had zero crop-hash overlap with the formal query set. FaceNet
achieved only `10/28 = 0.3571` known recall and `0/20` false accepts; removing
the query-quality gate for diagnosis improved this only to `11/28 = 0.3929`.
The held-out gate is therefore rejected. This is strong evidence of a
FaceNet/VGGFace2 domain or enrollment gap, not a threshold-tuning opportunity.

An attempted rebind using the older enrollment gallery was rejected because it
shared 121 query crop hashes; the collision guard worked as designed and that
gallery was not used for the held-out result. The reusable manifest rebinder is
`scripts/rebind_face_gallery_query_manifest.py`; it preserves crop hashes and
revalidates gallery/query disjointness before model inference.

The reusable `scripts/audit_face_gallery_source_overlap.py` audit explains why
the held-out result cannot currently be improved by simply adding the existing
CHI–UTA crops: after excluding the 161 formal
query hashes, the merged same-identity enrollment sources retain `0/22` for
player `23`, `0/7` for `70`, `2/27` for `893`, `0/19` for `937`, `3/31` for
`204`, and `2/22` for `304`. The non-overlapping Wikimedia gallery therefore
has only 2–3 samples per person. A real improvement requires newly reviewed,
hash-disjoint enrollment images or target-video frames, followed by another
held-out run; reusing the overlapping crop pool would invalidate the gate. Its
regression tests cover duplicate-content rejection and per-person overlap
counts, so future enrollment drops can be checked before model inference.

A repository-wide scan of all annotated face manifests under
`analysis_outputs/public_research` found no additional manifest containing any
of the six formal CHI–UTA identity IDs. ATL–CHI, LAL–BOS, HOU–ORL, and the
other local candidate families therefore cannot supply a hidden independent
gallery for this held-out benchmark.

## Distributed target-video feature coverage (2026-08-23)

Using the supplied 805-second MOV, AGU was run with the explicit
`BASKETBALL_ALLOWED_VIDEO_ROOTS=/Users/ppt/Movies` policy,
`facenet_pytorch`, CPU, VLM off, `tracking_fps=6`, `vid_stride=4`, and at most
180 processed frames per request. Four separated windows completed without
errors:

| Window | Task | Records | Features | Non-empty FaceNet | Samples | Quality |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0–180s | `91c31cf8e9fb4acf9ce0767fe1f3ea3f` | 122 | 12 | 9 | 2–9 | 0.531–0.820 |
| 240–420s | `d12c69ab2134426788707a09af483694` | 139 | 12 | 12 | 2–17 | 0.540–0.806 |
| 480–600s | `612f73e1da3348e4a0cba715ab01ee85` | 105 | 12 | 8 | 2–6 | 0.549–0.903 |
| 685–805s | `d0e1cf39c02d40708ccfdaa6abd4fd45` | 159 | 12 | 9 | 3–15 | 0.633–0.852 |

Across these windows, 38/48 (`79.2%`) identity features had a non-empty FaceNet
embedding. The windows are intentionally sparse and leave gaps; this is
feature-coverage evidence only. There is no gallery/name assignment, no
identity ground truth, and no 80% accuracy claim.

## Dense anonymous candidate recall screen (2026-08-23)

The same MOV was scanned with the target-video review mode at a 1-second
interval, 24px minimum face size, YuNet threshold `0.60`, complete-link SFace
cosine threshold `0.55`, and minimum two observations per cluster. The run
detected `1277` raw face observations; `1032` observations survived the
minimum-two-frame cluster retention, producing `322` anonymous clusters. The
cluster observation median was `2` (maximum `23`), so the large cluster count
is a recall-oriented candidate pool, not a player count or accuracy result.

The top 12 clusters by observation count were packaged into a separate
hash-bound review subset. Its source manifest SHA is
`9a97b0b6f3a0d08629c700b73b4160de476427ddcf8582a12e3e5e8962597415`, and the
subset SHA is `86927f98efce5f6a097e66a02e3b03710e6b88b5fbc1e769a055994a11da178e`.
Both remain `target_video_review_only`, `benchmark_disjoint=false`,
`runtime_consumable=false`, and `identity_verified=false`. The first three
review sheets are visually consistent within each cluster, but no person
identity is inferred. This screen increases candidate recall only; it does
not create a gallery, roster, or 80% accuracy evidence. Cross-cluster visual
comparison also shows that some high-support clusters may be the same person
under different views, so the cluster count is not a player count and no
automatic cross-cluster merge is promoted. An actual approval call against the
top-12 artifact failed closed with `enrollment candidates must be
benchmark-disjoint`.

The top-12 review-only artifact was then given a preliminary anonymous review:
clusters `0001` and `0004` were recorded as a `candidate_same_person` group
based on visual consistency, while the other ten clusters remain
`unresolved`. The sealed review artifact has 11 anonymous groups, no rejected
clusters, no identity fields, and manifest SHA
`f69a6b56ec2d16e782a4dd8be246d52fa8f30401bc3070ef4580a8d1eaf28de7`. This is
an auditable review hypothesis, not a verified player identity or an input to
the runtime gallery.

## Anonymous cross-cluster pair review (2026-08-23)

To make the observed same-person fragmentation reproducible, the new offline
`scripts/build_target_face_cross_cluster_review.py` command re-embeds only the
hash-checked crops already present in a target-video candidate manifest. It
emits `agu.target-face-cross-cluster-pairs.v1`, ranks high-similarity pairs
with deterministic per-cluster top-k truncation, and retains each pair's two
anonymous review-sheet paths. The validator requires
`source_role=target_video_review_only`, rejects identity fields, verifies the
candidate manifest hash, and always emits
`benchmark_disjoint=false`, `runtime_consumable=false`, and
`identity_verified=false`. It cannot merge clusters, create a gallery, or
assign a player name.

Against the dense 322-cluster manifest, the command embedded 206 clusters and
reported 116 unembedded clusters; with minimum similarity `0.55` and
`top_k_per_cluster=10`, it emitted 996 review pairs. The highest pair had
SFace cosine `0.917167` (`face-cluster-0014` ↔ `face-cluster-0028`); visual
inspection shows consistent appearance across the two anonymous sheets. The
sealed output SHA is
`3f70b56cc4e7aa571ae0bbcecb6970455a0659748f0853c8091695f962e97078`.
These counts are review-candidate evidence only, not a player count,
identity-accuracy result, or roster input.

The highest-similarity pair was isolated into a two-cluster subset for manual
review. The subset SHA is
`16c746988fd946717b0e964942cac5ec3d57314c92f5ba8ff7fda252bf1f0c00`; the
sealed anonymous review grouped `face-cluster-0014` and
`face-cluster-0028` as `candidate_same_person` with output SHA
`6252cd56ccfca87519bd24831528e8e47209a60a477398bb23ba7cede806ef02`.
The review artifact remains non-disjoint, non-runtime, and
identity-unverified; a direct enrollment approval attempt failed closed with
`enrollment candidates must be benchmark-disjoint`.

An expanded bounded review then combined the overlapping hypotheses into one
seven-cluster subset. It sealed three anonymous groups:
`0014/0028/0034`, `0002/0008`, and `0032/0040`. The subset SHA is
`99889fe92f99bf26a162bfddf6339009560e05aea84efec80c940a04d507a640`, and the
review SHA is
`a0a8ba56d974c4631d10becdb6b693c01128e5c41ff0349019d829f25d9586bf`.
This remains a visual same-person hypothesis only; no cluster is a named
player or runtime gallery entry.

## Enrollment/held-out data readiness audit

The new offline `scripts/audit_face_identity_data_readiness.py` command is the
next preflight for replacing the currently inadequate Wikimedia/CHI–UTA
material. It accepts only a benchmark-disjoint `agu.annotated-face-list.v1`
for enrollment and a hash-sealed `evaluation_split=heldout` query manifest;
the anonymous `target_video_review_only` candidate schema is rejected. It
checks that the explicit enrollment and held-out source-manifest hashes differ,
all sample SHA-256 values are valid and disjoint, the held-out labels name only
enrolled people, the default 20 known/20 unknown counts are met, and every
enrolled person has at least two known queries.

The command also requires a separately maintained,
`agu.face-identity-rights-ledger.v1` with `rights_cleared=true`, a non-empty
rights basis, independently reviewed identity labels, and
`labels_sealed_before_inference=true` for the held-out record. This ledger is
an auditable attestation input, not an independent legal determination by AGU.
The result is always `evidence_class=data_readiness_only` and
`runtime_promotion_allowed=false`; a passing result authorizes only the next
formal gallery/query build and held-out evaluation step.

The held-out evaluator now requires this report via `--readiness-report`. The
query artifact preserves and validates its held-out source-manifest SHA; the
evaluator binds that SHA to the readiness report, binds the enrollment source
SHA to the gallery, rechecks the query-count/per-person coverage thresholds,
and rejects a missing or tampered report before identity scoring. Development
calibration remains separate and does not require this report.

## Reproducible evaluator and readiness-gate recheck — 2026-08-23

The canonical evaluator was rerun against the sealed development artifacts
with similarity/margin `0.70/0.24`. It returned `accepted=true`, `20/20`
known recall, `0/20` false accepts, `8/8` covered gallery people, and
`runtime_promotion_allowed` was not created because this is a development
split. This reproduces calibration evidence only.

The same local gate was exercised against the existing CHI–UTA/formal inputs:
the readiness CLI returned `ready=false`,
`evidence_class=data_readiness_only`, and
`runtime_promotion_allowed=false` because no rights ledger exists. A held-out
evaluator invocation without `--readiness-report` failed closed with
`held-out face evaluation requires a readiness report`, before scoring. This
confirms that the local path cannot turn the existing artifacts into a formal
80% or production claim.

## License and release boundary

The upstream Python repository is available at
[timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch), but the
package license does not by itself clear the pretrained weights or their
training-data terms. AGU does not commit, redistribute, or enable those weights
by default. A future promotion requires a separate package/weight license
review, reproducible dependency compatibility, development-only quality
calibration, and a fresh held-out cross-source benchmark.

## Verification

- Focused face/gallery/readiness tests: `39 passed` for the latest binding
  increment.
- Full AGU suite: `2237 passed, 5 skipped, 15 warnings`.
- Harness focused gate: passed.
- FastAPI hook: `/health` and `/ready` returned 200; lightweight analysis task
  reached `completed`, `progress=100`, `error=null`.
- Optional-backend service smoke: AGU started with
  `face_identity=facenet_pytorch`; the repository example task completed with
  `76` records and `error=null`. The clip yielded no usable face feature, so
  this proves backend loading/configuration only, not recognition accuracy.
- User-video bounded smoke: with an explicit `BASKETBALL_ALLOWED_VIDEO_ROOTS`
  entry, the supplied MOV completed a `max_frames=180`, `tracking_fps=6`,
  `vid_stride=4` task in `25.03s`. It produced `174` records and `12` identity
  features; `7` had non-empty FaceNet embeddings, with quality values from
  `0.5347` to `0.8767` and sample counts from `1` to `5`. The model ID was
  `facenet_pytorch_inception_resnet_v1_vggface2_v1`. This is a bounded first
  window, with no gallery/name assignment and no accuracy claim.
- The user-video path was allowed only through the explicit configured-root
  policy; the API path-access boundary was not bypassed.
- Development split and rebinding utility tests: `3 passed`; Ruff and Python
  compilation passed for both new scripts.
- Enrollment/held-out data-readiness audit tests: `8 passed`; the CLI test
  verified that declared sample SHA-256 values are checked against the actual
  temporary files. No real rights-cleared data was created by this audit.
- Held-out evaluator binding tests verify required readiness reports and source
  hash matching; the development calibration path remains independent.
- P2 remains `blocked_external_authorization`; this work supplies no Apple
  entitlement, user approval, or kernel read-isolation attestation.

## Optional-backend input hardening — 2026-08-23

The FaceNet/VGGFace2 adapter now validates the aligned crop returned by the
local YuNet path before resizing and converting it. Empty, malformed, or
OpenCV-rejected crops are skipped fail-closed, so one bad detection cannot
abort the surrounding analysis task. This is an input-resilience change only;
it does not alter thresholds, gallery enrollment, identity labels, or runtime
promotion.

- Face identity regression: `11 passed` (including two invalid-crop cases).
- Hybrid analysis regression: `104 passed`, one existing Starlette/httpx
  deprecation warning.
- Full repository suite: `2256 passed, 5 skipped, 15 warnings`.
- Ruff, Python compilation, Harness, and local FastAPI curl hook passed;
  `/health` and `/ready` returned 200 and a VLM-off task reached
  `completed/progress=100/error=null`.
