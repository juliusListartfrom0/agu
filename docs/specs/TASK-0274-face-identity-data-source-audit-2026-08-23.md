# TASK-0274 face-identity data source audit — 2026-08-23

## Decision

No newly found public candidate is promoted to AGU's formal face-identity
enrollment or held-out benchmark. The current repository gate requires more
than a permissive dataset license: it requires source-specific permission for
identity/biometric use, independently verified identity labels, a sealed
held-out split, and file-level provenance. None of the candidates below
currently supplies all of those inputs in a form that can be bound to
`agu.face-identity-rights-ledger.v1`.

No payload was downloaded or added to runtime/training data in this audit.

## Candidate matrix

| Candidate | What it provides | License / identity boundary | AGU decision |
| --- | --- | --- | --- |
| [MuPNIT / GIF paper](https://openaccess.thecvf.com/content/WACV2026/papers/Wojtulewicz_Advancing_Player_Identification_and_Tracking_with_Global_ID_Fusion_GIF_WACV_2026_paper.pdf) and [official repository](https://github.com/Wojak27/GIF) | Broadcast multi-perspective tracking and a 211-player ReID companion described in the WACV 2026 paper | The repository exposes a Baidu data link/password and author contacts, but has no data-license section or file-level rights receipt. The paper describes mixed in-game footage and public-web gallery images, which do not by themselves establish identity/biometric permission | Metadata-only candidate; request an upstream data card, exact file inventory, identity-use terms, and independent label provenance before any acquisition |
| [TrackID3x3](https://github.com/open-starlab/TrackID3x3) | 3x3 fixed-camera video, player boxes, tracks, pose, jersey/attribute-based identification | Upstream states CC BY 4.0 for the dataset; the bundled jersey-number pipeline is CC BY-NC 3.0. It is not a face-identity roster and is not a 5x5 broadcast benchmark | Auxiliary tracking/pose/jersey research only; never formal face enrollment or held-out truth |
| [E-BARD JNR](https://huggingface.co/datasets/GabrieleGiudici/E-BARD-JerseyNumberRecognition) | 3,633 16-frame player stubs and 57 visible jersey-number classes | Dataset card states CC BY 4.0, but the labels are jersey-number classes, not independently verified person identities or face-use permissions | Auxiliary jersey/OCR training or diagnostics only |
| [DeepSport](https://ispgroup.gitlab.io/code/deepsport/) | Basketball images with ball/player keypoints and masks | Official page states CC BY-NC-SA and describes non-commercial research use; no player identity labels or face-use ledger | Auxiliary detection/pose only; not formal identity data |
| [NBA-Identity](https://arxiv.org/abs/2507.20163) | Identity-aware basketball video captioning benchmark described as 9,726 clips | The paper is relevant technically, but the repository/source audit found no declared license and no reproducible rights/identity ledger | Rejected pending explicit upstream terms and file-level provenance |
| [FACET](https://ai.meta.com/datasets/facet/) | Privacy-protecting person-attribute benchmark containing a basketball-player class | It labels a person class/attributes, not named basketball-player identities; its data license does not turn it into a player face roster | Generic fairness/attribute evaluation only; not enrollment or held-out identity truth |

The MuPNIT classification above is deliberately conservative: it is an
inference from the published benchmark description and repository access
instructions, not a legal conclusion. The source must be rechecked against an
upstream data card or signed permission record before use. Merely possessing
the public access password or downloading the archive would not satisfy AGU's
rights-ledger gate.

## Required external handoff

The next data provider must deliver all of the following before AGU can run a
formal gallery build:

1. A benchmark-disjoint `agu.annotated-face-list.v1` enrollment manifest with
   at least two samples per person and independently verified `person_id`
   labels.
2. A separately sourced, hash-sealed
   `agu.face-gallery-query-manifest.v1` with `evaluation_split=heldout`, at
   least 20 known and 20 unknown queries, and at least two known queries per
   enrolled person.
3. An independently maintained
   `agu.face-identity-rights-ledger.v1` containing enrollment and held-out
   records, `rights_cleared=true`, a non-empty rights basis,
   `identity_labels_verified=true`, `label_provenance=independent_reviewer`,
   and `labels_sealed_before_inference=true` for held-out labels.
4. Actual file SHA-256 values and distinct enrollment/held-out source-manifest
   SHA-256 values, with zero sample-hash overlap.

Run the repository preflight before producing a gallery:

```bash
./.venv/bin/python -m scripts.audit_face_identity_data_readiness \
  --enrollment-manifest /absolute/path/to/enrollment.json \
  --heldout-query-manifest /absolute/path/to/heldout_queries.json \
  --rights-ledger /absolute/path/to/rights_ledger.json \
  --enrollment-source-manifest-sha256 <sha256> \
  --output analysis_outputs/game/face_identity_data_readiness.json
```

The resulting report is only `data_readiness_only` and
`runtime_promotion_allowed=false`. Passing it authorizes the next offline
gallery/evaluation step; it does not establish legal rights independently,
identify players in the supplied target video, or change P2/P5 status.

## Evidence and verification

- Repository implementation: commit `a174a0e`.
- The held-out evaluator requires and source-binds the readiness report;
  development calibration remains separate.
- No data payload was downloaded for this audit.
- This document is a candidate-source decision record, not a claim that any
  candidate is legally cleared for AGU's intended deployment.
