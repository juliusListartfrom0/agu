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

## License and release boundary

The upstream Python repository is available at
[timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch), but the
package license does not by itself clear the pretrained weights or their
training-data terms. AGU does not commit, redistribute, or enable those weights
by default. A future promotion requires a separate package/weight license
review, reproducible dependency compatibility, development-only quality
calibration, and a fresh held-out cross-source benchmark.

## Verification

- Focused face/gallery/hybrid tests: `127 passed`.
- Full AGU suite: `2215 passed, 5 skipped, 15 warnings`.
- Harness focused gate: passed.
- FastAPI hook: `/health` and `/ready` returned 200; lightweight analysis task
  reached `completed`, `progress=100`, `error=null`.
- Optional-backend service smoke: AGU started with
  `face_identity=facenet_pytorch`; the repository example task completed with
  `76` records and `error=null`. The clip yielded no usable face feature, so
  this proves backend loading/configuration only, not recognition accuracy.
- The separately supplied user-media path was rejected by the existing API
  path-access policy; that boundary was not bypassed during verification.
- P2 remains `blocked_external_authorization`; this work supplies no Apple
  entitlement, user approval, or kernel read-isolation attestation.
