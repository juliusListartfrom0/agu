# Face-gallery long-video integration (2026-08-22)

## Scope

The normal segmented long-video path now consumes the existing sealed
`agu.face-gallery.v1` artifact when `BASKETBALL_FACE_GALLERY_PATH` is configured.
The implementation remains local-only and does not require Apple Developer
Program membership, Endpoint Security, or a system extension.

## Decisions

- YuNet/SFace remains the local face detector/embedding baseline.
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
match count, and rejected-match count. Directly matched summaries use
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

The real-video accuracy gate remains open: the enrollment gallery must be
authorization-safe, benchmark-disjoint, roster-complete, and evaluated against
held-out labels. The existing local gallery is not promoted to a production
roster by this change.
