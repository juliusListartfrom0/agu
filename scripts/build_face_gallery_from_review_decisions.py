#!/usr/bin/env python3
"""Build a hash-bound, review-only gallery from exhaustive human decisions.

This command materializes only observations explicitly confirmed by a human
reviewer.  The resulting gallery is deliberately target-video-derived,
``review_only=true``, and ``runtime_consumable=false``.  It is diagnostic
evidence for a later second pass, not a production enrollment or evaluation
asset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_gallery import (  # noqa: E402
    FaceGallery,
    load_face_gallery,
    seal_face_gallery_payload,
)
from app.analysis.face_identity import (  # noqa: E402
    FaceIdentityAdapter,
    OpenCvSFaceIdentityAdapter,
    build_face_identity_adapter,
)
from app.analysis.face_roster import FaceDisplayRoster, load_face_display_roster  # noqa: E402
from scripts.build_face_gallery_review_pack import (  # noqa: E402
    _crop_box,
    _resolve_global_frame,
)

REVIEW_SCHEMA = "agu.face-gallery-candidate-review.v1"
DECISION_SCHEMA = "agu.face-gallery-candidate-decisions.v1"
MINIMUM_REVIEW_SAMPLES = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-gallery", type=Path, required=True)
    parser.add_argument("--candidate-review", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path, required=True)
    parser.add_argument("--recognizer-model", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.60)
    parser.add_argument("--face-backend", default="opencv_sface")
    parser.add_argument("--face-device", default="cpu")
    parser.add_argument("--face-batch-size", type=int, default=8)
    parser.add_argument("--crop-margin", type=float, default=0.12)
    parser.add_argument(
        "--minimum-review-samples",
        type=int,
        default=MINIMUM_REVIEW_SAMPLES,
        help="Minimum reliable target-video samples required for an output entry.",
    )
    return parser.parse_args()


def build_review_gallery(
    base_gallery: FaceGallery,
    candidate_review: Mapping[str, Any],
    decisions: Mapping[str, Any],
    roster: FaceDisplayRoster,
    *,
    video_path: str | Path,
    adapter: FaceIdentityAdapter,
    crop_margin: float = 0.12,
    minimum_review_samples: int = MINIMUM_REVIEW_SAMPLES,
) -> dict[str, Any]:
    """Build a target-video review gallery after validating every boundary."""

    review_sha = _validated_review_sha(candidate_review)
    _validate_candidate_review(candidate_review, review_sha, base_gallery)
    _validate_decisions(candidate_review, decisions, review_sha, roster, base_gallery)
    if not 0.0 <= crop_margin <= 1.0:
        raise ValueError("crop margin must be between 0 and 1")
    if minimum_review_samples < 2:
        raise ValueError("minimum review samples must be at least 2")
    if adapter.model_id != base_gallery.model_id:
        raise ValueError("review adapter model does not match base gallery")

    video = Path(video_path).expanduser()
    declared_video = Path(str(candidate_review.get("video") or "")).expanduser()
    if not video.is_file() or video.is_symlink():
        raise ValueError(f"review video must be a regular file: {video}")
    if not declared_video.is_file() or declared_video.is_symlink():
        raise ValueError(f"candidate review video must be a regular file: {declared_video}")
    if video.resolve() != declared_video.resolve():
        raise ValueError("candidate review and --video paths do not match")

    decision_by_key = _decision_by_key(decisions)
    observations_by_person: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for raw_observation in candidate_review.get("observations") or []:
        observation = dict(raw_observation)
        key = _observation_key(observation)
        decision = decision_by_key[key]
        if decision.get("decision") == "confirmed":
            observations_by_person[str(decision["person_id"])].append(observation)
    if not observations_by_person:
        raise ValueError("no confirmed observations are available for review-gallery construction")

    fps = _video_fps(video)
    crops_by_person: dict[str, list[Any]] = defaultdict(list)
    samples_by_person: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_sample_hashes: dict[str, str] = {}
    extraction_counts: dict[str, int] = defaultdict(int)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"unable to open review video: {video}")
        for person_id, observations in sorted(observations_by_person.items()):
            for observation in observations:
                segment_start_frame = _integer_or_default(observation.get("start_frame"), 0)
                for raw_box in observation.get("sampled_boxes") or []:
                    if not isinstance(raw_box, Mapping):
                        continue
                    box = dict(raw_box)
                    global_frame = _resolve_global_frame(
                        box,
                        start_frame=segment_start_frame,
                        fps=fps,
                    )
                    cap.set(cv2.CAP_PROP_POS_FRAMES, global_frame)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise ValueError(
                            f"unable to read confirmed review frame {global_frame} "
                            f"for {_observation_key(observation)}"
                        )
                    crop, clipped_box = _crop_box(frame, box, crop_margin)
                    if crop is None or crop.size == 0:
                        raise ValueError(
                            f"confirmed review crop is empty for {_observation_key(observation)}"
                        )
                    sample_sha256 = _encoded_image_sha256(crop)
                    previous_person = seen_sample_hashes.get(sample_sha256)
                    if previous_person is not None:
                        if previous_person != person_id:
                            raise ValueError(
                                "the same confirmed crop was assigned to multiple people: "
                                f"{sample_sha256}"
                            )
                        continue
                    seen_sample_hashes[sample_sha256] = person_id
                    crops_by_person[person_id].append(crop)
                    extraction_counts[person_id] += 1
                    samples_by_person[person_id].append(
                        {
                            "sample_sha256": sample_sha256,
                            "observation_key": _observation_key(observation),
                            "segment_id": observation.get("segment_id"),
                            "local_player_id": observation.get("local_player_id"),
                            "global_frame": global_frame,
                            "time_sec": global_frame / fps,
                            "bbox": list(clipped_box),
                        }
                    )
    finally:
        cap.release()

    base_entries = {entry.person_id: entry for entry in base_gallery.entries}
    output_entries: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for person_id in sorted(crops_by_person):
        result = adapter.embed_player_crops(crops_by_person[person_id])
        if result is None:
            skipped.append(
                {
                    "person_id": person_id,
                    "reason": "no_reliable_face_embedding",
                    "input_sample_count": len(crops_by_person[person_id]),
                }
            )
            continue
        if result.model_id != base_gallery.model_id:
            raise ValueError(f"review embedding model mismatch for {person_id}")
        if result.sample_count < minimum_review_samples:
            skipped.append(
                {
                    "person_id": person_id,
                    "reason": "insufficient_reliable_review_samples",
                    "input_sample_count": len(crops_by_person[person_id]),
                    "reliable_sample_count": result.sample_count,
                }
            )
            continue
        base_entry = base_entries[person_id]
        prototype_qualities = result.prototype_qualities or (result.quality,)
        prototype_sample_counts = result.prototype_sample_counts or (result.sample_count,)
        prototype_embeddings = result.prototype_embeddings or (result.embedding,)
        output_entries.append(
            {
                "person_id": person_id,
                "team_id": base_entry.team_id,
                "jersey_number": base_entry.jersey_number,
                "embedding": [float(value) for value in result.embedding.tolist()],
                "sample_count": int(result.sample_count),
                "quality": max(float(value) for value in prototype_qualities),
                "sample_sha256": [
                    str(item["sample_sha256"]) for item in samples_by_person[person_id]
                ],
                "prototypes": [
                    [float(value) for value in prototype.tolist()]
                    for prototype in prototype_embeddings
                ],
                "prototype_qualities": [float(value) for value in prototype_qualities],
                "prototype_sample_counts": [int(value) for value in prototype_sample_counts],
            }
        )

    if not output_entries:
        raise ValueError(
            "no confirmed person has enough reliable review samples; "
            f"skipped={json.dumps(skipped, ensure_ascii=False)}"
        )

    payload = seal_face_gallery_payload(
        {
            "model_id": base_gallery.model_id,
            "source_manifest_sha256": base_gallery.source_manifest_sha256,
            "benchmark_disjoint": False,
            "source_role": "target_video_review_only",
            "runtime_consumable": False,
            "review_only": True,
            "enrollment_mode": "multi_sample",
            "entries": output_entries,
            "base_gallery_sha256": base_gallery.gallery_sha256,
            "candidate_review_sha256": review_sha,
            "decision_manifest_sha256": decisions["decision_manifest_sha256"],
            "reviewer": decisions["reviewer"],
            "review_video_sha256": _sha256_file(video),
            "review_video_basename": video.name,
            "confirmed_observation_count": int(decisions["confirmed_observation_count"]),
            "enrollment_skipped_persons": skipped,
            "target_video_review_samples": [
                {"person_id": person_id, "samples": samples_by_person[person_id]}
                for person_id in sorted(samples_by_person)
            ],
            "notes": [
                "Target-video samples were included only after exhaustive human decisions.",
                "This gallery is review-only and runtime_consumable=false; it is not formal enrollment.",
                "The target video must not be used as held-out evaluation evidence for this gallery.",
                "Build a benchmark-disjoint multi-view gallery before any production promotion.",
            ],
        }
    )
    return payload


def _validate_candidate_review(
    payload: Mapping[str, Any],
    review_sha: str,
    base_gallery: FaceGallery,
) -> None:
    if payload.get("review_only") is not True or payload.get("runtime_consumable") is not False:
        raise ValueError("candidate review must be review-only and non-runtime")
    if payload.get("identity_verified") is not False:
        raise ValueError("candidate review must remain identity-unverified")
    if str(payload.get("gallery_sha256") or "") != base_gallery.gallery_sha256:
        raise ValueError("candidate review and base gallery hashes do not match")
    if str(payload.get("gallery_model_id") or "") != base_gallery.model_id:
        raise ValueError("candidate review and base gallery models do not match")
    if payload.get("review_sha256") != review_sha:
        raise ValueError("candidate review hash mismatch")
    if not payload.get("observations"):
        raise ValueError("candidate review has no observations")


def _validate_decisions(
    candidate_review: Mapping[str, Any],
    decisions: Mapping[str, Any],
    review_sha: str,
    roster: FaceDisplayRoster,
    base_gallery: FaceGallery,
) -> None:
    if decisions.get("schema_version") != DECISION_SCHEMA:
        raise ValueError("unsupported face-gallery candidate decision schema")
    claimed_manifest = str(decisions.get("decision_manifest_sha256") or "").strip().lower()
    expected_manifest = _canonical_sha256({**dict(decisions), "decision_manifest_sha256": ""})
    if not claimed_manifest or claimed_manifest != expected_manifest:
        raise ValueError("candidate decision manifest hash mismatch")
    if decisions.get("candidate_review_sha256") != review_sha:
        raise ValueError("candidate decisions do not match candidate review")
    if decisions.get("source_role") != "target_video_review_only":
        raise ValueError("candidate decisions must be target-video review-only")
    if decisions.get("benchmark_disjoint") is not False:
        raise ValueError("target-video candidate decisions cannot be benchmark-disjoint")
    if decisions.get("runtime_consumable") is not False:
        raise ValueError("candidate decisions must not be runtime-consumable")
    if decisions.get("identity_verified") is not False:
        raise ValueError("candidate decisions must remain identity-unverified")
    if not str(decisions.get("reviewer") or "").strip():
        raise ValueError("candidate decision reviewer is required")

    expected_keys = {_observation_key(raw) for raw in candidate_review.get("observations") or []}
    actual_keys: set[str] = set()
    base_ids = {entry.person_id for entry in base_gallery.entries}
    for raw in decisions.get("observations") or []:
        if not isinstance(raw, Mapping):
            raise ValueError("candidate decision observations must be objects")
        key = _observation_key(raw)
        if key in actual_keys or key not in expected_keys:
            raise ValueError(f"unknown or duplicate candidate decision: {key}")
        decision = str(raw.get("decision") or "").strip().lower()
        person_id = str(raw.get("person_id") or "").strip() or None
        if decision == "confirmed":
            if person_id is None or roster.get(person_id) is None or person_id not in base_ids:
                raise ValueError(f"confirmed candidate is not a base-gallery roster person: {key}")
        elif person_id is not None:
            raise ValueError(f"non-confirmed candidate cannot contain person_id: {key}")
        if decision not in {"confirmed", "rejected", "unresolved"}:
            raise ValueError(f"unsupported candidate decision: {decision}")
        actual_keys.add(key)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        raise ValueError(f"candidate decisions are not exhaustive: {missing}")


def _decision_by_key(decisions: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {_observation_key(raw): raw for raw in decisions.get("observations") or []}


def _observation_key(raw: Mapping[str, Any]) -> str:
    local_player_id = str(raw.get("local_player_id") or "").strip()
    segment_id = str(raw.get("segment_id") if raw.get("segment_id") is not None else "")
    if not local_player_id:
        raise ValueError("candidate observation local_player_id is required")
    return f"{segment_id}/{local_player_id}"


def _validated_review_sha(payload: Mapping[str, Any]) -> str:
    if payload.get("schema_version") != REVIEW_SCHEMA:
        raise ValueError("unsupported candidate review schema")
    claimed = str(payload.get("review_sha256") or "").strip().lower()
    expected = _canonical_sha256({**dict(payload), "review_sha256": ""})
    if not claimed or claimed != expected:
        raise ValueError("candidate review hash mismatch")
    return claimed


def _video_fps(video: Path) -> float:
    cap = cv2.VideoCapture(str(video))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()
    return fps if math.isfinite(fps) and fps > 0.0 else 30.0


def _encoded_image_sha256(image: Any) -> str:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("unable to encode review crop")
    return hashlib.sha256(encoded.tobytes()).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _integer_or_default(value: object, default: int) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _build_adapter(args: argparse.Namespace) -> FaceIdentityAdapter:
    if args.face_backend == "opencv_sface":
        return OpenCvSFaceIdentityAdapter(
            str(args.detector_model),
            str(args.recognizer_model),
            score_threshold=args.score_threshold,
        )
    adapter = build_face_identity_adapter(
        backend=args.face_backend,
        detector_model_path=str(args.detector_model),
        recognizer_model_path=str(args.recognizer_model),
        score_threshold=args.score_threshold,
        device=args.face_device,
        batch_size=args.face_batch_size,
        allow_fallback=False,
    )
    if adapter is None:
        raise ValueError(f"face backend is disabled: {args.face_backend}")
    return adapter


def main() -> int:
    args = parse_args()
    base_gallery = load_face_gallery(args.base_gallery)
    candidate_review = json.loads(args.candidate_review.read_text(encoding="utf-8"))
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    roster = load_face_display_roster(args.roster)
    payload = build_review_gallery(
        base_gallery,
        candidate_review,
        decisions,
        roster,
        video_path=args.video,
        adapter=_build_adapter(args),
        crop_margin=args.crop_margin,
        minimum_review_samples=args.minimum_review_samples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "gallery_sha256": payload["gallery_sha256"],
                "enrolled_person_count": len(payload["entries"]),
                "skipped_person_count": len(payload.get("enrollment_skipped_persons") or []),
                "review_only": payload["review_only"],
                "runtime_consumable": payload["runtime_consumable"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
