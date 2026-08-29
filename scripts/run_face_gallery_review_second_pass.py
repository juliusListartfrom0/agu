#!/usr/bin/env python3
"""Run a non-runtime second-pass diagnostic over cached face features.

The first pass already extracted per-track face embeddings. After a human
review-only gallery is built, this command re-matches those cached features so
the expensive video inference does not need to be repeated. The output is an
audit report only: it contains no face embeddings, is not runtime-consumable,
and cannot satisfy the production release gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_gallery import FaceGallery, load_face_gallery, match_face_gallery  # noqa: E402
from app.analysis.face_roster import FaceDisplayRoster, load_face_display_roster  # noqa: E402

REPORT_SCHEMA = "agu.face-gallery-review-second-pass.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-status", type=Path, required=True)
    parser.add_argument("--review-gallery", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--similarity-threshold", type=float, default=0.45)
    parser.add_argument("--minimum-margin", type=float, default=0.08)
    parser.add_argument("--minimum-quality", type=float, default=0.65)
    return parser.parse_args()


def run_review_second_pass(
    status_payload: Mapping[str, Any],
    gallery: FaceGallery,
    roster: FaceDisplayRoster,
    *,
    video_path: str | Path,
    similarity_threshold: float = 0.45,
    minimum_margin: float = 0.08,
    minimum_quality: float = 0.65,
) -> dict[str, Any]:
    """Match cached face features against a confirmed review-only gallery."""

    if gallery.review_only is not True:
        raise ValueError("second-pass diagnostic requires a review-only gallery")
    if gallery.runtime_consumable is not False:
        raise ValueError("second-pass diagnostic gallery must be non-runtime")
    if gallery.source_role != "target_video_review_only":
        raise ValueError("second-pass diagnostic requires a target-video review gallery")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity threshold must be between 0 and 1")
    if not 0.0 <= minimum_margin <= 1.0:
        raise ValueError("minimum margin must be between 0 and 1")
    if not 0.0 <= minimum_quality <= 1.0:
        raise ValueError("minimum quality must be between 0 and 1")
    if roster.source_manifest_sha256 != gallery.source_manifest_sha256:
        raise ValueError("review roster and gallery source manifests do not match")

    result = _analysis_result(status_payload)
    expected_base_gallery_sha = str(gallery.base_gallery_sha256 or "")
    first_pass_gallery_sha = str(
        result.get("long_video", {}).get("identity_graph_summary", {}).get("face_gallery_sha256")
        or ""
    )
    if expected_base_gallery_sha and first_pass_gallery_sha != expected_base_gallery_sha:
        raise ValueError("first-pass status is not bound to the review gallery base gallery")
    if not expected_base_gallery_sha:
        raise ValueError("review gallery is missing base_gallery_sha256")

    video = Path(video_path).expanduser()
    if not video.is_file() or video.is_symlink():
        raise ValueError(f"review video must be a regular file: {video}")
    review_video_sha = str(gallery.review_video_sha256 or "").lower()
    if review_video_sha and _sha256_file(video) != review_video_sha:
        raise ValueError("review video hash does not match review gallery")

    features = result.get("player_identity_features") or []
    sanitized_features: list[dict[str, Any]] = []
    claimed_by_segment: dict[tuple[str, str], str] = {}
    status_counts: Counter[str] = Counter()
    intervals_by_person: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for raw_feature in features:
        feature = dict(raw_feature)
        status, reason, match = _match_feature(
            feature,
            gallery,
            similarity_threshold=similarity_threshold,
            minimum_margin=minimum_margin,
            minimum_quality=minimum_quality,
        )
        person_id = match.person_id if match is not None else None
        if match is not None:
            segment_key = str(feature.get("segment_id") if feature.get("segment_id") is not None else "")
            collision_key = (segment_key, person_id)
            previous_local_id = claimed_by_segment.get(collision_key)
            local_player_id = str(feature.get("local_player_id") or feature.get("player") or "")
            if previous_local_id is not None and previous_local_id != local_player_id:
                status = "rejected_collision"
                reason = f"same segment/person already claimed by {previous_local_id}"
                match = None
                person_id = None
            else:
                claimed_by_segment[collision_key] = local_player_id

        status_counts[status] += 1
        output_feature = {
            "segment_id": feature.get("segment_id"),
            "local_player_id": feature.get("local_player_id"),
            "start_frame": feature.get("start_frame"),
            "end_frame": feature.get("end_frame"),
            "start_sec": _number_or_none(feature.get("start_frame"), result),
            "end_sec": _number_or_none(feature.get("end_frame"), result),
            "face_sample_count": int(feature.get("face_sample_count") or 0),
            "face_embedding_quality": float(feature.get("face_embedding_quality") or 0.0),
            "gallery_match_status": status,
            "gallery_match_reason": reason,
            "gallery_person_id": person_id,
            "gallery_display_name": roster.get(person_id) if person_id else None,
            "gallery_confidence": match.confidence if match is not None else 0.0,
            "gallery_runner_up_confidence": (
                match.runner_up_confidence if match is not None else -1.0
            ),
            "gallery_sha256": gallery.gallery_sha256,
        }
        sanitized_features.append(output_feature)
        if person_id is not None and match is not None:
            intervals_by_person[person_id].append(
                {
                    "display_name": roster.get(person_id),
                    "segment_id": feature.get("segment_id"),
                    "local_player_id": feature.get("local_player_id"),
                    "start_frame": feature.get("start_frame"),
                    "end_frame": feature.get("end_frame"),
                    "start_sec": output_feature["start_sec"],
                    "end_sec": output_feature["end_sec"],
                    "confidence": match.confidence,
                    "runner_up_confidence": match.runner_up_confidence,
                }
            )

    output = {
        "schema_version": REPORT_SCHEMA,
        "diagnostic_only": True,
        "review_only": True,
        "runtime_consumable": False,
        "identity_verified": False,
        "source_role": "target_video_review_only",
        "benchmark_disjoint": False,
        "video_basename": video.name,
        "video_sha256": _sha256_file(video),
        "base_gallery_sha256": expected_base_gallery_sha,
        "review_gallery_sha256": gallery.gallery_sha256,
        "review_gallery_model_id": gallery.model_id,
        "similarity_threshold": similarity_threshold,
        "minimum_margin": minimum_margin,
        "minimum_quality": minimum_quality,
        "feature_count": len(sanitized_features),
        "status_counts": dict(sorted(status_counts.items())),
        "matched_person_count": len(intervals_by_person),
        "matched_intervals_by_person": {
            person_id: intervals_by_person[person_id]
            for person_id in sorted(intervals_by_person)
        },
        "player_identity_features": sanitized_features,
        "notes": [
            "This report re-matches cached first-pass embeddings; it does not rerun video inference.",
            "The report is diagnostic evidence only and contains no face embeddings.",
            "Target-video review evidence cannot satisfy the independent held-out release gate.",
        ],
        "report_sha256": "",
    }
    output["report_sha256"] = _canonical_sha256(output)
    return output


def _match_feature(
    feature: Mapping[str, Any],
    gallery: FaceGallery,
    *,
    similarity_threshold: float,
    minimum_margin: float,
    minimum_quality: float,
) -> tuple[str, str, Any | None]:
    embedding = feature.get("face_embedding")
    model_id = str(feature.get("face_embedding_model") or "")
    if embedding is None or len(embedding) == 0 or not model_id:
        return "not_evaluated", "face embedding is unavailable", None
    if model_id != gallery.model_id:
        return "rejected_model_mismatch", "cached face model does not match review gallery", None
    sample_count = int(feature.get("face_sample_count") or 0)
    quality = float(feature.get("face_embedding_quality") or 0.0)
    if sample_count < 2 or quality < minimum_quality:
        return (
            "rejected_quality",
            f"requires face_sample_count>=2 and quality>={minimum_quality:.2f}",
            None,
        )
    match = match_face_gallery(
        gallery,
        embedding,
        model_id=model_id,
        similarity_threshold=similarity_threshold,
        minimum_margin=minimum_margin,
        minimum_entry_quality=0.0,
    )
    if match is None:
        return (
            "rejected_threshold",
            f"threshold={similarity_threshold:.2f}; margin={minimum_margin:.2f}",
            None,
        )
    return "matched", "review-only diagnostic match", match


def _analysis_result(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    result = payload.get("result") if payload.get("status") == "completed" else payload
    if not isinstance(result, Mapping):
        raise ValueError("analysis status must contain a completed result")
    return result


def _number_or_none(value: object, result: Mapping[str, Any]) -> float | None:
    if value is None:
        return None
    try:
        frame = float(value)
    except (TypeError, ValueError):
        return None
    fps = float(result.get("long_video", {}).get("fps") or 0.0)
    return frame / fps if fps > 0.0 else None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    args = parse_args()
    status_payload = json.loads(args.analysis_status.read_text(encoding="utf-8"))
    gallery = load_face_gallery(args.review_gallery)
    roster = load_face_display_roster(args.roster)
    report = run_review_second_pass(
        status_payload,
        gallery,
        roster,
        video_path=args.video,
        similarity_threshold=args.similarity_threshold,
        minimum_margin=args.minimum_margin,
        minimum_quality=args.minimum_quality,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "report_sha256": report["report_sha256"],
                "matched_person_count": report["matched_person_count"],
                "status_counts": report["status_counts"],
                "diagnostic_only": report["diagnostic_only"],
                "runtime_consumable": report["runtime_consumable"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
