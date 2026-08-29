#!/usr/bin/env python3
"""Build a review-only diagnostic report for rejected face-gallery tracks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_gallery import FaceGallery, load_face_gallery  # noqa: E402
from app.analysis.face_roster import FaceDisplayRoster, load_face_display_roster  # noqa: E402

DEFAULT_REVIEW_STATUSES = frozenset(
    {"rejected_quality", "rejected_threshold", "rejected_model_mismatch", "not_evaluated"}
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-status", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--review-status",
        action="append",
        dest="review_statuses",
        help="Include only this runtime status; repeat for multiple statuses.",
    )
    return parser.parse_args()


def build_candidate_review(
    status_payload: Mapping[str, Any],
    gallery: FaceGallery,
    *,
    roster: FaceDisplayRoster | None = None,
    top_k: int = 3,
    review_statuses: Sequence[str] = DEFAULT_REVIEW_STATUSES,
) -> dict[str, Any]:
    """Rank diagnostic gallery candidates without creating runtime identities."""

    if top_k < 1 or top_k > 10:
        raise ValueError("top_k must be between 1 and 10")
    result = _analysis_result(status_payload)
    runtime_gallery_sha = (
        result.get("long_video", {})
        .get("identity_graph_summary", {})
        .get("face_gallery_sha256")
    )
    if not isinstance(runtime_gallery_sha, str) or not runtime_gallery_sha:
        raise ValueError("analysis result is not bound to a face gallery")
    if runtime_gallery_sha and runtime_gallery_sha != gallery.gallery_sha256:
        raise ValueError("analysis status and gallery hashes do not match")
    statuses = {str(value).strip() for value in review_statuses if str(value).strip()}
    features = result.get("player_identity_features") or []
    fps = float(result.get("long_video", {}).get("fps") or 0.0)
    if fps <= 0.0:
        fps = 30.0

    observations: list[dict[str, Any]] = []
    skipped_counts: defaultdict[str, int] = defaultdict(int)
    for raw_feature in features:
        feature = dict(raw_feature)
        runtime_status = str(feature.get("gallery_match_status") or "not_evaluated")
        if runtime_status not in statuses:
            skipped_counts[runtime_status] += 1
            continue
        embedding = np.asarray(feature.get("face_embedding") or [], dtype=np.float32)
        if embedding.ndim != 1 or embedding.size == 0 or not np.all(np.isfinite(embedding)):
            skipped_counts["missing_embedding"] += 1
            continue
        model_id = str(feature.get("face_embedding_model") or "").strip()
        if model_id != gallery.model_id:
            skipped_counts["model_mismatch"] += 1
            continue
        ranked = rank_gallery_candidates(gallery, embedding, roster=roster)
        if not ranked:
            skipped_counts["no_compatible_gallery_entry"] += 1
            continue
        start_frame = int(feature.get("start_frame") or 0)
        end_frame = int(feature.get("end_frame") or start_frame)
        observations.append(
            {
                "local_player_id": feature.get("local_player_id"),
                "segment_id": feature.get("segment_id"),
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_sec": start_frame / fps,
                "end_sec": end_frame / fps,
                "face_sample_count": int(feature.get("face_sample_count") or 0),
                "face_embedding_quality": float(feature.get("face_embedding_quality") or 0.0),
                "runtime_gallery_match_status": runtime_status,
                "runtime_gallery_match_reason": str(feature.get("gallery_match_reason") or ""),
                "sampled_boxes": [dict(box) for box in (feature.get("sampled_boxes") or [])[:6]],
                "candidates": ranked[:top_k],
            }
        )

    groups: dict[str, dict[str, Any]] = {}
    for observation in observations:
        top = observation["candidates"][0]
        group = groups.setdefault(
            top["person_id"],
            {
                "person_id": top["person_id"],
                "display_name": top.get("display_name"),
                "diagnostic_feature_count": 0,
                "max_similarity": -1.0,
                "max_margin": -1.0,
                "intervals": [],
            },
        )
        group["diagnostic_feature_count"] += 1
        group["max_similarity"] = max(group["max_similarity"], top["similarity"])
        group["max_margin"] = max(group["max_margin"], top["margin"])
        group["intervals"].append(
            {
                "local_player_id": observation["local_player_id"],
                "segment_id": observation["segment_id"],
                "start_frame": observation["start_frame"],
                "end_frame": observation["end_frame"],
                "start_sec": observation["start_sec"],
                "end_sec": observation["end_sec"],
                "runtime_gallery_match_status": observation["runtime_gallery_match_status"],
            }
        )

    for group in groups.values():
        group["intervals"].sort(key=lambda item: (item["start_frame"], item["local_player_id"] or ""))
    return seal_candidate_review_payload(
        {
        "schema_version": "agu.face-gallery-candidate-review.v1",
        "review_only": True,
        "runtime_consumable": False,
        "identity_verified": False,
        "identity_assignment": "none",
        "video": result.get("video"),
        "gallery_sha256": gallery.gallery_sha256,
        "gallery_model_id": gallery.model_id,
        "enrollment_mode": gallery.enrollment_mode,
        "review_statuses": sorted(statuses),
        "feature_count": len(features),
        "diagnostic_observation_count": len(observations),
        "skipped_counts": dict(sorted(skipped_counts.items())),
        "candidate_groups": sorted(
            groups.values(),
            key=lambda item: (-item["max_similarity"], item["person_id"]),
        ),
        "observations": observations,
        "notes": [
            "Candidates are diagnostic review leads only and do not create registered identities.",
            "Similarity and margin are computed without relaxing the runtime quality gate.",
            "A human reviewer must inspect the corresponding video frames before any gallery update.",
        ],
        }
    )


def seal_candidate_review_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a review report so human decisions bind to the exact candidate set."""

    sealed = {**dict(payload), "review_sha256": ""}
    sealed["review_sha256"] = _canonical_sha256(sealed)
    return sealed


def rank_gallery_candidates(
    gallery: FaceGallery,
    embedding: Sequence[float] | np.ndarray,
    *,
    roster: FaceDisplayRoster | None = None,
) -> list[dict[str, Any]]:
    query = np.asarray(embedding, dtype=np.float32)
    norm = float(np.linalg.norm(query))
    if query.ndim != 1 or query.size == 0 or norm <= 0.0:
        return []
    query = query / norm
    scores: list[dict[str, Any]] = []
    for entry in gallery.entries:
        similarity = max(
            float(query @ np.asarray(prototype, dtype=np.float32))
            for prototype in entry.prototypes
        )
        scores.append(
            {
                "person_id": entry.person_id,
                "display_name": roster.get(entry.person_id) if roster else None,
                "similarity": max(-1.0, min(1.0, similarity)),
                "sample_count": entry.sample_count,
                "gallery_entry_quality": entry.quality,
            }
        )
    scores.sort(key=lambda item: (-item["similarity"], item["person_id"]))
    runner_up = scores[1]["similarity"] if len(scores) > 1 else -1.0
    for index, score in enumerate(scores):
        next_score = scores[index + 1]["similarity"] if index + 1 < len(scores) else -1.0
        score["runner_up_similarity"] = runner_up if index == 0 else next_score
        score["margin"] = score["similarity"] - score["runner_up_similarity"]
    return scores


def _analysis_result(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    if payload.get("status") == "completed":
        result = payload.get("result")
    else:
        result = payload
    if not isinstance(result, Mapping):
        raise ValueError("analysis status must contain a completed result")
    if not result.get("player_identity_features"):
        raise ValueError("analysis result has no player identity features")
    return result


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
    gallery = load_face_gallery(args.gallery)
    roster = load_face_display_roster(args.roster) if args.roster else None
    review = build_candidate_review(
        status_payload,
        gallery,
        roster=roster,
        top_k=args.top_k,
        review_statuses=args.review_statuses or DEFAULT_REVIEW_STATUSES,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "diagnostic_observation_count": review["diagnostic_observation_count"],
                "candidate_group_count": len(review["candidate_groups"]),
                "review_only": review["review_only"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
