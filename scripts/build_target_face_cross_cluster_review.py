#!/usr/bin/env python3
"""Build an anonymous, offline review list for fragmented target-video face clusters."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_identity import OpenCvSFaceIdentityAdapter  # noqa: E402
from scripts.rank_face_enrollment_candidates import (  # noqa: E402
    _load_cluster_images,
)

_IDENTITY_FIELDS = {"person_id", "team_id", "jersey_number", "player_id"}


def build_cross_cluster_review_payload(
    candidate_payload: Mapping[str, Any],
    cluster_embeddings: Mapping[str, np.ndarray],
    *,
    minimum_similarity: float = 0.55,
    top_k_per_cluster: int = 10,
) -> dict[str, Any]:
    """Rank anonymous cross-cluster pairs without merging or naming them."""

    _validate_target_candidates(candidate_payload)
    if not 0.0 <= minimum_similarity <= 1.0:
        raise ValueError("minimum_similarity must be in [0,1]")
    if top_k_per_cluster < 1:
        raise ValueError("top_k_per_cluster must be positive")

    candidate_sha256 = _validated_manifest_sha(candidate_payload)
    clusters = _validated_clusters(candidate_payload)
    unknown = sorted(set(cluster_embeddings) - set(clusters))
    if unknown:
        raise ValueError(f"embeddings supplied for unknown clusters: {unknown}")
    normalized = _normalize_embeddings(cluster_embeddings)
    dimensions = {int(vector.size) for vector in normalized.values()}
    if len(dimensions) > 1:
        raise ValueError("cluster embedding dimensions do not match")

    pair_candidates: dict[tuple[str, str], dict[str, Any]] = {}
    ordered_ids = sorted(normalized)
    for left_index, left_id in enumerate(ordered_ids):
        for right_id in ordered_ids[left_index + 1 :]:
            similarity = float(normalized[left_id] @ normalized[right_id])
            if similarity < minimum_similarity:
                continue
            left = clusters[left_id]
            right = clusters[right_id]
            pair_candidates[(left_id, right_id)] = {
                "left_cluster_id": left_id,
                "right_cluster_id": right_id,
                "similarity": similarity,
                "left_observation_count": int(left.get("observation_count") or 0),
                "right_observation_count": int(right.get("observation_count") or 0),
                "left_review_sheet": left.get("review_sheet"),
                "right_review_sheet": right.get("review_sheet"),
                "review_status": "unreviewed",
            }

    selected_pairs: set[tuple[str, str]] = set()
    for cluster_id in sorted(normalized):
        incident = [
            pair
            for pair_key, pair in pair_candidates.items()
            if cluster_id in pair_key
        ]
        incident.sort(
            key=lambda pair: (
                -float(pair["similarity"]),
                str(pair["left_cluster_id"]),
                str(pair["right_cluster_id"]),
            )
        )
        selected_pairs.update(
            (
                str(pair["left_cluster_id"]),
                str(pair["right_cluster_id"]),
            )
            for pair in incident[:top_k_per_cluster]
        )

    pairs = [pair_candidates[key] for key in sorted(selected_pairs)]
    pairs.sort(
        key=lambda pair: (
            -float(pair["similarity"]),
            str(pair["left_cluster_id"]),
            str(pair["right_cluster_id"]),
        )
    )
    output: dict[str, Any] = {
        "schema_version": "agu.target-face-cross-cluster-pairs.v1",
        "source_role": "target_video_review_only",
        "benchmark_disjoint": False,
        "runtime_consumable": False,
        "identity_verified": False,
        "identity_assignment": "none",
        "producer": "agu_target_face_cross_cluster_review",
        "model_id": str(candidate_payload.get("model_id") or ""),
        "source_candidate_manifest_sha256": candidate_sha256,
        "minimum_similarity": minimum_similarity,
        "top_k_per_cluster": top_k_per_cluster,
        "pairs": pairs,
        "unembedded_cluster_ids": sorted(set(clusters) - set(normalized)),
        "manifest_sha256": "",
    }
    output["manifest_sha256"] = _canonical_sha256(output)
    return output


def _validate_target_candidates(candidate_payload: Mapping[str, Any]) -> None:
    if candidate_payload.get("schema_version") != "agu.face-enrollment-candidates.v1":
        raise ValueError("unsupported face enrollment candidate schema")
    if candidate_payload.get("source_role") != "target_video_review_only":
        raise ValueError("cross-cluster review requires target-video review candidates")
    if candidate_payload.get("benchmark_disjoint") is not False:
        raise ValueError("cross-cluster review requires non-disjoint candidates")
    if (
        candidate_payload.get("runtime_consumable") is not False
        or candidate_payload.get("identity_verified") is not False
        or candidate_payload.get("identity_assignment") != "none"
    ):
        raise ValueError("target face candidates must remain anonymous and review-only")
    if _contains_identity_field(candidate_payload):
        raise ValueError("target face candidates cannot contain identity fields")


def _validated_manifest_sha(candidate_payload: Mapping[str, Any]) -> str:
    claimed = str(candidate_payload.get("manifest_sha256") or "")
    expected = _canonical_sha256({**dict(candidate_payload), "manifest_sha256": ""})
    if not claimed or claimed != expected:
        raise ValueError("face enrollment candidate manifest hash mismatch")
    return claimed


def _validated_clusters(candidate_payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    raw_clusters = candidate_payload.get("clusters") or []
    clusters = {
        str(item.get("cluster_id") or ""): item
        for item in raw_clusters
        if isinstance(item, Mapping)
    }
    if (
        not clusters
        or "" in clusters
        or len(clusters) != len(raw_clusters)
    ):
        raise ValueError("target face cluster IDs must be non-empty and unique")
    return clusters


def _normalize_embeddings(
    embeddings: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    normalized: dict[str, np.ndarray] = {}
    for cluster_id, raw_embedding in embeddings.items():
        embedding = np.asarray(raw_embedding, dtype=np.float32)
        if embedding.ndim != 1 or not np.all(np.isfinite(embedding)):
            raise ValueError(f"invalid cluster embedding: {cluster_id}")
        norm = float(np.linalg.norm(embedding))
        if norm <= 0.0:
            raise ValueError(f"invalid cluster embedding: {cluster_id}")
        normalized[str(cluster_id)] = embedding / norm
    return normalized


def _contains_identity_field(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            key in _IDENTITY_FIELDS or _contains_identity_field(child)
            for key, child in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_identity_field(item) for item in value)
    return False


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path, required=True)
    parser.add_argument("--recognizer-model", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.60)
    parser.add_argument("--minimum-similarity", type=float, default=0.55)
    parser.add_argument("--top-k-per-cluster", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidate_payload = json.loads(args.candidates.read_text(encoding="utf-8"))
    _validate_target_candidates(candidate_payload)
    _validated_manifest_sha(candidate_payload)
    adapter = OpenCvSFaceIdentityAdapter(
        str(args.detector_model),
        str(args.recognizer_model),
        score_threshold=args.score_threshold,
    )
    embeddings: dict[str, np.ndarray] = {}
    clusters = list(candidate_payload.get("clusters") or [])
    for index, cluster in enumerate(clusters, start=1):
        cluster_id = str(cluster.get("cluster_id") or "")
        images = _load_cluster_images(cluster, base_dir=args.candidates.parent)
        result = adapter.embed_player_crops(images)
        if result is not None:
            embeddings[cluster_id] = result.embedding
        if index % 100 == 0 or index == len(clusters):
            print(
                json.dumps(
                    {
                        "processed_clusters": index,
                        "embedded_clusters": len(embeddings),
                        "total_clusters": len(clusters),
                    }
                ),
                file=sys.stderr,
            )
    reviewed = build_cross_cluster_review_payload(
        candidate_payload,
        embeddings,
        minimum_similarity=args.minimum_similarity,
        top_k_per_cluster=args.top_k_per_cluster,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(reviewed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "manifest_sha256": reviewed["manifest_sha256"],
                "pair_count": len(reviewed["pairs"]),
                "embedded_cluster_count": len(embeddings),
                "unembedded_cluster_count": len(reviewed["unembedded_cluster_ids"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
