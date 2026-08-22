from __future__ import annotations

import numpy as np
import pytest

from scripts.build_face_enrollment_candidates import build_candidate_manifest_payload
from scripts.build_target_face_cross_cluster_review import (
    build_cross_cluster_review_payload,
)


def _candidates(*, target_video: bool = True) -> dict[str, object]:
    return build_candidate_manifest_payload(
        benchmark_disjoint=not target_video,
        producer=(
            "agu_yunet_sface_target_video_review"
            if target_video
            else "agu_yunet_sface"
        ),
        model_id="sface-test",
        sources=[{"source_video_id": "target_video_001"}],
        config={"sample_interval_sec": 1.0},
        clusters=[
            {
                "cluster_id": "face-1",
                "observation_count": 8,
                "review_sheet": "/tmp/face-1.jpg",
            },
            {
                "cluster_id": "face-2",
                "observation_count": 5,
                "review_sheet": "/tmp/face-2.jpg",
            },
            {
                "cluster_id": "face-3",
                "observation_count": 3,
                "review_sheet": "/tmp/face-3.jpg",
            },
        ],
    )


def test_cross_cluster_review_ranks_anonymous_pairs_and_preserves_boundary() -> None:
    payload = build_cross_cluster_review_payload(
        _candidates(),
        {
            "face-1": np.asarray([1.0, 0.0], dtype=np.float32),
            "face-2": np.asarray([0.99, 0.1], dtype=np.float32),
            "face-3": np.asarray([0.0, 1.0], dtype=np.float32),
        },
        minimum_similarity=0.5,
        top_k_per_cluster=1,
    )

    assert payload["schema_version"] == "agu.target-face-cross-cluster-pairs.v1"
    assert payload["source_role"] == "target_video_review_only"
    assert payload["benchmark_disjoint"] is False
    assert payload["runtime_consumable"] is False
    assert payload["identity_verified"] is False
    assert payload["identity_assignment"] == "none"
    assert payload["unembedded_cluster_ids"] == []
    assert [
        (pair["left_cluster_id"], pair["right_cluster_id"])
        for pair in payload["pairs"]
    ] == [("face-1", "face-2")]
    assert payload["pairs"][0]["similarity"] > 0.99
    assert payload["manifest_sha256"]


def test_cross_cluster_review_reports_missing_embeddings_and_rejects_enrollment() -> None:
    with pytest.raises(ValueError, match="target-video review"):
        build_cross_cluster_review_payload(
            _candidates(target_video=False),
            {},
        )

    payload = build_cross_cluster_review_payload(
        _candidates(),
        {"face-1": np.asarray([1.0, 0.0], dtype=np.float32)},
        minimum_similarity=0.0,
        top_k_per_cluster=2,
    )

    assert payload["unembedded_cluster_ids"] == ["face-2", "face-3"]
    assert payload["pairs"] == []


def test_cross_cluster_review_rejects_invalid_limits_and_vectors() -> None:
    candidates = _candidates()
    with pytest.raises(ValueError, match="minimum_similarity"):
        build_cross_cluster_review_payload(candidates, {}, minimum_similarity=1.1)
    with pytest.raises(ValueError, match="top_k_per_cluster"):
        build_cross_cluster_review_payload(candidates, {}, top_k_per_cluster=0)
    with pytest.raises(ValueError, match="invalid cluster embedding"):
        build_cross_cluster_review_payload(
            candidates,
            {"face-1": np.asarray([0.0, 0.0], dtype=np.float32)},
        )
