from __future__ import annotations

import pytest

from scripts.build_face_enrollment_candidates import build_candidate_manifest_payload
from scripts.record_target_face_review import seal_target_face_review


def _candidates() -> dict[str, object]:
    return build_candidate_manifest_payload(
        benchmark_disjoint=False,
        producer="agu_yunet_sface_target_video_review",
        model_id="sface-test",
        sources=[{"source_video_id": "target_video_001"}],
        config={"sample_interval_sec": 1.0},
        clusters=[
            {"cluster_id": "face-1", "observation_count": 5},
            {"cluster_id": "face-2", "observation_count": 4},
            {"cluster_id": "face-3", "observation_count": 2},
        ],
    )


def _decisions(candidates: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": "agu.target-face-review-decisions.v1",
        "candidate_manifest_sha256": candidates["manifest_sha256"],
        "reviewer": "codex-face-review",
        "groups": [
            {
                "anonymous_group_id": "anonymous-group-001",
                "cluster_ids": ["face-1", "face-2"],
                "review_status": "candidate_same_person",
            }
        ],
        "rejected_cluster_ids": ["face-3"],
    }


def test_target_face_review_seals_anonymous_group_without_identity() -> None:
    candidates = _candidates()

    reviewed = seal_target_face_review(candidates, _decisions(candidates))

    assert reviewed["schema_version"] == "agu.target-face-review.v1"
    assert reviewed["source_role"] == "target_video_review_only"
    assert reviewed["benchmark_disjoint"] is False
    assert reviewed["runtime_consumable"] is False
    assert reviewed["identity_verified"] is False
    assert reviewed["identity_assignment"] == "none"
    assert reviewed["anonymous_groups"][0]["cluster_ids"] == ["face-1", "face-2"]
    assert reviewed["rejected_cluster_ids"] == ["face-3"]
    assert "person_id" not in reviewed["anonymous_groups"][0]
    assert reviewed["manifest_sha256"]


def test_target_face_review_requires_exhaustive_unique_cluster_decisions() -> None:
    candidates = _candidates()
    decisions = _decisions(candidates)
    decisions["rejected_cluster_ids"] = []
    with pytest.raises(ValueError, match="not exhaustive"):
        seal_target_face_review(candidates, decisions)

    decisions = _decisions(candidates)
    decisions["groups"][0]["cluster_ids"] = ["face-1", "face-1"]
    with pytest.raises(ValueError, match="more than once"):
        seal_target_face_review(candidates, decisions)


def test_target_face_review_rejects_identity_fields_and_tampered_source() -> None:
    candidates = _candidates()
    decisions = _decisions(candidates)
    decisions["groups"][0]["person_id"] = "player-1"
    with pytest.raises(ValueError, match="identity fields"):
        seal_target_face_review(candidates, decisions)

    decisions = _decisions(candidates)
    decisions["candidate_manifest_sha256"] = "tampered"
    with pytest.raises(ValueError, match="does not match"):
        seal_target_face_review(candidates, decisions)
