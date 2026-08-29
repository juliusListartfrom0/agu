from __future__ import annotations

import pytest

from app.analysis.face_roster import parse_face_display_roster, seal_face_display_roster_payload
from scripts.build_face_gallery_candidate_review import seal_candidate_review_payload
from scripts.seal_face_gallery_candidate_decisions import seal_candidate_decisions


def _roster():
    return parse_face_display_roster(
        seal_face_display_roster_payload(
            {
                "source_manifest_sha256": "a" * 64,
                "persons": [{"person_id": "face-001", "display_name": "Alice"}],
            }
        )
    )


def _review():
    return seal_candidate_review_payload(
        {
            "schema_version": "agu.face-gallery-candidate-review.v1",
            "review_only": True,
            "runtime_consumable": False,
            "identity_verified": False,
            "identity_assignment": "none",
            "observations": [
                {"local_player_id": "segment_0:player_1", "segment_id": 0},
                {"local_player_id": "segment_0:player_2", "segment_id": 0},
            ],
        }
    )


def test_candidate_decisions_are_exhaustive_and_never_runtime_consumable() -> None:
    review = _review()
    decisions = seal_candidate_decisions(
        review,
        {
            "schema_version": "agu.face-gallery-candidate-decisions.v1",
            "candidate_review_sha256": review["review_sha256"],
            "reviewer": "user-review",
            "observations": [
                {
                    "local_player_id": "segment_0:player_1",
                    "segment_id": 0,
                    "decision": "confirmed",
                    "person_id": "face-001",
                },
                {
                    "local_player_id": "segment_0:player_2",
                    "segment_id": 0,
                    "decision": "unresolved",
                },
            ],
        },
        _roster(),
    )

    assert decisions["source_role"] == "target_video_review_only"
    assert decisions["benchmark_disjoint"] is False
    assert decisions["runtime_consumable"] is False
    assert decisions["identity_verified"] is False
    assert decisions["confirmed_observation_count"] == 1
    assert decisions["unresolved_observation_count"] == 1


def test_candidate_decisions_reject_missing_observation_or_unknown_person() -> None:
    review = _review()
    base = {
        "schema_version": "agu.face-gallery-candidate-decisions.v1",
        "candidate_review_sha256": review["review_sha256"],
        "reviewer": "user-review",
    }
    with pytest.raises(ValueError, match="not exhaustive"):
        seal_candidate_decisions(
            review,
            {
                **base,
                "observations": [
                    {
                        "local_player_id": "segment_0:player_1",
                        "segment_id": 0,
                        "decision": "unresolved",
                    }
                ],
            },
            _roster(),
        )
    with pytest.raises(ValueError, match="roster person"):
        seal_candidate_decisions(
            review,
            {
                **base,
                "observations": [
                    {
                        "local_player_id": "segment_0:player_1",
                        "segment_id": 0,
                        "decision": "confirmed",
                        "person_id": "not-in-roster",
                    },
                    {
                        "local_player_id": "segment_0:player_2",
                        "segment_id": 0,
                        "decision": "unresolved",
                    },
                ],
            },
            _roster(),
        )
