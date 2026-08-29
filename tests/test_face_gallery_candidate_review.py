from __future__ import annotations

import numpy as np

from app.analysis.face_gallery import parse_face_gallery, seal_face_gallery_payload
from app.analysis.face_roster import parse_face_display_roster, seal_face_display_roster_payload
from scripts.build_face_gallery_candidate_review import build_candidate_review


def _gallery():
    payload = seal_face_gallery_payload(
        {
            "model_id": "sface-test",
            "source_manifest_sha256": "a" * 64,
            "benchmark_disjoint": True,
            "entries": [
                {
                    "person_id": "face-001",
                    "embedding": [1.0, 0.0],
                    "sample_count": 1,
                    "quality": 0.0,
                    "sample_sha256": ["b" * 64],
                    "prototype_qualities": [0.0],
                    "prototype_sample_counts": [1],
                },
                {
                    "person_id": "face-002",
                    "embedding": [0.0, 1.0],
                    "sample_count": 1,
                    "quality": 0.0,
                    "sample_sha256": ["c" * 64],
                    "prototype_qualities": [0.0],
                    "prototype_sample_counts": [1],
                },
            ],
            "enrollment_mode": "single_image_bootstrap",
        }
    )
    return parse_face_gallery(payload)


def test_candidate_review_is_diagnostic_only_and_ranks_rejected_feature() -> None:
    gallery = _gallery()
    roster = parse_face_display_roster(
        seal_face_display_roster_payload(
            {
                "source_manifest_sha256": "a" * 64,
                "persons": [
                    {"person_id": "face-001", "display_name": "Alice"},
                    {"person_id": "face-002", "display_name": "Bob"},
                ],
            }
        )
    )
    status = {
        "status": "completed",
        "result": {
            "video": "game.mov",
            "long_video": {
                "fps": 30.0,
                "identity_graph_summary": {"face_gallery_sha256": gallery.gallery_sha256},
            },
            "player_identity_features": [
                {
                    "local_player_id": "segment_0:player_1",
                    "segment_id": 0,
                    "start_frame": 30,
                    "end_frame": 60,
                    "face_embedding": np.asarray([0.98, 0.20], dtype=np.float32).tolist(),
                    "face_embedding_model": "sface-test",
                    "face_sample_count": 2,
                    "face_embedding_quality": 0.40,
                    "gallery_match_status": "rejected_quality",
                    "gallery_match_reason": "quality gate",
                }
            ],
        },
    }

    review = build_candidate_review(status, gallery, roster=roster)

    assert review["review_only"] is True
    assert review["runtime_consumable"] is False
    assert review["identity_verified"] is False
    assert review["diagnostic_observation_count"] == 1
    observation = review["observations"][0]
    assert observation["runtime_gallery_match_status"] == "rejected_quality"
    assert observation["candidates"][0]["person_id"] == "face-001"
    assert observation["candidates"][0]["display_name"] == "Alice"
    assert "face_embedding" not in observation


def test_candidate_review_rejects_gallery_hash_mismatch() -> None:
    gallery = _gallery()
    status = {
        "status": "completed",
        "result": {
            "long_video": {
                "fps": 30.0,
                "identity_graph_summary": {"face_gallery_sha256": "d" * 64},
            },
            "player_identity_features": [{}],
        },
    }

    try:
        build_candidate_review(status, gallery)
    except ValueError as exc:
        assert "hashes do not match" in str(exc)
    else:
        raise AssertionError("expected gallery hash mismatch")


def test_candidate_review_rejects_analysis_without_gallery_binding() -> None:
    gallery = _gallery()
    status = {
        "status": "completed",
        "result": {
            "long_video": {"fps": 30.0, "identity_graph_summary": {}},
            "player_identity_features": [{}],
        },
    }

    try:
        build_candidate_review(status, gallery)
    except ValueError as exc:
        assert "not bound to a face gallery" in str(exc)
    else:
        raise AssertionError("expected missing gallery binding")
