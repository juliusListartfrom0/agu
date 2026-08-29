from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app.analysis.face_gallery import parse_face_gallery, seal_face_gallery_payload
from app.analysis.face_roster import parse_face_display_roster, seal_face_display_roster_payload
from scripts.run_face_gallery_review_second_pass import run_review_second_pass


def _inputs(tmp_path: Path):
    video = tmp_path / "target.mov"
    video.write_bytes(b"target-video-fixture")
    base_gallery_sha = "a" * 64
    gallery_payload = seal_face_gallery_payload(
        {
            "model_id": "sface-test",
            "source_manifest_sha256": "b" * 64,
            "benchmark_disjoint": False,
            "source_role": "target_video_review_only",
            "runtime_consumable": False,
            "review_only": True,
            "enrollment_mode": "multi_sample",
            "base_gallery_sha256": base_gallery_sha,
            "review_video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
            "entries": [
                {
                    "person_id": "person-1",
                    "embedding": [1.0, 0.0],
                    "sample_count": 2,
                    "quality": 0.8,
                    "sample_sha256": ["c" * 64],
                },
                {
                    "person_id": "person-2",
                    "embedding": [0.0, 1.0],
                    "sample_count": 2,
                    "quality": 0.8,
                    "sample_sha256": ["d" * 64],
                },
            ],
        }
    )
    gallery = parse_face_gallery(gallery_payload)
    roster = parse_face_display_roster(
        seal_face_display_roster_payload(
            {
                "source_manifest_sha256": "b" * 64,
                "persons": [
                    {"person_id": "person-1", "display_name": "球员1"},
                    {"person_id": "person-2", "display_name": "球员2"},
                ],
            }
        )
    )
    status_payload = {
        "status": "completed",
        "result": {
            "video": str(video),
            "long_video": {
                "fps": 10.0,
                "identity_graph_summary": {"face_gallery_sha256": base_gallery_sha},
            },
            "player_identity_features": [
                {
                    "segment_id": 0,
                    "local_player_id": "player-1",
                    "start_frame": 0,
                    "end_frame": 9,
                    "face_embedding": [1.0, 0.0],
                    "face_embedding_model": "sface-test",
                    "face_sample_count": 3,
                    "face_embedding_quality": 0.8,
                },
                {
                    "segment_id": 0,
                    "local_player_id": "player-2",
                    "start_frame": 10,
                    "end_frame": 19,
                    "face_embedding": [1.0, 0.0],
                    "face_embedding_model": "sface-test",
                    "face_sample_count": 3,
                    "face_embedding_quality": 0.8,
                },
                {
                    "segment_id": 1,
                    "local_player_id": "player-3",
                    "start_frame": 20,
                    "end_frame": 29,
                    "face_embedding": [0.0, 1.0],
                    "face_embedding_model": "sface-test",
                    "face_sample_count": 1,
                    "face_embedding_quality": 0.8,
                },
                {
                    "segment_id": 1,
                    "local_player_id": "player-4",
                    "start_frame": 30,
                    "end_frame": 39,
                    "face_embedding": [],
                    "face_embedding_model": None,
                    "face_sample_count": 0,
                    "face_embedding_quality": 0.0,
                },
            ],
        }
    }
    return video, gallery, roster, status_payload


def test_review_second_pass_is_diagnostic_only_and_strips_embeddings(tmp_path: Path) -> None:
    video, gallery, roster, status_payload = _inputs(tmp_path)

    report = run_review_second_pass(
        status_payload,
        gallery,
        roster,
        video_path=video,
    )

    assert report["diagnostic_only"] is True
    assert report["review_only"] is True
    assert report["runtime_consumable"] is False
    assert report["matched_person_count"] == 1
    assert report["status_counts"] == {
        "matched": 1,
        "not_evaluated": 1,
        "rejected_collision": 1,
        "rejected_quality": 1,
    }
    assert report["matched_intervals_by_person"]["person-1"][0]["display_name"] == "球员1"
    assert '"face_embedding":' not in json.dumps(report, ensure_ascii=False)
    assert report["report_sha256"] == _canonical_sha256({**report, "report_sha256": ""})


def test_review_second_pass_rejects_wrong_first_pass_gallery_binding(tmp_path: Path) -> None:
    video, gallery, roster, status_payload = _inputs(tmp_path)
    status_payload["result"]["long_video"]["identity_graph_summary"]["face_gallery_sha256"] = "f" * 64

    with pytest.raises(ValueError, match="base gallery"):
        run_review_second_pass(
            status_payload,
            gallery,
            roster,
            video_path=video,
        )


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
