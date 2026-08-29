from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.analysis.face_gallery import seal_face_gallery_payload
from app.analysis.face_roster import parse_face_display_roster, seal_face_display_roster_payload
from scripts.build_face_gallery_candidate_review import seal_candidate_review_payload
from scripts.build_face_gallery_review_pack import build_review_pack


def _roster():
    return parse_face_display_roster(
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


def _video(path: Path) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (96, 64)
    )
    assert writer.isOpened()
    for value in (40, 180):
        frame = np.full((64, 96, 3), value, dtype=np.uint8)
        cv2.rectangle(frame, (10, 10), (50, 55), (0, 0, 255), 2)
        writer.write(frame)
    writer.release()


def test_review_pack_extracts_frames_and_stays_review_only(tmp_path: Path) -> None:
    video_path = tmp_path / "game.avi"
    _video(video_path)
    gallery = seal_face_gallery_payload(
        {
            "model_id": "sface-test",
            "source_manifest_sha256": "a" * 64,
            "benchmark_disjoint": True,
            "enrollment_mode": "single_image_bootstrap",
            "entries": [
                {
                    "person_id": "face-001",
                    "embedding": [1.0, 0.0],
                    "sample_count": 1,
                    "quality": 0.0,
                    "sample_sha256": ["b" * 64],
                    "prototype_qualities": [0.0],
                    "prototype_sample_counts": [1],
                }
            ],
        }
    )
    review = seal_candidate_review_payload(
        {
            "schema_version": "agu.face-gallery-candidate-review.v1",
            "review_only": True,
            "runtime_consumable": False,
            "identity_verified": False,
            "identity_assignment": "none",
            "video": str(video_path),
            "gallery_sha256": gallery["gallery_sha256"],
            "observations": [
                {
                    "local_player_id": "segment_0:player_1",
                    "segment_id": 0,
                    "start_sec": 0.0,
                    "end_sec": 0.2,
                    "runtime_gallery_match_status": "rejected_quality",
                    "runtime_gallery_match_reason": "quality",
                    "face_sample_count": 2,
                    "face_embedding_quality": 0.2,
                    "sampled_boxes": [{"frame": 0, "x": 10, "y": 10, "w": 40, "h": 45}],
                    "candidates": [
                        {"person_id": "face-001", "display_name": "Alice", "similarity": 0.6, "margin": 0.2}
                    ],
                }
            ],
        }
    )
    status = {
        "status": "completed",
        "result": {
            "video": str(video_path),
            "long_video": {"fps": 10.0, "segments": [{"segment_id": 0, "start_frame": 0}]},
        },
    }

    output = build_review_pack(status, review, _roster(), output_dir=tmp_path / "pack")

    assert output["review_only"] is True
    assert output["observation_count"] == 1
    assert output["observation_with_images"] == 1
    assert (tmp_path / "pack" / "index.html").is_file()
    assert (tmp_path / "pack" / "review-pack.json").is_file()
    assert (tmp_path / "pack" / "manifest.webmanifest").is_file()
    assert (tmp_path / "pack" / "service-worker.js").is_file()
    assert output["pwa_enabled"] is True
    assert output["offline_asset_count"] >= 6
    assert list((tmp_path / "pack" / "frames").glob("*.jpg"))
    assert "face_embedding" not in (tmp_path / "pack" / "index.html").read_text()


def test_review_pack_prefers_global_sample_time_over_downsampled_frame_index(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "game.avi"
    _video(video_path)
    review = seal_candidate_review_payload(
        {
            "schema_version": "agu.face-gallery-candidate-review.v1",
            "review_only": True,
            "runtime_consumable": False,
            "identity_verified": False,
            "identity_assignment": "none",
            "video": str(video_path),
            "gallery_sha256": "gallery",
            "observations": [
                {
                    "local_player_id": "segment_0:player_1",
                    "segment_id": 0,
                    "start_sec": 0.0,
                    "end_sec": 0.2,
                    "sampled_boxes": [
                        {"frame": 0, "time_sec": 0.1, "x": 10, "y": 10, "w": 40, "h": 45}
                    ],
                    "candidates": [
                        {"person_id": "face-001", "display_name": "Alice", "similarity": 0.6, "margin": 0.2}
                    ],
                }
            ],
        }
    )
    status = {
        "status": "completed",
        "result": {
            "video": str(video_path),
            "long_video": {"fps": 10.0, "segments": [{"segment_id": 0, "start_frame": 0}]},
        },
    }
    gallery = _roster()

    # The sampled-stream index is 0, but the persisted global time points to
    # source frame 1 in this 10 FPS fixture.
    output = build_review_pack(status, review, gallery, output_dir=tmp_path / "pack")

    assert output["observations"][0]["images"][0]["global_frame"] == 1


def test_review_pack_rejects_tampered_candidate_review(tmp_path: Path) -> None:
    review = {
        "schema_version": "agu.face-gallery-candidate-review.v1",
        "review_only": True,
        "runtime_consumable": False,
        "review_sha256": "0" * 64,
    }
    with pytest.raises(ValueError, match="hash mismatch"):
        build_review_pack(
            {"status": "completed", "result": {}}, review, _roster(), output_dir=tmp_path
        )
