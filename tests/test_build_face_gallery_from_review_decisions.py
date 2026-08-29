from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.analysis.face_gallery import parse_face_gallery, seal_face_gallery_payload
from app.analysis.face_identity import FaceIdentityResult
from app.analysis.face_roster import (
    parse_face_display_roster,
    seal_face_display_roster_payload,
)
from scripts.build_face_gallery_candidate_review import seal_candidate_review_payload
from scripts.build_face_gallery_from_review_decisions import build_review_gallery
from scripts.seal_face_gallery_candidate_decisions import seal_candidate_decisions


class _FakeAdapter:
    model_id = "sface-test"

    def embed_player_crops(self, crops_bgr):
        return FaceIdentityResult(
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            model_id=self.model_id,
            sample_count=len(crops_bgr),
            quality=0.82,
            prototype_embeddings=(np.array([1.0, 0.0], dtype=np.float32),),
            prototype_qualities=(0.82,),
            prototype_sample_counts=(len(crops_bgr),),
        )

    def embed_single_face_crop(self, crop_bgr):
        raise AssertionError("single-image embedding is not used")


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (64, 48),
    )
    assert writer.isOpened()
    try:
        for index in range(4):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[:, :, 0] = 30 + index * 20
            frame[8:32, 12 + index : 28 + index] = (20, 180, 240)
            writer.write(frame)
    finally:
        writer.release()


def _inputs(tmp_path: Path):
    video = tmp_path / "review.avi"
    _write_video(video)
    base_payload = seal_face_gallery_payload(
        {
            "model_id": "sface-test",
            "source_manifest_sha256": "a" * 64,
            "benchmark_disjoint": True,
            "enrollment_mode": "single_image_bootstrap",
            "review_only": True,
            "entries": [
                {
                    "person_id": "person-1",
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
    base_gallery = parse_face_gallery(base_payload)
    roster_payload = seal_face_display_roster_payload(
        {
            "source_manifest_sha256": "a" * 64,
            "persons": [{"person_id": "person-1", "display_name": "球员1"}],
        }
    )
    roster = parse_face_display_roster(roster_payload)
    candidate_review = seal_candidate_review_payload(
        {
            "schema_version": "agu.face-gallery-candidate-review.v1",
            "review_only": True,
            "runtime_consumable": False,
            "identity_verified": False,
            "video": str(video),
            "gallery_sha256": base_gallery.gallery_sha256,
            "gallery_model_id": base_gallery.model_id,
            "observations": [
                {
                    "local_player_id": "segment_0:player_1",
                    "segment_id": 0,
                    "start_frame": 0,
                    "sampled_boxes": [{"time_sec": 0.1, "x": 12, "y": 8, "w": 16, "h": 24}],
                },
                {
                    "local_player_id": "segment_0:player_2",
                    "segment_id": 0,
                    "start_frame": 0,
                    "sampled_boxes": [{"time_sec": 0.2, "x": 13, "y": 8, "w": 16, "h": 24}],
                },
            ],
        }
    )
    decisions = seal_candidate_decisions(
        candidate_review,
        {
            "schema_version": "agu.face-gallery-candidate-decisions.v1",
            "candidate_review_sha256": candidate_review["review_sha256"],
            "reviewer": "reviewer-1",
            "observations": [
                {
                    "local_player_id": "segment_0:player_1",
                    "segment_id": 0,
                    "decision": "confirmed",
                    "person_id": "person-1",
                },
                {
                    "local_player_id": "segment_0:player_2",
                    "segment_id": 0,
                    "decision": "confirmed",
                    "person_id": "person-1",
                },
            ],
        },
        roster,
    )
    return video, base_gallery, candidate_review, decisions, roster


def test_build_review_gallery_is_hash_bound_and_non_runtime(tmp_path: Path) -> None:
    video, base_gallery, candidate_review, decisions, roster = _inputs(tmp_path)

    payload = build_review_gallery(
        base_gallery,
        candidate_review,
        decisions,
        roster,
        video_path=video,
        adapter=_FakeAdapter(),
    )

    gallery = parse_face_gallery(payload)
    assert payload["gallery_sha256"] == _canonical_sha256({**payload, "gallery_sha256": ""})
    assert payload["base_gallery_sha256"] == base_gallery.gallery_sha256
    assert payload["candidate_review_sha256"] == candidate_review["review_sha256"]
    assert payload["decision_manifest_sha256"] == decisions["decision_manifest_sha256"]
    assert payload["review_video_sha256"] == _sha256_file(video)
    assert gallery.review_only is True
    assert gallery.runtime_consumable is False
    assert gallery.benchmark_disjoint is False
    assert gallery.entries[0].person_id == "person-1"
    assert gallery.entries[0].sample_count == 2
    assert len(gallery.entries[0].sample_sha256) == 2


def test_build_review_gallery_rejects_tampered_decisions(tmp_path: Path) -> None:
    video, base_gallery, candidate_review, decisions, roster = _inputs(tmp_path)
    tampered = {**decisions, "reviewer": "different-reviewer"}

    with pytest.raises(ValueError, match="decision manifest hash mismatch"):
        build_review_gallery(
            base_gallery,
            candidate_review,
            tampered,
            roster,
            video_path=video,
            adapter=_FakeAdapter(),
        )


def _canonical_sha256(payload: object) -> str:
    import json

    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
