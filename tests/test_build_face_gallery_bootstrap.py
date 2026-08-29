from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.analysis.face_gallery import parse_face_gallery
from app.analysis.face_identity import FaceIdentityResult
from scripts.build_face_gallery import build_face_gallery_payload


class _FakeAdapter:
    model_id = "fake-sface"

    def embed_player_crops(self, crops):
        return None

    def embed_single_face_crop(self, crop):
        vector = np.asarray([1.0, 0.0], dtype=np.float32)
        return FaceIdentityResult(
            embedding=vector,
            model_id=self.model_id,
            sample_count=1,
            quality=0.0,
            prototype_embeddings=(vector,),
            prototype_qualities=(0.0,),
            prototype_sample_counts=(1,),
        )


class _MissingFaceAdapter(_FakeAdapter):
    def __init__(self):
        self._calls = 0

    def embed_single_face_crop(self, crop):
        self._calls += 1
        return None if self._calls == 1 else super().embed_single_face_crop(crop)


def test_gallery_builder_requires_explicit_single_image_flag(tmp_path: Path) -> None:
    sample_path = tmp_path / "face.jpg"
    assert cv2.imwrite(str(sample_path), np.zeros((32, 32, 3), dtype=np.uint8))
    sample_sha256 = hashlib.sha256(sample_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "agu.annotated-face-list.v1",
        "benchmark_disjoint": True,
        "enrollment_mode": "single_image_bootstrap",
        "persons": [
            {
                "person_id": "player-001",
                "samples": [{"path": str(sample_path), "sha256": sample_sha256}],
            }
        ],
    }
    with pytest.raises(ValueError, match="requires --single-image-bootstrap"):
        build_face_gallery_payload(
            manifest,
            manifest_bytes=b"manifest",
            manifest_parent=tmp_path,
            adapter=_FakeAdapter(),
        )


def test_gallery_builder_emits_bootstrap_gallery_with_one_embedding(tmp_path: Path) -> None:
    sample_path = tmp_path / "face.jpg"
    assert cv2.imwrite(str(sample_path), np.zeros((32, 32, 3), dtype=np.uint8))
    sample_sha256 = hashlib.sha256(sample_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "agu.annotated-face-list.v1",
        "benchmark_disjoint": True,
        "enrollment_mode": "single_image_bootstrap",
        "annotation_status": "needs_review",
        "persons": [
            {
                "person_id": "player-001",
                "samples": [{"path": str(sample_path), "sha256": sample_sha256}],
            }
        ],
    }

    payload = build_face_gallery_payload(
        manifest,
        manifest_bytes=b"manifest",
        manifest_parent=tmp_path,
        adapter=_FakeAdapter(),
        single_image_bootstrap=True,
    )
    gallery = parse_face_gallery(payload)

    assert gallery.enrollment_mode == "single_image_bootstrap"
    assert payload["review_only"] is True
    assert gallery.entries[0].sample_count == 1


def test_gallery_builder_can_keep_missing_bootstrap_person_anonymous(tmp_path: Path) -> None:
    sample_path = tmp_path / "face.jpg"
    assert cv2.imwrite(str(sample_path), np.zeros((32, 32, 3), dtype=np.uint8))
    manifest = {
        "schema_version": "agu.annotated-face-list.v1",
        "benchmark_disjoint": True,
        "enrollment_mode": "single_image_bootstrap",
        "persons": [
            {"person_id": "face-008", "samples": [{"path": str(sample_path)}]},
            {"person_id": "face-009", "samples": [{"path": str(sample_path)}]},
        ],
    }

    payload = build_face_gallery_payload(
        manifest,
        manifest_bytes=b"manifest",
        manifest_parent=tmp_path,
        adapter=_MissingFaceAdapter(),
        single_image_bootstrap=True,
        allow_missing_bootstrap_persons=True,
    )

    assert [entry["person_id"] for entry in payload["entries"]] == ["face-009"]
    assert payload["enrollment_skipped_persons"] == [
        {
            "person_id": "face-008",
            "reason": "no_reliable_face_embedding",
            "runtime_identity": "unknown",
        }
    ]
