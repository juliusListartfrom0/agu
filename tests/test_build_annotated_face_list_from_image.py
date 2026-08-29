from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.build_annotated_face_list_from_image import build_artifacts
from app.analysis.face_roster import parse_face_display_roster


def test_build_artifacts_crops_only_explicitly_named_faces(tmp_path: Path) -> None:
    source_path = tmp_path / "roster.jpg"
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    image[20:60, 30:70] = (20, 80, 160)
    assert cv2.imwrite(str(source_path), image)
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    payload = {
        "schema_version": "agu.annotated-roster-image.v1",
        "benchmark_disjoint": True,
        "identity_only": True,
        "annotation_status": "needs_review",
        "source_image": {"path": str(source_path), "sha256": source_sha256},
        "persons": [
            {
                "person_id": "player-001",
                "display_name": "Alice",
                "face_bbox": [30, 20, 70, 60],
            }
        ],
    }

    annotated, roster_payload = build_artifacts(
        payload,
        crop_dir=tmp_path / "crops",
    )

    sample = annotated["persons"][0]["samples"][0]
    assert Path(sample["path"]).is_file()
    assert annotated["enrollment_mode"] == "single_image_bootstrap"
    assert annotated["annotation_status"] == "needs_review"
    assert annotated["manifest_sha256"]
    roster = parse_face_display_roster(roster_payload)
    assert roster.get("player-001") == "Alice"
    assert roster.source_manifest_sha256 == annotated["manifest_sha256"]


def test_build_artifacts_rejects_source_hash_mismatch(tmp_path: Path) -> None:
    source_path = tmp_path / "roster.jpg"
    assert cv2.imwrite(str(source_path), np.zeros((20, 20, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="source image hash mismatch"):
        build_artifacts(
            {
                "schema_version": "agu.annotated-roster-image.v1",
                "benchmark_disjoint": True,
                "identity_only": True,
            "source_image": {"path": str(source_path), "sha256": "0" * 64},
            "persons": [],
        },
            crop_dir=tmp_path / "crops",
        )
