from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.analysis.face_gallery import load_face_gallery, seal_face_gallery_payload
from app.analysis.face_gallery_evaluation import parse_face_gallery_query_manifest_payload
from scripts.rebind_face_gallery_query_manifest import rebind_query_manifest_payload


def test_rebind_query_manifest_changes_model_binding_without_changing_crops(tmp_path: Path):
    gallery_sample = tmp_path / "gallery.jpg"
    query_samples = [tmp_path / "query-1.jpg", tmp_path / "query-2.jpg"]
    gallery_sample.write_bytes(b"gallery")
    query_samples[0].write_bytes(b"query-1")
    query_samples[1].write_bytes(b"query-2")

    gallery_payload = seal_face_gallery_payload(
        {
            "model_id": "facenet-test-v1",
            "benchmark_disjoint": True,
            "source_manifest_sha256": "a" * 64,
            "entries": [
                {
                    "person_id": "p1",
                    "team_id": "T",
                    "embedding": [1.0, 0.0],
                    "sample_count": 2,
                    "quality": 0.9,
                    "sample_sha256": [hashlib.sha256(b"gallery").hexdigest()],
                    "prototypes": [[1.0, 0.0]],
                    "prototype_qualities": [0.9],
                    "prototype_sample_counts": [2],
                }
            ],
        }
    )
    gallery_path = tmp_path / "gallery.json"
    gallery_path.write_text(json.dumps(gallery_payload), encoding="utf-8")
    gallery = load_face_gallery(gallery_path)

    source = {
        "schema_version": "agu.face-gallery-query-manifest.v1",
        "benchmark_disjoint": True,
        "source_manifest_sha256": "b" * 64,
        "evaluation_split": "heldout",
        "entries": [
            {
                "query_id": "q1",
                "expected_person_id": "p1",
                "team_id": "T",
                "samples": [
                    {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for path in query_samples
                ],
            }
        ],
    }

    rebound = rebind_query_manifest_payload(source, gallery)
    parsed = parse_face_gallery_query_manifest_payload(rebound, gallery)

    assert rebound["model_id"] == "facenet-test-v1"
    assert rebound["gallery_sha256"] == gallery.gallery_sha256
    assert parsed.evaluation_split == "heldout"
    assert len(parsed.entries) == 1
    assert len(parsed.entries[0].samples) == 2
