from __future__ import annotations

import hashlib
from pathlib import Path

from scripts.audit_face_gallery_source_overlap import audit_candidate_manifest


def test_audit_candidate_reports_known_overlap_and_non_overlap(tmp_path: Path):
    overlap = tmp_path / "overlap.jpg"
    clean = tmp_path / "clean.jpg"
    other = tmp_path / "other.jpg"
    overlap.write_bytes(b"overlap")
    clean.write_bytes(b"clean")
    other.write_bytes(b"other")

    report = audit_candidate_manifest(
        {
            "schema_version": "agu.annotated-face-list.v1",
            "benchmark_disjoint": True,
            "source_candidate_manifest_sha256": "a" * 64,
            "persons": [
                {
                    "person_id": "known",
                    "samples": [{"path": str(overlap)}, {"path": str(clean)}],
                },
                {"person_id": "other", "samples": [{"path": str(other)}]},
            ],
        },
        manifest_path=tmp_path / "candidate.json",
        query_hashes={hashlib.sha256(b"overlap").hexdigest()},
        query_person_ids={"known"},
    )

    assert report["query_hash_overlap_count"] == 1
    assert report["non_overlap_sample_count"] == 2
    assert report["known_persons_eligible_at_minimum"] == 0
    assert report["known_persons"][0]["non_overlap_sample_count"] == 1


def test_audit_rejects_duplicate_candidate_content(tmp_path: Path):
    sample_a = tmp_path / "a.jpg"
    sample_b = tmp_path / "b.jpg"
    sample_a.write_bytes(b"same")
    sample_b.write_bytes(b"same")

    try:
        audit_candidate_manifest(
            {
                "schema_version": "agu.annotated-face-list.v1",
                "benchmark_disjoint": True,
                "persons": [
                    {"person_id": "p1", "samples": [{"path": str(sample_a)}]},
                    {"person_id": "p2", "samples": [{"path": str(sample_b)}]},
                ],
            },
            manifest_path=tmp_path / "candidate.json",
            query_hashes=set(),
            query_person_ids=set(),
        )
    except ValueError as error:
        assert "duplicate sample content" in str(error)
    else:
        raise AssertionError("duplicate candidate content must fail closed")
