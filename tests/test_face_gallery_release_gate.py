from __future__ import annotations

import pytest

from app.analysis.face_gallery import seal_face_gallery_payload
from app.analysis.face_roster import seal_face_display_roster_payload
from scripts.audit_face_gallery_release_gate import audit_face_gallery_release_gate
from scripts.audit_face_identity_data_readiness import seal_readiness_report_payload


def _inputs(*, review_only: bool = False, accepted: bool = True):
    source_sha = "a" * 64
    heldout_sha = "b" * 64
    gallery = seal_face_gallery_payload(
        {
            "model_id": "sface-test",
            "source_manifest_sha256": source_sha,
            "benchmark_disjoint": True,
            "enrollment_mode": "multi_sample",
            "review_only": review_only,
            "entries": [
                {
                    "person_id": "face-001",
                    "embedding": [1.0, 0.0],
                    "sample_count": 2,
                    "quality": 0.9,
                }
            ],
        }
    )
    roster = seal_face_display_roster_payload(
        {
            "source_manifest_sha256": source_sha,
            "persons": [{"person_id": "face-001", "display_name": "Alice"}],
        }
    )
    readiness = seal_readiness_report_payload(
        {
            "enrollment_source_manifest_sha256": source_sha,
            "heldout_source_manifest_sha256": heldout_sha,
            "enrollment_person_count": 1,
            "enrollment_sample_count": 2,
            "heldout_query_sample_count": 40,
            "known_query_count": 20,
            "unknown_query_count": 20,
            "known_query_counts_by_person": {"face-001": 20},
            "sample_hash_overlap_count": 0,
            "rights_ledger_sha256": "c" * 64,
            "checks": {"all_inputs_attested": True},
        }
    )
    evaluation = {
        "schema_version": "agu.face-gallery-evaluation.v1",
        "evaluation_split": "heldout",
        "accepted": accepted,
        "gallery_sha256": gallery["gallery_sha256"],
        "model_id": "sface-test",
        "readiness_report_sha256": readiness["readiness_sha256"],
        "query_source_manifest_sha256": heldout_sha,
        "metrics": {
            "known_query_count": 20,
            "unknown_query_count": 20,
            "known_recall": 0.9,
            "false_accept_rate": 0.0,
            "minimum_known_queries_per_person": 2,
            "missing_gallery_person_ids": [],
        },
    }
    return gallery, roster, readiness, evaluation


def test_release_gate_requires_all_independent_checks() -> None:
    report = audit_face_gallery_release_gate(*_inputs())

    assert report["release_eligible"] is True
    assert report["runtime_promotion_allowed"] is True
    assert report["evidence_class"] == "formal_heldout_evaluation"
    assert report["blockers"] == []
    assert report["release_gate_sha256"]


@pytest.mark.parametrize(
    "kwargs, blocker",
    [
        ({"review_only": True}, "gallery_is_review_only"),
        ({"accepted": False}, "evaluation_gate_not_accepted"),
    ],
)
def test_release_gate_fails_closed(kwargs, blocker: str) -> None:
    report = audit_face_gallery_release_gate(*_inputs(**kwargs))

    assert report["release_eligible"] is False
    assert report["runtime_promotion_allowed"] is False
    assert blocker in report["blockers"]
