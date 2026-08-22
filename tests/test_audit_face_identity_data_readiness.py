from __future__ import annotations

import hashlib
import json
import sys

import pytest

from scripts.audit_face_identity_data_readiness import (
    audit_face_identity_data_readiness,
    main,
    seal_rights_ledger_payload,
)

ENROLLMENT_SOURCE_SHA = "a" * 64
HELDOUT_SOURCE_SHA = "b" * 64


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _enrollment_payload(sample_hashes: list[str] | None = None) -> dict[str, object]:
    hashes = sample_hashes or [_sha(f"enrollment-{value}".encode()) for value in "abc"]
    return {
        "schema_version": "agu.annotated-face-list.v1",
        "benchmark_disjoint": True,
        "annotation_producer": "independent_reviewer",
        "persons": [
            {
                "person_id": "person-1",
                "samples": [{"path": f"p1-{index}.jpg", "sha256": value} for index, value in enumerate(hashes)],
            },
            {
                "person_id": "person-2",
                "samples":[
                    {"path": f"p2-{index}.jpg", "sha256": _sha(f"person-2-{index}".encode())}
                    for index in range(3)
                ],
            },
        ],
    }


def _query_payload(
    *,
    expected_person_ids: list[str | None] | None = None,
    sample_hashes: list[str] | None = None,
) -> dict[str, object]:
    labels = expected_person_ids or (["person-1"] * 10 + ["person-2"] * 10 + [None] * 20)
    hashes = sample_hashes or [
        _sha(f"query-{index}".encode()) for index in range(len(labels) * 2)
    ]
    entries = []
    for index, expected_person_id in enumerate(labels):
        entries.append(
            {
                "query_id": f"query-{index:02d}",
                "expected_person_id": expected_person_id,
                "samples": [
                    {"path": f"query-{index:02d}-0.jpg", "sha256": hashes[index * 2]},
                    {"path": f"query-{index:02d}-1.jpg", "sha256": hashes[index * 2 + 1]},
                ],
            }
        )
    payload = {
        "schema_version": "agu.face-gallery-query-manifest.v1",
        "gallery_sha256": "c" * 64,
        "model_id": "test-model",
        "source_manifest_sha256": HELDOUT_SOURCE_SHA,
        "evaluation_split": "heldout",
        "benchmark_disjoint": True,
        "entries": entries,
        "manifest_sha256": "",
    }
    payload["manifest_sha256"] = _canonical_sha256(payload)
    return payload


def _rights_payload(
    *,
    heldout_labels_sealed: bool = True,
    rights_cleared: bool = True,
) -> dict[str, object]:
    return seal_rights_ledger_payload(
        {
            "records": [
                {
                    "role": "enrollment",
                    "source_manifest_sha256": ENROLLMENT_SOURCE_SHA,
                    "rights_cleared": rights_cleared,
                    "rights_basis": "written_owner_permission",
                    "identity_labels_verified": True,
                    "label_provenance": "independent_reviewer",
                },
                {
                    "role": "heldout",
                    "source_manifest_sha256": HELDOUT_SOURCE_SHA,
                    "rights_cleared": rights_cleared,
                    "rights_basis": "written_owner_permission",
                    "identity_labels_verified": True,
                    "label_provenance": "independent_reviewer",
                    "labels_sealed_before_inference": heldout_labels_sealed,
                },
            ]
        }
    )


def _all_enrollment_hashes() -> set[str]:
    return {
        *(_sha(f"enrollment-{value}".encode()) for value in "abc"),
        *(_sha(f"person-2-{index}".encode()) for index in range(3)),
    }


def _canonical_sha256(payload: object) -> str:
    import json

    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def test_readiness_audit_accepts_rights_cleared_hash_disjoint_heldout() -> None:
    result = audit_face_identity_data_readiness(
        _enrollment_payload(),
        _query_payload(),
        _rights_payload(),
        enrollment_source_manifest_sha256=ENROLLMENT_SOURCE_SHA,
        enrollment_sample_hashes=_all_enrollment_hashes(),
    )

    assert result["ready"] is True
    assert result["runtime_promotion_allowed"] is False
    assert result["known_query_count"] == 20
    assert result["unknown_query_count"] == 20
    assert result["known_query_counts_by_person"] == {"person-1": 10, "person-2": 10}
    assert result["sample_hash_overlap_count"] == 0


def test_readiness_audit_rejects_target_video_candidate_as_enrollment() -> None:
    payload = {
        "schema_version": "agu.face-enrollment-candidates.v1",
        "source_role": "target_video_review_only",
        "benchmark_disjoint": False,
        "runtime_consumable": False,
        "identity_verified": False,
        "identity_assignment": "none",
    }

    with pytest.raises(ValueError, match="annotated face list"):
        audit_face_identity_data_readiness(
            payload,
            _query_payload(),
            _rights_payload(),
            enrollment_source_manifest_sha256=ENROLLMENT_SOURCE_SHA,
            enrollment_sample_hashes=set(),
        )


def test_readiness_audit_rejects_sample_hash_overlap() -> None:
    with pytest.raises(ValueError, match="sample hash overlap"):
        audit_face_identity_data_readiness(
            _enrollment_payload(),
            _query_payload(
                sample_hashes=[
                    _sha(b"enrollment-a")
                ] + [_sha(f"query-{index}".encode()) for index in range(1, 80)]
            ),
            _rights_payload(),
            enrollment_source_manifest_sha256=ENROLLMENT_SOURCE_SHA,
            enrollment_sample_hashes=_all_enrollment_hashes(),
        )


def test_readiness_audit_normalizes_known_query_person_ids() -> None:
    payload = _query_payload()
    payload["entries"][0]["expected_person_id"] = " person-1 "
    payload["manifest_sha256"] = _canonical_sha256({**payload, "manifest_sha256": ""})

    result = audit_face_identity_data_readiness(
        _enrollment_payload(),
        payload,
        _rights_payload(),
        enrollment_source_manifest_sha256=ENROLLMENT_SOURCE_SHA,
        enrollment_sample_hashes=_all_enrollment_hashes(),
    )

    assert result["known_query_counts_by_person"]["person-1"] == 10


def test_readiness_audit_requires_independent_sealed_heldout_labels() -> None:
    with pytest.raises(ValueError, match="labels_sealed_before_inference"):
        audit_face_identity_data_readiness(
            _enrollment_payload(),
            _query_payload(),
            _rights_payload(heldout_labels_sealed=False),
            enrollment_source_manifest_sha256=ENROLLMENT_SOURCE_SHA,
            enrollment_sample_hashes=_all_enrollment_hashes(),
        )


def test_readiness_audit_requires_rights_cleared_sources() -> None:
    with pytest.raises(ValueError, match="rights_cleared"):
        audit_face_identity_data_readiness(
            _enrollment_payload(),
            _query_payload(),
            _rights_payload(rights_cleared=False),
            enrollment_source_manifest_sha256=ENROLLMENT_SOURCE_SHA,
            enrollment_sample_hashes=_all_enrollment_hashes(),
        )


def test_readiness_audit_rejects_enrollment_without_sample_hashes() -> None:
    payload = _enrollment_payload()
    for person in payload["persons"]:
        for sample in person["samples"]:
            sample.pop("sha256")

    with pytest.raises(ValueError, match="enrollment sample hashes are required"):
        audit_face_identity_data_readiness(
            payload,
            _query_payload(),
            _rights_payload(),
            enrollment_source_manifest_sha256=ENROLLMENT_SOURCE_SHA,
        )


def test_readiness_cli_binds_declared_hashes_to_real_files(tmp_path, monkeypatch) -> None:
    enrollment = _enrollment_payload()
    for person_index, person in enumerate(enrollment["persons"], start=1):
        for sample_index, sample in enumerate(person["samples"], start=1):
            content = f"enrollment-{person_index}-{sample_index}".encode()
            sample_path = tmp_path / f"enrollment-{person_index}-{sample_index}.jpg"
            sample_path.write_bytes(content)
            sample["path"] = sample_path.name
            sample["sha256"] = _sha(content)

    query = _query_payload()
    for entry_index, entry in enumerate(query["entries"]):
        for sample_index, sample in enumerate(entry["samples"]):
            content = f"query-{entry_index}-{sample_index}".encode()
            sample_path = tmp_path / f"query-{entry_index}-{sample_index}.jpg"
            sample_path.write_bytes(content)
            sample["path"] = sample_path.name
            sample["sha256"] = _sha(content)
    query["manifest_sha256"] = _canonical_sha256({**query, "manifest_sha256": ""})

    enrollment_path = tmp_path / "enrollment.json"
    query_path = tmp_path / "heldout.json"
    rights_path = tmp_path / "rights.json"
    output_path = tmp_path / "readiness.json"
    enrollment_path.write_text(json.dumps(enrollment), encoding="utf-8")
    query_path.write_text(json.dumps(query), encoding="utf-8")
    rights_path.write_text(json.dumps(_rights_payload()), encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_face_identity_data_readiness",
            "--enrollment-manifest",
            str(enrollment_path),
            "--heldout-query-manifest",
            str(query_path),
            "--rights-ledger",
            str(rights_path),
            "--enrollment-source-manifest-sha256",
            ENROLLMENT_SOURCE_SHA,
            "--output",
            str(output_path),
        ],
    )

    assert main() == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["ready"] is True
    assert report["enrollment_sample_count"] == 6
    assert report["heldout_query_sample_count"] == 80
