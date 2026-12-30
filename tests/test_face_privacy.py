from __future__ import annotations

import pytest

from app.analysis.face_privacy import (
    FACE_IDENTITY_LOG_FORBIDDEN_FIELDS,
    parse_face_identity_retention_policy,
    redact_face_identity_log_message,
)
from scripts.audit_face_identity_retention_policy import audit_face_identity_retention_policy


def _policy_payload(*, policy_status: str = "proposed") -> dict[str, object]:
    artifact_classes = (
        "enrollment_source",
        "target_video",
        "heldout_query",
        "face_crops",
        "face_gallery",
        "review_pack",
        "analysis_results",
        "logs",
    )
    return {
        "schema_version": "agu.face-identity-retention-policy.v1",
        "policy_status": policy_status,
        "scope": "face_identity_analysis",
        "records": [
            {
                "artifact_class": artifact_class,
                "retention_days": 30 if artifact_class != "logs" else 14,
                "deletion_path": f"analysis_outputs/face_identity/{artifact_class}",
                "deletion_strategy": "move_to_trash_then_purge",
                "deletion_receipt_required": True,
                "contains_biometric_data": artifact_class
                in {"enrollment_source", "face_crops", "face_gallery", "review_pack"},
            }
            for artifact_class in artifact_classes
        ],
        "log_redaction": {
            "mode": "drop_or_hash",
            "identity_reference": "pseudonymous_person_id_only",
            "forbidden_fields": sorted(FACE_IDENTITY_LOG_FORBIDDEN_FIELDS),
            "source_paths": "redact_basename_and_parent_path",
        },
        "policy_sha256": "",
    }


def test_retention_policy_parser_accepts_sealed_policy() -> None:
    from app.analysis.face_privacy import seal_face_identity_retention_policy_payload

    payload = seal_face_identity_retention_policy_payload(_policy_payload())
    policy = parse_face_identity_retention_policy(payload)

    assert policy.policy_status == "proposed"
    assert set(policy.records) == {
        "enrollment_source",
        "target_video",
        "heldout_query",
        "face_crops",
        "face_gallery",
        "review_pack",
        "analysis_results",
        "logs",
    }


def test_retention_policy_rejects_unsafe_deletion_path() -> None:
    from app.analysis.face_privacy import seal_face_identity_retention_policy_payload

    payload = _policy_payload()
    payload["records"][0]["deletion_path"] = "../outside"  # type: ignore[index]
    sealed = seal_face_identity_retention_policy_payload(payload)

    with pytest.raises(ValueError, match="deletion path"):
        parse_face_identity_retention_policy(sealed)


def test_log_redaction_removes_sensitive_values() -> None:
    message = (
        "video=/opt/fixture/Movies/game.mov face_embedding=[0.1,0.2] "
        "gallery_display_name=FixturePlayer source_path=/private/input.jpg"
    )

    redacted = redact_face_identity_log_message(message)

    assert "game.mov" not in redacted
    assert "0.1" not in redacted
    assert "0.2" not in redacted
    assert "FixturePlayer" not in redacted
    assert "input.jpg" not in redacted
    assert "<redacted>" in redacted


def test_retention_audit_is_valid_but_proposed_policy_is_not_operational() -> None:
    from app.analysis.face_privacy import seal_face_identity_retention_policy_payload

    payload = seal_face_identity_retention_policy_payload(_policy_payload())
    report = audit_face_identity_retention_policy(payload)

    assert report["valid"] is True
    assert report["operationally_enforced"] is False
    assert report["blockers"] == ["policy_requires_owner_activation"]


def test_retention_audit_rejects_missing_required_artifact_class() -> None:
    from app.analysis.face_privacy import seal_face_identity_retention_policy_payload

    payload = _policy_payload()
    payload["records"] = payload["records"][:-1]  # type: ignore[index]
    sealed = seal_face_identity_retention_policy_payload(payload)
    report = audit_face_identity_retention_policy(sealed)

    assert report["valid"] is False
    assert any("required artifact classes" in item for item in report["blockers"])
