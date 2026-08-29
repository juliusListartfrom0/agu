"""Local privacy contracts for face-identity analysis artifacts and logs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

RETENTION_POLICY_SCHEMA = "agu.face-identity-retention-policy.v1"
REQUIRED_ARTIFACT_CLASSES = (
    "enrollment_source",
    "target_video",
    "heldout_query",
    "face_crops",
    "face_gallery",
    "review_pack",
    "analysis_results",
    "logs",
)
ALLOWED_POLICY_STATUSES = frozenset({"proposed", "active"})
ALLOWED_DELETION_STRATEGIES = frozenset({"move_to_trash_then_purge"})
FACE_IDENTITY_LOG_FORBIDDEN_FIELDS = frozenset(
    {
        "face_embedding",
        "face_embeddings",
        "face_crop",
        "face_crops",
        "display_name",
        "gallery_display_name",
        "source_path",
        "source_paths",
        "source_media",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SENSITIVE_LOG_VALUE_RE = re.compile(
    r"(?P<key>face_embeddings?|face_crops?|display_name|gallery_display_name|"
    r"source_path|source_paths|source_media|video)=(?P<value>\"[^\"]*\"|\[[^\]]*\]|[^\s,]+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FaceIdentityRetentionRecord:
    artifact_class: str
    retention_days: int
    deletion_path: str
    deletion_strategy: str
    deletion_receipt_required: bool
    contains_biometric_data: bool


@dataclass(frozen=True)
class FaceIdentityRetentionPolicy:
    policy_status: str
    scope: str
    records: dict[str, FaceIdentityRetentionRecord]
    forbidden_log_fields: frozenset[str]
    policy_sha256: str


def seal_face_identity_retention_policy_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Add the policy schema and content hash without activating the policy."""

    sealed = {
        **dict(payload),
        "schema_version": RETENTION_POLICY_SCHEMA,
        "policy_sha256": "",
    }
    sealed["policy_sha256"] = _canonical_sha256(sealed)
    return sealed


def load_face_identity_retention_policy(path: str | Path) -> FaceIdentityRetentionPolicy:
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    return parse_face_identity_retention_policy(payload)


def parse_face_identity_retention_policy(
    payload: Mapping[str, Any],
) -> FaceIdentityRetentionPolicy:
    if not isinstance(payload, Mapping):
        raise ValueError("face identity retention policy must be a JSON object")
    if payload.get("schema_version") != RETENTION_POLICY_SCHEMA:
        raise ValueError("unsupported face identity retention policy schema")
    policy_status = str(payload.get("policy_status") or "").strip().lower()
    if policy_status not in ALLOWED_POLICY_STATUSES:
        raise ValueError("face identity retention policy status is invalid")
    if policy_status == "active":
        if not str(payload.get("owner_activation_ref") or "").strip():
            raise ValueError("active retention policy requires owner_activation_ref")
        if not str(payload.get("activated_at") or "").strip():
            raise ValueError("active retention policy requires activated_at")
    scope = str(payload.get("scope") or "").strip()
    if not scope:
        raise ValueError("face identity retention policy scope is required")
    claimed_sha256 = str(payload.get("policy_sha256") or "").strip().lower()
    if not _SHA256_RE.fullmatch(claimed_sha256):
        raise ValueError("face identity retention policy hash is required")
    if claimed_sha256 != _canonical_sha256({**dict(payload), "policy_sha256": ""}):
        raise ValueError("face identity retention policy hash mismatch")

    raw_records = payload.get("records")
    if not isinstance(raw_records, list):
        raise ValueError("face identity retention policy records are required")
    records: dict[str, FaceIdentityRetentionRecord] = {}
    for raw in raw_records:
        if not isinstance(raw, Mapping):
            raise ValueError("face identity retention records must be objects")
        artifact_class = str(raw.get("artifact_class") or "").strip()
        if artifact_class in records:
            raise ValueError(f"duplicate retention artifact class: {artifact_class}")
        if artifact_class not in REQUIRED_ARTIFACT_CLASSES:
            raise ValueError(f"unsupported retention artifact class: {artifact_class}")
        try:
            retention_days = int(raw.get("retention_days"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"retention days are invalid for {artifact_class}") from exc
        if retention_days < 1 or retention_days > 3650:
            raise ValueError(f"retention days are outside the allowed range for {artifact_class}")
        deletion_path = _safe_relative_path(raw.get("deletion_path"), artifact_class)
        deletion_strategy = str(raw.get("deletion_strategy") or "").strip()
        if deletion_strategy not in ALLOWED_DELETION_STRATEGIES:
            raise ValueError(f"deletion strategy is invalid for {artifact_class}")
        if raw.get("deletion_receipt_required") is not True:
            raise ValueError(f"deletion receipt is required for {artifact_class}")
        if not isinstance(raw.get("contains_biometric_data"), bool):
            raise ValueError(f"biometric-data declaration is required for {artifact_class}")
        records[artifact_class] = FaceIdentityRetentionRecord(
            artifact_class=artifact_class,
            retention_days=retention_days,
            deletion_path=deletion_path,
            deletion_strategy=deletion_strategy,
            deletion_receipt_required=True,
            contains_biometric_data=bool(raw["contains_biometric_data"]),
        )

    missing_classes = sorted(set(REQUIRED_ARTIFACT_CLASSES) - set(records))
    if missing_classes:
        raise ValueError("required artifact classes are missing: " + ", ".join(missing_classes))

    log_redaction = payload.get("log_redaction")
    if not isinstance(log_redaction, Mapping):
        raise ValueError("face identity log redaction policy is required")
    if log_redaction.get("mode") != "drop_or_hash":
        raise ValueError("face identity log redaction mode must be drop_or_hash")
    if log_redaction.get("identity_reference") != "pseudonymous_person_id_only":
        raise ValueError("logs may contain only pseudonymous person IDs")
    forbidden_fields = {
        str(value).strip()
        for value in (log_redaction.get("forbidden_fields") or [])
        if str(value).strip()
    }
    if not FACE_IDENTITY_LOG_FORBIDDEN_FIELDS.issubset(forbidden_fields):
        raise ValueError("log redaction policy does not forbid all sensitive face fields")
    if log_redaction.get("source_paths") != "redact_basename_and_parent_path":
        raise ValueError("source path redaction policy is required")

    return FaceIdentityRetentionPolicy(
        policy_status=policy_status,
        scope=scope,
        records=records,
        forbidden_log_fields=frozenset(forbidden_fields),
        policy_sha256=claimed_sha256,
    )


def redact_face_identity_log_message(message: str) -> str:
    """Redact path and biometric values from progress/log messages.

    AGU result schemas may still contain identity evidence when explicitly
    requested. This helper is for operational log messages, where raw crops,
    embeddings, names, and source paths are never appropriate.
    """

    return _SENSITIVE_LOG_VALUE_RE.sub(
        lambda match: f"{match.group('key')}=<redacted>",
        str(message),
    )


def _safe_relative_path(value: Any, artifact_class: str) -> str:
    raw = str(value or "").strip()
    if not raw or "\\" in raw or ":" in raw:
        raise ValueError(f"deletion path is not a safe relative path for {artifact_class}")
    path = PurePosixPath(raw)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"deletion path is not a safe relative path for {artifact_class}")
    return path.as_posix()


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
