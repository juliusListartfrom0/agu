#!/usr/bin/env python3
"""Validate the retention, deletion, and log-redaction contract for face data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_privacy import (  # noqa: E402
    RETENTION_POLICY_SCHEMA,
    parse_face_identity_retention_policy,
)

AUDIT_SCHEMA = "agu.face-identity-retention-policy-audit.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def audit_face_identity_retention_policy(payload: Mapping[str, Any]) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    blockers: list[str] = []
    policy = None
    try:
        policy = parse_face_identity_retention_policy(payload)
        checks["schema_hash_and_contract"] = True
    except (TypeError, ValueError) as exc:
        checks["schema_hash_and_contract"] = False
        blockers.append(f"policy_invalid:{exc}")

    if policy is not None:
        checks["all_required_artifacts_have_retention"] = True
        checks["all_deletion_paths_are_relative"] = all(
            not record.deletion_path.startswith(("/", "~"))
            for record in policy.records.values()
        )
        checks["all_deletions_require_receipts"] = all(
            record.deletion_receipt_required for record in policy.records.values()
        )
        checks["biometric_artifacts_are_declared"] = all(
            policy.records[name].contains_biometric_data
            for name in ("enrollment_source", "face_crops", "face_gallery", "review_pack")
        )
        if not checks["all_deletion_paths_are_relative"]:
            blockers.append("deletion_path_is_not_relative")
        if not checks["all_deletions_require_receipts"]:
            blockers.append("deletion_receipt_is_missing")
        if not checks["biometric_artifacts_are_declared"]:
            blockers.append("biometric_artifact_declaration_is_incomplete")
        if policy.policy_status != "active":
            blockers.append("policy_requires_owner_activation")

    valid = bool(checks) and all(checks.values())
    operationally_enforced = valid and policy is not None and policy.policy_status == "active"
    report: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA,
        "policy_schema_version": RETENTION_POLICY_SCHEMA,
        "policy_sha256": policy.policy_sha256 if policy is not None else None,
        "valid": valid,
        "operationally_enforced": operationally_enforced,
        "checks": checks,
        "blockers": blockers,
        "notes": [
            "This audit validates a contract; it does not delete files or grant biometric-data rights.",
            "Owner activation is required before the policy is treated as operational.",
        ],
        "audit_sha256": "",
    }
    report["audit_sha256"] = _canonical_sha256(report)
    return report


def main() -> int:
    args = parse_args()
    payload = json.loads(args.policy.read_text(encoding="utf-8"))
    report = audit_face_identity_retention_policy(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 2


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
