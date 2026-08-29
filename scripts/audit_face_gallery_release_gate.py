#!/usr/bin/env python3
"""Audit the final independent-evaluation gate before face-gallery release."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_gallery import (  # noqa: E402
    assess_face_gallery_coverage,
    parse_face_gallery,
)
from app.analysis.face_roster import parse_face_display_roster  # noqa: E402
from scripts.audit_face_identity_data_readiness import (  # noqa: E402
    parse_face_identity_data_readiness_report,
)

RELEASE_GATE_SCHEMA = "agu.face-gallery-release-gate.v1"
EVALUATION_SCHEMA = "agu.face-gallery-evaluation.v1"
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--readiness-report", type=Path, required=True)
    parser.add_argument("--evaluation-report", type=Path, required=True)
    parser.add_argument("--minimum-entry-quality", type=float, default=0.65)
    parser.add_argument("--minimum-known-recall", type=float, default=0.80)
    parser.add_argument("--maximum-false-accept-rate", type=float, default=0.05)
    parser.add_argument("--minimum-known-queries", type=int, default=20)
    parser.add_argument("--minimum-unknown-queries", type=int, default=20)
    parser.add_argument("--minimum-known-queries-per-person", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def audit_face_gallery_release_gate(
    gallery_payload: Mapping[str, Any],
    roster_payload: Mapping[str, Any],
    readiness_payload: Mapping[str, Any],
    evaluation_payload: Mapping[str, Any],
    *,
    minimum_entry_quality: float = 0.65,
    minimum_known_recall: float = 0.80,
    maximum_false_accept_rate: float = 0.05,
    minimum_known_queries: int = 20,
    minimum_unknown_queries: int = 20,
    minimum_known_queries_per_person: int = 2,
) -> dict[str, Any]:
    """Return a sealed, fail-closed release receipt.

    This receipt is an audit artifact; it never changes a gallery or enables a
    service by itself.  Every input is bound by its existing content hash and
    formal evaluation output.
    """

    blockers: list[str] = []
    checks: dict[str, bool] = {}
    gallery = None
    roster = None
    readiness = None

    try:
        gallery = parse_face_gallery(gallery_payload)
        checks["gallery_hash_and_schema"] = True
    except (TypeError, ValueError) as exc:
        checks["gallery_hash_and_schema"] = False
        blockers.append(f"gallery_invalid:{exc}")

    try:
        roster = parse_face_display_roster(roster_payload)
        checks["roster_hash_and_schema"] = True
    except (TypeError, ValueError) as exc:
        checks["roster_hash_and_schema"] = False
        blockers.append(f"roster_invalid:{exc}")

    try:
        readiness = parse_face_identity_data_readiness_report(readiness_payload)
        checks["readiness_report"] = True
    except (TypeError, ValueError) as exc:
        checks["readiness_report"] = False
        blockers.append(f"readiness_invalid:{exc}")

    if gallery is not None:
        checks["production_enrollment_mode"] = gallery.enrollment_mode == "multi_sample"
        if not checks["production_enrollment_mode"]:
            blockers.append("gallery_enrollment_mode_is_not_multi_sample")
        checks["gallery_not_review_only"] = (
            gallery_payload.get("review_only") is False
            and gallery.review_only is False
        )
        if not checks["gallery_not_review_only"]:
            blockers.append("gallery_is_review_only")
        checks["gallery_source_hash_is_sha256"] = _is_sha256(gallery.source_manifest_sha256)
        if not checks["gallery_source_hash_is_sha256"]:
            blockers.append("gallery_source_manifest_hash_is_not_sha256")

    if gallery is not None and roster is not None:
        roster_ids = set(roster.display_names)
        gallery_ids = {entry.person_id for entry in gallery.entries}
        checks["roster_gallery_source_binding"] = (
            roster.source_manifest_sha256 == gallery.source_manifest_sha256
        )
        checks["roster_gallery_identity_coverage"] = roster_ids == gallery_ids
        if not checks["roster_gallery_source_binding"]:
            blockers.append("roster_source_does_not_match_gallery")
        if not checks["roster_gallery_identity_coverage"]:
            blockers.append("roster_and_gallery_person_ids_differ")
        try:
            coverage = assess_face_gallery_coverage(
                gallery,
                sorted(roster_ids),
                minimum_coverage=1.0,
                minimum_entry_quality=minimum_entry_quality,
            )
            checks["complete_quality_coverage"] = coverage.ready and not coverage.extra_person_ids
            if not checks["complete_quality_coverage"]:
                blockers.append("gallery_quality_coverage_is_incomplete")
        except (TypeError, ValueError) as exc:
            coverage = None
            checks["complete_quality_coverage"] = False
            blockers.append(f"coverage_invalid:{exc}")
    else:
        coverage = None
        checks["roster_gallery_source_binding"] = False
        checks["roster_gallery_identity_coverage"] = False
        checks["complete_quality_coverage"] = False

    if readiness is not None and gallery is not None:
        checks["readiness_gallery_source_binding"] = (
            readiness["enrollment_source_manifest_sha256"]
            == gallery.source_manifest_sha256.lower()
        )
        if not checks["readiness_gallery_source_binding"]:
            blockers.append("readiness_enrollment_source_does_not_match_gallery")
    else:
        checks["readiness_gallery_source_binding"] = False

    evaluation_checks, evaluation_blockers = _evaluate_report(
        evaluation_payload,
        gallery_sha256=gallery.gallery_sha256 if gallery is not None else None,
        model_id=gallery.model_id if gallery is not None else None,
        readiness=readiness,
        minimum_known_recall=minimum_known_recall,
        maximum_false_accept_rate=maximum_false_accept_rate,
        minimum_known_queries=minimum_known_queries,
        minimum_unknown_queries=minimum_unknown_queries,
        minimum_known_queries_per_person=minimum_known_queries_per_person,
    )
    checks.update(evaluation_checks)
    blockers.extend(evaluation_blockers)

    eligible = bool(checks) and all(checks.values()) and not blockers
    output: dict[str, Any] = {
        "schema_version": RELEASE_GATE_SCHEMA,
        "release_eligible": eligible,
        "runtime_promotion_allowed": eligible,
        "evidence_class": "formal_heldout_evaluation" if eligible else "review_only_gate_failed",
        "gallery_sha256": gallery.gallery_sha256 if gallery is not None else None,
        "gallery_model_id": gallery.model_id if gallery is not None else None,
        "gallery_source_manifest_sha256": (
            gallery.source_manifest_sha256 if gallery is not None else None
        ),
        "roster_sha256": roster.roster_sha256 if roster is not None else None,
        "readiness_report_sha256": readiness.get("readiness_sha256") if readiness else None,
        "evaluation_report_sha256": _canonical_sha256(evaluation_payload),
        "coverage": _coverage_payload(coverage),
        "checks": checks,
        "blockers": blockers,
        "notes": [
            "This receipt is an audit artifact and does not mutate or enable a runtime service.",
            "A target-video-derived or review-only gallery cannot pass this gate.",
        ],
        "release_gate_sha256": "",
    }
    output["release_gate_sha256"] = _canonical_sha256(output)
    return output


def main() -> int:
    args = parse_args()
    payloads = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (args.gallery, args.roster, args.readiness_report, args.evaluation_report)
    ]
    report = audit_face_gallery_release_gate(
        payloads[0],
        payloads[1],
        payloads[2],
        payloads[3],
        minimum_entry_quality=args.minimum_entry_quality,
        minimum_known_recall=args.minimum_known_recall,
        maximum_false_accept_rate=args.maximum_false_accept_rate,
        minimum_known_queries=args.minimum_known_queries,
        minimum_unknown_queries=args.minimum_unknown_queries,
        minimum_known_queries_per_person=args.minimum_known_queries_per_person,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["release_eligible"] else 2


def _evaluate_report(
    payload: Mapping[str, Any],
    *,
    gallery_sha256: str | None,
    model_id: str | None,
    readiness: Mapping[str, Any] | None,
    minimum_known_recall: float,
    maximum_false_accept_rate: float,
    minimum_known_queries: int,
    minimum_unknown_queries: int,
    minimum_known_queries_per_person: int,
) -> tuple[dict[str, bool], list[str]]:
    checks: dict[str, bool] = {}
    blockers: list[str] = []
    checks["evaluation_schema"] = payload.get("schema_version") == EVALUATION_SCHEMA
    if not checks["evaluation_schema"]:
        blockers.append("evaluation_schema_invalid")
    checks["evaluation_is_heldout"] = payload.get("evaluation_split") == "heldout"
    if not checks["evaluation_is_heldout"]:
        blockers.append("evaluation_is_not_heldout")
    checks["evaluation_accepted"] = payload.get("accepted") is True
    if not checks["evaluation_accepted"]:
        blockers.append("evaluation_gate_not_accepted")
    checks["evaluation_gallery_binding"] = (
        gallery_sha256 is not None and payload.get("gallery_sha256") == gallery_sha256
    )
    if not checks["evaluation_gallery_binding"]:
        blockers.append("evaluation_gallery_binding_mismatch")
    checks["evaluation_model_binding"] = model_id is not None and payload.get("model_id") == model_id
    if not checks["evaluation_model_binding"]:
        blockers.append("evaluation_model_binding_mismatch")
    checks["evaluation_readiness_binding"] = (
        readiness is not None
        and payload.get("readiness_report_sha256") == readiness.get("readiness_sha256")
        and payload.get("query_source_manifest_sha256")
        == readiness.get("heldout_source_manifest_sha256")
    )
    if not checks["evaluation_readiness_binding"]:
        blockers.append("evaluation_readiness_binding_mismatch")

    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping):
        metrics = {}
    checks["evaluation_known_query_count"] = _at_least(metrics.get("known_query_count"), minimum_known_queries)
    checks["evaluation_unknown_query_count"] = _at_least(metrics.get("unknown_query_count"), minimum_unknown_queries)
    checks["evaluation_known_recall"] = _at_least(metrics.get("known_recall"), minimum_known_recall)
    checks["evaluation_false_accept_rate"] = _at_most(
        metrics.get("false_accept_rate"), maximum_false_accept_rate
    )
    checks["evaluation_per_person_coverage"] = (
        not metrics.get("missing_gallery_person_ids")
        and _at_least(metrics.get("minimum_known_queries_per_person"), minimum_known_queries_per_person)
    )
    if not checks["evaluation_known_query_count"]:
        blockers.append("evaluation_known_query_count")
    if not checks["evaluation_unknown_query_count"]:
        blockers.append("evaluation_unknown_query_count")
    if not checks["evaluation_known_recall"]:
        blockers.append("evaluation_known_recall")
    if not checks["evaluation_false_accept_rate"]:
        blockers.append("evaluation_false_accept_rate")
    if not checks["evaluation_per_person_coverage"]:
        blockers.append("evaluation_per_person_coverage")
    return checks, blockers


def _coverage_payload(coverage: Any) -> dict[str, Any] | None:
    if coverage is None:
        return None
    return {
        "expected_person_count": coverage.expected_person_count,
        "enrolled_person_count": coverage.enrolled_person_count,
        "covered_person_count": coverage.covered_person_count,
        "coverage": coverage.coverage,
        "missing_person_ids": list(coverage.missing_person_ids),
        "extra_person_ids": list(coverage.extra_person_ids),
        "low_quality_person_ids": list(coverage.low_quality_person_ids),
    }


def _at_least(value: object, minimum: float | int) -> bool:
    try:
        return float(value) >= float(minimum)
    except (TypeError, ValueError):
        return False


def _at_most(value: object, maximum: float | int) -> bool:
    try:
        return float(value) <= float(maximum)
    except (TypeError, ValueError):
        return False


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256(value: object) -> bool:
    return bool(_SHA256_RE.fullmatch(str(value or "").strip()))


if __name__ == "__main__":
    raise SystemExit(main())
