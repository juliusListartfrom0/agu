#!/usr/bin/env python3
"""Audit rights, provenance, and split independence before face evaluation."""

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


ANNOTATED_FACE_LIST_SCHEMA = "agu.annotated-face-list.v1"
QUERY_MANIFEST_SCHEMA = "agu.face-gallery-query-manifest.v1"
RIGHTS_LEDGER_SCHEMA = "agu.face-identity-rights-ledger.v1"
READINESS_SCHEMA = "agu.face-identity-data-readiness.v1"
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enrollment-manifest", type=Path, required=True)
    parser.add_argument("--heldout-query-manifest", type=Path, required=True)
    parser.add_argument("--rights-ledger", type=Path, required=True)
    parser.add_argument(
        "--enrollment-source-manifest-sha256",
        required=True,
        help="Hash of the independent enrollment source manifest recorded in the rights ledger.",
    )
    parser.add_argument("--minimum-known-query-count", type=int, default=20)
    parser.add_argument("--minimum-unknown-query-count", type=int, default=20)
    parser.add_argument("--minimum-known-queries-per-person", type=int, default=2)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def seal_rights_ledger_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a rights/label-provenance attestation without asserting its truth."""

    sealed = {
        **dict(payload),
        "schema_version": RIGHTS_LEDGER_SCHEMA,
        "ledger_sha256": "",
    }
    sealed["ledger_sha256"] = _canonical_sha256(sealed)
    return sealed


def seal_readiness_report_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a passing readiness report for the downstream held-out gate."""

    sealed = {
        **dict(payload),
        "schema_version": READINESS_SCHEMA,
        "ready": True,
        "evidence_class": "data_readiness_only",
        "runtime_promotion_allowed": False,
        "readiness_sha256": "",
    }
    sealed["readiness_sha256"] = _canonical_sha256(sealed)
    return sealed


def load_face_identity_data_readiness_report(path: str | Path) -> dict[str, Any]:
    """Load and validate a hash-sealed passing readiness report."""

    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    return parse_face_identity_data_readiness_report(payload)


def parse_face_identity_data_readiness_report(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an already loaded hash-sealed passing readiness report."""

    if not isinstance(payload, dict):
        raise ValueError("face identity readiness report must be a JSON object")
    if payload.get("schema_version") != READINESS_SCHEMA or payload.get("ready") is not True:
        raise ValueError("readiness report is not a passing face identity audit")
    if payload.get("evidence_class") != "data_readiness_only":
        raise ValueError("readiness report evidence class is invalid")
    if payload.get("runtime_promotion_allowed") is not False:
        raise ValueError("readiness report must forbid runtime promotion")
    claimed = _require_sha256(payload.get("readiness_sha256"), "readiness report hash")
    expected = _canonical_sha256({**payload, "readiness_sha256": ""})
    if claimed != expected:
        raise ValueError("readiness report hash mismatch")
    _require_sha256(
        payload.get("enrollment_source_manifest_sha256"),
        "readiness enrollment source manifest hash",
    )
    _require_sha256(
        payload.get("heldout_source_manifest_sha256"),
        "readiness held-out source manifest hash",
    )
    _require_sha256(payload.get("rights_ledger_sha256"), "readiness rights ledger hash")
    if payload.get("sample_hash_overlap_count") != 0:
        raise ValueError("readiness report contains sample hash overlap")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or not checks or not all(value is True for value in checks.values()):
        raise ValueError("readiness report checks are not all passing")
    known_counts = payload.get("known_query_counts_by_person")
    if not isinstance(known_counts, Mapping):
        raise ValueError("readiness report per-person query counts are required")
    return payload


def audit_face_identity_data_readiness(
    enrollment_payload: Mapping[str, Any],
    heldout_query_payload: Mapping[str, Any],
    rights_payload: Mapping[str, Any],
    *,
    enrollment_source_manifest_sha256: str,
    enrollment_sample_hashes: set[str] | None = None,
    heldout_query_sample_hashes: set[str] | None = None,
    minimum_known_query_count: int = 20,
    minimum_unknown_query_count: int = 20,
    minimum_known_queries_per_person: int = 2,
) -> dict[str, Any]:
    """Return a fail-closed preflight for a formal face identity benchmark.

    The rights ledger is an external attestation input.  This function checks
    its shape, hash, and required declarations; it does not independently
    determine whether a media license or identity label is legally valid.
    """

    for value, name in (
        (minimum_known_query_count, "minimum known query count"),
        (minimum_unknown_query_count, "minimum unknown query count"),
        (minimum_known_queries_per_person, "minimum known queries per person"),
    ):
        if value < 1:
            raise ValueError(f"{name} must be positive")

    enrollment_source_manifest_sha256 = _require_sha256(
        enrollment_source_manifest_sha256,
        "enrollment source manifest hash",
    )
    rights_by_role = _parse_rights_ledger(rights_payload)
    enrollment_person_ids, enrollment_hashes_from_payload = _parse_enrollment_manifest(
        enrollment_payload
    )
    enrollment_hashes = {
        _require_sha256(value, "enrollment sample hash")
        for value in (
            enrollment_sample_hashes
            if enrollment_sample_hashes is not None
            else enrollment_hashes_from_payload
        )
    }
    if not enrollment_hashes:
        raise ValueError("enrollment sample hashes are required")
    if enrollment_sample_hashes is not None and enrollment_hashes_from_payload:
        declared = {
            _require_sha256(value, "enrollment sample hash")
            for value in enrollment_hashes_from_payload
        }
        if not declared.issubset(enrollment_hashes):
            raise ValueError("enrollment sample hash declaration does not match files")

    query_source_manifest_sha256, query_entries, query_hashes_from_payload = _parse_query_manifest(
        heldout_query_payload,
        enrollment_person_ids,
    )
    query_hashes = {
        _require_sha256(value, "held-out query sample hash")
        for value in (
            heldout_query_sample_hashes
            if heldout_query_sample_hashes is not None
            else query_hashes_from_payload
        )
    }
    if not query_hashes:
        raise ValueError("held-out query sample hashes are required")
    if heldout_query_sample_hashes is not None and query_hashes_from_payload:
        declared = {
            _require_sha256(value, "held-out query sample hash")
            for value in query_hashes_from_payload
        }
        if declared != query_hashes:
            raise ValueError("held-out query sample hash declaration does not match files")

    if enrollment_source_manifest_sha256 == query_source_manifest_sha256:
        raise ValueError("enrollment and held-out source manifests must differ")
    overlap = enrollment_hashes.intersection(query_hashes)
    if overlap:
        raise ValueError(f"sample hash overlap between enrollment and held-out query: {len(overlap)}")

    enrollment_rights = rights_by_role.get("enrollment")
    heldout_rights = rights_by_role.get("heldout")
    if enrollment_rights is None or heldout_rights is None:
        raise ValueError("rights ledger must contain enrollment and heldout records")
    if enrollment_rights["source_manifest_sha256"] != enrollment_source_manifest_sha256:
        raise ValueError("enrollment rights record does not match source manifest")
    if heldout_rights["source_manifest_sha256"] != query_source_manifest_sha256:
        raise ValueError("held-out rights record does not match source manifest")

    known_counts = {
        person_id: 0 for person_id in sorted(enrollment_person_ids)
    }
    known_query_count = 0
    unknown_query_count = 0
    for entry in query_entries:
        expected_person_id = entry.get("expected_person_id")
        if expected_person_id is None:
            unknown_query_count += 1
        else:
            expected_person_id = str(expected_person_id).strip()
            known_query_count += 1
            known_counts[expected_person_id] += 1

    if known_query_count < minimum_known_query_count:
        raise ValueError(
            f"held-out known query count {known_query_count} is below "
            f"{minimum_known_query_count}"
        )
    if unknown_query_count < minimum_unknown_query_count:
        raise ValueError(
            f"held-out unknown query count {unknown_query_count} is below "
            f"{minimum_unknown_query_count}"
        )
    missing_people = sorted(
        person_id
        for person_id, count in known_counts.items()
        if count < minimum_known_queries_per_person
    )
    if missing_people:
        raise ValueError(
            "held-out known-query coverage is below the per-person minimum: "
            + ", ".join(missing_people)
        )

    return seal_readiness_report_payload(
        {
            "schema_version": READINESS_SCHEMA,
            "ready": True,
            "evidence_class": "data_readiness_only",
            "runtime_promotion_allowed": False,
            "enrollment_source_manifest_sha256": enrollment_source_manifest_sha256,
            "heldout_source_manifest_sha256": query_source_manifest_sha256,
            "enrollment_person_count": len(enrollment_person_ids),
            "enrollment_sample_count": len(enrollment_hashes),
            "heldout_query_sample_count": len(query_hashes),
            "known_query_count": known_query_count,
            "unknown_query_count": unknown_query_count,
            "known_query_counts_by_person": known_counts,
            "sample_hash_overlap_count": 0,
            "rights_ledger_sha256": str(rights_payload["ledger_sha256"]),
            "checks": {
                "enrollment_identity_manifest": True,
                "rights_cleared": True,
                "independent_source_manifests": True,
                "sample_hash_disjoint": True,
                "heldout_split": True,
                "heldout_labels_sealed_before_inference": True,
                "known_query_count": True,
                "unknown_query_count": True,
                "per_person_known_query_coverage": True,
            },
        }
    )


def main() -> int:
    args = parse_args()
    try:
        enrollment_payload = _load_json(args.enrollment_manifest)
        query_payload = _load_json(args.heldout_query_manifest)
        rights_payload = _load_json(args.rights_ledger)
        enrollment_hashes = _hash_enrollment_samples(args.enrollment_manifest, enrollment_payload)
        query_hashes = _hash_query_samples(args.heldout_query_manifest, query_payload)
        result = audit_face_identity_data_readiness(
            enrollment_payload,
            query_payload,
            rights_payload,
            enrollment_source_manifest_sha256=args.enrollment_source_manifest_sha256,
            enrollment_sample_hashes=enrollment_hashes,
            heldout_query_sample_hashes=query_hashes,
            minimum_known_query_count=args.minimum_known_query_count,
            minimum_unknown_query_count=args.minimum_unknown_query_count,
            minimum_known_queries_per_person=args.minimum_known_queries_per_person,
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        result = {
            "schema_version": READINESS_SCHEMA,
            "ready": False,
            "evidence_class": "data_readiness_only",
            "runtime_promotion_allowed": False,
            "error": str(exc),
        }
        exit_code = 2
    else:
        exit_code = 0

    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return exit_code


def _parse_rights_ledger(payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    if payload.get("schema_version") != RIGHTS_LEDGER_SCHEMA:
        raise ValueError("unsupported face identity rights ledger schema")
    claimed = str(payload.get("ledger_sha256") or "")
    expected = _canonical_sha256({**dict(payload), "ledger_sha256": ""})
    if not _is_sha256(claimed) or claimed.lower() != expected:
        raise ValueError("face identity rights ledger hash mismatch")
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("rights ledger records must be a non-empty list")
    result: dict[str, Mapping[str, Any]] = {}
    for raw in records:
        if not isinstance(raw, Mapping):
            raise ValueError("rights ledger records must be objects")
        role = str(raw.get("role") or "").strip()
        if role not in {"enrollment", "heldout"} or role in result:
            raise ValueError("rights ledger must have one enrollment and one heldout record")
        source_manifest_sha256 = _require_sha256(
            raw.get("source_manifest_sha256"),
            f"{role} source manifest hash",
        )
        if raw.get("rights_cleared") is not True:
            raise ValueError(f"{role} rights_cleared must be true")
        if not str(raw.get("rights_basis") or "").strip():
            raise ValueError(f"{role} rights_basis is required")
        if raw.get("identity_labels_verified") is not True:
            raise ValueError(f"{role} identity_labels_verified must be true")
        if str(raw.get("label_provenance") or "").strip() != "independent_reviewer":
            raise ValueError(f"{role} label_provenance must be independent_reviewer")
        if role == "heldout" and raw.get("labels_sealed_before_inference") is not True:
            raise ValueError("heldout labels_sealed_before_inference must be true")
        normalized = dict(raw)
        normalized["source_manifest_sha256"] = source_manifest_sha256
        result[role] = normalized
    return result


def _parse_enrollment_manifest(
    payload: Mapping[str, Any],
) -> tuple[set[str], set[str]]:
    if payload.get("schema_version") != ANNOTATED_FACE_LIST_SCHEMA:
        raise ValueError("enrollment must be a benchmark-disjoint annotated face list")
    if payload.get("benchmark_disjoint") is not True:
        raise ValueError("enrollment face list must be benchmark-disjoint")
    if payload.get("runtime_consumable") is True:
        raise ValueError("enrollment identity manifest must not be runtime-consumable")
    if payload.get("identity_verified") is False:
        raise ValueError("enrollment identity manifest is not identity-verified")
    if payload.get("source_role") not in {None, "benchmark_disjoint_enrollment"}:
        raise ValueError("target-video review candidates cannot be enrollment")
    persons = payload.get("persons")
    if not isinstance(persons, list) or not persons:
        raise ValueError("enrollment persons must be a non-empty list")
    person_ids: set[str] = set()
    sample_hashes: set[str] = set()
    for raw_person in persons:
        if not isinstance(raw_person, Mapping):
            raise ValueError("enrollment persons must be objects")
        person_id = str(raw_person.get("person_id") or "").strip()
        if not person_id or person_id in person_ids:
            raise ValueError("enrollment person IDs must be non-empty and unique")
        samples = raw_person.get("samples")
        if not isinstance(samples, list) or len(samples) < 2:
            raise ValueError(f"enrollment person {person_id} needs at least two samples")
        for raw_sample in samples:
            sample = {"path": raw_sample} if isinstance(raw_sample, str) else raw_sample
            if not isinstance(sample, Mapping) or not str(sample.get("path") or "").strip():
                raise ValueError(f"enrollment sample path is required for {person_id}")
            if sample.get("sha256") is not None:
                sample_hash = _require_sha256(sample.get("sha256"), "enrollment sample hash")
                if sample_hash in sample_hashes:
                    raise ValueError("enrollment sample hashes must be unique")
                sample_hashes.add(sample_hash)
        person_ids.add(person_id)
    return person_ids, sample_hashes


def _parse_query_manifest(
    payload: Mapping[str, Any],
    enrollment_person_ids: set[str],
) -> tuple[str, list[Mapping[str, Any]], set[str]]:
    if payload.get("schema_version") != QUERY_MANIFEST_SCHEMA:
        raise ValueError("held-out input must be a face gallery query manifest")
    if payload.get("benchmark_disjoint") is not True:
        raise ValueError("held-out query manifest must be benchmark-disjoint")
    claimed = str(payload.get("manifest_sha256") or "")
    expected = _canonical_sha256({**dict(payload), "manifest_sha256": ""})
    if not _is_sha256(claimed) or claimed.lower() != expected:
        raise ValueError("held-out query manifest hash mismatch")
    source_hash = _require_sha256(
        payload.get("source_manifest_sha256"),
        "held-out source manifest hash",
    )
    if str(payload.get("evaluation_split") or "").strip().lower() != "heldout":
        raise ValueError("formal readiness audit requires evaluation_split=heldout")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("held-out query entries must be a non-empty list")
    query_ids: set[str] = set()
    sample_hashes: set[str] = set()
    for raw_entry in entries:
        if not isinstance(raw_entry, Mapping):
            raise ValueError("held-out query entries must be objects")
        query_id = str(raw_entry.get("query_id") or "").strip()
        if not query_id or query_id in query_ids:
            raise ValueError("held-out query IDs must be non-empty and unique")
        query_ids.add(query_id)
        expected_person_id = raw_entry.get("expected_person_id")
        if expected_person_id is not None:
            expected_person_id = str(expected_person_id).strip()
            if expected_person_id not in enrollment_person_ids:
                raise ValueError(f"held-out query names unknown person: {query_id}")
        samples = raw_entry.get("samples")
        if not isinstance(samples, list) or len(samples) < 2:
            raise ValueError(f"held-out query {query_id} needs at least two samples")
        for raw_sample in samples:
            if not isinstance(raw_sample, Mapping):
                raise ValueError(f"held-out query samples must be objects: {query_id}")
            sample_hash = _require_sha256(raw_sample.get("sha256"), "held-out query sample hash")
            if sample_hash in sample_hashes:
                raise ValueError("held-out query sample hashes must be unique")
            sample_hashes.add(sample_hash)
    return source_hash, entries, sample_hashes


def _hash_enrollment_samples(path: Path, payload: Mapping[str, Any]) -> set[str]:
    hashes: set[str] = set()
    for person in payload.get("persons") or []:
        for raw_sample in person.get("samples") or []:
            sample = {"path": raw_sample} if isinstance(raw_sample, str) else raw_sample
            sample_path = _resolve_regular_file(path.parent, sample.get("path"))
            actual = _sha256_file(sample_path)
            declared = sample.get("sha256")
            if declared is not None and _require_sha256(declared, "enrollment sample hash") != actual:
                raise ValueError(f"enrollment sample hash mismatch: {sample_path}")
            if actual in hashes:
                raise ValueError("enrollment sample files contain duplicate content")
            hashes.add(actual)
    return hashes


def _hash_query_samples(path: Path, payload: Mapping[str, Any]) -> set[str]:
    hashes: set[str] = set()
    for entry in payload.get("entries") or []:
        for raw_sample in entry.get("samples") or []:
            sample_path = _resolve_regular_file(path.parent, raw_sample.get("path"))
            declared = _require_sha256(raw_sample.get("sha256"), "held-out query sample hash")
            actual = _sha256_file(sample_path)
            if declared != actual:
                raise ValueError(f"held-out query sample hash mismatch: {sample_path}")
            if actual in hashes:
                raise ValueError("held-out query files contain duplicate content")
            hashes.add(actual)
    return hashes


def _resolve_regular_file(parent: Path, raw_path: object) -> Path:
    value = str(raw_path or "").strip()
    if not value or "\x00" in value:
        raise ValueError("sample path is invalid")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = parent / path
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"sample must be a regular non-symlink file: {path}")
    return path


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: object, field: str) -> str:
    normalized = str(value or "").strip().lower()
    if not _is_sha256(normalized):
        raise ValueError(f"{field} must be a SHA-256 hex string")
    return normalized


def _is_sha256(value: object) -> bool:
    return bool(_SHA256_RE.fullmatch(str(value or "").strip()))


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
