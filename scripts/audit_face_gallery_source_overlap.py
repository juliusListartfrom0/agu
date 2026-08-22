#!/usr/bin/env python3
"""Audit annotated enrollment sources against a hash-bound query manifest."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-manifest", type=Path, required=True)
    parser.add_argument(
        "--candidate-manifest",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument("--minimum-non-overlap-samples", type=int, default=2)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    query_payload = _load_query_manifest(args.query_manifest)
    query_hashes = {
        str(sample["sha256"]).strip().lower()
        for entry in query_payload["entries"]
        for sample in entry["samples"]
    }
    query_person_ids = {
        str(entry["expected_person_id"])
        for entry in query_payload["entries"]
        if entry.get("expected_person_id") is not None
    }
    reports = []
    for path in args.candidate_manifest:
        payload = _load_annotated_face_list(path)
        reports.append(
            audit_candidate_manifest(
                payload,
                manifest_path=path,
                query_hashes=query_hashes,
                query_person_ids=query_person_ids,
                minimum_non_overlap_samples=args.minimum_non_overlap_samples,
            )
        )
    result = {
        "schema_version": "agu.face-gallery-source-overlap-audit.v1",
        "query_manifest_sha256": _sha256_file(args.query_manifest),
        "query_sample_count": len(query_hashes),
        "query_known_person_count": len(query_person_ids),
        "minimum_non_overlap_samples": args.minimum_non_overlap_samples,
        "candidates": reports,
    }
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


def audit_candidate_manifest(
    payload: Mapping[str, Any],
    *,
    manifest_path: Path,
    query_hashes: set[str],
    query_person_ids: set[str],
    minimum_non_overlap_samples: int = 2,
) -> dict[str, Any]:
    """Return a deterministic, fail-closed source-overlap report."""

    if minimum_non_overlap_samples < 1:
        raise ValueError("minimum non-overlap sample count must be positive")
    persons = _persons(payload)
    person_reports = []
    all_hashes: list[str] = []
    for person in persons:
        person_id = _person_id(person)
        sample_hashes = []
        overlap_count = 0
        for raw_sample in person.get("samples") or []:
            sample = {"path": raw_sample} if isinstance(raw_sample, str) else dict(raw_sample)
            path = Path(str(sample.get("path") or "")).expanduser()
            if not path.is_absolute():
                path = manifest_path.parent / path
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"candidate sample must be a regular file: {path}")
            sample_sha256 = _sha256_file(path)
            sample_hashes.append(sample_sha256)
            all_hashes.append(sample_sha256)
            overlap_count += sample_sha256 in query_hashes
        non_overlap_count = len(sample_hashes) - overlap_count
        person_reports.append(
            {
                "person_id": person_id,
                "is_query_known_person": person_id in query_person_ids,
                "total_sample_count": len(sample_hashes),
                "query_hash_overlap_count": overlap_count,
                "non_overlap_sample_count": non_overlap_count,
                "eligible_at_minimum": non_overlap_count >= minimum_non_overlap_samples,
            }
        )
    if len(all_hashes) != len(set(all_hashes)):
        raise ValueError(f"candidate manifest contains duplicate sample content: {manifest_path}")
    known_reports = [item for item in person_reports if item["is_query_known_person"]]
    return {
        "manifest": str(manifest_path),
        "source_candidate_manifest_sha256": str(
            payload.get("source_candidate_manifest_sha256") or ""
        ),
        "person_count": len(person_reports),
        "sample_count": len(all_hashes),
        "query_hash_overlap_count": sum(item["query_hash_overlap_count"] for item in person_reports),
        "non_overlap_sample_count": sum(item["non_overlap_sample_count"] for item in person_reports),
        "known_person_count": len(known_reports),
        "known_persons_eligible_at_minimum": sum(
            item["eligible_at_minimum"] for item in known_reports
        ),
        "known_persons": known_reports,
    }


def _load_query_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != QUERY_MANIFEST_SCHEMA:
        raise ValueError(f"unsupported query manifest schema: {path}")
    if payload.get("benchmark_disjoint") is not True:
        raise ValueError(f"query manifest is not benchmark-disjoint: {path}")
    for entry in payload.get("entries") or []:
        for sample in entry.get("samples") or []:
            if not re.fullmatch(r"[0-9a-fA-F]{64}", str(sample.get("sha256") or "")):
                raise ValueError(f"query sample hash is invalid: {path}")
    return payload


def _load_annotated_face_list(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != ANNOTATED_FACE_LIST_SCHEMA:
        raise ValueError(f"unsupported annotated face list schema: {path}")
    if payload.get("benchmark_disjoint") is not True:
        raise ValueError(f"annotated face list is not benchmark-disjoint: {path}")
    _persons(payload)
    return payload


def _persons(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    persons = payload.get("persons")
    if not isinstance(persons, list) or not persons:
        raise ValueError("annotated face list persons must be a non-empty list")
    return [person for person in persons if isinstance(person, Mapping)]


def _person_id(person: Mapping[str, Any]) -> str:
    person_id = str(person.get("person_id") or "").strip()
    if not person_id:
        raise ValueError("annotated face person_id is required")
    return person_id


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
