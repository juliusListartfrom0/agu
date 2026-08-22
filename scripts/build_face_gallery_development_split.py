#!/usr/bin/env python3
"""Build a hash-bound development split for face-gallery calibration.

This utility only prepares role-labeled manifests.  It deliberately does not
claim capture-source independence: the known development queries may come
from the same annotated source as the enrollment gallery, but their sample
hashes are disjoint.  Use a separate held-out artifact for the final report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_gallery import load_face_gallery  # noqa: E402
from app.analysis.face_gallery_evaluation import (  # noqa: E402
    seal_face_gallery_query_manifest_payload,
)

ANNOTATED_FACE_LIST_SCHEMA = "agu.annotated-face-list.v1"
DEVELOPMENT_SOURCE_SCHEMA = "agu.face-gallery-development-source.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--known-manifest", type=Path, required=True)
    parser.add_argument(
        "--unknown-manifest",
        type=Path,
        action="append",
        required=True,
        help="Annotated face list(s) supplying unknown development queries.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--gallery",
        type=Path,
        help="Optional built gallery; when present, emit the sealed query manifest.",
    )
    parser.add_argument("--gallery-samples", type=int, default=2)
    parser.add_argument("--known-query-samples", type=int, default=2)
    parser.add_argument("--known-query-count", type=int, default=2)
    parser.add_argument("--unknown-query-count", type=int, default=20)
    parser.add_argument(
        "--exclude-known-person-id",
        action="append",
        default=[],
        help="Known IDs to exclude when the selected backend cannot form stable evidence.",
    )
    parser.add_argument(
        "--exclude-unknown-person-id",
        action="append",
        default=[],
        help="Unknown IDs to exclude when the selected backend cannot form stable evidence.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    known_payload = _load_annotated_face_list(args.known_manifest)
    unknown_payloads = [
        _load_annotated_face_list(path) for path in args.unknown_manifest
    ]
    gallery_payload, query_entries, source_manifest_sha256 = build_development_split(
        known_payload,
        unknown_payloads,
        known_manifest_sha256=_sha256_file(args.known_manifest),
        unknown_manifest_sha256s=[_sha256_file(path) for path in args.unknown_manifest],
        gallery_samples=args.gallery_samples,
        known_query_samples=args.known_query_samples,
        known_query_count=args.known_query_count,
        unknown_query_count=args.unknown_query_count,
        exclude_known_person_ids=args.exclude_known_person_id,
        exclude_unknown_person_ids=args.exclude_unknown_person_id,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gallery_manifest_path = args.output_dir / "development_gallery_annotated_face_list.json"
    gallery_manifest_path.write_text(
        json.dumps(gallery_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    result: dict[str, Any] = {
        "gallery_manifest": str(gallery_manifest_path),
        "gallery_person_count": len(gallery_payload["persons"]),
        "known_query_count": sum(
            1 for entry in query_entries if entry["expected_person_id"] is not None
        ),
        "unknown_query_count": sum(
            1 for entry in query_entries if entry["expected_person_id"] is None
        ),
        "source_manifest_sha256": source_manifest_sha256,
    }
    if args.gallery is not None:
        gallery = load_face_gallery(args.gallery)
        expected_gallery_source = _sha256_bytes(
            gallery_manifest_path.read_bytes()
        )
        if gallery.source_manifest_sha256 != expected_gallery_source:
            raise ValueError("built gallery does not match generated development manifest")
        query_payload = seal_face_gallery_query_manifest_payload(
            {
                "gallery_sha256": gallery.gallery_sha256,
                "model_id": gallery.model_id,
                "source_manifest_sha256": source_manifest_sha256,
                "evaluation_split": "development",
                "benchmark_disjoint": True,
                "entries": query_entries,
            }
        )
        query_manifest_path = args.output_dir / "development_query_manifest.json"
        query_manifest_path.write_text(
            json.dumps(query_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        result.update(
            {
                "query_manifest": str(query_manifest_path),
                "query_manifest_sha256": query_payload["manifest_sha256"],
                "gallery_sha256": gallery.gallery_sha256,
                "model_id": gallery.model_id,
            }
        )
    else:
        result["query_manifest"] = None
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_development_split(
    known_payload: Mapping[str, Any],
    unknown_payloads: Sequence[Mapping[str, Any]],
    *,
    known_manifest_sha256: str,
    unknown_manifest_sha256s: Sequence[str],
    gallery_samples: int = 2,
    known_query_samples: int = 2,
    known_query_count: int = 2,
    unknown_query_count: int = 20,
    exclude_known_person_ids: Sequence[str] = (),
    exclude_unknown_person_ids: Sequence[str] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Return a deterministic gallery manifest and development query entries."""

    if not all(
        value > 0
        for value in (
            gallery_samples,
            known_query_samples,
            known_query_count,
            unknown_query_count,
        )
    ):
        raise ValueError("split sizes must be positive")
    known_persons = _persons(known_payload)
    excluded_ids = {str(value).strip() for value in exclude_known_person_ids if str(value).strip()}
    excluded_unknown_ids = {
        str(value).strip()
        for value in exclude_unknown_person_ids
        if str(value).strip()
    }
    gallery_persons: list[dict[str, Any]] = []
    query_entries: list[dict[str, Any]] = []
    split_states: list[dict[str, Any]] = []
    for person in known_persons:
        person_id = _person_id(person)
        if person_id in excluded_ids:
            continue
        samples = list(person.get("samples") or [])
        max_query_count = (len(samples) - gallery_samples) // known_query_samples
        if max_query_count < known_query_count:
            continue
        gallery_persons.append(
            {
                "person_id": person_id,
                "team_id": person.get("team_id"),
                "samples": samples[:gallery_samples],
            }
        )
        split_states.append(
            {
                "person": person,
                "person_id": person_id,
                "remaining": samples[gallery_samples:],
                "max_query_count": max_query_count,
                "query_count": 0,
            }
        )
    for state in split_states:
        _append_known_query_entries(
            state,
            query_entries,
            known_query_samples=known_query_samples,
            target_count=known_query_count,
        )
    if not gallery_persons:
        raise ValueError("known manifest has no person with enough development samples")

    # Keep at least two queries per enrolled person, then use surplus crops from
    # high-support people to reach the global calibration minimum of 20 known
    # query entries without weakening the per-person gate.
    while sum(entry["expected_person_id"] is not None for entry in query_entries) < 20:
        candidates = [
            state
            for state in split_states
            if state["query_count"] < state["max_query_count"]
        ]
        if not candidates:
            break
        state = max(candidates, key=lambda item: (item["max_query_count"], item["person_id"]))
        _append_known_query_entries(
            state,
            query_entries,
            known_query_samples=known_query_samples,
            target_count=state["query_count"] + 1,
        )

    gallery_ids = {person["person_id"] for person in gallery_persons}
    seen_unknown_ids: set[str] = set()
    for payload in unknown_payloads:
        for person in _persons(payload):
            person_id = _person_id(person)
            if (
                person_id in gallery_ids
                or person_id in excluded_ids
                or person_id in excluded_unknown_ids
                or person_id in seen_unknown_ids
            ):
                continue
            samples = list(person.get("samples") or [])
            if len(samples) < 2:
                continue
            query_entries.append(
                _query_entry(
                    f"unknown-{len(seen_unknown_ids) + 1:02d}-{person_id}",
                    None,
                    None,
                    samples[:2],
                )
            )
            seen_unknown_ids.add(person_id)
            if len(seen_unknown_ids) >= unknown_query_count:
                break
        if len(seen_unknown_ids) >= unknown_query_count:
            break
    known_count = sum(entry["expected_person_id"] is not None for entry in query_entries)
    unknown_count = sum(entry["expected_person_id"] is None for entry in query_entries)
    if known_count < 20 or unknown_count < 20:
        raise ValueError(
            f"development split requires at least 20 known and 20 unknown queries; "
            f"got {known_count} known and {unknown_count} unknown"
        )
    source_payload = {
        "schema_version": DEVELOPMENT_SOURCE_SCHEMA,
        "known_manifest_sha256": known_manifest_sha256,
        "unknown_manifest_sha256s": list(unknown_manifest_sha256s),
        "gallery_person_ids": [person["person_id"] for person in gallery_persons],
        "known_query_count": known_count,
        "unknown_query_count": unknown_count,
        "gallery_samples_per_person": gallery_samples,
        "known_query_samples_per_entry": known_query_samples,
        "known_query_entries_per_person_minimum": known_query_count,
        "excluded_known_person_ids": sorted(excluded_ids),
        "excluded_unknown_person_ids": sorted(excluded_unknown_ids),
    }
    source_manifest_sha256 = _sha256_bytes(_canonical_json(source_payload))
    gallery_payload = {
        "schema_version": ANNOTATED_FACE_LIST_SCHEMA,
        "annotation_producer": "development-sample-disjoint-split",
        "benchmark_disjoint": True,
        "source_candidate_manifest_sha256": known_manifest_sha256,
        "source_candidate_manifest_sha256s": [known_manifest_sha256],
        "split_role": "development_gallery_enrollment",
        "persons": gallery_persons,
    }
    return gallery_payload, query_entries, source_manifest_sha256


def _load_annotated_face_list(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != ANNOTATED_FACE_LIST_SCHEMA:
        raise ValueError(f"unsupported annotated face list schema: {path}")
    if payload.get("benchmark_disjoint") is not True:
        raise ValueError(f"annotated face list is not benchmark-disjoint: {path}")
    persons = _persons(payload)
    for person in persons:
        normalized_samples = []
        for raw_sample in person.get("samples") or []:
            sample = {"path": raw_sample} if isinstance(raw_sample, str) else dict(raw_sample)
            sample_path = Path(str(sample.get("path") or "")).expanduser()
            if not sample_path.is_absolute():
                sample_path = path.parent / sample_path
            sample["path"] = str(sample_path.resolve())
            normalized_samples.append(sample)
        person["samples"] = normalized_samples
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


def _query_entry(
    query_id: str,
    expected_person_id: str | None,
    team_id: Any,
    samples: Sequence[Any],
) -> dict[str, Any]:
    if len(samples) < 2:
        raise ValueError(f"query {query_id} needs at least two samples")
    encoded_samples = []
    for raw_sample in samples:
        sample = {"path": raw_sample} if isinstance(raw_sample, str) else dict(raw_sample)
        path = Path(str(sample.get("path") or "")).expanduser()
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"query sample must be a regular file: {path}")
        encoded_samples.append(
            {
                "path": str(path),
                "sha256": _sha256_file(path),
                **({"bbox": sample["bbox"]} if sample.get("bbox") is not None else {}),
            }
        )
    return {
        "query_id": query_id,
        "expected_person_id": expected_person_id,
        "team_id": str(team_id).strip() if expected_person_id and team_id else None,
        "samples": encoded_samples,
    }


def _append_known_query_entries(
    state: dict[str, Any],
    query_entries: list[dict[str, Any]],
    *,
    known_query_samples: int,
    target_count: int,
) -> None:
    person = state["person"]
    person_id = state["person_id"]
    remaining = state["remaining"]
    while state["query_count"] < target_count:
        index = state["query_count"]
        chunk_start = index * known_query_samples
        chunk = remaining[chunk_start : chunk_start + known_query_samples]
        if len(chunk) < known_query_samples:
            raise ValueError(f"insufficient query samples for {person_id}")
        query_entries.append(
            _query_entry(
                f"known-{person_id}-{index + 1:02d}",
                person_id,
                person.get("team_id"),
                chunk,
            )
        )
        state["query_count"] += 1


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


if __name__ == "__main__":
    raise SystemExit(main())
