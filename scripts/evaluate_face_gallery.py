#!/usr/bin/env python3
"""Evaluate a sealed held-out face-gallery query artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_gallery import load_face_gallery  # noqa: E402
from app.analysis.face_gallery_evaluation import (  # noqa: E402
    evaluate_face_gallery_queries,
    load_face_gallery_query_artifact,
)
from scripts.audit_face_identity_data_readiness import (  # noqa: E402
    load_face_identity_data_readiness_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument(
        "--readiness-report",
        type=Path,
        help="Required for held-out evaluation; output of the face identity readiness audit.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--similarity-threshold", type=float, default=0.45)
    parser.add_argument("--minimum-margin", type=float, default=0.08)
    parser.add_argument("--minimum-entry-quality", type=float, default=0.65)
    parser.add_argument("--minimum-query-quality", type=float, default=0.65)
    parser.add_argument("--minimum-known-recall", type=float, default=0.80)
    parser.add_argument("--maximum-false-accept-rate", type=float, default=0.05)
    parser.add_argument(
        "--minimum-known-queries",
        type=int,
        default=20,
        help="Minimum labeled known-person queries required by the gate (default: 20)",
    )
    parser.add_argument(
        "--minimum-unknown-queries",
        type=int,
        default=20,
        help="Minimum labeled unknown-person queries required by the gate (default: 20)",
    )
    parser.add_argument("--minimum-known-queries-per-person", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gallery = load_face_gallery(args.gallery)
    artifact = load_face_gallery_query_artifact(args.queries, gallery)
    readiness_report = None
    if artifact.evaluation_split == "heldout":
        if args.readiness_report is None:
            raise ValueError("held-out face evaluation requires a readiness report")
        readiness_report = load_face_identity_data_readiness_report(args.readiness_report)
        _validate_readiness_binding(
            readiness_report,
            gallery_source_manifest_sha256=gallery.source_manifest_sha256,
            heldout_source_manifest_sha256=artifact.source_manifest_sha256,
            gallery_person_ids={entry.person_id for entry in gallery.entries},
            minimum_known_queries=args.minimum_known_queries,
            minimum_unknown_queries=args.minimum_unknown_queries,
            minimum_known_queries_per_person=args.minimum_known_queries_per_person,
        )
    result = evaluate_face_gallery_queries(
        gallery,
        artifact.queries,
        similarity_threshold=args.similarity_threshold,
        minimum_margin=args.minimum_margin,
        minimum_entry_quality=args.minimum_entry_quality,
        minimum_query_quality=args.minimum_query_quality,
        minimum_known_recall=args.minimum_known_recall,
        maximum_false_accept_rate=args.maximum_false_accept_rate,
        minimum_known_queries=args.minimum_known_queries,
        minimum_unknown_queries=args.minimum_unknown_queries,
        minimum_known_queries_per_person=args.minimum_known_queries_per_person,
    )
    result.update(
        {
            "evaluation_split": artifact.evaluation_split,
            "query_artifact_sha256": artifact.artifact_sha256,
            "query_manifest_sha256": artifact.query_manifest_sha256,
            "query_source_manifest_sha256": artifact.source_manifest_sha256,
            "readiness_report_sha256": (
                readiness_report["readiness_sha256"] if readiness_report is not None else None
            ),
            "readiness_rights_ledger_sha256": (
                readiness_report["rights_ledger_sha256"] if readiness_report is not None else None
            ),
        }
    )
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if result["accepted"] else 2


def _validate_readiness_binding(
    report: dict[str, object],
    *,
    gallery_source_manifest_sha256: str,
    heldout_source_manifest_sha256: str,
    gallery_person_ids: set[str],
    minimum_known_queries: int,
    minimum_unknown_queries: int,
    minimum_known_queries_per_person: int,
) -> None:
    if report.get("enrollment_source_manifest_sha256") != gallery_source_manifest_sha256.lower():
        raise ValueError("readiness enrollment source does not match gallery")
    if report.get("heldout_source_manifest_sha256") != heldout_source_manifest_sha256.lower():
        raise ValueError("readiness held-out source does not match query artifact")
    if int(report.get("known_query_count") or 0) < minimum_known_queries:
        raise ValueError("readiness report known-query count is below evaluation gate")
    if int(report.get("unknown_query_count") or 0) < minimum_unknown_queries:
        raise ValueError("readiness report unknown-query count is below evaluation gate")
    counts = report.get("known_query_counts_by_person")
    if not isinstance(counts, dict):
        raise ValueError("readiness report per-person query counts are invalid")
    missing = sorted(
        person_id
        for person_id in gallery_person_ids
        if int(counts.get(person_id) or 0) < minimum_known_queries_per_person
    )
    if missing:
        raise ValueError(
            "readiness report lacks per-person held-out coverage: " + ", ".join(missing)
        )


if __name__ == "__main__":
    raise SystemExit(main())
