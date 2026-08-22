#!/usr/bin/env python3
"""Calibrate face-gallery thresholds on a labeled development query artifact."""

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
    calibrate_face_gallery_thresholds,
    load_face_gallery_query_artifact,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument(
        "--similarity-threshold-grid",
        default="0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75",
        help="Comma-separated development threshold grid in [0,1]",
    )
    parser.add_argument(
        "--minimum-margin-grid",
        default="0.00,0.04,0.08,0.12,0.16,0.20,0.24",
        help="Comma-separated development margin grid in [0,1]",
    )
    parser.add_argument("--minimum-entry-quality", type=float, default=0.65)
    parser.add_argument("--minimum-query-quality", type=float, default=0.65)
    parser.add_argument("--minimum-known-recall", type=float, default=0.80)
    parser.add_argument("--maximum-false-accept-rate", type=float, default=0.05)
    parser.add_argument("--minimum-known-queries", type=int, default=20)
    parser.add_argument("--minimum-unknown-queries", type=int, default=20)
    parser.add_argument("--minimum-known-queries-per-person", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gallery = load_face_gallery(args.gallery)
    artifact = load_face_gallery_query_artifact(args.queries, gallery)
    if artifact.evaluation_split != "development":
        raise ValueError("face gallery calibration requires evaluation_split=development")
    result = calibrate_face_gallery_thresholds(
        gallery,
        artifact.queries,
        evaluation_split=artifact.evaluation_split,
        similarity_thresholds=_parse_grid(args.similarity_threshold_grid, "similarity threshold"),
        minimum_margins=_parse_grid(args.minimum_margin_grid, "minimum margin"),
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
            "input_role": "development_only",
            "query_artifact_sha256": artifact.artifact_sha256,
            "query_manifest_sha256": artifact.query_manifest_sha256,
            "query_source_manifest_sha256": artifact.source_manifest_sha256,
        }
    )
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if result["selected"]["accepted"] else 2


def _parse_grid(raw: str, label: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in str(raw).split(",") if item.strip())
    if not values:
        raise ValueError(f"{label} grid is empty")
    return values


if __name__ == "__main__":
    raise SystemExit(main())
