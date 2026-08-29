#!/usr/bin/env python3
"""Convert a reviewed face-label image into a hash-bound face-list artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_roster import seal_face_display_roster_payload  # noqa: E402

ANNOTATED_IMAGE_SCHEMA = "agu.annotated-roster-image.v1"
ANNOTATED_FACE_LIST_SCHEMA = "agu.annotated-face-list.v1"
_SAFE_PERSON_ID = re.compile(r"[A-Za-z0-9_-]+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-roster", type=Path, required=True)
    parser.add_argument("--crop-dir", type=Path, required=True)
    parser.add_argument("--padding-ratio", type=float, default=0.35)
    return parser.parse_args()


def build_artifacts(
    annotation_payload: Mapping[str, Any],
    *,
    crop_dir: Path,
    padding_ratio: float = 0.35,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the face-list and display-name roster without guessing labels."""

    if annotation_payload.get("schema_version") != ANNOTATED_IMAGE_SCHEMA:
        raise ValueError("unsupported annotated roster image schema")
    if annotation_payload.get("benchmark_disjoint") is not True:
        raise ValueError("annotated roster image must be benchmark-disjoint")
    if annotation_payload.get("identity_only") is not True:
        raise ValueError("annotated roster image must be identity-only")
    if not 0.0 <= padding_ratio <= 1.0:
        raise ValueError("padding ratio must be in [0,1]")

    source = dict(annotation_payload.get("source_image") or {})
    source_path = Path(str(source.get("path") or "")).expanduser()
    if not source_path.is_file():
        raise ValueError(f"annotated source image is unavailable: {source_path}")
    source_bytes = source_path.read_bytes()
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    declared_source_sha256 = str(source.get("sha256") or "").strip().lower()
    if declared_source_sha256 != source_sha256:
        raise ValueError("annotated source image hash mismatch")
    image = cv2.imread(str(source_path))
    if image is None:
        raise ValueError(f"unable to read annotated source image: {source_path}")
    height, width = image.shape[:2]

    persons: list[dict[str, Any]] = []
    roster_persons: list[dict[str, Any]] = []
    person_ids: set[str] = set()
    for raw in annotation_payload.get("persons") or []:
        person = dict(raw)
        person_id = str(person.get("person_id") or "").strip()
        display_name = str(person.get("display_name") or "").strip()
        if not person_id or not _SAFE_PERSON_ID.fullmatch(person_id):
            raise ValueError(f"unsafe or empty person_id: {person_id!r}")
        if person_id in person_ids:
            raise ValueError(f"duplicate person_id: {person_id}")
        if not display_name:
            raise ValueError(f"display_name is required for {person_id}")
        bbox = person.get("face_bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f"face_bbox must be [x1,y1,x2,y2]: {person_id}")
        x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
            raise ValueError(f"face_bbox is outside source image: {person_id}")
        box_width, box_height = x2 - x1, y2 - y1
        pad_x = int(round(box_width * padding_ratio))
        pad_y = int(round(box_height * padding_ratio))
        crop_x1, crop_y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        crop_x2, crop_y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
        crop = image[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        if crop.size == 0:
            raise ValueError(f"empty face crop: {person_id}")
        crop_path = (crop_dir / f"{person_id}.jpg").resolve()
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise ValueError(f"unable to write face crop: {crop_path}")
        crop_sha256 = _sha256_file(crop_path)
        persons.append(
            {
                "person_id": person_id,
                "team_id": person.get("team_id"),
                "face_bbox": [x1, y1, x2, y2],
                "samples": [
                    {
                        "path": str(crop_path),
                        "sha256": crop_sha256,
                        "source_image_sha256": source_sha256,
                        "source_bbox": [x1, y1, x2, y2],
                    }
                ],
            }
        )
        roster_persons.append(
            {
                "person_id": person_id,
                "display_name": display_name,
                "team_id": person.get("team_id"),
                "jersey_number": person.get("jersey_number"),
            }
        )
        person_ids.add(person_id)

    if not persons:
        raise ValueError("annotated roster image cannot be empty")
    annotated = {
        "schema_version": ANNOTATED_FACE_LIST_SCHEMA,
        "benchmark_disjoint": True,
        "identity_only": True,
        "runtime_consumable": False,
        "enrollment_mode": "single_image_bootstrap",
        "annotation_status": str(annotation_payload.get("annotation_status") or "needs_review"),
        "annotation_producer": str(annotation_payload.get("annotation_producer") or "human_review"),
        "source_image_path": str(source_path),
        "source_image_sha256": source_sha256,
        "source_role": "identity_enrollment",
        "excluded_annotations": list(annotation_payload.get("excluded_annotations") or []),
        "persons": persons,
        "manifest_sha256": "",
    }
    annotated["manifest_sha256"] = _canonical_sha256(annotated)
    roster = seal_face_display_roster_payload(
        {
            "source_manifest_sha256": annotated["manifest_sha256"],
            "source_image_sha256": source_sha256,
            "annotation_status": annotated["annotation_status"],
            "runtime_consumable": True,
            "persons": roster_persons,
        }
    )
    return annotated, roster


def main() -> int:
    args = parse_args()
    annotation_payload = json.loads(args.annotations.read_text(encoding="utf-8"))
    annotated, roster = build_artifacts(
        annotation_payload,
        crop_dir=args.crop_dir,
        padding_ratio=args.padding_ratio,
    )
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_roster.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(
        json.dumps(annotated, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.output_roster.write_text(
        json.dumps(roster, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "person_count": len(annotated["persons"]),
                "annotation_status": annotated["annotation_status"],
                "manifest_sha256": annotated["manifest_sha256"],
                "roster_sha256": roster["roster_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
