#!/usr/bin/env python3
"""Rebind an existing hash-bound crop manifest to a different gallery model."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Mapping

from app.analysis.face_gallery import FaceGallery, load_face_gallery
from app.analysis.face_gallery_evaluation import (
    parse_face_gallery_query_manifest_payload,
    seal_face_gallery_query_manifest_payload,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = json.loads(args.manifest.read_text(encoding="utf-8"))
    if source.get("schema_version") != "agu.face-gallery-query-manifest.v1":
        raise ValueError("unsupported face gallery query manifest schema")
    if source.get("benchmark_disjoint") is not True:
        raise ValueError("query manifest must be explicitly benchmark-disjoint")
    source_manifest_sha256 = str(source.get("source_manifest_sha256") or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", source_manifest_sha256):
        raise ValueError("query source manifest hash is required")
    gallery = load_face_gallery(args.gallery)
    payload = rebind_query_manifest_payload(source, gallery)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest_sha256": payload["manifest_sha256"],
                "gallery_sha256": gallery.gallery_sha256,
                "model_id": gallery.model_id,
                "evaluation_split": payload["evaluation_split"],
                "entry_count": len(payload["entries"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def rebind_query_manifest_payload(
    source: Mapping[str, Any], gallery: FaceGallery
) -> dict[str, Any]:
    """Re-seal crop entries for ``gallery`` and validate every sample hash."""

    if source.get("schema_version") != "agu.face-gallery-query-manifest.v1":
        raise ValueError("unsupported face gallery query manifest schema")
    if source.get("benchmark_disjoint") is not True:
        raise ValueError("query manifest must be explicitly benchmark-disjoint")
    source_manifest_sha256 = str(source.get("source_manifest_sha256") or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", source_manifest_sha256):
        raise ValueError("query source manifest hash is required")
    payload = seal_face_gallery_query_manifest_payload(
        {
            "gallery_sha256": gallery.gallery_sha256,
            "model_id": gallery.model_id,
            "source_manifest_sha256": source_manifest_sha256,
            "evaluation_split": source.get("evaluation_split", "heldout"),
            "benchmark_disjoint": True,
            "entries": source.get("entries") or [],
        }
    )
    parse_face_gallery_query_manifest_payload(payload, gallery)
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
