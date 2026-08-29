#!/usr/bin/env python3
"""Build a sealed face gallery from a benchmark-disjoint annotated face list."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_gallery import seal_face_gallery_payload  # noqa: E402
from app.analysis.face_identity import (  # noqa: E402
    FaceIdentityAdapter,
    OpenCvSFaceIdentityAdapter,
    build_face_identity_adapter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path, required=True)
    parser.add_argument("--recognizer-model", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.60)
    parser.add_argument("--face-backend", default="opencv_sface")
    parser.add_argument("--face-device", default="cpu")
    parser.add_argument("--face-batch-size", type=int, default=8)
    parser.add_argument(
        "--single-image-bootstrap",
        action="store_true",
        help="Allow one explicitly annotated face crop per person as a review-only bootstrap gallery.",
    )
    parser.add_argument(
        "--allow-missing-bootstrap-persons",
        action="store_true",
        help="Keep a review-only bootstrap gallery when an annotated person has no reliable face embedding.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != "agu.annotated-face-list.v1":
        raise ValueError("unsupported annotated face list schema")
    if manifest.get("benchmark_disjoint") is not True:
        raise ValueError("face gallery sources must be explicitly benchmark-disjoint")
    adapter = _build_adapter(args)
    payload = build_face_gallery_payload(
        manifest,
        manifest_bytes=manifest_bytes,
        manifest_parent=args.manifest.parent,
        adapter=adapter,
        single_image_bootstrap=args.single_image_bootstrap,
        allow_missing_bootstrap_persons=args.allow_missing_bootstrap_persons,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "gallery_sha256": payload["gallery_sha256"],
                "person_count": len(payload["entries"]),
                "missing_person_count": len(payload.get("enrollment_skipped_persons") or []),
            },
            indent=2,
        )
    )
    return 0


def build_face_gallery_payload(
    manifest: dict,
    *,
    manifest_bytes: bytes,
    manifest_parent: Path,
    adapter: FaceIdentityAdapter,
    single_image_bootstrap: bool = False,
    allow_missing_bootstrap_persons: bool = False,
) -> dict:
    """Build a sealed gallery while keeping single-image mode explicit."""

    enrollment_mode = str(manifest.get("enrollment_mode") or "multi_sample").strip().lower()
    if enrollment_mode not in {"multi_sample", "single_image_bootstrap"}:
        raise ValueError(f"unsupported enrollment mode: {enrollment_mode}")
    if enrollment_mode == "single_image_bootstrap" and not single_image_bootstrap:
        raise ValueError("single-image bootstrap requires --single-image-bootstrap")
    declared_manifest_sha256 = str(manifest.get("manifest_sha256") or "").strip().lower()
    if declared_manifest_sha256:
        if declared_manifest_sha256 != _canonical_sha256({**manifest, "manifest_sha256": ""}):
            raise ValueError("annotated face list manifest hash mismatch")
        source_manifest_sha256 = declared_manifest_sha256
    else:
        source_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    entries = []
    skipped_persons = []
    for person in manifest.get("persons") or []:
        person_id = str(person.get("person_id") or "").strip()
        if not person_id:
            raise ValueError("annotated face person_id is required")
        crops = []
        sample_hashes = []
        for raw_sample in person.get("samples") or []:
            sample = {"path": raw_sample} if isinstance(raw_sample, str) else dict(raw_sample)
            path = Path(str(sample.get("path") or ""))
            if not path.is_absolute():
                path = manifest_parent / path
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"unable to read annotated face sample: {path}")
            bbox = sample.get("bbox")
            if bbox is not None:
                x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
                height, width = image.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"invalid annotated face bbox: {path}")
                image = image[y1:y2, x1:x2].copy()
            crops.append(image)
            actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            declared_sha256 = str(sample.get("sha256") or "").strip().lower()
            if declared_sha256 and declared_sha256 != actual_sha256:
                raise ValueError(f"annotated face sample hash mismatch: {path}")
            sample_hashes.append(actual_sha256)
        if enrollment_mode == "single_image_bootstrap":
            if len(crops) != 1:
                raise ValueError(f"single-image bootstrap requires exactly one sample: {person_id}")
            result = adapter.embed_single_face_crop(crops[0])
        else:
            result = adapter.embed_player_crops(crops)
        if result is None:
            if not (single_image_bootstrap and allow_missing_bootstrap_persons):
                raise ValueError(f"insufficient consistent face samples for {person_id}")
            skipped_persons.append(
                {
                    "person_id": person_id,
                    "reason": "no_reliable_face_embedding",
                    "runtime_identity": "unknown",
                }
            )
            continue
        prototype_qualities = result.prototype_qualities or (result.quality,)
        prototype_sample_counts = result.prototype_sample_counts or (result.sample_count,)
        prototype_embeddings = result.prototype_embeddings or (result.embedding,)
        entries.append(
            {
                "person_id": person_id,
                "team_id": person.get("team_id"),
                "embedding": [float(value) for value in result.embedding.tolist()],
                "sample_count": result.sample_count,
                "quality": max(prototype_qualities),
                "sample_sha256": sample_hashes,
                "prototypes": [
                    [float(value) for value in prototype.tolist()]
                    for prototype in prototype_embeddings
                ],
                "prototype_qualities": list(prototype_qualities),
                "prototype_sample_counts": list(prototype_sample_counts),
            }
        )
    if not entries:
        raise ValueError("face gallery has no enrollable people")
    payload = seal_face_gallery_payload(
        {
            "model_id": adapter.model_id,
            "entries": entries,
            "source_manifest_sha256": source_manifest_sha256,
            "benchmark_disjoint": True,
            "enrollment_mode": enrollment_mode,
            "review_only": enrollment_mode == "single_image_bootstrap"
            or str(manifest.get("annotation_status") or "").strip().lower() != "confirmed",
            "enrollment_skipped_persons": skipped_persons,
            "annotation_producer": str(manifest.get("annotation_producer") or "unspecified"),
        }
    )
    return payload


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _build_adapter(args: argparse.Namespace) -> FaceIdentityAdapter:
    if args.face_backend == "opencv_sface":
        return OpenCvSFaceIdentityAdapter(
            str(args.detector_model),
            str(args.recognizer_model),
            score_threshold=args.score_threshold,
        )
    adapter = build_face_identity_adapter(
        backend=args.face_backend,
        detector_model_path=str(args.detector_model),
        recognizer_model_path=str(args.recognizer_model),
        score_threshold=args.score_threshold,
        device=args.face_device,
        batch_size=args.face_batch_size,
        allow_fallback=False,
    )
    if adapter is None:
        raise ValueError(f"face backend is disabled: {args.face_backend}")
    return adapter


if __name__ == "__main__":
    raise SystemExit(main())
