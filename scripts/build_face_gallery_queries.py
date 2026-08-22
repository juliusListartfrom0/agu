#!/usr/bin/env python3
"""Build a hash-bound held-out face-gallery query artifact from face crops."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_gallery import load_face_gallery  # noqa: E402
from app.analysis.face_gallery_evaluation import (  # noqa: E402
    build_face_gallery_query_payload,
    parse_face_gallery_query_manifest_payload,
)
from app.analysis.face_identity import (  # noqa: E402
    FaceIdentityAdapter,
    OpenCvSFaceIdentityAdapter,
    build_face_identity_adapter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path, required=True)
    parser.add_argument("--recognizer-model", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.60)
    parser.add_argument("--face-backend", default="opencv_sface")
    parser.add_argument("--face-device", default="cpu")
    parser.add_argument("--face-batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gallery = load_face_gallery(args.gallery)
    manifest_payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest = parse_face_gallery_query_manifest_payload(manifest_payload, gallery)
    adapter = _build_adapter(args)
    payload = build_face_gallery_query_payload(
        manifest,
        gallery,
        adapter,
        resolve_path=lambda raw_path: _resolve_sample_path(args.manifest.parent, raw_path),
        read_image=lambda path: cv2.imread(str(path)),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "query_artifact_sha256": payload["query_artifact_sha256"],
                "query_manifest_sha256": payload["query_manifest_sha256"],
                "query_count": len(payload["queries"]),
                "gallery_sha256": payload["gallery_sha256"],
            },
            indent=2,
        )
    )
    return 0


def _resolve_sample_path(manifest_parent: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else manifest_parent / path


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
