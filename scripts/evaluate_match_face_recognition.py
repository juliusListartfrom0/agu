"""Evaluate player face recognition accuracy against independent, sealed, hash-bound query sets."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from app.analysis.face_gallery import FaceGallery, load_face_gallery
from app.analysis.face_gallery_evaluation import (
    FaceGalleryQuery,
    FaceGalleryQueryArtifact,
    FaceGalleryQueryManifest,
    build_face_gallery_query_payload,
    evaluate_face_gallery_queries,
    parse_face_gallery_query_manifest_payload,
    parse_face_gallery_query_payload,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MatchFaceQuery:
    query_id: str
    expected_person_id: str | None
    embedding: Sequence[float] | np.ndarray
    confidence: float = 1.0
    quality: float = 1.0
    expected_team_id: str | None = None
    source_video: str = ""
    timestamp_sec: float = 0.0
    bbox: tuple[int, int, int, int] | None = None
    model_id: str = ""
    sample_count: int = 2
    prototypes: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True)
class QueryMatchResult:
    query_id: str
    expected_person_id: str | None
    predicted_person_id: str | None
    confidence: float
    runner_up_confidence: float
    margin: float
    is_correct: bool


class MatchVideoFaceEvaluator:
    """Evaluates face gallery matching against independent, hash-bound held-out queries."""

    def __init__(
        self,
        gallery: FaceGallery | str | Path,
        *,
        adapter: Any | None = None,
        detector_model_path: str = "model_checkpoints/opencv_face/face_detection_yunet_2023mar.onnx",
        recognizer_model_path: str = "model_checkpoints/opencv_face/face_recognition_sface_2021dec.onnx",
        score_threshold: float = 0.60,
    ) -> None:
        if isinstance(gallery, FaceGallery):
            self.gallery = gallery
            self.gallery_path = None
        else:
            self.gallery_path = Path(gallery).expanduser()
            if not self.gallery_path.is_file():
                raise FileNotFoundError(f"Face gallery not found at: {self.gallery_path}")
            self.gallery = load_face_gallery(self.gallery_path)

        self.detector_model_path = detector_model_path
        self.recognizer_model_path = recognizer_model_path
        self.score_threshold = float(score_threshold)
        self._adapter = adapter

    @property
    def adapter(self) -> Any:
        if self._adapter is None:
            from app.analysis.face_identity import OpenCvSFaceIdentityAdapter

            self._adapter = OpenCvSFaceIdentityAdapter(
                str(Path(self.detector_model_path).expanduser()),
                str(Path(self.recognizer_model_path).expanduser()),
                score_threshold=self.score_threshold,
            )
        return self._adapter

    def load_and_validate_manifest(
        self,
        manifest_payload: Mapping[str, Any] | str | Path,
    ) -> FaceGalleryQueryManifest:
        """Parse and strictly validate an independent query manifest.

        Fails closed if:
        - Manifest is missing or unreadable
        - Manifest schema is invalid or benchmark_disjoint is not True
        - evaluation_split is not 'heldout'
        - Manifest contains no annotated labels (all expected_person_id are None or missing)
        - Sample SHA-256 is missing or invalid
        - Query samples overlap with gallery enrollment samples
        - Query source manifest overlaps with gallery source manifest
        """
        if isinstance(manifest_payload, (str, Path)):
            manifest_path = Path(manifest_payload).expanduser()
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Query manifest file not found: {manifest_path}")
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        elif isinstance(manifest_payload, Mapping):
            raw = manifest_payload
        else:
            raise TypeError(f"Expected manifest path or mapping, got {type(manifest_payload)}")

        parsed = parse_face_gallery_query_manifest_payload(raw, self.gallery)

        if parsed.evaluation_split != "heldout":
            raise ValueError(
                f"Face recognition evaluation requires heldout split declaration, got '{parsed.evaluation_split}'"
            )

        annotated_labels = [entry.expected_person_id for entry in parsed.entries if entry.expected_person_id]
        if not annotated_labels:
            raise ValueError("Query manifest must contain human-annotated expected_person_id labels")

        return parsed

    def build_query_artifact(
        self,
        manifest: FaceGalleryQueryManifest,
        *,
        resolve_path: Callable[[str], Path] | None = None,
        read_image: Callable[[Path], np.ndarray | None] | None = None,
    ) -> FaceGalleryQueryArtifact:
        """Build sealed query artifact by verifying actual file content SHA-256 and embedding crops."""
        if resolve_path is None:

            def resolve_path(p: str) -> Path:
                return Path(p).expanduser()

        if read_image is None:
            read_image = cv2.imread

        payload = build_face_gallery_query_payload(
            manifest,
            self.gallery,
            self.adapter,
            resolve_path=resolve_path,
            read_image=read_image,
        )
        return parse_face_gallery_query_payload(payload, self.gallery)

    def evaluate_manifest(
        self,
        manifest_payload: Mapping[str, Any] | str | Path,
        *,
        resolve_path: Callable[[str], Path] | None = None,
        read_image: Callable[[Path], np.ndarray | None] | None = None,
        similarity_threshold: float = 0.45,
        minimum_margin: float = 0.08,
        minimum_query_quality: float = 0.65,
        minimum_entry_quality: float = 0.65,
        minimum_known_recall: float = 0.80,
        maximum_false_accept_rate: float = 0.05,
        minimum_known_queries: int = 20,
        minimum_unknown_queries: int = 20,
        minimum_known_queries_per_person: int = 2,
    ) -> dict[str, Any]:
        """Evaluate match face recognition against an independent query manifest."""
        manifest = self.load_and_validate_manifest(manifest_payload)
        artifact = self.build_query_artifact(manifest, resolve_path=resolve_path, read_image=read_image)
        return self.evaluate_queries(
            artifact.queries,
            similarity_threshold=similarity_threshold,
            minimum_margin=minimum_margin,
            minimum_query_quality=minimum_query_quality,
            minimum_entry_quality=minimum_entry_quality,
            minimum_known_recall=minimum_known_recall,
            maximum_false_accept_rate=maximum_false_accept_rate,
            minimum_known_queries=minimum_known_queries,
            minimum_unknown_queries=minimum_unknown_queries,
            minimum_known_queries_per_person=minimum_known_queries_per_person,
        )

    def evaluate_artifact(
        self,
        artifact_payload: Mapping[str, Any] | str | Path,
        *,
        similarity_threshold: float = 0.45,
        minimum_margin: float = 0.08,
        minimum_query_quality: float = 0.65,
        minimum_entry_quality: float = 0.65,
        minimum_known_recall: float = 0.80,
        maximum_false_accept_rate: float = 0.05,
        minimum_known_queries: int = 20,
        minimum_unknown_queries: int = 20,
        minimum_known_queries_per_person: int = 2,
    ) -> dict[str, Any]:
        """Evaluate match face recognition against a pre-sealed query artifact."""
        if isinstance(artifact_payload, (str, Path)):
            artifact_path = Path(artifact_payload).expanduser()
            if not artifact_path.is_file():
                raise FileNotFoundError(f"Query artifact file not found: {artifact_path}")
            raw = json.loads(artifact_path.read_text(encoding="utf-8"))
        elif isinstance(artifact_payload, Mapping):
            raw = artifact_payload
        else:
            raise TypeError(f"Expected artifact path or mapping, got {type(artifact_payload)}")

        parsed = parse_face_gallery_query_payload(raw, self.gallery)
        if parsed.evaluation_split != "heldout":
            raise ValueError(
                f"Face recognition evaluation requires heldout split declaration, got '{parsed.evaluation_split}'"
            )

        return self.evaluate_queries(
            parsed.queries,
            similarity_threshold=similarity_threshold,
            minimum_margin=minimum_margin,
            minimum_query_quality=minimum_query_quality,
            minimum_entry_quality=minimum_entry_quality,
            minimum_known_recall=minimum_known_recall,
            maximum_false_accept_rate=maximum_false_accept_rate,
            minimum_known_queries=minimum_known_queries,
            minimum_unknown_queries=minimum_unknown_queries,
            minimum_known_queries_per_person=minimum_known_queries_per_person,
        )

    def evaluate_queries(
        self,
        queries: Sequence[FaceGalleryQuery | MatchFaceQuery],
        similarity_threshold: float = 0.45,
        minimum_margin: float = 0.08,
        minimum_query_quality: float = 0.65,
        minimum_entry_quality: float = 0.65,
        minimum_known_recall: float = 0.80,
        maximum_false_accept_rate: float = 0.05,
        minimum_known_queries: int = 20,
        minimum_unknown_queries: int = 20,
        minimum_known_queries_per_person: int = 2,
    ) -> dict[str, Any]:
        """Evaluate matching accuracy reusing app.analysis.face_gallery_evaluation contract."""
        if not queries:
            raise ValueError("No queries provided for evaluation")

        normalized_queries: list[FaceGalleryQuery] = []
        for q in queries:
            if isinstance(q, FaceGalleryQuery):
                normalized_queries.append(q)
            else:
                emb = tuple(float(v) for v in np.asarray(q.embedding, dtype=np.float32).reshape(-1))
                proto_list = tuple(tuple(float(v) for v in p) for p in getattr(q, "prototypes", ()))
                normalized_queries.append(
                    FaceGalleryQuery(
                        query_id=q.query_id,
                        expected_person_id=q.expected_person_id,
                        embedding=emb,
                        model_id=getattr(q, "model_id", "") or self.gallery.model_id,
                        sample_count=getattr(q, "sample_count", 2),
                        quality=float(getattr(q, "quality", 1.0)),
                        team_id=getattr(q, "expected_team_id", None) or getattr(q, "team_id", None),
                        prototypes=proto_list,
                    )
                )

        eval_res = evaluate_face_gallery_queries(
            self.gallery,
            normalized_queries,
            similarity_threshold=similarity_threshold,
            minimum_margin=minimum_margin,
            minimum_entry_quality=minimum_entry_quality,
            minimum_query_quality=minimum_query_quality,
            minimum_known_recall=minimum_known_recall,
            maximum_false_accept_rate=maximum_false_accept_rate,
            minimum_known_queries=minimum_known_queries,
            minimum_unknown_queries=minimum_unknown_queries,
            minimum_known_queries_per_person=minimum_known_queries_per_person,
        )

        metrics = eval_res["metrics"]
        total_queries = metrics["total_query_count"]
        correct_matches = metrics["correct_match_count"]
        predictions_made = correct_matches + metrics["wrong_identity_count"] + metrics["false_accept_count"]
        known_accuracy = metrics["known_recall"]
        known_precision = metrics["known_precision"]
        known_recall = metrics["known_recall"]
        f1 = (
            (2.0 * known_precision * known_recall) / (known_precision + known_recall)
            if (known_precision + known_recall) > 0
            else 0.0
        )

        per_player_breakdown: dict[str, Any] = {}
        for pid, pdata in metrics["per_person"].items():
            per_player_breakdown[pid] = {
                "query_count": pdata["query_count"],
                "correct_count": pdata["correct_count"],
                "accuracy": round(float(pdata["recall"]), 4),
            }

        detailed = [
            {
                "query_id": row["query_id"],
                "expected": row["expected_person_id"],
                "predicted": row["predicted_person_id"],
                "confidence": row["confidence"],
                "margin": (
                    (row["confidence"] - row["runner_up_confidence"])
                    if row["confidence"] is not None and row["runner_up_confidence"] is not None
                    else None
                ),
                "is_correct": row["evaluation_status"] == "correct",
            }
            for row in eval_res["queries"]
        ]

        report = {
            **eval_res,
            "gallery_sha256": self.gallery.gallery_sha256,
            "gallery_player_count": len(self.gallery.entries),
            "enrolled_players": [e.person_id for e in self.gallery.entries],
            "total_queries": total_queries,
            "correct_matches": correct_matches,
            "predictions_made": predictions_made,
            "top1_accuracy": round(float(known_accuracy), 4),
            "precision": round(float(known_precision), 4),
            "recall": round(float(known_recall), 4),
            "f1_score": round(float(f1), 4),
            "target_threshold_met": bool(eval_res["accepted"]),
            "evaluation_thresholds": {
                "minimum_known_queries": minimum_known_queries,
                "minimum_unknown_queries": minimum_unknown_queries,
                "minimum_known_queries_per_person": minimum_known_queries_per_person,
                "minimum_known_recall": minimum_known_recall,
                "maximum_false_accept_rate": maximum_false_accept_rate,
                "similarity_threshold": similarity_threshold,
                "minimum_margin": minimum_margin,
            },
            "per_player": per_player_breakdown,
            "detailed_results": detailed,
        }
        return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True, help="Path to sealed FaceGallery JSON")
    parser.add_argument("--manifest", type=Path, help="Path to sealed independent query manifest JSON")
    parser.add_argument("--queries", type=Path, help="Path to sealed FaceGalleryQuery artifact JSON")
    parser.add_argument("--output", type=Path, help="Optional output path for evaluation report JSON")
    parser.add_argument("--similarity-threshold", type=float, default=0.45)
    parser.add_argument("--minimum-margin", type=float, default=0.08)
    parser.add_argument("--minimum-entry-quality", type=float, default=0.65)
    parser.add_argument("--minimum-query-quality", type=float, default=0.65)
    parser.add_argument("--minimum-known-recall", type=float, default=0.80)
    parser.add_argument("--maximum-false-accept-rate", type=float, default=0.05)
    parser.add_argument("--minimum-known-queries", type=int, default=20)
    parser.add_argument("--minimum-unknown-queries", type=int, default=20)
    parser.add_argument("--minimum-known-queries-per-person", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.manifest and not args.queries:
        LOGGER.error("Evaluation requires either --manifest or --queries (independent held-out data required).")
        return 2

    evaluator = MatchVideoFaceEvaluator(args.gallery)
    common_kwargs = {
        "similarity_threshold": args.similarity_threshold,
        "minimum_margin": args.minimum_margin,
        "minimum_entry_quality": args.minimum_entry_quality,
        "minimum_query_quality": args.minimum_query_quality,
        "minimum_known_recall": args.minimum_known_recall,
        "maximum_false_accept_rate": args.maximum_false_accept_rate,
        "minimum_known_queries": args.minimum_known_queries,
        "minimum_unknown_queries": args.minimum_unknown_queries,
        "minimum_known_queries_per_person": args.minimum_known_queries_per_person,
    }
    if args.manifest:
        report = evaluator.evaluate_manifest(args.manifest, **common_kwargs)
    else:
        report = evaluator.evaluate_artifact(args.queries, **common_kwargs)

    encoded = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
        LOGGER.info("Report written to: %s", args.output)

    print(encoded, end="")
    return 0 if report.get("target_threshold_met") else 2


if __name__ == "__main__":
    sys.exit(main())
