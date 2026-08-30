"""Hash-bound held-out evaluation for face-gallery matching."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from app.analysis.face_gallery import FaceGallery, match_face_gallery

SCHEMA_VERSION = "agu.face-gallery-query.v1"
QUERY_MANIFEST_SCHEMA_VERSION = "agu.face-gallery-query-manifest.v1"
EVALUATION_SCHEMA_VERSION = "agu.face-gallery-evaluation.v1"
CALIBRATION_SCHEMA_VERSION = "agu.face-gallery-calibration.v1"
_EVALUATION_SPLITS = frozenset({"development", "heldout"})


@dataclass(frozen=True)
class FaceGalleryQuery:
    query_id: str
    expected_person_id: str | None
    embedding: tuple[float, ...]
    model_id: str
    sample_count: int
    quality: float
    team_id: str | None = None
    prototypes: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True)
class FaceGalleryQueryArtifact:
    model_id: str
    gallery_sha256: str
    query_manifest_sha256: str
    source_manifest_sha256: str
    evaluation_split: str
    queries: tuple[FaceGalleryQuery, ...]
    artifact_sha256: str


@dataclass(frozen=True)
class FaceGalleryQueryManifestSample:
    path: str
    sha256: str
    bbox: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class FaceGalleryQueryManifestEntry:
    query_id: str
    expected_person_id: str | None
    samples: tuple[FaceGalleryQueryManifestSample, ...]
    team_id: str | None = None


@dataclass(frozen=True)
class FaceGalleryQueryManifest:
    gallery_sha256: str
    source_manifest_sha256: str
    evaluation_split: str
    entries: tuple[FaceGalleryQueryManifestEntry, ...]
    manifest_sha256: str


def seal_face_gallery_query_manifest_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal the crop manifest that is used to build a held-out query artifact."""

    sealed = {
        **dict(payload),
        "schema_version": QUERY_MANIFEST_SCHEMA_VERSION,
        "manifest_sha256": "",
    }
    sealed["manifest_sha256"] = _canonical_sha256(sealed)
    return sealed


def parse_face_gallery_query_manifest_payload(
    payload: Mapping[str, Any],
    gallery: FaceGallery,
) -> FaceGalleryQueryManifest:
    """Validate a benchmark-disjoint crop manifest before model inference."""

    if payload.get("schema_version") != QUERY_MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported face gallery query manifest schema")
    if payload.get("benchmark_disjoint") is not True:
        raise ValueError("face gallery query manifest must be explicitly benchmark-disjoint")
    claimed_sha256 = str(payload.get("manifest_sha256") or "")
    expected_sha256 = _canonical_sha256({**dict(payload), "manifest_sha256": ""})
    if not claimed_sha256 or claimed_sha256 != expected_sha256:
        raise ValueError("face gallery query manifest hash mismatch")
    gallery_sha256 = str(payload.get("gallery_sha256") or "").strip()
    if gallery_sha256 != gallery.gallery_sha256:
        raise ValueError("gallery hash does not match query manifest")
    manifest_model_id = str(payload.get("model_id") or "").strip()
    if manifest_model_id and manifest_model_id != gallery.model_id:
        raise ValueError("query manifest model does not match gallery model")
    source_manifest_sha256 = str(payload.get("source_manifest_sha256") or "").strip()
    if not _is_sha256(source_manifest_sha256):
        raise ValueError("query source manifest hash is required")
    if (
        _is_sha256(gallery.source_manifest_sha256)
        and source_manifest_sha256 == gallery.source_manifest_sha256.lower()
    ):
        raise ValueError("query source manifest must differ from gallery enrollment source")
    evaluation_split = _normalize_evaluation_split(payload.get("evaluation_split"))

    gallery_person_ids = {entry.person_id for entry in gallery.entries}
    gallery_sample_hashes = {
        sample_sha256.strip().lower()
        for entry in gallery.entries
        for sample_sha256 in entry.sample_sha256
        if sample_sha256.strip()
    }
    query_ids: set[str] = set()
    sample_hashes: set[str] = set()
    entries: list[FaceGalleryQueryManifestEntry] = []
    for raw in payload.get("entries") or []:
        if not isinstance(raw, Mapping):
            raise ValueError("face gallery query manifest entries must be objects")
        query_id = str(raw.get("query_id") or "").strip()
        if not query_id or query_id in query_ids:
            raise ValueError("query manifest query_id values must be non-empty and unique")
        query_ids.add(query_id)
        expected_person_id = raw.get("expected_person_id")
        if expected_person_id is not None:
            expected_person_id = str(expected_person_id).strip()
            if not expected_person_id or expected_person_id not in gallery_person_ids:
                raise ValueError(f"unknown expected person for query {query_id}")
        samples: list[FaceGalleryQueryManifestSample] = []
        for sample in raw.get("samples") or []:
            if not isinstance(sample, Mapping):
                raise ValueError(f"query samples must be objects for {query_id}")
            path = str(sample.get("path") or "").strip()
            sample_sha256 = str(sample.get("sha256") or "").strip().lower()
            if (
                not path
                or "\x00" in path
                or not _is_sha256(sample_sha256)
                or sample_sha256 in sample_hashes
            ):
                raise ValueError(f"invalid query sample for {query_id}")
            if sample_sha256 in gallery_sample_hashes:
                raise ValueError(f"query sample overlaps face gallery enrollment: {path}")
            sample_hashes.add(sample_sha256)
            samples.append(
                FaceGalleryQueryManifestSample(
                    path=path,
                    sha256=sample_sha256,
                    bbox=_normalize_query_bbox(sample.get("bbox"), path=path),
                )
            )
        if len(samples) < 2:
            raise ValueError(f"query {query_id} must contain at least two samples")
        entries.append(
            FaceGalleryQueryManifestEntry(
                query_id=query_id,
                expected_person_id=expected_person_id,
                samples=tuple(samples),
                team_id=str(raw.get("team_id") or "").strip() or None,
            )
        )
    if not entries:
        raise ValueError("face gallery query manifest is empty")
    return FaceGalleryQueryManifest(
        gallery_sha256=gallery_sha256,
        source_manifest_sha256=source_manifest_sha256,
        evaluation_split=evaluation_split,
        entries=tuple(entries),
        manifest_sha256=claimed_sha256,
    )


def build_face_gallery_query_payload(
    manifest: FaceGalleryQueryManifest,
    gallery: FaceGallery,
    adapter: Any,
    *,
    resolve_path: Callable[[str], Path],
    read_image: Callable[[Path], np.ndarray | None],
) -> dict[str, Any]:
    """Build a sealed query artifact from hash-bound face crops."""

    model_id = str(getattr(adapter, "model_id", "") or "").strip()
    if model_id != gallery.model_id:
        raise ValueError("query adapter model does not match gallery model")
    queries: list[dict[str, Any]] = []
    for entry in manifest.entries:
        crops: list[np.ndarray] = []
        for sample in entry.samples:
            path = resolve_path(sample.path)
            actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual_sha256 != sample.sha256:
                raise ValueError(f"query sample hash mismatch: {sample.path}")
            image = read_image(path)
            if image is None or image.size == 0:
                raise ValueError(f"unable to read query sample: {sample.path}")
            if sample.bbox is not None:
                x1, y1, x2, y2 = sample.bbox
                height, width = image.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"invalid query sample bbox: {sample.path}")
                image = image[y1:y2, x1:x2].copy()
            crops.append(image)
        result = adapter.embed_player_crops(crops)
        if result is None:
            raise ValueError(f"insufficient consistent query samples for {entry.query_id}")
        result_model_id = str(getattr(result, "model_id", "") or "").strip()
        if result_model_id != gallery.model_id:
            raise ValueError(f"query result model does not match gallery for {entry.query_id}")
        sample_count = int(getattr(result, "sample_count", 0) or 0)
        quality = float(getattr(result, "quality", 0.0) or 0.0)
        if sample_count < 2 or not 0.0 <= quality <= 1.0:
            raise ValueError(f"invalid query evidence for {entry.query_id}")
        embedding = np.asarray(result.embedding, dtype=np.float32)
        if embedding.ndim != 1 or embedding.size == 0 or not np.all(np.isfinite(embedding)):
            raise ValueError(f"invalid query embedding for {entry.query_id}")
        norm = float(np.linalg.norm(embedding))
        if norm < 0.99 or norm > 1.01:
            raise ValueError(f"query embedding for {entry.query_id} must be L2 normalized")
        prototype_embeddings = tuple(
            tuple(float(v) for v in proto)
            for proto in getattr(result, "prototype_embeddings", ())
        )
        queries.append(
            {
                "query_id": entry.query_id,
                "expected_person_id": entry.expected_person_id,
                "team_id": entry.team_id,
                "embedding": [float(value) for value in embedding.tolist()],
                "prototypes": [list(proto) for proto in prototype_embeddings] if prototype_embeddings else [],
                "sample_count": sample_count,
                "quality": quality,
                "model_id": result_model_id,
            }
        )
    return seal_face_gallery_query_payload(
        {
            "model_id": gallery.model_id,
            "gallery_sha256": gallery.gallery_sha256,
            "query_manifest_sha256": manifest.manifest_sha256,
            "source_manifest_sha256": manifest.source_manifest_sha256,
            "evaluation_split": manifest.evaluation_split,
            "benchmark_disjoint": True,
            "queries": queries,
        }
    )


def seal_face_gallery_query_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a benchmark-disjoint query set before labels are opened."""

    sealed = {
        **dict(payload),
        "schema_version": SCHEMA_VERSION,
        "query_artifact_sha256": "",
    }
    sealed["query_artifact_sha256"] = _canonical_sha256(sealed)
    return sealed


def parse_face_gallery_query_payload(
    payload: Mapping[str, Any],
    gallery: FaceGallery,
) -> FaceGalleryQueryArtifact:
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported face gallery query schema")
    if payload.get("benchmark_disjoint") is not True:
        raise ValueError("face gallery queries must be explicitly benchmark-disjoint")
    claimed_sha256 = str(payload.get("query_artifact_sha256") or "")
    expected_sha256 = _canonical_sha256({**dict(payload), "query_artifact_sha256": ""})
    if not claimed_sha256 or claimed_sha256 != expected_sha256:
        raise ValueError("query artifact hash mismatch")

    model_id = str(payload.get("model_id") or "").strip()
    if not model_id:
        raise ValueError("face gallery query model_id is required")
    gallery_sha256 = str(payload.get("gallery_sha256") or "").strip()
    if gallery_sha256 != gallery.gallery_sha256:
        raise ValueError("gallery hash does not match query artifact")
    if model_id != gallery.model_id:
        raise ValueError("query model does not match gallery model")
    query_manifest_sha256 = str(payload.get("query_manifest_sha256") or "").strip()
    if not query_manifest_sha256:
        raise ValueError("face gallery query manifest hash is required")
    source_manifest_sha256 = str(payload.get("source_manifest_sha256") or "").strip().lower()
    if not _is_sha256(source_manifest_sha256):
        raise ValueError("face gallery query source manifest hash is required")
    if _is_sha256(gallery.source_manifest_sha256) and source_manifest_sha256 == gallery.source_manifest_sha256.lower():
        raise ValueError("face gallery query source manifest must differ from enrollment source")
    evaluation_split = _normalize_evaluation_split(payload.get("evaluation_split"))

    gallery_person_ids = {entry.person_id for entry in gallery.entries}
    query_ids: set[str] = set()
    queries: list[FaceGalleryQuery] = []
    for raw in payload.get("queries") or []:
        if not isinstance(raw, Mapping):
            raise ValueError("face gallery queries must be objects")
        query_id = str(raw.get("query_id") or "").strip()
        if not query_id or query_id in query_ids:
            raise ValueError("face gallery query_id values must be non-empty and unique")
        query_ids.add(query_id)
        expected_person_id = raw.get("expected_person_id")
        if expected_person_id is not None:
            expected_person_id = str(expected_person_id).strip()
            if not expected_person_id or expected_person_id not in gallery_person_ids:
                raise ValueError(f"unknown expected person for query {query_id}")
        vector = np.asarray(raw.get("embedding") or [], dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
            raise ValueError(f"invalid query embedding for {query_id}")
        norm = float(np.linalg.norm(vector))
        if norm < 0.99 or norm > 1.01:
            raise ValueError(f"query embedding for {query_id} must be L2 normalized")
        sample_count = int(raw.get("sample_count") or 0)
        quality = float(raw.get("quality") or 0.0)
        if sample_count < 1 or not 0.0 <= quality <= 1.0:
            raise ValueError(f"invalid query evidence for {query_id}")
        prototypes = tuple(
            tuple(float(v) for v in proto)
            for proto in raw.get("prototypes") or []
            if isinstance(proto, (list, tuple)) and len(proto) == vector.size
        )
        queries.append(
            FaceGalleryQuery(
                query_id=query_id,
                expected_person_id=expected_person_id,
                embedding=tuple(float(value) for value in vector.tolist()),
                model_id=str(raw.get("model_id") or model_id).strip(),
                sample_count=sample_count,
                quality=quality,
                team_id=str(raw.get("team_id") or "").strip() or None,
                prototypes=prototypes,
            )
        )
    if not queries:
        raise ValueError("face gallery query artifact is empty")
    return FaceGalleryQueryArtifact(
        model_id=model_id,
        gallery_sha256=gallery_sha256,
        query_manifest_sha256=query_manifest_sha256,
        source_manifest_sha256=source_manifest_sha256,
        evaluation_split=evaluation_split,
        queries=tuple(queries),
        artifact_sha256=claimed_sha256,
    )


def evaluate_face_gallery_queries(
    gallery: FaceGallery,
    queries: Sequence[FaceGalleryQuery],
    *,
    similarity_threshold: float = 0.45,
    minimum_margin: float = 0.08,
    minimum_entry_quality: float = 0.65,
    minimum_query_quality: float = 0.65,
    minimum_known_recall: float = 0.80,
    maximum_false_accept_rate: float = 0.05,
    minimum_known_queries: int = 20,
    minimum_unknown_queries: int = 20,
    minimum_known_queries_per_person: int = 2,
) -> dict[str, Any]:
    """Evaluate known and unknown held-out face queries with explicit gates."""

    if not 0.0 <= minimum_known_recall <= 1.0:
        raise ValueError("minimum_known_recall must be in [0,1]")
    if not 0.0 <= maximum_false_accept_rate <= 1.0:
        raise ValueError("maximum_false_accept_rate must be in [0,1]")
    if minimum_known_queries < 1 or minimum_unknown_queries < 1:
        raise ValueError("minimum query counts must be positive")
    if minimum_known_queries_per_person < 1:
        raise ValueError("minimum_known_queries_per_person must be positive")

    evaluated: list[dict[str, Any]] = []
    for query in queries:
        match = None
        if query.model_id != gallery.model_id:
            match_status = "rejected_model_mismatch"
        elif query.sample_count < 2 or query.quality < minimum_query_quality:
            match_status = "rejected_quality"
        else:
            match = match_face_gallery(
                gallery,
                query.embedding,
                model_id=query.model_id,
                team_id=query.team_id,
                similarity_threshold=similarity_threshold,
                minimum_margin=minimum_margin,
                minimum_entry_quality=minimum_entry_quality,
                query_prototypes=query.prototypes or None,
            )
            match_status = "matched" if match is not None else "rejected_threshold"

        predicted_person_id = match.person_id if match is not None else None
        if query.expected_person_id is None:
            evaluation_status = "false_accept" if predicted_person_id else "true_reject"
        elif predicted_person_id == query.expected_person_id:
            evaluation_status = "correct"
        elif predicted_person_id:
            evaluation_status = "wrong_identity"
        else:
            evaluation_status = "missed_known"
        evaluated.append(
            {
                "query_id": query.query_id,
                "expected_person_id": query.expected_person_id,
                "predicted_person_id": predicted_person_id,
                "match_status": match_status,
                "evaluation_status": evaluation_status,
                "confidence": match.confidence if match is not None else None,
                "runner_up_confidence": match.runner_up_confidence if match is not None else None,
            }
        )

    known_count = sum(query.expected_person_id is not None for query in queries)
    unknown_count = len(queries) - known_count
    correct_count = sum(row["evaluation_status"] == "correct" for row in evaluated)
    wrong_identity_count = sum(row["evaluation_status"] == "wrong_identity" for row in evaluated)
    missed_known_count = sum(row["evaluation_status"] == "missed_known" for row in evaluated)
    rejected_known_count = missed_known_count
    false_accept_count = sum(row["evaluation_status"] == "false_accept" for row in evaluated)
    true_reject_count = sum(row["evaluation_status"] == "true_reject" for row in evaluated)
    predicted_count = correct_count + wrong_identity_count + false_accept_count
    match_status_counts = dict(sorted(Counter(row["match_status"] for row in evaluated).items()))
    known_recall = correct_count / known_count if known_count else 0.0
    known_precision = correct_count / predicted_count if predicted_count else 0.0
    false_accept_rate = false_accept_count / unknown_count if unknown_count else 0.0
    known_counts = {entry.person_id: 0 for entry in gallery.entries}
    correct_counts = {entry.person_id: 0 for entry in gallery.entries}
    for query, row in zip(queries, evaluated):
        if query.expected_person_id is not None:
            known_counts[query.expected_person_id] += 1
            if row["evaluation_status"] == "correct":
                correct_counts[query.expected_person_id] += 1
    per_person = {
        person_id: {
            "query_count": known_counts[person_id],
            "correct_count": correct_counts[person_id],
            "recall": (
                correct_counts[person_id] / known_counts[person_id]
                if known_counts[person_id]
                else 0.0
            ),
            "minimum_query_count": minimum_known_queries_per_person,
            "covered": known_counts[person_id] >= minimum_known_queries_per_person,
        }
        for person_id in sorted(known_counts)
    }
    missing_gallery_person_ids = [
        person_id for person_id, row in per_person.items() if not row["covered"]
    ]
    metrics = {
        "total_query_count": len(queries),
        "known_query_count": known_count,
        "unknown_query_count": unknown_count,
        "correct_match_count": correct_count,
        "wrong_identity_count": wrong_identity_count,
        "missed_known_count": missed_known_count,
        "rejected_known_count": rejected_known_count,
        "false_accept_count": false_accept_count,
        "true_reject_count": true_reject_count,
        "match_status_counts": match_status_counts,
        "known_recall": known_recall,
        "known_precision": known_precision,
        "false_accept_rate": false_accept_rate,
        "rejection_rate": sum(row["predicted_person_id"] is None for row in evaluated) / max(1, len(evaluated)),
        "minimum_known_recall": minimum_known_recall,
        "maximum_false_accept_rate": maximum_false_accept_rate,
        "minimum_known_queries": minimum_known_queries,
        "minimum_unknown_queries": minimum_unknown_queries,
        "minimum_known_queries_per_person": minimum_known_queries_per_person,
        "gallery_person_count": len(per_person),
        "known_person_count": sum(row["query_count"] > 0 for row in per_person.values()),
        "covered_person_count": sum(row["covered"] for row in per_person.values()),
        "missing_gallery_person_ids": missing_gallery_person_ids,
        "per_person": per_person,
        "similarity_threshold": similarity_threshold,
        "minimum_margin": minimum_margin,
        "minimum_entry_quality": minimum_entry_quality,
        "minimum_query_quality": minimum_query_quality,
    }
    accepted = (
        known_count >= minimum_known_queries
        and unknown_count >= minimum_unknown_queries
        and known_recall >= minimum_known_recall
        and false_accept_rate <= maximum_false_accept_rate
        and not missing_gallery_person_ids
        and not any(row["match_status"] == "rejected_model_mismatch" for row in evaluated)
    )
    return {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "gallery_sha256": gallery.gallery_sha256,
        "model_id": gallery.model_id,
        "accepted": accepted,
        "metrics": metrics,
        "queries": evaluated,
    }


def calibrate_face_gallery_thresholds(
    gallery: FaceGallery,
    queries: Sequence[FaceGalleryQuery],
    *,
    evaluation_split: str,
    similarity_thresholds: Sequence[float],
    minimum_margins: Sequence[float],
    minimum_entry_quality: float = 0.65,
    minimum_query_quality: float = 0.65,
    minimum_known_recall: float = 0.80,
    maximum_false_accept_rate: float = 0.05,
    minimum_known_queries: int = 20,
    minimum_unknown_queries: int = 20,
    minimum_known_queries_per_person: int = 2,
) -> dict[str, Any]:
    """Select face thresholds on a development split without runtime promotion."""

    if _normalize_evaluation_split(evaluation_split) != "development":
        raise ValueError("face gallery calibration requires evaluation_split=development")
    if not queries:
        raise ValueError("face gallery calibration queries are empty")
    threshold_grid = _normalized_threshold_grid(similarity_thresholds, "similarity_thresholds")
    margin_grid = _normalized_threshold_grid(minimum_margins, "minimum_margins")
    candidates: list[dict[str, Any]] = []
    for similarity_threshold in threshold_grid:
        for minimum_margin in margin_grid:
            result = evaluate_face_gallery_queries(
                gallery,
                queries,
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
            candidates.append(
                {
                    "similarity_threshold": similarity_threshold,
                    "minimum_margin": minimum_margin,
                    "accepted": bool(result["accepted"]),
                    "metrics": result["metrics"],
                }
            )
    accepted_candidates = [candidate for candidate in candidates if candidate["accepted"]]
    pool = accepted_candidates or candidates
    if accepted_candidates:
        selected = min(
            pool,
            key=lambda candidate: (
                candidate["metrics"]["false_accept_rate"],
                -candidate["metrics"]["known_recall"],
                -candidate["metrics"]["known_precision"],
                -candidate["similarity_threshold"],
                -candidate["minimum_margin"],
            ),
        )
    else:
        selected = min(
            pool,
            key=lambda candidate: (
                -candidate["metrics"]["known_recall"],
                candidate["metrics"]["false_accept_rate"],
                -candidate["metrics"]["known_precision"],
                -candidate["similarity_threshold"],
                -candidate["minimum_margin"],
            ),
        )
    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "calibration_only": True,
        "runtime_promotion_allowed": False,
        "gallery_sha256": gallery.gallery_sha256,
        "model_id": gallery.model_id,
        "candidate_count": len(candidates),
        "accepted_candidate_count": len(accepted_candidates),
        "selected": selected,
        "candidates": candidates,
    }


def load_face_gallery_query_artifact(path: str | Path, gallery: FaceGallery) -> FaceGalleryQueryArtifact:
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    return parse_face_gallery_query_payload(payload, gallery)


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256(value: str) -> bool:
    if len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _normalize_query_bbox(
    value: Any,
    *,
    path: str,
) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 4:
        raise ValueError(f"invalid query sample bbox: {path}")
    coordinates: list[int] = []
    for raw_coordinate in value:
        if isinstance(raw_coordinate, bool):
            raise ValueError(f"invalid query sample bbox: {path}")
        try:
            coordinate = float(raw_coordinate)
        except (TypeError, ValueError):
            raise ValueError(f"invalid query sample bbox: {path}") from None
        if not np.isfinite(coordinate) or coordinate < 0.0:
            raise ValueError(f"invalid query sample bbox: {path}")
        coordinates.append(int(round(coordinate)))
    x1, y1, x2, y2 = coordinates
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid query sample bbox: {path}")
    return (x1, y1, x2, y2)


def _normalize_evaluation_split(value: object) -> str:
    normalized = str(value or "heldout").strip().lower()
    if normalized not in _EVALUATION_SPLITS:
        raise ValueError("evaluation_split must be development or heldout")
    return normalized


def _normalized_threshold_grid(values: Sequence[float], name: str) -> tuple[float, ...]:
    if not values:
        raise ValueError(f"{name} must not be empty")
    normalized = sorted({float(value) for value in values})
    if any(not np.isfinite(value) or not 0.0 <= value <= 1.0 for value in normalized):
        raise ValueError(f"{name} values must be finite and in [0,1]")
    return tuple(normalized)
