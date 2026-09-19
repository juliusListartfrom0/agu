"""Build hash-sealed multi-prototype face galleries from player highlight reels."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

from app.analysis.face_gallery import (
    FaceGallery,
    parse_face_gallery,
    seal_face_gallery_payload,
    update_feature_bank_prototypes,
)
from app.analysis.face_quality import assess_face_crop_quality

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractedPlayerFaceSample:
    """One high-quality detected and aligned face crop from a highlight video."""

    frame_idx: int
    timestamp_sec: float
    bbox: tuple[int, int, int, int]
    confidence: float
    quality: float
    embedding: np.ndarray
    crop_bgr: np.ndarray
    sample_sha256: str


@dataclass(frozen=True)
class ExtractedPlayerGalleryEntry:
    """Gallery entry and representative crops for one enrolled player."""

    person_id: str
    team_id: str | None
    jersey_number: str | None
    embedding: tuple[float, ...]
    sample_count: int
    quality: float
    sample_sha256: tuple[str, ...]
    prototypes: tuple[tuple[float, ...], ...]
    prototype_qualities: tuple[float, ...]
    prototype_sample_counts: tuple[int, ...]
    crops: tuple[np.ndarray, ...]


class PlayerHighlightFaceExtractor:
    """Extracts target player face clusters and diverse prototypes from highlight videos."""

    def __init__(
        self,
        detector_model_path: str = "model_checkpoints/opencv_face/face_detection_yunet_2023mar.onnx",
        recognizer_model_path: str = "model_checkpoints/opencv_face/face_recognition_sface_2021dec.onnx",
        score_threshold: float = 0.60,
    ) -> None:
        det_path = Path(detector_model_path).expanduser()
        rec_path = Path(recognizer_model_path).expanduser()
        if not det_path.is_file():
            raise FileNotFoundError(f"YuNet face detector not found: {det_path}")
        if not rec_path.is_file():
            raise FileNotFoundError(f"SFace recognizer not found: {rec_path}")

        self.detector_model_path = str(det_path)
        self.recognizer_model_path = str(rec_path)
        self.score_threshold = float(score_threshold)
        self.model_id = "opencv_yunet_2023mar+sface_2021dec_embedding_v1"

        self._detector = cv2.FaceDetectorYN.create(
            str(det_path),
            "",
            (320, 320),
            self.score_threshold,
            0.30,
            5000,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")

    def extract_player_from_video(
        self,
        video_path: str | Path,
        player_id: str,
        *,
        team_id: str | None = None,
        jersey_number: str | None = None,
        reference_embedding: np.ndarray | None = None,
        sample_interval_sec: float = 0.40,
        skip_intro_sec: float = 3.50,
        max_prototypes: int = 6,
    ) -> ExtractedPlayerGalleryEntry | None:
        """Extract multi-prototype face representation for the target player from their highlight video.

        Args:
            video_path: Path to the player's highlight video (.mov or .mp4).
            player_id: Canonical player name or ID.
            team_id: Optional team identifier.
            jersey_number: Optional jersey number string.
            reference_embedding: Optional known embedding vector to verify cluster identity.
            sample_interval_sec: Temporal sampling stride in seconds.
            skip_intro_sec: Initial title card duration to ignore.
            max_prototypes: Maximum number of distinct view prototypes to retain.

        Returns:
            ExtractedPlayerGalleryEntry if sufficient quality face samples found, else None.
        """
        path = Path(video_path).expanduser()
        if not path.is_file():
            LOGGER.warning("Highlight video not found: %s", path)
            return None

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            LOGGER.warning("Failed to open video: %s", path)
            return None

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        start_frame = int(skip_intro_sec * fps)
        step_frames = max(1, int(sample_interval_sec * fps))

        raw_samples: list[ExtractedPlayerFaceSample] = []

        try:
            for f_idx in range(start_frame, total_frames, step_frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue

                h_img, w_img = frame.shape[:2]
                self._detector.setInputSize((w_img, h_img))
                _, faces = self._detector.detect(frame)
                if faces is None:
                    continue

                for face in faces:
                    x, y, w, h = float(face[0]), float(face[1]), float(face[2]), float(face[3])
                    conf = float(face[-1])
                    # Filter out wall posters/banners near ceiling/upper walls
                    if y < 420:
                        continue
                    if w < 20 or h < 20 or conf < 0.70:
                        continue

                    bbox = (
                        max(0, int(round(x))),
                        max(0, int(round(y))),
                        max(1, int(round(w))),
                        max(1, int(round(h))),
                    )
                    landmarks = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
                    fqa = assess_face_crop_quality(frame, bbox=bbox, landmarks=landmarks)
                    if fqa.composite_quality < 0.35:
                        continue

                    try:
                        aligned = self._recognizer.alignCrop(frame, face)
                        raw_feat = self._recognizer.feature(aligned).reshape(-1).astype(np.float32)
                    except cv2.error:
                        continue

                    norm = float(np.linalg.norm(raw_feat))
                    if norm <= 0.0:
                        continue
                    embedding = raw_feat / norm

                    crop_jpeg = cv2.imencode(".jpg", aligned, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
                    sample_sha256 = hashlib.sha256(crop_jpeg.tobytes()).hexdigest()

                    raw_samples.append(
                        ExtractedPlayerFaceSample(
                            frame_idx=f_idx,
                            timestamp_sec=f_idx / fps,
                            bbox=bbox,
                            confidence=conf,
                            quality=fqa.composite_quality,
                            embedding=embedding,
                            crop_bgr=aligned,
                            sample_sha256=sample_sha256,
                        )
                    )
        finally:
            cap.release()

        if len(raw_samples) < 3:
            LOGGER.warning("Insufficient face samples for player %s in %s", player_id, path)
            return None

        target_samples = self._isolate_player_cluster(
            raw_samples,
            player_id=player_id,
            reference_embedding=reference_embedding,
        )
        if len(target_samples) < 2:
            LOGGER.warning("Could not isolate dominant cluster for %s", player_id)
            return None

        return self._build_player_entry(
            target_samples,
            player_id=player_id,
            team_id=team_id,
            jersey_number=jersey_number,
            max_prototypes=max_prototypes,
        )

    def _isolate_player_cluster(
        self,
        samples: list[ExtractedPlayerFaceSample],
        *,
        player_id: str,
        reference_embedding: np.ndarray | None = None,
    ) -> list[ExtractedPlayerFaceSample]:
        """Isolate target player face cluster using cross-scene persistence and reference matching."""
        embeddings = np.array([s.embedding for s in samples], dtype=np.float32)
        sim_matrix = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
        dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)

        clustering = DBSCAN(eps=0.40, min_samples=3, metric="precomputed").fit(dist_matrix)
        labels = clustering.labels_

        unique_clusters = [c for c in set(labels) if c >= 0]
        if not unique_clusters:
            return sorted(samples, key=lambda s: s.quality, reverse=True)[:20]

        cluster_stats: list[dict[str, Any]] = []
        for cl_id in unique_clusters:
            cl_indices = [i for i in range(len(labels)) if labels[i] == cl_id]
            cl_samples = [samples[i] for i in cl_indices]
            cl_times = [s.timestamp_sec for s in cl_samples]

            distinct_scenes = len(set(int(t // 8.0) for t in cl_times))
            mean_quality = float(np.mean([s.quality for s in cl_samples]))
            std_x = float(np.std([s.bbox[0] for s in cl_samples]))
            std_y = float(np.std([s.bbox[1] for s in cl_samples]))

            ref_sim = 0.0
            if reference_embedding is not None:
                cl_embs = np.array([s.embedding for s in cl_samples])
                ref_sim = float(np.mean(cl_embs @ reference_embedding))

            cluster_stats.append(
                {
                    "cluster_id": cl_id,
                    "samples": cl_samples,
                    "count": len(cl_samples),
                    "distinct_scenes": distinct_scenes,
                    "mean_quality": mean_quality,
                    "std_x": std_x,
                    "std_y": std_y,
                    "ref_similarity": ref_sim,
                }
            )

        # Filter out static spectator/bench clusters that don't move across court
        active_clusters = [c for c in cluster_stats if c["std_x"] >= 35.0 or c["std_y"] >= 20.0]
        if not active_clusters:
            active_clusters = cluster_stats

        if reference_embedding is not None:
            valid_ref_clusters = [c for c in active_clusters if c["ref_similarity"] >= 0.40]
            if valid_ref_clusters:
                best = max(valid_ref_clusters, key=lambda c: c["ref_similarity"])
                LOGGER.info(
                    "Player %s matched cluster %d via reference (sim=%.3f, count=%d, scenes=%d, std_x=%.1f)",
                    player_id,
                    best["cluster_id"],
                    best["ref_similarity"],
                    best["count"],
                    best["distinct_scenes"],
                    best["std_x"],
                )
                return best["samples"]

        best = max(
            active_clusters,
            key=lambda c: c["distinct_scenes"] * 100 + min(c["count"], 60) + c["mean_quality"] * 10,
        )
        LOGGER.info(
            "Player %s identified as cluster %d by scene persistence (scenes=%d, count=%d, quality=%.2f, std_x=%.1f)",
            player_id,
            best["cluster_id"],
            best["distinct_scenes"],
            best["count"],
            best["mean_quality"],
            best["std_x"],
        )
        return best["samples"]

    def _build_player_entry(
        self,
        samples: list[ExtractedPlayerFaceSample],
        *,
        player_id: str,
        team_id: str | None,
        jersey_number: str | None,
        max_prototypes: int,
    ) -> ExtractedPlayerGalleryEntry:
        """Construct multi-prototype gallery entry from selected player face crops."""
        sorted_samples = sorted(samples, key=lambda s: s.quality, reverse=True)

        existing_protos: list[tuple[float, ...]] = []
        existing_quals: list[float] = []
        chosen_crops: list[np.ndarray] = []
        chosen_hashes: list[str] = []

        for s in sorted_samples:
            cand_emb = tuple(float(v) for v in s.embedding)
            new_protos, new_quals = update_feature_bank_prototypes(
                existing_protos,
                existing_quals,
                cand_emb,
                s.quality,
                max_prototypes=max_prototypes,
                similarity_threshold_upper=0.88,
                minimum_quality=0.45,
            )
            if len(new_protos) > len(existing_protos) or not existing_protos:
                existing_protos = list(new_protos)
                existing_quals = list(new_quals)
                chosen_crops.append(s.crop_bgr)
                chosen_hashes.append(s.sample_sha256)
            elif new_quals != tuple(existing_quals):
                existing_protos = list(new_protos)
                existing_quals = list(new_quals)

        if not existing_protos:
            top_s = sorted_samples[0]
            existing_protos = [tuple(float(v) for v in top_s.embedding)]
            existing_quals = [top_s.quality]
            chosen_crops = [top_s.crop_bgr]
            chosen_hashes = [top_s.sample_sha256]

        if len(chosen_hashes) < 2 and len(sorted_samples) >= 2:
            second_s = sorted_samples[1]
            chosen_crops.append(second_s.crop_bgr)
            chosen_hashes.append(second_s.sample_sha256)

        weights = np.array(existing_quals, dtype=np.float32)
        proto_mat = np.array(existing_protos, dtype=np.float32)
        centroid = (weights[:, None] * proto_mat).sum(axis=0)
        norm = float(np.linalg.norm(centroid))
        centroid = centroid / norm if norm > 0 else proto_mat[0]

        prototype_sample_counts = tuple(max(2, len(samples) // len(existing_protos)) for _ in existing_protos)

        return ExtractedPlayerGalleryEntry(
            person_id=player_id,
            team_id=team_id,
            jersey_number=jersey_number,
            embedding=tuple(float(v) for v in centroid),
            sample_count=len(samples),
            quality=float(np.mean(existing_quals)),
            sample_sha256=tuple(chosen_hashes),
            prototypes=tuple(existing_protos),
            prototype_qualities=tuple(existing_quals),
            prototype_sample_counts=prototype_sample_counts,
            crops=tuple(chosen_crops),
        )


def _compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _is_sha256(value: str) -> bool:
    if len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


class HighlightFaceGalleryBuilder:
    """Builds and seals a complete FaceGallery JSON artifact from player highlight videos."""

    def __init__(
        self,
        extractor: Any | None = None,
    ) -> None:
        self.extractor = extractor or PlayerHighlightFaceExtractor()

    def build_and_save_gallery(
        self,
        player_specs: Sequence[Mapping[str, Any]],
        output_dir: str | Path,
        *,
        source_manifest_sha256: str = "",
    ) -> tuple[FaceGallery, Path]:
        """Build face gallery for all specified players and write to disk.

        Args:
            player_specs: Sequence of dicts with keys:
                - "player_id": str (required)
                - "video_path": str | Path (required)
                - "video_sha256": str (optional declared file hash)
                - "team_id": str (optional)
                - "jersey_number": str (optional)
                - "reference_embedding": np.ndarray (optional)
            output_dir: Target directory to save face_gallery.json and face crops.
            source_manifest_sha256: Optional manifest provenance hash.

        Returns:
            Tuple of (FaceGallery dataclass, path to face_gallery.json).
        """
        out_dir = Path(output_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        crops_root = out_dir / "crops"
        crops_root.mkdir(parents=True, exist_ok=True)

        entries_data: list[dict[str, Any]] = []
        global_sample_hashes: set[str] = set()
        file_sha256_by_path: dict[Path, str] = {}

        for spec in player_specs:
            player_id = str(spec["player_id"]).strip()
            video_path = Path(spec["video_path"]).expanduser()
            if not video_path.is_file():
                raise FileNotFoundError(f"Source video file not found for player {player_id}: {video_path}")

            actual_video_sha256 = _compute_file_sha256(video_path)
            file_sha256_by_path[video_path.resolve()] = actual_video_sha256

            declared_video_sha256 = spec.get("video_sha256") or spec.get("source_sha256")
            if declared_video_sha256:
                if str(declared_video_sha256).strip().lower() != actual_video_sha256:
                    raise ValueError(
                        f"Source video SHA-256 mismatch for player {player_id}: "
                        f"declared {declared_video_sha256}, actual {actual_video_sha256}"
                    )

            team_id = str(spec.get("team_id") or "").strip() or None
            jersey_number = str(spec.get("jersey_number") or "").strip() or None
            ref_emb = spec.get("reference_embedding")

            LOGGER.info("Extracting face representation for player: %s...", player_id)
            extracted = self.extractor.extract_player_from_video(
                video_path=video_path,
                player_id=player_id,
                team_id=team_id,
                jersey_number=jersey_number,
                reference_embedding=ref_emb,
            )
            if extracted is None:
                LOGGER.warning("Skipping player %s (no valid face cluster extracted)", player_id)
                continue

            # Reject duplicate crop content hashes within a player's extracted samples
            if len(set(extracted.sample_sha256)) != len(extracted.sample_sha256):
                raise ValueError(f"duplicate face crop content hash detected within samples for player {player_id}")

            # Reject duplicate crop content hashes across gallery entries (never create salted hash!)
            for h in extracted.sample_sha256:
                if h in global_sample_hashes:
                    raise ValueError(
                        f"duplicate face crop content hash detected across gallery entries: {h} for player {player_id}"
                    )
                global_sample_hashes.add(h)

            player_crop_dir = crops_root / player_id
            player_crop_dir.mkdir(parents=True, exist_ok=True)
            for idx, (crop, sha) in enumerate(zip(extracted.crops, extracted.sample_sha256)):
                crop_file = player_crop_dir / f"crop_{idx:02d}_{sha[:8]}.jpg"
                cv2.imwrite(str(crop_file), crop)

            entry_dict: dict[str, Any] = {
                "person_id": extracted.person_id,
                "team_id": extracted.team_id,
                "jersey_number": extracted.jersey_number,
                "embedding": list(extracted.embedding),
                "sample_count": max(2, extracted.sample_count),
                "quality": round(float(extracted.quality), 4),
                "sample_sha256": list(extracted.sample_sha256),
                "prototypes": [list(p) for p in extracted.prototypes],
                "prototype_qualities": [round(float(q), 4) for q in extracted.prototype_qualities],
                "prototype_sample_counts": list(extracted.prototype_sample_counts),
            }
            entries_data.append(entry_dict)

        if not entries_data:
            raise RuntimeError("No player entries could be constructed from the provided highlight videos")

        # Always compute expected manifest hash from player_id and real source video content SHA-256
        source_manifest_records = [
            {
                "player_id": str(s["player_id"]).strip(),
                "video_sha256": file_sha256_by_path[Path(s["video_path"]).expanduser().resolve()],
            }
            for s in player_specs
            if Path(s["video_path"]).expanduser().resolve() in file_sha256_by_path
        ]
        expected_manifest_hash = hashlib.sha256(
            json.dumps(source_manifest_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        provided_hash = str(source_manifest_sha256 or "").strip().lower()
        if provided_hash:
            if not _is_sha256(provided_hash):
                raise ValueError(f"source_manifest_sha256 must be a 64-char hex string: {provided_hash}")
            if provided_hash != expected_manifest_hash:
                raise ValueError(
                    f"source_manifest_sha256 does not match canonical source video content hash: "
                    f"provided {provided_hash}, expected {expected_manifest_hash}"
                )
            manifest_hash = provided_hash
        else:
            manifest_hash = expected_manifest_hash

        raw_payload: dict[str, Any] = {
            "schema_version": "agu.face-gallery.v1",
            "model_id": self.extractor.model_id,
            "enrollment_mode": "multi_sample",
            "benchmark_disjoint": False,
            "review_only": True,
            "runtime_consumable": False,
            "source_role": "target_video_review_only",
            "source_manifest_sha256": manifest_hash,
            "entries": entries_data,
        }

        sealed_payload = seal_face_gallery_payload(raw_payload)
        gallery_file = out_dir / "face_gallery.json"
        gallery_file.write_text(
            json.dumps(sealed_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        LOGGER.info("Sealed face gallery written to: %s", gallery_file)

        parsed_gallery = parse_face_gallery(sealed_payload)
        return parsed_gallery, gallery_file
