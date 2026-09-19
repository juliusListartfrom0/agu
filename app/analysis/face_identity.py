from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

import cv2
import numpy as np

from app.analysis.face_quality import assess_face_crop_quality

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceIdentityResult:
    embedding: np.ndarray
    model_id: str
    sample_count: int
    quality: float
    prototype_embeddings: tuple[np.ndarray, ...] = ()
    prototype_qualities: tuple[float, ...] = ()
    prototype_sample_counts: tuple[int, ...] = ()


@dataclass(frozen=True)
class DetectedFace:
    """One YuNet detection with its SFace embedding and aligned face crop."""

    bbox: tuple[int, int, int, int]
    confidence: float
    embedding: np.ndarray
    aligned_crop: np.ndarray
    quality: float = 1.0


class FaceIdentityAdapter(Protocol):
    model_id: str

    def embed_player_crops(self, crops_bgr: Sequence[np.ndarray]) -> Optional[FaceIdentityResult]: ...

    def embed_single_face_crop(self, crop_bgr: np.ndarray) -> Optional[FaceIdentityResult]: ...


class OpenCvSFaceIdentityAdapter:
    """Local YuNet face detection and SFace recognition adapter."""

    model_id = "opencv_yunet_2023mar+sface_2021dec_embedding_v1"

    def __init__(
        self,
        detector_model_path: str,
        recognizer_model_path: str,
        score_threshold: float = 0.60,
    ) -> None:
        detector_path = Path(detector_model_path).expanduser()
        recognizer_path = Path(recognizer_model_path).expanduser()
        if not detector_path.is_file():
            raise FileNotFoundError(f"YuNet face detector model not found: {detector_path}")
        if not recognizer_path.is_file():
            raise FileNotFoundError(f"SFace recognizer model not found: {recognizer_path}")

        self.score_threshold = max(0.0, min(1.0, float(score_threshold)))
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path),
            "",
            (320, 320),
            self.score_threshold,
            0.30,
            5000,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self._lock = threading.Lock()

    def embed_player_crops(self, crops_bgr: Sequence[np.ndarray]) -> Optional[FaceIdentityResult]:
        embeddings: list[np.ndarray] = []
        qualities: list[float] = []
        with self._lock:
            for crop in crops_bgr:
                best = self._embed_best_face(crop)
                if best is not None:
                    if isinstance(best, tuple) and len(best) == 2:
                        emb, qual = best
                    else:
                        emb, qual = best, 1.0
                    embeddings.append(emb)
                    qualities.append(float(qual))
        if len(embeddings) < 2:
            return None
        reliable_indices, quality = _select_consistent_embedding_indices(embeddings, qualities=qualities)
        if not reliable_indices:
            return None
        reliable_embeddings = [embeddings[i] for i in reliable_indices]
        reliable_qualities = [qualities[i] for i in reliable_indices]

        weights = np.array([max(0.05, float(q)) for q in reliable_qualities], dtype=np.float32)
        weighted_sum = (weights[:, None] * np.stack(reliable_embeddings, axis=0)).sum(axis=0)
        aggregate = _l2_normalize(weighted_sum)

        prototypes = _supported_face_prototypes(
            reliable_embeddings,
            qualities=reliable_qualities,
        )
        if not prototypes:
            prototypes = [(aggregate, quality, len(reliable_embeddings))]
        return FaceIdentityResult(
            embedding=aggregate,
            model_id=self.model_id,
            sample_count=len(reliable_embeddings),
            quality=quality,
            prototype_embeddings=tuple(item[0] for item in prototypes),
            prototype_qualities=tuple(item[1] for item in prototypes),
            prototype_sample_counts=tuple(item[2] for item in prototypes),
        )

    def embed_single_face_crop(self, crop_bgr: np.ndarray) -> Optional[FaceIdentityResult]:
        """Embed one explicitly annotated face for a bootstrap gallery.

        A single enrollment crop has no cross-view consistency evidence.  It is
        therefore represented with quality ``0.0`` and is only usable by the
        explicit single-image bootstrap mode; runtime query tracks still need
        multiple consistent face observations.
        """

        with self._lock:
            faces = self._detect_faces(
                crop_bgr,
                minimum_face_size=8,
                require_upper_player_region=False,
            )
        if not faces:
            return None
        best_face = max(faces, key=lambda item: item.confidence * (0.6 + 0.4 * item.quality))
        embedding = best_face.embedding
        return FaceIdentityResult(
            embedding=embedding,
            model_id=self.model_id,
            sample_count=1,
            quality=0.0,
            prototype_embeddings=(embedding,),
            prototype_qualities=(0.0,),
            prototype_sample_counts=(1,),
        )

    def detect_frame_faces(
        self,
        frame_bgr: np.ndarray,
        *,
        minimum_face_size: int = 24,
    ) -> list[DetectedFace]:
        """Detect and embed every sufficiently large face in a full raw frame."""

        with self._lock:
            return self._detect_faces(
                frame_bgr,
                minimum_face_size=minimum_face_size,
                require_upper_player_region=False,
            )

    def _select_consistent_embeddings(
        self,
        embeddings: Sequence[np.ndarray],
    ) -> tuple[list[np.ndarray], float]:
        return _select_consistent_embeddings(embeddings)

    def _embed_best_face(self, player_crop: np.ndarray) -> tuple[np.ndarray, float] | None:
        if player_crop is None or player_crop.size == 0 or min(player_crop.shape[:2]) < 20:
            return None
        faces = self._detect_faces(
            player_crop,
            minimum_face_size=10,
            require_upper_player_region=True,
        )
        if not faces:
            return None
        height, width = player_crop.shape[:2]
        best_face = max(
            faces,
            key=lambda item: (
                item.confidence * (0.6 + 0.4 * item.quality)
                - abs(((item.bbox[0] + item.bbox[2] / 2.0) / width) - 0.5) * 0.15
            ),
        )
        return best_face.embedding, best_face.quality

    def _detect_faces(
        self,
        image: np.ndarray,
        *,
        minimum_face_size: int,
        require_upper_player_region: bool,
    ) -> list[DetectedFace]:
        if image is None or image.size == 0 or min(image.shape[:2]) < minimum_face_size:
            return []
        height, width = image.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(image)
        if faces is None:
            return []
        detected: list[DetectedFace] = []
        for face in faces:
            face_width = float(face[2])
            face_height = float(face[3])
            center_x = (float(face[0]) + face_width / 2.0) / width
            center_y = (float(face[1]) + face_height / 2.0) / height
            if face_width < minimum_face_size or face_height < minimum_face_size:
                continue
            if require_upper_player_region and not (-0.02 <= center_x <= 1.02 and -0.02 <= center_y <= 0.42):
                continue
            try:
                aligned = self._recognizer.alignCrop(image, face)
                embedding = self._recognizer.feature(aligned).reshape(-1).astype(np.float32)
            except cv2.error as exc:
                LOGGER.debug("SFace rejected a detected face crop: %s", exc)
                continue
            if embedding.size == 0:
                continue
            landmarks = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
            fqa_score = assess_face_crop_quality(
                image,
                bbox=(
                    max(0, int(round(float(face[0])))),
                    max(0, int(round(float(face[1])))),
                    max(1, int(round(face_width))),
                    max(1, int(round(face_height))),
                ),
                landmarks=landmarks,
            )
            detected.append(
                DetectedFace(
                    bbox=(
                        max(0, int(round(float(face[0])))),
                        max(0, int(round(float(face[1])))),
                        max(1, int(round(face_width))),
                        max(1, int(round(face_height))),
                    ),
                    confidence=float(face[-1]),
                    embedding=_l2_normalize(embedding),
                    aligned_crop=aligned.copy(),
                    quality=fqa_score.composite_quality,
                )
            )
        return detected


class FaceNetPytorchIdentityAdapter:
    """Optional FaceNet/VGGFace2 recognizer using the existing local YuNet detector.

    This backend is intentionally opt-in.  The Python package and its pretrained
    weights are not part of AGU's base dependencies or redistributed assets.  A
    caller must provide a local state-dict path and accept the model's own
    licensing terms before enabling it.
    """

    model_id = "facenet_pytorch_inception_resnet_v1_vggface2_v1"

    def __init__(
        self,
        detector_model_path: str,
        recognizer_model_path: str,
        score_threshold: float = 0.60,
        device: str = "cpu",
        batch_size: int = 8,
    ) -> None:
        detector_path = Path(detector_model_path).expanduser()
        recognizer_path = Path(recognizer_model_path).expanduser()
        if not detector_path.is_file():
            raise FileNotFoundError(f"YuNet face detector model not found: {detector_path}")
        if not recognizer_path.is_file():
            raise FileNotFoundError(f"FaceNet recognizer weights not found: {recognizer_path}")
        try:
            import torch
            from facenet_pytorch import InceptionResnetV1
        except ImportError as exc:
            raise RuntimeError(
                "facenet_pytorch backend requires the optional facenet-pytorch package"
            ) from exc

        self.score_threshold = max(0.0, min(1.0, float(score_threshold)))
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path),
            "",
            (320, 320),
            self.score_threshold,
            0.30,
            5000,
        )
        state_dict = torch.load(
            str(recognizer_path),
            map_location="cpu",
            weights_only=True,
        )
        # The published VGGFace2 state dict includes its classifier head.  Load
        # with that head present, then use the 512-D embedding path only.
        self._model = InceptionResnetV1(classify=True, num_classes=8631)
        self._model.load_state_dict(state_dict)
        self._model.eval()
        self._torch = torch
        self._device = _resolve_torch_device(torch, device)
        self._model.to(self._device)
        self._batch_size = max(1, int(batch_size))
        self._lock = threading.Lock()

    def embed_player_crops(self, crops_bgr: Sequence[np.ndarray]) -> Optional[FaceIdentityResult]:
        tensors: list[Any] = []
        crop_qualities: list[float] = []
        with self._lock:
            for crop in crops_bgr:
                result = self._select_face_crop(crop)
                if result is None:
                    continue
                if isinstance(result, tuple) and len(result) == 2:
                    face_crop, qual = result
                else:
                    face_crop, qual = result, 1.0
                if (
                    face_crop is None
                    or not isinstance(face_crop, np.ndarray)
                    or face_crop.ndim != 3
                    or face_crop.shape[2] != 3
                    or face_crop.size == 0
                ):
                    continue
                try:
                    rgb = cv2.cvtColor(cv2.resize(face_crop, (160, 160)), cv2.COLOR_BGR2RGB)
                except (cv2.error, TypeError, ValueError):
                    continue
                tensor = self._torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1.0
                tensors.append(tensor)
                crop_qualities.append(float(qual))
            if not tensors:
                return None
            embeddings: list[np.ndarray] = []
            with self._torch.inference_mode():
                for start in range(0, len(tensors), self._batch_size):
                    batch = self._torch.stack(tensors[start : start + self._batch_size]).to(self._device)
                    output = self._model(batch).detach().cpu().numpy().astype(np.float32)
                    embeddings.extend(_l2_normalize(row) for row in output)

        reliable_indices, quality = _select_consistent_embedding_indices(embeddings, qualities=crop_qualities)
        if not reliable_indices:
            return None
        reliable_embeddings = [embeddings[i] for i in reliable_indices]
        reliable_qualities = [crop_qualities[i] for i in reliable_indices]

        weights = np.array([max(0.05, float(q)) for q in reliable_qualities], dtype=np.float32)
        weighted_sum = (weights[:, None] * np.stack(reliable_embeddings, axis=0)).sum(axis=0)
        aggregate = _l2_normalize(weighted_sum)

        prototypes = _supported_face_prototypes(reliable_embeddings, qualities=reliable_qualities)
        if not prototypes:
            prototypes = [(aggregate, quality, len(reliable_embeddings))]
        return FaceIdentityResult(
            embedding=aggregate,
            model_id=self.model_id,
            sample_count=len(reliable_embeddings),
            quality=quality,
            prototype_embeddings=tuple(item[0] for item in prototypes),
            prototype_qualities=tuple(item[1] for item in prototypes),
            prototype_sample_counts=tuple(item[2] for item in prototypes),
        )

    def embed_single_face_crop(self, crop_bgr: np.ndarray) -> Optional[FaceIdentityResult]:
        result = self._select_face_crop(crop_bgr)
        if result is None:
            return None
        face_crop, _ = result
        try:
            rgb = cv2.cvtColor(cv2.resize(face_crop, (160, 160)), cv2.COLOR_BGR2RGB)
        except (cv2.error, TypeError, ValueError):
            return None
        tensor = self._torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1.0
        with self._lock, self._torch.inference_mode():
            embedding = self._model(tensor.unsqueeze(0).to(self._device))[0].detach().cpu().numpy()
        embedding = _l2_normalize(embedding.astype(np.float32))
        return FaceIdentityResult(
            embedding=embedding,
            model_id=self.model_id,
            sample_count=1,
            quality=0.0,
            prototype_embeddings=(embedding,),
            prototype_qualities=(0.0,),
            prototype_sample_counts=(1,),
        )

    def _select_face_crop(self, player_crop: np.ndarray) -> tuple[np.ndarray, float] | None:
        if player_crop is None or player_crop.size == 0 or min(player_crop.shape[:2]) < 20:
            return None
        height, width = player_crop.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(player_crop)
        if faces is None:
            return None
        candidates = []
        for face in faces:
            face_width = float(face[2])
            face_height = float(face[3])
            center_x = (float(face[0]) + face_width / 2.0) / width
            center_y = (float(face[1]) + face_height / 2.0) / height
            if face_width < 10.0 or face_height < 10.0:
                continue
            if not (-0.02 <= center_x <= 1.02 and -0.02 <= center_y <= 0.42):
                continue
            landmarks = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
            fqa = assess_face_crop_quality(
                player_crop,
                bbox=(
                    max(0, int(round(float(face[0])))),
                    max(0, int(round(float(face[1])))),
                    max(1, int(round(face_width))),
                    max(1, int(round(face_height))),
                ),
                landmarks=landmarks,
            )
            candidates.append((float(face[-1]), fqa.composite_quality, face))
        if not candidates:
            return None
        _, quality, face = max(
            candidates,
            key=lambda item: item[0] * (0.6 + 0.4 * item[1])
            - abs(((float(item[2][0]) + float(item[2][2]) / 2.0) / width) - 0.5) * 0.15,
        )
        aligned = _align_yunet_face(player_crop, face)
        if aligned is None:
            return None
        return aligned, quality


def build_face_identity_adapter(
    backend: str,
    detector_model_path: str,
    recognizer_model_path: str,
    score_threshold: float = 0.60,
    device: str = "cpu",
    batch_size: int = 8,
    allow_fallback: bool = True,
) -> Optional[FaceIdentityAdapter]:
    normalized_backend = (backend or "opencv_sface_if_available").strip().lower()
    if normalized_backend in {"off", "none", "haar", "opencv_haar"}:
        return None
    if normalized_backend in {"facenet_pytorch", "facenet", "facenet_pytorch_if_available"}:
        try:
            return FaceNetPytorchIdentityAdapter(
                detector_model_path=detector_model_path,
                recognizer_model_path=recognizer_model_path,
                score_threshold=score_threshold,
                device=device,
                batch_size=batch_size,
            )
        except Exception as exc:
            if not allow_fallback or normalized_backend == "facenet_pytorch":
                raise
            LOGGER.warning("Falling back because FaceNet/PyTorch is unavailable: %s", exc)
            return None
    if normalized_backend not in {
        "opencv_sface",
        "opencv_sface_if_available",
        "yunet_sface",
    }:
        raise ValueError(f"Unsupported face identity backend: {backend}")
    try:
        return OpenCvSFaceIdentityAdapter(
            detector_model_path=detector_model_path,
            recognizer_model_path=recognizer_model_path,
            score_threshold=score_threshold,
        )
    except Exception as exc:
        if not allow_fallback or normalized_backend == "opencv_sface":
            raise
        LOGGER.warning("Falling back to Haar face sampling because OpenCV SFace is unavailable: %s", exc)
        return None


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = vector.astype(np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0.0 else vector


def _resolve_torch_device(torch_module: object, requested: str) -> object:
    normalized = str(requested or "cpu").strip().lower()
    if normalized in {"mps", "mps_if_available"}:
        backends = getattr(torch_module, "backends")
        if getattr(getattr(backends, "mps"), "is_available")():
            return torch_module.device("mps")
        return torch_module.device("cpu")
    if normalized == "cuda" and getattr(torch_module, "cuda").is_available():
        return torch_module.device("cuda")
    return torch_module.device("cpu")


def _align_yunet_face(image: np.ndarray, face: np.ndarray) -> Optional[np.ndarray]:
    """Align a YuNet five-point detection to the ArcFace/SFace 112px template."""

    landmarks = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
    target = np.asarray(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )
    transform, _ = cv2.estimateAffinePartial2D(landmarks, target, method=cv2.LMEDS)
    if transform is None:
        return None
    return cv2.warpAffine(
        image,
        transform,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _select_consistent_embedding_indices(
    embeddings: Sequence[np.ndarray],
    qualities: Sequence[float] | None = None,
) -> tuple[list[int], float]:
    if len(embeddings) < 2:
        return [], 0.0
    matrix = np.stack(embeddings, axis=0)
    similarities = matrix @ matrix.T
    medoid_index = int(np.argmax(similarities.mean(axis=1)))
    selected_indices = [
        index for index, similarity in enumerate(similarities[medoid_index]) if float(similarity) >= 0.50
    ]
    required_count = max(2, (len(embeddings) + 1) // 2)
    if len(selected_indices) < required_count:
        return [], 0.0
    selected = [embeddings[index] for index in selected_indices]
    pair_scores = [
        float(selected[left] @ selected[right])
        for left in range(len(selected))
        for right in range(left + 1, len(selected))
    ]
    cosine_quality = _bounded_quality(np.mean(pair_scores)) if pair_scores else 0.0
    if cosine_quality < 0.50:
        return [], cosine_quality
    return selected_indices, cosine_quality


def _select_consistent_embeddings(
    embeddings: Sequence[np.ndarray],
    qualities: Sequence[float] | None = None,
) -> tuple[list[np.ndarray], float]:
    indices, quality = _select_consistent_embedding_indices(embeddings, qualities=qualities)
    return [embeddings[i] for i in indices], quality


def _supported_face_prototypes(
    embeddings: Sequence[np.ndarray],
    *,
    similarity_threshold: float = 0.65,
    maximum_prototypes: int = 4,
    qualities: Sequence[float] | None = None,
) -> list[tuple[np.ndarray, float, int]]:
    """Partition consistent samples into supported view templates.

    A prototype needs at least two mutually compatible observations. This avoids
    turning a single unusual pose into a permissive gallery template while
    preserving distinct frontal/profile or lighting modes that should not be
    averaged into one weak identity vector.
    """

    if len(embeddings) < 2:
        return []
    matrix = np.stack([_l2_normalize(item) for item in embeddings], axis=0)
    similarities = matrix @ matrix.T
    remaining = set(range(len(embeddings)))
    prototypes: list[tuple[np.ndarray, float, int]] = []
    while len(remaining) >= 2 and len(prototypes) < maximum_prototypes:
        seed = max(
            remaining,
            key=lambda index: (
                sum(float(similarities[index, other]) >= similarity_threshold for other in remaining),
                float(np.mean([similarities[index, other] for other in remaining])),
                -index,
            ),
        )
        ordered = sorted(
            remaining - {seed},
            key=lambda index: (float(similarities[seed, index]), -index),
            reverse=True,
        )
        cluster = [seed]
        for candidate in ordered:
            if all(float(similarities[candidate, member]) >= similarity_threshold for member in cluster):
                cluster.append(candidate)
        if len(cluster) < 2:
            remaining.remove(seed)
            continue
        vectors = matrix[cluster]
        pair_scores = [
            float(vectors[left] @ vectors[right])
            for left in range(len(vectors))
            for right in range(left + 1, len(vectors))
        ]
        cosine_quality = _bounded_quality(np.mean(pair_scores)) if pair_scores else 0.0
        if qualities is not None and len(qualities) == len(embeddings):
            cluster_weights = np.array([max(0.05, float(qualities[i])) for i in cluster], dtype=np.float32)
            proto_vec = _l2_normalize((cluster_weights[:, None] * vectors).sum(axis=0))
        else:
            proto_vec = _l2_normalize(vectors.mean(axis=0))

        prototypes.append(
            (
                proto_vec,
                cosine_quality,
                len(cluster),
            )
        )
        remaining.difference_update(cluster)
    return sorted(prototypes, key=lambda item: (item[2], item[1]), reverse=True)


def _bounded_quality(value: float) -> float:
    """Keep float32 cosine-derived quality inside its public [0, 1] contract."""

    return min(1.0, max(0.0, float(value)))
