from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.analysis.face_identity import (
    FaceIdentityResult,
    FaceNetPytorchIdentityAdapter,
    OpenCvSFaceIdentityAdapter,
    build_face_identity_adapter,
)


def test_sface_adapter_aggregates_normalized_face_embeddings(tmp_path):
    detector_model = tmp_path / "yunet.onnx"
    recognizer_model = tmp_path / "sface.onnx"
    detector_model.touch()
    recognizer_model.touch()

    detector = MagicMock()
    detector.detect.return_value = (
        None,
        np.array(
            [[8.0, 4.0, 16.0, 16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.90]],
            dtype=np.float32,
        ),
    )
    recognizer = MagicMock()
    recognizer.alignCrop.side_effect = lambda crop, face: crop
    recognizer.feature.side_effect = [
        np.array([[3.0, 4.0]], dtype=np.float32),
        np.array([[4.0, 3.0]], dtype=np.float32),
    ]

    with (
        patch("app.analysis.face_identity.cv2.FaceDetectorYN.create", return_value=detector),
        patch(
            "app.analysis.face_identity.cv2.FaceRecognizerSF.create",
            return_value=recognizer,
        ),
    ):
        adapter = OpenCvSFaceIdentityAdapter(str(detector_model), str(recognizer_model))
        result = adapter.embed_player_crops([np.full((80, 40, 3), 100, dtype=np.uint8) for _ in range(2)])

    assert result is not None
    assert result.sample_count == 2
    assert result.quality > 0.90
    assert result.embedding.shape == (2,)
    assert np.linalg.norm(result.embedding) == pytest.approx(1.0)
    assert "sface" in result.model_id
    assert len(result.prototype_embeddings) == 1
    assert result.prototype_sample_counts == (2,)
    assert result.prototype_qualities[0] > 0.90


def test_sface_adapter_clamps_float32_similarity_quality_to_one(tmp_path):
    detector_model = tmp_path / "yunet.onnx"
    recognizer_model = tmp_path / "sface.onnx"
    detector_model.touch()
    recognizer_model.touch()

    detector = MagicMock()
    detector.detect.return_value = (
        None,
        np.array(
            [[8.0, 4.0, 16.0, 16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.90]],
            dtype=np.float32,
        ),
    )
    recognizer = MagicMock()
    recognizer.alignCrop.side_effect = lambda crop, face: crop
    recognizer.feature.side_effect = [
        np.array([[-0.9978091, 0.06615936]], dtype=np.float32),
        np.array([[-0.9978091, 0.06615936]], dtype=np.float32),
    ]

    with (
        patch("app.analysis.face_identity.cv2.FaceDetectorYN.create", return_value=detector),
        patch(
            "app.analysis.face_identity.cv2.FaceRecognizerSF.create",
            return_value=recognizer,
        ),
    ):
        adapter = OpenCvSFaceIdentityAdapter(str(detector_model), str(recognizer_model))
        result = adapter.embed_player_crops([np.full((80, 40, 3), 100, dtype=np.uint8) for _ in range(2)])

    assert result is not None
    assert result.quality == 1.0
    assert result.prototype_qualities == (1.0,)


def test_sface_adapter_rejects_face_below_player_upper_body(tmp_path):
    detector_model = tmp_path / "yunet.onnx"
    recognizer_model = tmp_path / "sface.onnx"
    detector_model.touch()
    recognizer_model.touch()

    detector = MagicMock()
    detector.detect.return_value = (
        None,
        np.array(
            [[8.0, 55.0, 16.0, 16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.90]],
            dtype=np.float32,
        ),
    )

    with (
        patch("app.analysis.face_identity.cv2.FaceDetectorYN.create", return_value=detector),
        patch(
            "app.analysis.face_identity.cv2.FaceRecognizerSF.create",
            return_value=MagicMock(),
        ),
    ):
        adapter = OpenCvSFaceIdentityAdapter(str(detector_model), str(recognizer_model))
        result = adapter.embed_player_crops([np.full((80, 40, 3), 100, dtype=np.uint8)])

    assert result is None


def test_sface_adapter_rejects_inconsistent_track_faces(tmp_path):
    detector_model = tmp_path / "yunet.onnx"
    recognizer_model = tmp_path / "sface.onnx"
    detector_model.touch()
    recognizer_model.touch()

    detector = MagicMock()
    detector.detect.return_value = (
        None,
        np.array(
            [[8.0, 4.0, 16.0, 16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.90]],
            dtype=np.float32,
        ),
    )
    recognizer = MagicMock()
    recognizer.alignCrop.side_effect = lambda crop, face: crop
    recognizer.feature.side_effect = [
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.array([[0.0, 1.0]], dtype=np.float32),
        np.array([[-1.0, 0.0]], dtype=np.float32),
    ]

    with (
        patch("app.analysis.face_identity.cv2.FaceDetectorYN.create", return_value=detector),
        patch(
            "app.analysis.face_identity.cv2.FaceRecognizerSF.create",
            return_value=recognizer,
        ),
    ):
        adapter = OpenCvSFaceIdentityAdapter(str(detector_model), str(recognizer_model))
        result = adapter.embed_player_crops([np.full((80, 40, 3), 100, dtype=np.uint8) for _ in range(3)])

    assert result is None


def test_sface_if_available_falls_back_when_models_are_missing(tmp_path):
    adapter = build_face_identity_adapter(
        backend="opencv_sface_if_available",
        detector_model_path=str(tmp_path / "missing-yunet.onnx"),
        recognizer_model_path=str(tmp_path / "missing-sface.onnx"),
        allow_fallback=True,
    )

    assert adapter is None


def test_required_sface_backend_raises_when_models_are_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_face_identity_adapter(
            backend="opencv_sface",
            detector_model_path=str(tmp_path / "missing-yunet.onnx"),
            recognizer_model_path=str(tmp_path / "missing-sface.onnx"),
            allow_fallback=True,
        )


def test_facenet_backend_is_selectable_without_changing_sface_default(monkeypatch, tmp_path):
    sentinel = FaceIdentityResult(
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        model_id="facenet-test",
        sample_count=2,
        quality=0.9,
    )

    class _FakeFaceNetAdapter:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def embed_player_crops(self, crops):
            return sentinel

    monkeypatch.setattr("app.analysis.face_identity.FaceNetPytorchIdentityAdapter", _FakeFaceNetAdapter)
    result = build_face_identity_adapter(
        backend="facenet_pytorch",
        detector_model_path=str(tmp_path / "yunet.onnx"),
        recognizer_model_path=str(tmp_path / "facenet.pt"),
        device="cpu",
        batch_size=4,
        allow_fallback=False,
    )

    assert result.embed_player_crops([]) is sentinel
    assert result.kwargs["detector_model_path"].endswith("yunet.onnx")
    assert result.kwargs["recognizer_model_path"].endswith("facenet.pt")
    assert result.kwargs["device"] == "cpu"
    assert result.kwargs["batch_size"] == 4


def test_facenet_adapter_skips_failed_face_alignment(monkeypatch):
    adapter = object.__new__(FaceNetPytorchIdentityAdapter)
    adapter._lock = threading.Lock()
    select_face_crop = MagicMock(return_value=None)
    monkeypatch.setattr(adapter, "_select_face_crop", select_face_crop)

    result = adapter.embed_player_crops([np.zeros((64, 64, 3), dtype=np.uint8)])

    assert result is None
    select_face_crop.assert_called_once()


def test_facenet_adapter_skips_empty_aligned_face_crop(monkeypatch):
    adapter = object.__new__(FaceNetPytorchIdentityAdapter)
    adapter._lock = threading.Lock()
    monkeypatch.setattr(
        adapter,
        "_select_face_crop",
        MagicMock(return_value=np.empty((0, 0, 3), dtype=np.uint8)),
    )

    result = adapter.embed_player_crops([np.zeros((64, 64, 3), dtype=np.uint8)])

    assert result is None


def test_sface_quality_weighted_embedding_favors_high_quality_crop(tmp_path):
    detector_model = tmp_path / "yunet.onnx"
    recognizer_model = tmp_path / "sface.onnx"
    detector_model.touch()
    recognizer_model.touch()

    detector = MagicMock()
    # Return valid face detection
    detector.detect.return_value = (
        None,
        np.array(
            [[10.0, 10.0, 32.0, 32.0, 15.0, 15.0, 25.0, 15.0, 20.0, 22.0, 16.0, 28.0, 24.0, 28.0, 0.95]],
            dtype=np.float32,
        ),
    )
    recognizer = MagicMock()
    recognizer.alignCrop.side_effect = lambda crop, face: crop
    # Vector 1: [1.0, 0.0], Vector 2: [0.8, 0.6] (cos sim = 0.8)
    recognizer.feature.side_effect = [
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.array([[0.8, 0.6]], dtype=np.float32),
    ]

    with (
        patch("app.analysis.face_identity.cv2.FaceDetectorYN.create", return_value=detector),
        patch("app.analysis.face_identity.cv2.FaceRecognizerSF.create", return_value=recognizer),
    ):
        adapter = OpenCvSFaceIdentityAdapter(str(detector_model), str(recognizer_model))
        # Pass 1 high resolution sharp crop (100x100 texture) and 1 flat blur crop (100x100 constant)
        sharp_crop = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        blur_crop = np.full((100, 100, 3), 128, dtype=np.uint8)
        result = adapter.embed_player_crops([sharp_crop, blur_crop])

    assert result is not None
    assert result.sample_count == 2
    # Result embedding is closer to Vector 1 [1.0, 0.0] than unweighted average
    assert result.embedding[0] > 0.90
    assert result.embedding[1] < 0.40
