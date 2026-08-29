"""Unit tests for Face Quality Assessment (FQA) module."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.analysis.face_quality import FaceQualityScore, assess_face_crop_quality


def test_assess_face_crop_quality_empty_and_invalid():
    score = assess_face_crop_quality(np.zeros((0, 0, 3), dtype=np.uint8))
    assert isinstance(score, FaceQualityScore)
    assert score.composite_quality == 0.0
    assert not score.is_usable
    assert not score.is_high_quality

    score_none = assess_face_crop_quality(None)  # type: ignore
    assert score_none.composite_quality == 0.0
    assert not score_none.is_usable


def test_assess_face_crop_quality_small_and_blurry():
    # 16x16 solid image (below 24px threshold, zero gradient)
    small_blur = np.full((16, 16, 3), 128, dtype=np.uint8)
    score = assess_face_crop_quality(small_blur)
    assert score.resolution_score == 0.0
    assert score.sharpness_score == 0.0
    assert not score.is_usable
    assert not score.is_high_quality


def test_assess_face_crop_quality_sharp_high_res():
    # 120x120 synthetic texture with high Laplacian variance
    np.random.seed(42)
    high_res_sharp = np.random.randint(0, 256, (120, 120, 3), dtype=np.uint8)
    score = assess_face_crop_quality(high_res_sharp)
    assert score.resolution_score == 1.0
    assert score.sharpness_score > 0.80
    assert score.composite_quality >= 0.60
    assert score.is_high_quality
    assert score.is_usable


def test_assess_face_crop_quality_with_bbox():
    # Full frame 200x200, crop valid 80x80 region
    full_frame = np.zeros((200, 200, 3), dtype=np.uint8)
    np.random.seed(42)
    full_frame[50:150, 50:150] = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

    score = assess_face_crop_quality(full_frame, bbox=(50, 50, 100, 100))
    assert score.resolution_score > 0.9
    assert score.sharpness_score > 0.8
    assert score.is_high_quality

    # Out of bounds / invalid bbox
    invalid_score = assess_face_crop_quality(full_frame, bbox=(300, 300, 50, 50))
    assert invalid_score.composite_quality == 0.0


def test_assess_face_crop_quality_landmarks_pose():
    # Synthetic face with balanced landmarks (frontal)
    img = np.random.randint(0, 256, (96, 96, 3), dtype=np.uint8)
    frontal_landmarks = np.array(
        [
            [30.0, 35.0],  # right eye
            [66.0, 35.0],  # left eye
            [48.0, 55.0],  # nose
            [34.0, 75.0],  # right mouth
            [62.0, 75.0],  # left mouth
        ],
        dtype=np.float32,
    )
    score_frontal = assess_face_crop_quality(img, landmarks=frontal_landmarks)
    assert score_frontal.pose_score >= 0.80

    # Profile landmarks (extreme asymmetric yaw: nose close to right eye)
    profile_landmarks = np.array(
        [
            [15.0, 35.0],  # right eye
            [35.0, 35.0],  # left eye
            [17.0, 55.0],  # nose (strongly shifted towards right eye)
            [16.0, 75.0],  # right mouth
            [30.0, 75.0],  # left mouth
        ],
        dtype=np.float32,
    )
    score_profile = assess_face_crop_quality(img, landmarks=profile_landmarks)
    assert score_profile.pose_score < score_frontal.pose_score
