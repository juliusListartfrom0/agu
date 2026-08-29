"""Lightweight face quality assessment (FQA) for robust identity enrollment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceQualityScore:
    """Detailed face quality metrics and usability flags.

    Attributes:
        sharpness_score: Normalized Laplacian variance score in [0.0, 1.0].
        resolution_score: Face bbox resolution score in [0.0, 1.0].
        pose_score: Landmark-based frontal and pose symmetry score in [0.0, 1.0].
        composite_quality: Weighted composite quality score in [0.0, 1.0].
        is_usable: True if composite_quality >= 0.40 (eligible for short-term tracking).
        is_high_quality: True if composite_quality >= 0.60 (eligible for gallery enrollment).
    """

    sharpness_score: float
    resolution_score: float
    pose_score: float
    composite_quality: float
    is_usable: bool
    is_high_quality: bool


def assess_face_crop_quality(
    image: np.ndarray,
    *,
    bbox: tuple[int, int, int, int] | None = None,
    landmarks: Sequence[tuple[float, float]] | np.ndarray | None = None,
) -> FaceQualityScore:
    """Compute composite face quality score from image crop and optional landmarks.

    Args:
        image: BGR or Grayscale image (face crop or full frame).
        bbox: Optional (x, y, w, h) bounding box if full frame is passed.
        landmarks: Optional 5-point facial landmarks:
            [(right_eye_x, right_eye_y), (left_eye_x, left_eye_y),
             (nose_tip_x, nose_tip_y),
             (right_mouth_x, right_mouth_y), (left_mouth_x, left_mouth_y)]

    Returns:
        FaceQualityScore dataclass with normalized components and thresholds.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return FaceQualityScore(0.0, 0.0, 0.0, 0.0, is_usable=False, is_high_quality=False)

    crop = image
    if bbox is not None:
        x, y, w, h = [int(v) for v in bbox]
        img_h, img_w = image.shape[:2]
        if x >= img_w or y >= img_h or x + w <= 0 or y + h <= 0 or w <= 0 or h <= 0:
            return FaceQualityScore(0.0, 0.0, 0.0, 0.0, is_usable=False, is_high_quality=False)
        x1 = max(0, min(img_w - 1, x))
        y1 = max(0, min(img_h - 1, y))
        x2 = max(0, min(img_w, x + max(1, w)))
        y2 = max(0, min(img_h, y + max(1, h)))
        if x2 <= x1 or y2 <= y1:
            return FaceQualityScore(0.0, 0.0, 0.0, 0.0, is_usable=False, is_high_quality=False)
        crop = image[y1:y2, x1:x2]

    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return FaceQualityScore(0.0, 0.0, 0.0, 0.0, is_usable=False, is_high_quality=False)

    # 1. Resolution / Scale score (0.0 at <=24px, 1.0 at >=96px)
    min_dim = min(h, w)
    resolution_score = float(np.clip((min_dim - 24.0) / 72.0, 0.0, 1.0))

    # 2. Sharpness score via Laplacian variance
    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_score = float(np.clip(laplacian_var / 300.0, 0.0, 1.0))

    # 3. Pose and symmetry score via 5-point landmarks (if available)
    pose_score = 0.70  # Default baseline when landmarks are omitted
    if landmarks is not None:
        pts = np.asarray(landmarks, dtype=np.float32)
        if pts.shape == (5, 2):
            re, le, nose, rm, lm = pts
            # Eye distance vs eye-to-nose geometry
            eye_dist = float(np.linalg.norm(re - le))
            if eye_dist > 1e-3:
                # Midpoint of eyes
                eye_mid = (re + le) / 2.0
                # Vector from eye_mid to nose
                d_re = float(np.linalg.norm(re - nose))
                d_le = float(np.linalg.norm(le - nose))
                # Yaw symmetry: ratio of distances from nose to eyes
                yaw_ratio = min(d_re, d_le) / max(d_re, d_le) if max(d_re, d_le) > 0 else 0.0
                # Eye tilt / roll penalty
                dy = abs(float(re[1] - le[1]))
                roll_penalty = max(0.0, 1.0 - (dy / eye_dist))
                pose_score = float(np.clip(0.6 * yaw_ratio + 0.4 * roll_penalty, 0.0, 1.0))

    # 4. Composite weighted quality score
    composite = float(
        np.clip(
            0.40 * sharpness_score + 0.35 * resolution_score + 0.25 * pose_score,
            0.0,
            1.0,
        )
    )

    is_usable = composite >= 0.40
    is_high_quality = composite >= 0.60

    return FaceQualityScore(
        sharpness_score=round(sharpness_score, 4),
        resolution_score=round(resolution_score, 4),
        pose_score=round(pose_score, 4),
        composite_quality=round(composite, 4),
        is_usable=is_usable,
        is_high_quality=is_high_quality,
    )
