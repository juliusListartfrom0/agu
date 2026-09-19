"""Frame providers for basketball event candidate review."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np

from app.analysis.schemas import GameEventResponse


def _review_frame_bounds(
    event: GameEventResponse,
    *,
    source_fps: float,
    pre_seconds: float = 3.0,
    post_seconds: float = 3.0,
) -> tuple[int, int]:
    """Calculate start and end frames around an event anchor."""
    anchor = event.outcome_frame or event.release_frame or (event.start_frame + event.end_frame) // 2
    start = max(0, int(anchor - round(source_fps * pre_seconds)))
    end = int(anchor + round(source_fps * post_seconds))
    return start, end


class VideoEventFrameProvider:
    """Extracts bounded chronological frames around an event from a video file."""

    def __init__(
        self,
        video_path: str | Path,
        *,
        sample_fps: float = 4.0,
        review_pre_seconds: float = 3.0,
        review_post_seconds: float = 3.0,
    ) -> None:
        self.video_path = Path(video_path)
        self.sample_fps = max(1.0, float(sample_fps))
        self.review_pre_seconds = max(0.5, float(review_pre_seconds))
        self.review_post_seconds = max(0.5, float(review_post_seconds))

        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            raise RuntimeError(f"unable to open video: {self.video_path}")
        self.source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        capture.release()

    def __call__(self, event: GameEventResponse) -> list[np.ndarray]:
        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            return []
        stride = max(1, int(round(self.source_fps / self.sample_fps)))
        frames: list[np.ndarray] = []
        start_frame, end_frame = _review_frame_bounds(
            event,
            source_fps=self.source_fps,
            pre_seconds=self.review_pre_seconds,
            post_seconds=self.review_post_seconds,
        )
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_number = start_frame
            while frame_number <= end_frame:
                ok, frame = capture.read()
                if not ok:
                    break
                if (frame_number - start_frame) % stride == 0:
                    frames.append(frame)
                frame_number += 1
        finally:
            capture.release()
        return frames


class InMemoryEventFrameProvider:
    """Returns pre-loaded or synthetic frames for testing and benchmarks."""

    def __init__(
        self,
        default_frames: Optional[Sequence[np.ndarray]] = None,
        frames_by_event_id: Optional[Mapping[str, Sequence[np.ndarray]]] = None,
        frames_by_event: Optional[Mapping[str, Sequence[np.ndarray]]] = None,
    ) -> None:
        self.default_frames = (
            list(default_frames)
            if default_frames is not None
            else [np.zeros((112, 112, 3), dtype=np.uint8) for _ in range(6)]
        )
        mapping = frames_by_event_id if frames_by_event_id is not None else frames_by_event
        self.frames_by_event_id = dict(mapping or {})

    def __call__(self, event: GameEventResponse) -> Sequence[np.ndarray]:
        return self.frames_by_event_id.get(event.event_id, self.default_frames)
