"""Immutable video index and frame-accurate, silent evidence windows."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from bisect import bisect_left
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import av


def fingerprint(path: Path) -> tuple[int, ...]:
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@dataclass(frozen=True)
class Index:
    sha: str
    signature: tuple[int, ...]
    num: int
    den: int
    pts: list[int]
    stop: int

    def timestamp(self, frame: int) -> int:
        return self.stop if frame == len(self.pts) else self.pts[frame]

    def seconds(self, frame: int) -> float:
        return (self.timestamp(frame) - self.pts[0]) * self.num / self.den

    def frame_at(self, seconds: float) -> int:
        if not 0 <= seconds < self.seconds(len(self.pts)):
            raise ValueError("time outside source")
        t = self.pts[0] + Fraction(str(seconds)) * self.den / self.num
        pos = min(bisect_left(self.pts, t), len(self.pts) - 1)
        return pos - 1 if pos and t - self.pts[pos - 1] < self.pts[pos] - t else pos

    def windows(self, seconds: int):
        if not 1 <= seconds <= 120:
            raise ValueError("window must be 1..120 seconds")
        start = 0
        while start < len(self.pts):
            end = bisect_left(self.pts, self.pts[start] + Fraction(seconds * self.den, self.num))
            yield start, end
            start = end

    def save(self, path: Path):
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
            json.dump(asdict(self), handle, separators=(",", ":"))

    @classmethod
    def load(cls, path: Path) -> Index:
        data = json.loads(path.read_text())
        data["signature"] = tuple(data["signature"])
        return cls(**data)


def inspect(path: Path, cancelled=None, *, progress=None, hash_progress=None) -> Index:
    before = fingerprint(path)
    with path.open("rb") as handle:
        hasher = hashlib.sha256()
        while chunk := handle.read(4 * 1024 * 1024):
            if cancelled and cancelled():
                raise InterruptedError("indexing cancelled")
            hasher.update(chunk)
            if hash_progress:
                hash_progress(handle.tell())
        digest = hasher.hexdigest()
    pts = []
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        if not container.streams.video:
            raise ValueError("source has no video stream")
        stream = container.streams.video[0]
        stream.codec_context.options = {"err_detect": "explode"}
        for frame in container.decode(stream):
            if cancelled and cancelled():
                raise InterruptedError("indexing cancelled")
            if frame.is_corrupt or frame.pts is None or (pts and frame.pts <= pts[-1]):
                raise ValueError("corrupt frame or invalid timestamp")
            pts.append(frame.pts)
            if progress and len(pts) % 60 == 0:
                progress(len(pts))
            duration = frame.duration
        if not pts or (stream.frames and stream.frames != len(pts)):
            raise ValueError("incomplete video or inconsistent frame count")
        tb = stream.time_base
        if not duration and stream.duration and stream.start_time is not None:
            duration = stream.start_time + stream.duration - pts[-1]
        if not duration or duration < 1:
            raise ValueError("missing last frame duration")
    if fingerprint(path) != before:
        raise ValueError("source changed while indexing")
    return Index(digest, before, tb.numerator, tb.denominator, pts, pts[-1] + duration)


def clip(path: Path, index: Index, start: int, end: int, folder: Path, progress=None) -> dict:
    """Use source PTS as clip time base. Validate all encoded frame times before handing off."""
    if not 0 <= start < end <= len(index.pts) or index.seconds(end) - index.seconds(start) > 130:
        raise ValueError("invalid clip interval")
    if fingerprint(path) != index.signature:
        raise ValueError("source changed")
    folder.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(suffix=".mp4", dir=folder)
    os.close(fd)
    tb = Fraction(index.num, index.den)
    first = index.pts[start]
    try:
        with av.open(str(path), options={"protocol_whitelist": "file"}) as src, av.open(name, "w") as out:
            stream = src.streams.video[0]
            src.seek(first, stream=stream, backward=True)
            video = out.add_stream("libx264", rate=stream.average_rate or 30)
            video.codec_context.width, video.codec_context.height = (
                stream.codec_context.width,
                stream.codec_context.height,
            )
            video.codec_context.pix_fmt = "yuv420p"
            video.codec_context.time_base = tb
            video.time_base = tb
            video.codec_context.options = {"preset": "veryfast", "crf": "18", "bf": "0"}
            i = start
            for frame in src.decode(stream):
                if frame.pts < first:
                    continue
                if frame.pts != index.pts[i] or frame.is_corrupt:
                    raise ValueError("seek diverged from index")
                frame.pts -= first
                for packet in video.encode(frame):
                    out.mux(packet)
                i += 1
                if progress and ((i - start) % 30 == 0 or i == end):
                    progress(i - start)
                if i == end:
                    break
            if i != end:
                raise ValueError("truncated window")
            for packet in video.encode():
                out.mux(packet)
        with av.open(name) as check:
            times = []
            for f in check.decode(video=0):
                times.append(f.pts * f.time_base)
                if progress and len(times) % 60 == 0:
                    progress(end - start)
        if times != [(p - first) * tb for p in index.pts[start:end]] or fingerprint(path) != index.signature:
            raise ValueError("encoded evidence failed timing validation")
        with open(name, "rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        return {
            "path": name,
            "sha256": sha,
            "source": index.sha,
            "start_frame": start,
            "end_frame": end,
            "offset_pts": first,
            "time_base": [index.num, index.den],
            "offset_seconds": index.seconds(start),
        }
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
