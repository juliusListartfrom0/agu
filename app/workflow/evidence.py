"""Private, content-checked local media. No binary payload is returned via MCP."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import wave
from fractions import Fraction
from pathlib import Path
from typing import Literal

import av
from PIL import Image, ImageDraw

from .media import Index, clip, fingerprint

VERSION = "pts-v2"


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _metadata_digest(receipt):
    return hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _cached(folder, path, idx, params, create):
    # The lock is per artefact, never a write transaction on the review ledger.
    # SQLite also releases it after a killed encoder.
    if fingerprint(path) != idx.signature:
        raise ValueError("source changed")
    identity = [VERSION, av.__version__, idx.sha, *params]
    ident = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    out = folder / ident[:2] / ident
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = out / "receipt.json"
    lock = sqlite3.connect(out / "lock.db", timeout=180)
    try:
        lock.execute("BEGIN IMMEDIATE")
        try:
            saved = json.loads(manifest.read_text())
            if not isinstance(saved, dict) or saved.pop("metadata_sha256", None) != _metadata_digest(saved):
                raise ValueError("damaged receipt")
            target = out / saved["name"]
            if (
                target.parent == out
                and not target.is_symlink()
                and saved["key"] == ident
                and _sha(target) == saved["sha256"]
                and fingerprint(path) == idx.signature
            ):
                return {**saved["data"], "path": str(target), "sha256": saved["sha256"], "cached": True}
        except (FileNotFoundError, KeyError, ValueError, TypeError):
            pass
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            data = create(Path(tmp))
            media = Path(data.pop("path"))
            if fingerprint(path) != idx.signature:
                raise ValueError("source changed during extraction")
            sha = data.pop("sha256", None) or _sha(media)
            name = sha + media.suffix
            target = out / name
            os.chmod(media, 0o600)
            media.replace(target)
            staged = Path(tmp) / "receipt.json"
            receipt = dict(key=ident, name=name, sha256=sha, data=data)
            receipt["metadata_sha256"] = _metadata_digest(receipt)
            staged.write_text(json.dumps(receipt))
            staged.replace(manifest)
            return {**data, "path": str(target), "sha256": sha, "cached": False}
    finally:
        lock.close()


def cached_clip(path: Path, idx: Index, start: int, stop: int, folder: Path, progress=None):
    return _cached(folder, path, idx, ["silent", start, stop], lambda tmp: clip(path, idx, start, stop, tmp, progress))


def decoded(path: Path, idx: Index, frames: list[int]):
    """Walk forward from a keyframe, requiring every requested PTS."""
    todo = iter(frames)
    f = next(todo)
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        video = container.streams.video[0]
        video.codec_context.thread_count = 2
        container.seek(idx.pts[f], stream=video, backward=True)
        for frame in container.decode(video):
            if frame.pts is None or frame.is_corrupt or frame.pts > idx.pts[f]:
                raise ValueError("source frame does not match index")
            if frame.pts == idx.pts[f]:
                yield f, frame
                f = next(todo, None)
                if f is None:
                    return
    raise ValueError("missing requested frame")


def _sheet(tmp, path, idx, frames, crop, width):
    cols = min(3, len(frames))
    image = None
    for n, (f, frame) in enumerate(decoded(path, idx, frames)):
        area = crop or [0, 0, frame.width, frame.height]
        x, y, w, h = area
        if x < 0 or y < 0 or min(w, h) < 1 or x + w > frame.width or y + h > frame.height:
            raise ValueError("crop outside frame")
        # Crop before scaling for small shirt numbers and clocks.
        tile = frame.to_image().crop((x, y, x + w, y + h))
        tile.thumbnail((width, min(320, 1200 // ((len(frames) + cols - 1) // cols) - 22)))
        if image is None:
            tw, th = max(100, tile.width), tile.height + 22
            image = Image.new("RGB", (cols * tw, th * ((len(frames) + cols - 1) // cols)), "#10243c")
        left, top = (n % cols) * tw, (n // cols) * th
        image.paste(tile, (left + (tw - tile.width) // 2, top))
        label = f"f{f}  {idx.seconds(f):.3f}s" if tw >= 144 else f"f{f}"
        ImageDraw.Draw(image).text((left + 3, top + th - 19), label, fill="white")
    dest = tmp / "sheet.jpg"
    image.save(dest, quality=90)
    return dict(path=str(dest), frames=frames, pts=[idx.pts[j] for j in frames], crop=crop, size=list(image.size))


def _sound(tmp, path, idx, start, stop):
    """Preserve the source time origin. Unrecorded intervals are explicit."""
    rate = 16000
    a = Fraction(idx.pts[start] * idx.num, idx.den)
    b = Fraction(idx.timestamp(stop) * idx.num, idx.den)
    samples = round((b - a) * rate)
    if not 0 < samples <= rate * 30:
        raise ValueError("request 1 sample to 30 seconds of original audio")
    data = bytearray(samples * 2)
    spans = []

    def put(frame):
        if frame.pts is None or frame.time_base is None:
            raise ValueError("no audio time reference")
        offset = round((frame.pts * frame.time_base - a) * rate)
        lo, hi = max(offset, 0), min(offset + frame.samples, samples)
        if lo < hi:
            data[lo * 2 : hi * 2] = bytes(frame.planes[0])[(lo - offset) * 2 : (hi - offset) * 2]
            if spans and lo <= spans[-1][1]:
                spans[-1][1] = max(hi, spans[-1][1])
            else:
                spans.append([lo, hi])

    with av.open(str(path), options={"protocol_whitelist": "file"}) as source:
        if not source.streams.audio:
            raise ValueError("source has no audio")
        audio = source.streams.audio[0]
        source.seek(max(0, int((a - Fraction(1, 2)) / audio.time_base)), stream=audio, backward=True)
        sampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        started = False
        for frame in source.decode(audio):
            if frame.pts is None or frame.is_corrupt:
                raise ValueError("invalid audio frames")
            if frame.pts * frame.time_base >= b:
                break
            started = True
            for part in sampler.resample(frame):
                put(part)
        if started:
            for part in sampler.resample(None):
                put(part)
    if not spans or len(spans) > 64:
        raise ValueError("no continuous timestamped audio in requested range")
    dest = tmp / "source.wav"
    with wave.open(str(dest), "wb") as out:
        out.setparams((1, 2, rate, samples, "NONE", "not compressed"))
        out.writeframes(data)
    return dict(path=str(dest), sample_rate=rate, recorded_samples=spans, samples=samples)


def extract(
    store,
    game: str,
    source: str,
    start: int,
    stop: int,
    mode: Literal["preview", "video", "audio"] = "preview",
    frames: list[int] | None = None,
    crop: list[int] | None = None,
    width: int = 320,
    count: int = 9,
    progress=None,
):
    """Take bounded previews, an original-audio WAV or a verified silent detail clip."""
    with store.connect() as db:
        path, idx = store.source(db, game, source)
    if not 0 <= start < stop <= len(idx.pts) or idx.seconds(stop) - idx.seconds(start) > 130:
        raise ValueError("invalid evidence range")
    if mode == "video":
        return cached_clip(path, idx, start, stop, store.root / "clips", progress)
    if mode == "preview":
        if not 1 <= count <= 12 or not 128 <= width <= 480 or (crop is not None and len(crop) != 4):
            raise ValueError("invalid preview settings")
        if frames is None:
            count = min(count, stop - start)
            frames = [start + i * (stop - start - 1) // max(1, count - 1) for i in range(count)]
        if not 1 <= len(frames) <= 12 or frames != sorted(set(frames)) or not start <= frames[0] <= frames[-1] < stop:
            raise ValueError("request 1..12 ordered frames inside the range")
        params = [mode, frames, crop, width]

        def create(tmp):
            return _sheet(tmp, path, idx, frames, crop, width)
    elif mode == "audio":
        params = [mode, start, stop]

        def create(tmp):
            return _sound(tmp, path, idx, start, stop)
    else:
        raise ValueError("unknown evidence mode")
    result = _cached(store.root / "previews", path, idx, params, create)
    if progress:
        progress(len(frames) if mode == "preview" else stop - start)
    return dict(
        source=idx.sha,
        start_frame=start,
        end_frame=stop,
        offset_pts=idx.pts[start],
        time_base=[idx.num, idx.den],
        offset_seconds=idx.seconds(start),
        **result,
    )
