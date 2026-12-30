# ruff: noqa: E402,F401,F811
"""Job controls and media-boundary checks, including absent optional dependencies."""

import json
import threading
import wave
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

av = pytest.importorskip("av")
pytest.importorskip("PIL")
from test_workflow import game

from app.workflow.candidates import scoreboard_candidates
from app.workflow.evidence import extract
from app.workflow.ocr_worker import _read
from app.workflow.runtime import HostSignals, Runtime, guidance
from app.workflow.store import Store


def test_audio_preserves_timestamp_holes(tmp_path):
    video = tmp_path / "test.mkv"
    with av.open(str(video), "w") as out:
        v = out.add_stream("ffv1", rate=10)
        v.codec_context.width = v.codec_context.height = 32
        v.codec_context.pix_fmt = "yuv420p"
        a = out.add_stream("pcm_s16le", rate=16000)
        a.codec_context.layout = "mono"
        for i in range(10):
            f = av.VideoFrame(32, 32, format="yuv420p")
            f.pts = i
            f.time_base = Fraction(1, 10)
            for packet in v.encode(f):
                out.mux(packet)
            if i in {0, 4, 5, 9}:
                continue
            sound = av.AudioFrame(format="s16", layout="mono", samples=1600)
            sound.sample_rate = 16000
            sound.pts = i * 1600
            sound.time_base = Fraction(1, 16000)
            sound.planes[0].update(b"\x01\x00" * 1600)
            for packet in a.encode(sound):
                out.mux(packet)
        for encoder in (v, a):
            for packet in encoder.encode():
                out.mux(packet)
    db = Store(tmp_path / "ledger", tmp_path)
    db.create("test", "v1")
    src = db.register("test", video.name, 1, 1)["source"]
    got = extract(db, "test", src, 0, 10, "audio")
    assert got["recorded_samples"] == [[1600, 6400], [9600, 14400]]
    with wave.open(got["path"]) as reader:
        assert reader.getnframes() == 16000 and reader.getframerate() == 16000
        assert reader.readframes(1600) == bytes(3200)
        assert reader.readframes(1) == b"\x01\x00"
    assert db.report("test")["reviewed"] == 0


def test_runtime_cancel_and_progress(game):
    rt = Runtime()
    started = threading.Event()
    proceed = threading.Event()

    def stall(progress):
        progress(1)
        started.set()
        assert proceed.wait(10)
        progress(2)
        return {}

    try:
        job = rt.submit("evidence", stall)
        assert started.wait(5)
        second = rt.submit("index", stall)
        assert rt.status(**second)["status"] == "queued"
        assert rt.status(**second, cancel=True)["status"] == "cancelled"
        signals = HostSignals(stream_errors_without_progress=2, stalled_seconds=600)
        assert rt.health(game, "g", signals)["guidance"] == "protect_inflight"
        assert rt.status(**job, cancel=True)["status"] == "cancelling"
    finally:
        proceed.set()
        rt.pool.shutdown()
    assert rt.status(**job)["status"] == "cancelled"
    assert not rt.health(game, "g")["active_jobs"]
    assert rt.health(game, "g", signals)["guidance"] == "check_receipt_before_resume"
    assert rt.health(game, "g")["guidance"] == "host_unknown"
    assert guidance(HostSignals(memory_stop=True)) == "pause_new_work"
    assert guidance(HostSignals(context_tokens=120000)) == "checkpoint_before_more_media"
    assert guidance(HostSignals(compressed_bytes=25000000)) == "checkpoint_before_more_media"
    assert guidance(HostSignals(phase="compacting", heartbeat_age_seconds=2)) == "protect_inflight"
    rt.measure("test", lambda: {"cached": True, "value": "not stored"})
    assert "not stored" not in json.dumps(rt.health(game, "g"))
    assert rt.health(game, "g")["counters"]["cache_hits"] == 1
    with pytest.raises(ValueError, match="unknown job"):
        Runtime().status(**job)


def test_no_ocr_dependencies_or_valid_read_does_not_record_a_score(game, monkeypatch):
    w = game.claim("g")
    args = game, "g", w["source"], [0, 3]
    monkeypatch.setattr("app.workflow.candidates._ocr", lambda payload: dict(status="ocr_extra_unavailable", reads=[]))
    result = scoreboard_candidates(*args)
    assert result["candidate_only"] and result["status"] == "ocr_extra_unavailable"
    with pytest.raises(ValueError, match="outside"):
        scoreboard_candidates(*args, crop=[1, 1, 999, 2])
    monkeypatch.setattr(
        "app.workflow.candidates._ocr", lambda payload: dict(status="complete", reads=[{"display": [3, 2]}, {}])
    )
    assert scoreboard_candidates(*args)["reads"][1]["pts"] == 310
    assert not game.report("g")["events"]


def test_ocr_conflicts_abstain():
    cv = SimpleNamespace(resize=lambda *a, **kw: None, INTER_CUBIC=0)
    reader = SimpleNamespace(read=iter([]))
    im = SimpleNamespace(shape=(100, 220, 3))

    def candidate(score):
        return SimpleNamespace(left_score=score, right_score=2, confidence=0.9)

    def run(*args):
        answers = iter(args)
        reader.read = lambda _: next(answers)
        return _read(reader, im, cv)

    assert run(candidate(9), candidate(8))["reason"] == "conflict"
    assert run(candidate(9), candidate(9))["display"] == [9, 2]
    assert run(None, None, None)["display"] is None


def test_long_source_keeps_window_boundaries_after_restart(tmp_path):
    # One hour of synthetic clock time at one frame per second, no real media.
    raw = tmp_path / "hour.mkv"
    with av.open(str(raw), "w") as out:
        stream = out.add_stream("ffv1", rate=1)
        stream.codec_context.width = stream.codec_context.height = 32
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(3600):
            frame = av.VideoFrame(32, 32, format="yuv420p")
            for plane in frame.planes:
                plane.update(bytes([i % 256]) * plane.buffer_size)
            frame.pts, frame.time_base = i, Fraction(1, 1)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    store = Store(tmp_path / "state", tmp_path)
    store.create("long", "synthetic")
    info = store.register("long", raw.name, 1, 1)
    assert info["frames"] == 3600
    reopened = Store(store.root, store.media)
    assert reopened.report("long")["windows"] == 120
    last = reopened.claim("long", source=info["source"], start=3570)
    assert last["stop"] == 3600
    clip = reopened.evidence(last["claim"], 0)
    assert (clip["start_frame"], clip["end_frame"]) == (3570, 3600)
    assert reopened.report("long")["reviewed"] == 0
