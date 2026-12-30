"""Single-host review health. Hosts supply optional numeric signals, never conversation data."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class HostSignals(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    context_tokens: int | None = Field(default=None, ge=0)
    compressed_bytes: int | None = Field(default=None, ge=0)
    stream_errors_without_progress: int = Field(default=0, ge=0)
    stalled_seconds: int = Field(default=0, ge=0)
    phase: Literal["sampling", "compacting", "tool", "unknown"] = "unknown"
    heartbeat_age_seconds: int | None = Field(default=None, ge=0)
    memory_stop: bool = False


def guidance(signals: HostSignals | None, working=False):
    """Advisory only. Missing observations are not evidence of a stall."""
    if signals is None:
        return "host_unknown"
    if signals.memory_stop:
        return "pause_new_work"
    if working or (
        signals.phase == "compacting"
        and signals.heartbeat_age_seconds is not None
        and signals.heartbeat_age_seconds < 90
    ):
        return "protect_inflight"
    if signals.stream_errors_without_progress >= 2 and signals.stalled_seconds >= 540:
        return "check_receipt_before_resume"
    if (signals.context_tokens or 0) >= 120000 or (signals.compressed_bytes or 0) >= 25000000:
        return "checkpoint_before_more_media"
    return "continue"


class Runtime:
    """Manages only this process. Committed state and drafts live in SQLite."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="review")
        self.lock = threading.RLock()
        self.jobs = {}
        self.samples = deque(maxlen=64)
        self.exchanges = deque(maxlen=8)
        self.counters = Counter()

    def measure(self, tool, fn, *args, **kw):
        started = time.monotonic()
        ok = False
        size = 0
        hit = None
        try:
            data = fn(*args, **kw)
            size = len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())
            hit = data.get("cached")
            ok = True
            return data
        finally:
            with self.lock:
                self.counters["calls"] += 1
                self.counters["errors"] += not ok
                if hit is not None:
                    self.counters["cache_hits" if hit else "cache_misses"] += 1
                self.samples.append(
                    dict(
                        tool=tool,
                        ok=ok,
                        elapsed_ms=round((time.monotonic() - started) * 1000, 2),
                        json_bytes=size,
                        at=time.time(),
                    )
                )

    def exchange(self, name, arguments, result, elapsed):
        """Record structural sizes only, excluding duplicated text and transport framing."""

        def size(value):
            return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())

        structured = result[1] if isinstance(result, tuple) and len(result) == 2 else result
        row = dict(
            tool=name if name.isidentifier() and len(name) <= 48 else "unknown",
            ok=result is not None,
            elapsed_ms=round(elapsed * 1000, 2),
            input_bytes=size(arguments),
            output_bytes=size(structured) if isinstance(structured, dict) else None,
        )
        with self.lock:
            self.exchanges.append(row)

    def close(self):
        with self.lock:
            for future, flag, _ in self.jobs.values():
                if not future.done():
                    flag.set()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def submit(self, kind, work):
        with self.lock:
            if len(self.jobs) >= 64:
                for old, (future, _, _) in list(self.jobs.items()):
                    if future.done():
                        del self.jobs[old]
                        break
                else:
                    raise ValueError("job queue full")
            job = uuid4().hex
            flag = threading.Event()
            state = dict(kind=kind, phase="queued", completed_frames=0, heartbeat=time.time())

            def progress(count, *, phase="processing", processed_bytes=None):
                with self.lock:
                    state.update(completed_frames=count, heartbeat=time.time(), phase=phase)
                    if processed_bytes is not None:
                        state["processed_bytes"] = processed_bytes
                if flag.is_set():
                    raise InterruptedError("cancelled")

            def run():
                progress(0)
                result = self.measure(kind, work, progress)
                with self.lock:
                    state.update(phase="finished", heartbeat=time.time())
                return result

            self.jobs[job] = (self.pool.submit(run), flag, state)
            return {"job": job}

    def status(self, job, cancel=False):
        with self.lock:
            if job not in self.jobs:
                raise ValueError("unknown job; check saved receipt and resubmit unfinished work after restart")
            future, flag, state = self.jobs[job]
            if cancel and not future.done():
                flag.set()
                future.cancel()
            if future.cancelled() or (future.done() and isinstance(future.exception(), InterruptedError)):
                return {"status": "cancelled", **state}
            if future.done():
                error = future.exception()
                if error is not None:
                    reason = (
                        str(error)
                        if type(error) is ValueError
                        else "Check the source, output directory and job inputs."
                    )
                    return {**state, "status": "failed", "error": reason}
                return {"status": "complete", **state, **future.result()}
            status = "cancelling" if flag.is_set() else "running" if future.running() else "queued"
            return {"status": status, **state}

    def health(self, store, game, signals=None):
        from .store import one

        with store.connect() as db:
            ledger = dict(one(db, "SELECT * FROM games WHERE game=?", game))
            ledger["last_submission"] = db.execute(
                "SELECT max(revision) FROM decisions WHERE game=?", (game,)
            ).fetchone()[0]
            ledger["last_checkpoint_at"] = db.execute(
                "SELECT max(created) FROM checkpoints WHERE game=?", (game,)
            ).fetchone()[0]
        with self.lock:
            active = [dict(job=k, running=f.running(), **s) for k, (f, _, s) in self.jobs.items() if not f.done()]
            working = any(x["running"] and time.time() - x["heartbeat"] < 90 for x in active)
            return dict(
                **ledger,
                active_jobs=len(active),
                jobs=active[:8],
                recent=list(self.samples)[-8:],
                exchanges=list(self.exchanges),
                counters=dict(self.counters),
                guidance=guidance(signals, working),
                host_signals_provided=signals is not None,
            )
