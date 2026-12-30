"""Bounded local tools. No inference, CloudBase or host-session access on startup."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from . import candidates, checkpoints
from .checkpoints import Checkpoint
from .evidence import extract
from .export import export_review as export
from .intervals import CandidateMinutes
from .patches import Patch, commit_patch
from .review import Kind, ReviewReader, View
from .runtime import HostSignals, Runtime
from .store import Store


def register_review_tools(mcp: FastMCP, store: Store, runtime: Runtime):
    reader = ReviewReader(store)

    # Keep stdio responsive during reads, media decode and writes. Each call owns its connection.
    async def run(name, fn, *args, **kwargs):
        return await asyncio.to_thread(runtime.measure, name, fn, *args, **kwargs)

    @mcp.tool()
    async def review_summary(game: str, final_score: list[int] | None = None) -> dict[str, Any]:
        """Start or resume here. Compact ledger counts, last commit, draft and next open question.
        Supply the independently read final board [home,away] on each applicable request."""
        return await run("review_summary", lambda: reader.read(game, final_score).summary)

    @mcp.tool()
    async def next_review(
        game: str,
        kind: Kind = "all",
        cursor: str | None = None,
        limit: int = 5,
        include_deferred: bool = False,
        final_score: list[int] | None = None,
    ) -> dict[str, Any]:
        """One small queue page. Gaps and contested scenes come first. Pass next as cursor unchanged.
        Use include_deferred for leased, waiting or checked items. Restart after changes."""
        return await run(
            "next_review", lambda: reader.read(game, final_score).queue(kind, cursor, limit, include_deferred)
        )

    @mcp.tool()
    async def review_delta(
        game: str,
        view: View = "facts",
        since: int = 0,
        cursor: str | None = None,
        limit: int = 10,
        source: str | None = None,
        start: int | None = None,
        stop: int | None = None,
    ) -> dict[str, Any]:
        """Read a bounded page. Use since (exclusive revision) for facts, history, bindings or windows.
        Narrow to a source SHA and [start,stop) for facts, history, windows, issues, reads or checkpoints."""
        return await run(
            "review_delta", lambda: reader.read(game).delta(store, view, since, cursor, limit, source, start, stop)
        )

    @mcp.tool()
    async def score_gap_review(
        game: str, final_score: list[int] | None = None, cursor: str | None = None, limit: int = 5
    ) -> dict[str, Any]:
        """Compare scoreboards with observed scoring in each interval. Differences never create events."""
        return await run("score_gap_review", lambda: reader.read(game, final_score).score_gaps(cursor, limit))

    @mcp.tool()
    async def note_review_task(
        game: str,
        task: str,
        expected_revision: int,
        status: Literal["waiting", "checked", "open"],
        reason: str,
        final_score: list[int] | None = None,
    ) -> dict[str, Any]:
        """Annotate a task for this revision only. Never closes a factual issue or certifies coverage."""
        return await run(
            "note_review_task",
            lambda: reader.read(game, final_score).note(store, task, expected_revision, status, reason),
        )

    @mcp.tool()
    async def save_checkpoint(claim: str, request_id: str, previous: int, draft: Checkpoint) -> dict[str, Any]:
        """Save an unscored draft for a live lease. Use previous=0 initially. Retry with identical request ID and body."""
        return await run("save_checkpoint", checkpoints.save_checkpoint, store, claim, request_id, previous, draft)

    @mcp.tool()
    async def resume_review(
        game: str,
        source: str | None = None,
        start: int | None = None,
        request_id: str | None = None,
        checkpoint: int | None = None,
    ) -> dict[str, Any]:
        """Return one draft and its lease state. Retrieve earlier entries by sequence or request ID."""
        return await run("resume_review", checkpoints.resume_review, store, game, source, start, request_id, checkpoint)

    @mcp.tool()
    async def review_receipt(game: str, claim: str) -> dict[str, Any]:
        """Check a submission after timeout before replaying any write."""
        return await run("review_receipt", checkpoints.receipt, store, game, claim)

    @mcp.tool()
    async def submit_patch(claim: str, patch: Patch) -> dict[str, Any]:
        """Recheck only. Acknowledge prior submission and all current nonvoid event versions.
        Add exact inspected frames or changed facts. Keeps disposition uncertain. Retry identically."""
        return await run("submit_patch", lambda: {"revision": commit_patch(store, claim, patch)})

    @mcp.tool()
    async def evidence_preview(
        game: str,
        source: str,
        start: int,
        stop: int,
        frames: list[int] | None = None,
        crop: list[int] | None = None,
        width: int = 320,
        count: int = 9,
    ) -> dict[str, Any]:
        """Local JPEG path with 1..12 source frames and PTS. Optional crop [x,y,width,height].
        Sampling does not count as continuous review. Inspect the file before logging observations."""
        return await run(
            "evidence_preview", extract, store, game, source, start, stop, "preview", frames, crop, width, count
        )

    @mcp.tool()
    async def evidence_detail(
        game: str, source: str, start: int, stop: int, mode: Literal["video", "audio"], background: bool = True
    ) -> dict[str, Any]:
        """Request local silent video up to 130s or separate original audio up to 30s.
        Poll index_status(job). Missing audio samples must not be treated as observed silence."""
        if background:
            return runtime.submit(
                "evidence_detail", lambda progress: extract(store, game, source, start, stop, mode, progress=progress)
            )
        return await run("evidence_detail", extract, store, game, source, start, stop, mode)

    @mcp.tool()
    async def scoreboard_candidates(
        game: str, source: str, frames: list[int], crop: list[int] | None = None
    ) -> dict[str, Any]:
        """Optional local OCR of 1..12 frames. Verify side changes, clock, delayed updates and rulings separately."""
        return await run("scoreboard_candidates", candidates.scoreboard_candidates, store, game, source, frames, crop)

    @mcp.tool()
    async def identity_candidates(game: str, hints: list[candidates.TrackHint]) -> dict[str, Any]:
        """Compare up to 48 track segments by jersey, co-presence and confirmed bindings. No biometric inputs or writes."""
        return await run("identity_candidates", lambda: candidates.identity_candidates(reader.read(game), hints))

    @mcp.tool()
    async def review_health(game: str, signals: HostSignals | None = None) -> dict[str, Any]:
        """Local job heartbeat, response measurements and optional host guidance. Pass measured counters only."""
        return await asyncio.to_thread(runtime.health, store, game, signals)

    @mcp.tool()
    async def export_review(
        game: str, final_score: list[int] | None = None, candidates: CandidateMinutes | None = None
    ) -> dict[str, Any]:
        """Write a private HTML, CSV and JSON bundle with checksums. Optional clock intervals are estimates only."""
        return await run("export_review", lambda: export(store, reader.read(game, final_score), candidates))
