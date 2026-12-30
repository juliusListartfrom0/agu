"""Local stdio tools for the Codex workflow. No web service or model startup."""

from __future__ import annotations

import argparse
import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from app.config import Settings

from .facts import Fact, Review, Team
from .media import inspect
from .runtime import Runtime
from .store import Store
from .tools import register_review_tools


def local_server(store: Store):
    runtime = Runtime()

    @asynccontextmanager
    async def lifespan(server):
        try:
            yield {}
        finally:
            runtime.close()

    class LocalMCP(FastMCP):
        async def call_tool(self, name, arguments):
            started = time.monotonic()
            result = None
            try:
                result = await super().call_tool(name, arguments)
                return result
            finally:
                runtime.exchange(name, arguments, result, time.monotonic() - started)

    mcp = LocalMCP("AGU local review", log_level="WARNING", lifespan=lifespan)

    @mcp.tool()
    def create_game(game: str, rules: str = "assisted-v1") -> dict[str, Any]:
        """Open or create a durable game. Use an opaque ID and a frozen rules version."""
        return store.create(game, rules)

    @mcp.tool()
    def list_media(folder: str = ".") -> dict[str, Any]:
        """List supported video files directly under a directory within the configured media root."""
        directory = (store.media / folder).resolve(strict=True)
        if not directory.is_relative_to(store.media) or not directory.is_dir():
            raise ValueError("invalid folder")
        names = [
            str(p.relative_to(store.media))
            for p in sorted(directory.iterdir())
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in {".mov", ".mp4", ".mkv", ".webm"}
        ]
        return {"paths": names}

    @mcp.tool()
    def index_video(
        game: str, path: str, period: int, ordinal: int, window_seconds: int = 30, exclude_reason: str = ""
    ) -> dict[str, Any]:
        """Start full decode and SHA-256 of one file. Use unique ordinal. Excluded sources get no windows."""
        video = store.resolve(path)

        def run(progress):
            idx = inspect(
                video,
                progress=lambda n: progress(n, phase="decoding"),
                hash_progress=lambda n: progress(0, phase="hashing", processed_bytes=n),
            )
            progress(len(idx.pts), phase="registering")
            return store.register(game, path, period, ordinal, window_seconds, exclude_reason, verified=idx)

        return runtime.submit("index_video", run)

    @mcp.tool()
    def index_status(job: str, cancel: bool = False) -> dict[str, Any]:
        """Poll or cancel an index or evidence job. Only finished artefacts survive restart."""
        return runtime.status(job, cancel)

    @mcp.tool()
    def claim_window(
        game: str,
        ttl_seconds: int = 900,
        reopen_completed_claim: str | None = None,
        source: str | None = None,
        start: int | None = None,
    ) -> dict[str, Any]:
        """Lease a half-open source frame interval. Null means busy or exhausted. Explicitly reopen for corrections."""
        return {"window": store.claim(game, ttl_seconds, retry=reopen_completed_claim, source=source, start=start)}

    @mcp.tool()
    def release_window(claim: str) -> dict[str, Any]:
        """Release an unresolved lease without claiming coverage."""
        return store.release(claim)

    @mcp.tool()
    async def evidence_clip(claim: str, padding_seconds: int = 2, background: bool = False) -> dict[str, Any]:
        """Export a silent clip with frame and PTS provenance. Export alone does not certify viewing."""
        if background:
            return runtime.submit("evidence_clip", lambda progress: store.evidence(claim, padding_seconds, progress))
        return await asyncio.to_thread(runtime.measure, "evidence_clip", store.evidence, claim, padding_seconds)

    @mcp.tool()
    def locate_frame(game: str, source: str, source_seconds: float) -> dict[str, Any]:
        """Find nearest original video frame using seconds from the first displayed frame, not clip zero."""
        with store.connect() as db:
            _, idx = store.source(db, game, source)
            f = idx.frame_at(source_seconds)
            return {"frame": f, "pts": idx.pts[f], "second": idx.seconds(f)}

    @mcp.tool()
    def submit_window(claim: str, review: Review, expected_checkpoint: int | None = None) -> dict[str, Any]:
        """Commit one observed, empty or uncertain window. Evidence is the last exported clip SHA. Retry unchanged."""
        if review.origin == "historical":
            raise ValueError("use offline replay for historical data")
        return {"revision": store.commit(claim, review, expected_checkpoint=expected_checkpoint)}

    @mcp.tool()
    def revise_event(game: str, expected_version: int, fact: Fact, reviewer: str) -> dict[str, Any]:
        """Append a corrected event or explicit void. Preserve its ID and owning window."""
        return {"revision": store.revise(game, expected_version, fact, reviewer)}

    @mcp.tool()
    def bind_actor(
        game: str, expected_revision: int, team: Team, actor: str, player_id: str | None, reason: str
    ) -> dict[str, Any]:
        """Bind a confirmed game actor to an existing player ID. Null removes the association."""
        return {"revision": store.bind(game, expected_revision, team, actor, player_id, reason)}

    @mcp.tool()
    def review_page(game: str, offset: int = 0, history: bool = False) -> dict[str, Any]:
        """List window progress or historical event versions. Follow next until null."""
        return store.page(game, offset, history)

    @mcp.tool()
    def box_score(game: str, final_score: list[int] | None = None) -> dict[str, Any]:
        """Recompute observed counts, minutes evidence and score differences. No write or acceptance."""
        return store.report(game, final_score)

    register_review_tools(mcp, store, runtime)
    return mcp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("local", "handoff"), default="local", nargs="?")
    args = parser.parse_args()
    cfg = Settings(_env_file=None)
    root = Path(cfg.workflow_root)
    if args.mode == "local":
        if not cfg.media_root:
            parser.error("set BASKETBALL_MEDIA_ROOT to the authorized directory")
        server = local_server(Store(root, Path(cfg.media_root)))
    else:
        from .handoff import handoff_server

        server = handoff_server(cfg)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
