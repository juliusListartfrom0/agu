# ruff: noqa: E402 -- optional dependencies must be checked before importing the workflow.
import asyncio
import json
import os
import sys

import pytest

pytest.importorskip("av")
mcp = pytest.importorskip("mcp")
from mcp.client.stdio import stdio_client
from test_workflow import video


def test_stdio_restart(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    video(media / "a.mkv")
    env = {**os.environ, "BASKETBALL_MEDIA_ROOT": str(media), "BASKETBALL_WORKFLOW_ROOT": str(tmp_path / "state")}
    server = mcp.StdioServerParameters(command=sys.executable, args=["-B", "-m", "app.workflow.server"], env=env)

    async def run(first):
        async with stdio_client(server) as (read, write), mcp.ClientSession(read, write) as c:
            await c.initialize()

            async def call(name, **args):
                r = await c.call_tool(name, args)
                assert not r.isError, r.content[0].text
                return r.structuredContent

            tools = {t.name for t in (await c.list_tools()).tools}
            assert "publish_game" not in tools
            assert {
                "save_checkpoint",
                "submit_patch",
                "review_health",
                "review_receipt",
                "review_summary",
                "evidence_detail",
            } <= tools
            if first:
                assert "a.mkv" in (await call("list_media"))["paths"]
                await call("create_game", game="test")
                job = await call("index_video", game="test", path="a.mkv", period=1, ordinal=1, window_seconds=1)
                for _ in range(100):
                    info = await call("index_status", **job)
                    if info["status"] == "complete":
                        break
                    await asyncio.sleep(0.02)
                assert info["frames"] == 20 and info["phase"] == "finished"
                assert info["processed_bytes"] == (media / "a.mkv").stat().st_size
            win = (await call("claim_window", game="test"))["window"]
            assert win["start"] == (0 if first else 10)
            clip = await call("evidence_clip", claim=win["claim"])
            f = await call("locate_frame", game="test", source=win["source"], source_seconds=win["start_sec"])
            assert f["frame"] == win["start"]
            await call(
                "submit_window",
                claim=win["claim"],
                review=dict(
                    reviewer="synthetic",
                    origin="codex",
                    disposition="empty",
                    evidence=clip["sha256"],
                    facts=[],
                    reads=[dict(first=win["start"], stop=win["stop"], samples=10)],
                ),
            )
            assert (await call("box_score", game="test"))["reviewed"] == (1 if first else 2)
            assert (await call("review_receipt", game="test", claim=win["claim"]))["status"] == "committed"
            summary = await call("review_summary", game="test")
            assert summary["reviewed"] == (1 if first else 2)
            health = await call("review_health", game="test")
            usage = health["exchanges"][-1]
            assert usage["tool"] == "review_summary" and usage["input_bytes"] == len('{"game":"test"}')
            assert usage["output_bytes"] == len(json.dumps(summary, ensure_ascii=False, separators=(",", ":")).encode())
            assert win["claim"] not in json.dumps(health)
            if not first:
                lease = (await call("claim_window", game="test", reopen_completed_claim=win["claim"]))["window"]
                saved = await call(
                    "save_checkpoint",
                    claim=lease["claim"],
                    request_id="retry1",
                    previous=0,
                    draft=dict(reviewer="test", note="private observation", next_frame=win["start"]),
                )
                draft = await call("resume_review", game="test", request_id="retry1")
                assert draft["claim"] == lease["claim"] and draft["checkpoint"] == saved["checkpoint"]
                assert (await call("evidence_clip", claim=lease["claim"]))["cached"]
                patch = dict(
                    reviewer="test",
                    origin="human",
                    versions={},
                    prior_submission=draft["last_submitted"],
                    expected_checkpoint=draft["checkpoint"],
                    evidence=clip["sha256"],
                )
                receipt = await call("submit_patch", claim=lease["claim"], patch=patch)
                assert receipt == await call("submit_patch", claim=lease["claim"], patch=patch)
                assert (await call("review_summary", game="test"))["reviewed"] == 1
                assert "private observation" not in json.dumps(await call("review_health", game="test"))

    asyncio.run(run(True))
    asyncio.run(run(False))
