"""Exercise the 28 local tools via the generated stdio manifest using only synthetic data."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mcp
from mcp.client.stdio import stdio_client


async def exercise(server, media):
    async with stdio_client(server) as streams, mcp.ClientSession(*streams) as session:
        await session.initialize()
        expected = {tool.name for tool in (await session.list_tools()).tools}
        used = set()

        async def call(name, **args):
            reply = await session.call_tool(name, args)
            assert not reply.isError, (name, reply.content)
            used.add(name)
            return reply.structuredContent

        async def wait(job):
            for _ in range(300):
                result = await call("index_status", **job)
                if result["status"] in ("failed", "cancelled", "complete"):
                    return result
                await asyncio.sleep(0.05)
            raise AssertionError("synthetic job did not finish")

        game = "sample"
        assert (await call("list_media"))["paths"] == ["synthetic.mkv"]
        await call("create_game", game=game)
        broken = media / "invalid.mkv"
        broken.write_bytes(b"no video")
        invalid = await wait(await call("index_video", game=game, path=broken.name, period=1, ordinal=2))
        assert invalid["status"] == "failed" and str(media) not in json.dumps(invalid)
        index = await wait(await call("index_video", game=game, path="synthetic.mkv", period=1, ordinal=1))
        assert index["status"] == "complete"
        source = index["source"]
        region = dict(game=game, source=source, start=0, stop=10)
        assert (await call("locate_frame", game=game, source=source, source_seconds=0.3))["frame"] == 3
        assert len((await call("evidence_preview", **region))["frames"]) == 9
        assert (await wait(await call("evidence_detail", **region, mode="video")))["status"] == "complete"
        assert (await wait(await call("evidence_detail", **region, mode="audio")))["status"] == "failed"
        ocr = await call("scoreboard_candidates", game=game, source=source, frames=[2])
        assert ocr["candidate_only"] and ocr["status"] in {"complete", "ocr_extra_unavailable"}, ocr["status"]
        hint = dict(team="home", source=source, actor="a", first=0, stop=10)
        assert (await call("identity_candidates", game=game, hints=[hint]))["candidate_only"]
        summary = await call("review_summary", game=game)
        task = (await call("next_review", game=game))["items"][0]
        await call(
            "note_review_task",
            game=game,
            task=task["task"],
            status="open",
            reason="fixture",
            expected_revision=summary["revision"],
        )
        window = (await call("claim_window", game=game))["window"]
        assert (await call("release_window", claim=window["claim"]))["released"]
        claim = (await call("claim_window", game=game))["window"]["claim"]
        clip = await call("evidence_clip", claim=claim)
        saved = await call(
            "save_checkpoint",
            claim=claim,
            previous=0,
            request_id="sample1",
            draft=dict(reviewer="test", note="pending", next_frame=0),
        )
        assert (await call("resume_review", game=game, request_id="sample1"))["claim"] == claim
        fact = dict(
            id="s",
            kind="shot",
            team="home",
            actor="a",
            frame=3,
            state="observed",
            outcome="made",
            value=2,
            reason="synthetic only",
        )
        body = dict(reviewer="test", origin="codex", disposition="uncertain", evidence=clip["sha256"], facts=[fact])
        revision = (await call("submit_window", claim=claim, review=body, expected_checkpoint=saved["checkpoint"]))[
            "revision"
        ]
        assert (await call("review_receipt", game=game, claim=claim))["revision"] == revision
        updated = await call(
            "revise_event", game=game, expected_version=revision, fact={**fact, "value": 3}, reviewer="test"
        )
        await call(
            "bind_actor",
            game=game,
            expected_revision=updated["revision"],
            team="home",
            actor="a",
            player_id="sample_account",
            reason="fixture",
        )
        score = await call("box_score", game=game)
        assert "sample_account" not in json.dumps(score) and score["teams"]["home"]["points"] == 3
        assert (await call("review_page", game=game))["items"]
        assert (await call("review_delta", game=game))["items"][0]["value"] == 3
        assert (await call("score_gap_review", game=game, final_score=[4, 0]))["total"] == 1
        again = (await call("claim_window", game=game, reopen_completed_claim=claim))["window"]["claim"]
        evidence = await call("evidence_clip", claim=again)
        patch = dict(
            reviewer="test",
            origin="codex",
            evidence=evidence["sha256"],
            prior_submission=revision,
            versions={"s": updated["revision"]},
        )
        await call("submit_patch", claim=again, patch=patch)
        assert (await call("review_health", game=game))["last_submission"]
        report = await call("export_review", game=game)
        assert Path(report["path"]).is_file() and not report["independent_acceptance_passed"]
        assert not report["independent_recount_differences"]
        assert used == expected and len(used) == 28
        print("28/28 local MCP tools exercised. OCR:", ocr["status"])


def smoke(root):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        demo = work / "example"
        media, state = demo / "media", demo / "state"
        command = [sys.executable, "-B", str(root.resolve() / "scripts/run_workflow.py")]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("BASKETBALL_", "PYTHONPATH"))}
        for args in (["demo", demo], ["install", "--prepare-only", "--media", media, "--state", state]):
            subprocess.run([*command, *args], cwd=work, env=env, check=True, timeout=40, capture_output=True)
        manifest = next(state.glob("plugin-*/marketplace/plugins/agu-basketball/mcp.json"))
        params = json.loads(manifest.read_text())["mcpServers"]["agu-local"]
        asyncio.run(exercise(mcp.StdioServerParameters(**params, cwd=work), media))


if __name__ == "__main__":
    smoke(Path(sys.argv[1]))
