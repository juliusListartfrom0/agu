"""Source archive and fresh CLI/stdio checks using only a disposable demo."""

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

pytest.importorskip("av")
mcp = pytest.importorskip("mcp")
from jsonschema import Draft202012Validator  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

from app.workflow import PLUGIN_VERSION  # noqa: E402
from scripts.build_workflow_release import BASE, ROOT, build  # noqa: E402


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = tmp_path_factory.mktemp("release")
    archive = build(root)
    assert digest(archive) == archive.with_suffix(".zip.sha256").read_text().split()[0]
    assert digest(archive) == digest(build(root / "again"))
    with ZipFile(archive) as package:
        for name in package.namelist():
            assert name.startswith(BASE + "/")
            assert not set(Path(name).parts).intersection({"..", ".env", ".venv", "analysis_outputs", "integrations"})
            assert Path(name).suffix in {".md", ".py", ".json", ".txt"} or Path(name).name in {"LICENSE", "SHA256SUMS"}
            data = package.read(name)
            assert not any(x in data for x in [str(ROOT).encode(), b"/Users/", b"/Volumes/", b"BEGIN PRIVATE KEY"])
        package.extractall(root)
    return root / BASE


def test_archive_inventory_and_reference(archive):
    sums = (archive / "SHA256SUMS").read_text().splitlines()
    for line in sums:
        sha, name = line.split("  ")
        assert digest(archive / name) == sha
    assert len(sums) + 1 == sum(p.is_file() for p in archive.rglob("*"))
    requirements = (archive / "requirements.txt").read_text()
    assert "--hash=sha256:" in requirements
    assert not re.search("^(torch|ultralytics|fastapi|opencv|mlx|numpy|rapidocr)", requirements, re.M)
    sbom = json.loads((archive / "sbom.cdx.json").read_text())
    assert sbom["metadata"]["component"]["version"] == PLUGIN_VERSION
    locked = set(re.findall(r"^([a-z0-9-]+)==([^ ]+)", requirements, re.M))
    assert {(item["name"], item["version"]) for item in sbom["components"]} == locked
    schemas = json.loads((archive / "docs/input-schemas.json").read_text())
    docs = (archive / "docs/workflow-tools.md").read_text(encoding="utf-8")
    examples = re.findall(r"^\| `(\w+)` \| `(.*?)` \|", docs, re.M)
    assert len(examples) == len(schemas) == 28
    for name, example in examples:
        Draft202012Validator(schemas[name]).validate(json.loads(example))
    assert {name for name, _ in examples} == set(schemas)


def cli(root, cwd, *args, check=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BASKETBALL_", "PYTHONPATH"))}
    env.update(CODEX_HOME=str(cwd / "client"), PYTHONUTF8="1", BASKETBALL_HANDOFF_TOKEN="fixture-never-copy")
    return subprocess.run(
        [sys.executable, "-B", str(root / "scripts/run_workflow.py"), *args],
        env=env,
        cwd=cwd,
        check=check,
        timeout=45,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_invalid_install_is_local(archive, tmp_path):
    for args in (
        [],
        ["--media", "", "--state", tmp_path.parent / "explicit-empty"],
        ["--media", tmp_path / "missing"],
        ["--media", tmp_path, "--state", tmp_path / "db"],
    ):
        result = cli(archive, tmp_path, "install", "--prepare-only", *args, check=False)
        assert result.returncode == 2
        assert "fixture-never-copy" not in result.stderr
    assert not (tmp_path / "client").exists()


async def use_package(server, schemas, restart):
    async with stdio_client(server) as streams, mcp.ClientSession(*streams) as session:
        await session.initialize()
        assert {t.name: t.inputSchema for t in (await session.list_tools()).tools} == schemas

        async def call(name, **args):
            reply = await session.call_tool(name, args)
            assert not reply.isError, reply.content
            return reply.structuredContent

        assert (await session.call_tool("list_media", {"folder": ".."})).isError
        assert (await call("list_media"))["paths"] == ["synthetic.mkv"]
        if not restart:
            win = (await call("claim_window", game="demo"))["window"]
            await call(
                "save_checkpoint",
                claim=win["claim"],
                request_id="draft1",
                previous=0,
                draft={"next_frame": win["start"], "reviewer": "fixture", "note": "pending"},
            )
            return
        saved = await call("resume_review", game="demo", request_id="draft1")
        claim = saved["claim"]
        clip = await call("evidence_clip", claim=claim)
        await call(
            "submit_window",
            claim=claim,
            expected_checkpoint=saved["checkpoint"],
            review={
                "origin": "codex",
                "reviewer": "fixture",
                "disposition": "uncertain",
                "facts": [],
                "evidence": clip["sha256"],
            },
        )
        assert (await call("review_receipt", game="demo", claim=claim))["status"] == "committed"
        summary = await call("review_summary", game="demo")
        assert (summary["events"], summary["reviewed"], summary["frames"]) == (1, 0, 20)
        report = await call("export_review", game="demo")
        assert Path(report["path"]).is_file()
        assert not report["independent_acceptance_passed"]


def test_extracted_workflow(archive, tmp_path):
    demo = tmp_path / "private demo"
    assert json.loads(cli(archive, tmp_path, "doctor").stdout)["plugin"] == PLUGIN_VERSION
    result = json.loads(cli(archive, tmp_path, "demo", demo).stdout)
    assert result["independent_recount_differences"] == []
    assert cli(archive, tmp_path, "demo", demo, check=False).returncode != 0
    state = demo / "state"
    args = ["install", "--media", demo / "media", "--state", state]
    cli(archive, tmp_path, *args, "--prepare-only")
    package = next(state.glob("plugin-*/marketplace/plugins/agu-basketball"))
    for skill in ("agu-video-review", "agu-stat-audit"):
        assert digest(package / "skills" / skill / "SKILL.md") == digest(ROOT / ".agents/skills" / skill / "SKILL.md")
    manifest = (package / "mcp.json").read_text()
    assert "fixture-never-copy" not in manifest
    servers = json.loads(manifest)["mcpServers"]
    assert set(servers) == {"agu-local"}
    config = servers["agu-local"]
    assert Path(config["args"][1]).is_relative_to(archive)
    server = mcp.StdioServerParameters(**config, cwd=tmp_path)
    for restart in (False, True):
        asyncio.run(use_package(server, json.loads((archive / "docs/input-schemas.json").read_text()), restart))


@pytest.mark.skipif(not shutil.which("codex"), reason="Codex CLI not installed on this runner")
def test_codex_lifecycle(archive, tmp_path):
    # Exercise the actual CLI only against a new, empty Codex home.
    home = tmp_path / "client"
    home.mkdir()
    demo = tmp_path / "demo"
    cli(archive, tmp_path, "demo", demo)
    state = demo / "state"
    original = digest(state / "review.db")
    for attempt in range(2):
        cli(archive, tmp_path, "install", "--media", demo / "media", "--state", state)
        installed = home / "plugins/cache/agu-local/agu-basketball" / PLUGIN_VERSION / "mcp.json"
        assert installed.is_file()
        assert "fixture-never-copy" not in installed.read_text()
        cli(archive, tmp_path, "install", "--media", demo / "media", "--state", state)
        assert len(list(state.glob("plugin-*"))) == attempt + 1
        changed = cli(
            archive, tmp_path, "install", "--media", demo / "media", "--state", state, "--with-handoff", check=False
        )
        assert changed.returncode == 2 and "uninstall" in changed.stderr
        assert "agu-handoff" not in installed.read_text()
        cli(archive, tmp_path, "uninstall")
        cli(archive, tmp_path, "uninstall")
        assert not installed.exists()
        assert digest(state / "review.db") == original


def test_all_local_tools_in_extracted_archive(archive):
    from workflow_archive_smoke import smoke

    smoke(archive)
