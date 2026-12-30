"""No outbound requests. Validate transport, redaction, and packaging against local fixtures."""

import base64
import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("av")
import httpx
from test_workflow import fact, review, video

from app.config import Settings
from app.workflow.handoff import Gateway, handoff_server, prepare, sync
from app.workflow.store import Store
from scripts.build_workflow_plugin import build


def test_handoff_disabled():
    with pytest.raises(ValueError):
        Gateway(Settings(_env_file=None))


def test_private_sync(tmp_path):
    video(tmp_path / "a.mkv")
    game = Store(tmp_path / "db", tmp_path)
    game.create("g", "v1")
    game.register("g", "a.mkv", 1, 1, 1)
    w = game.claim("g")
    rev = game.commit(
        w["claim"], review(game.evidence(w["claim"]), fact(actor="a", reason="private note", value=2, outcome="made"))
    )
    game.bind("g", rev, "home", "a", "pid", "private note")
    p = prepare(game, "g", "target", [2, 0], "2026-01-01", ["Home", "Away"])
    assert p["rows"][0]["points"] == 2 and p["rows"][0]["steals"] is None
    assert "private note" not in json.dumps(p) and str(game.root) not in json.dumps(p)
    chunks = []

    def endpoint(request):
        b = json.loads(request.content)
        assert b["environment"] == "demo"
        if b["action"] == "chunk":
            chunks.append(base64.b64decode(b["data"]))
        else:
            assert b["action"] == "seal"
            assert b["count"] == len(chunks)
            assert hashlib.sha256(b"".join(chunks)).hexdigest() == b["draft"]
        return httpx.Response(200, json=dict(ok=True, environment="demo", result={"draft": b["draft"]}))

    cfg = Settings(
        _env_file=None,
        handoff_url="https://example.invalid/",
        handoff_environment="demo",
        handoff_token="fixture",
        workflow_root=str(game.root),
    )
    sync(Gateway(cfg, httpx.MockTransport(endpoint)), p)
    assert json.loads(b"".join(chunks)) == p
    assert handoff_server(cfg)


def test_local_package(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    root = build(tmp_path / "market", media, tmp_path / "state")
    servers = json.loads((root / "mcp.json").read_text())["mcpServers"]
    assert list(servers) == ["agu-local"]
    assert Path(servers["agu-local"]["args"][1]).exists()
    assert {p.parent.name for p in (root / "skills").glob("*/SKILL.md")} == {"agu-video-review", "agu-stat-audit"}
    opted = build(tmp_path / "opted", media, tmp_path / "state", with_handoff=True)
    cfg = json.loads((opted / "mcp.json").read_text())["mcpServers"]
    assert set(cfg) == {"agu-local", "agu-handoff"}
    assert "BASKETBALL_MEDIA_ROOT" not in cfg["agu-handoff"]["env"]
    assert (opted / "skills/agu-cloudbase-handoff/SKILL.md").is_file()


def test_python_draft_round_trip_through_node_adapter(tmp_path):
    """Invoke the real Node service through isolated document storage only."""
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("Node required for cross-runtime validation")
    video(tmp_path / "a.mkv")
    store = Store(tmp_path / "state", tmp_path)
    store.create("g", "v1")
    store.register("g", "a.mkv", 1, 1, 1)
    w = store.claim("g")
    store.commit(w["claim"], review(store.evidence(w["claim"]), fact(actor="a", value=2, outcome="made")))
    w = store.claim("g")
    r = review(store.evidence(w["claim"]), fact(id="b", actor="b", team="away", frame=14, value=2))
    r.reads[0].first = 10
    r.reads[0].stop = 20
    rev = store.commit(w["claim"], r)
    rev = store.bind("g", rev, "home", "a", "p", "confirmed")
    store.bind("g", rev, "away", "b", "q", "confirmed")
    pkg = prepare(store, "g", "match", [2, 0], "2025-01-01", ["home", "away"])
    actions = []

    def mock(request):
        data = json.loads(request.content)
        actions.append(data)
        return httpx.Response(200, json={"ok": True, "environment": "demo", "result": {"draft": data["draft"]}})

    cfg = Settings(
        _env_file=None, handoff_url="https://example.invalid", handoff_token="test", handoff_environment="demo"
    )
    sync(Gateway(cfg, httpx.MockTransport(mock)), pkg)
    code = """
    const state={players:{p:{},q:{}}}
    const db={get:async(n,k)=>state[n]?.[k]??null,put:async(n,k,v)=>{(state[n]??={})[k]=v},
        find:async()=>[],atomic:async(fn)=>fn(db)}
    const execute=require('./integrations/cloudbase/handler').makeService(db,'demo')
    async function test(){
        const actions=JSON.parse(require('fs').readFileSync(0,'utf8'))
        for(const a of actions) await execute(a,'authorized',false)
        const {draft,environment}=actions.at(-1)
        const {expected}=await execute({action:'preview',draft,environment},'authorized')
        await execute({action:'publish',draft,environment,expected,requestId:'release',complete:true},'authorized',true)
        console.log(JSON.stringify(state.matches.match))
    }
    test().catch(error=>{console.error(error); process.exitCode=1})
    """
    result = subprocess.run(["node", "-e", code], input=json.dumps(actions), text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    match = json.loads(result.stdout)
    assert match["playerStats"][0]["points"] == 2 and match["grouping"]["teamBPlayerIds"] == ["q"]
