# ruff: noqa: E402, F401, F811
"""Candidate review regressions. All identities and notes are synthetic."""

import asyncio
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("av")
pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError
from test_workflow import fact, game, review

from app.workflow.export import export_review
from app.workflow.facts import aggregate
from app.workflow.handoff import prepare
from app.workflow.review import Snapshot
from app.workflow.server import local_server
from scripts.verify_workflow_copy import verify


def call(store, name, **args):
    return asyncio.run(local_server(store).call_tool(name, args))[1]


def test_model_score_is_pseudonymous_and_still_verifiable(game, tmp_path):
    token = game.claim("g")["claim"]
    rev = game.commit(token, review(game.evidence(token), fact(value=2, outcome="made", actor="a")))
    rev = game.bind("g", rev, "home", "a", "private_acct", "private_binding_note")
    game.bind("g", rev, "home", "unused", "unused_acct", "private_binding_note")
    result = call(game, "box_score", game="g")
    assert "private_acct" not in json.dumps(result)
    assert "unused_acct" not in json.dumps(result)
    assert result["players"][result["bindings"]["home/a"]]["points"] == 2
    draft = prepare(game, "g", "m", [2, 0], "2026-01-01", ["H", "A"])
    assert draft["rows"][0]["playerId"] == "private_acct"
    assert "unused_acct" not in json.dumps(draft)
    assert "private_binding_note" not in json.dumps(draft)
    assert (
        verify(game.root, game.media, "g", tmp_path.parent / (tmp_path.name + "-out"), reference=result)[
            "reference_differences"
        ]
        == []
    )


def test_missing_media_message_does_not_include_root(game):
    with pytest.raises(ToolError) as err:
        call(game, "list_media", folder="missing")
    assert str(game.media) not in str(err.value)


def test_window_query_includes_intersection(game):
    w = game.claim("g")
    snapshot = Snapshot(game, "g")
    rows = snapshot.delta(game, "windows", source=w["source"], start=8, stop=11)["items"]
    assert [r["start"] for r in rows] == [0, 10]


def test_invalid_assist_is_preserved_without_credit(game):
    w = game.claim("g")
    shot = fact(value=2, actor="a", outcome="made")
    assist = fact(id="b", kind="assist", outcome=None, frame=4, actor="a", related="a")
    game.commit(w["claim"], review(game.evidence(w["claim"]), shot, assist))
    snap = Snapshot(game, "g")
    assert snap.summary["events"] == 2
    assert "assists" not in snap.report["teams"]["home"]
    assert not snap.disagreements
    assert any(c["check"] == "invalid_assist" for c in snap.analysis["checks"])


def test_duplicate_not_double_assigned_in_export(game):
    w = game.claim("g")
    made = fact(value=2, actor="a", outcome="made")
    game.commit(w["claim"], review(game.evidence(w["claim"]), made, made.model_copy(update={"id": "b"})))
    snap = Snapshot(game, "g")
    report = export_review(game, snap)
    audit = json.loads(Path(report["path"]).with_name("audit.json").read_text())
    assert audit["periods"][0]["points"] == audit["periods"][0]["anonymous"] == 2
    assert ["b", "duplicate_anchor"] in snap.report["issues"]


def test_model_errors_and_history_omit_private_metadata(game):
    with pytest.raises(ToolError) as err:
        call(game, "create_game", game="private name")
    assert "private name" not in str(err.value)
    claim = game.claim("g")["claim"]
    data = game.evidence(claim)
    queue = call(game, "review_page", game="g")
    assert data["sha256"] not in json.dumps(queue)
    body = review(data, fact())
    body.reviewer = "private_reviewer"
    game.commit(claim, body)
    page = call(game, "review_page", game="g", history=True)
    assert "private_reviewer" not in json.dumps(page)
    game.create("excluded", "demo")
    game.register("excluded", "a.mkv", 1, 1, excluded="fixture private memo")
    assert "fixture private memo" not in json.dumps(call(game, "box_score", game="excluded"))
    out = export_review(game, Snapshot(game, "excluded"))
    assert "fixture private memo" not in Path(out["path"]).with_name("audit.json").read_text()


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions")
def test_private_files_in_existing_directory(game):
    for path in [game.root / "review.db", *game.root.glob("*.json")]:
        assert path.stat().st_mode & 0o077 == 0


def test_linked_credit_requires_a_single_eligible_parent():
    shot = fact(value=2, actor="a", outcome="made")
    assist = fact(id="b", kind="assist", frame=1, outcome=None, actor="b", related="a")
    for source, bindings, eligible in [
        ("s", {}, True),
        ("other", {}, False),
        ("s", {"home/a": "same", "home/b": "same"}, False),
    ]:
        result = aggregate([(source, 1, assist), ("s", 1, shot)], bindings)
        assert ("assists" in result["teams"]["home"]) is eligible
        assert (["b", "check_relationship"] in result["issues"]) is not eligible
        assert result["teams"]["home"]["points"] == 2


def test_unrecognized_market_never_removed(tmp_path, monkeypatch):
    from app.workflow import cli

    calls = []

    def listing(*args, **kw):
        calls.append(args)
        return f"MARKETPLACE ROOT\nagu-local    {tmp_path}\n"

    monkeypatch.setattr(cli, "codex", listing)
    with pytest.raises(ValueError, match="Unrecognized"):
        cli.uninstall()
    assert calls == [("marketplace", "list")]


def test_archive_rejects_host_configuration():
    from scripts.build_workflow_release import validate_public_inputs

    for data in (b"export BASKETBALL_HANDOFF_TOKEN=fixture", b"/Users/" + b"sample/recordings", b"file:///tmp/sample"):
        with pytest.raises(ValueError) as error:
            validate_public_inputs({"README.md": data, "requirements.txt": b""})
        assert data.decode() not in str(error.value)
    with pytest.raises(ValueError, match="pinned"):
        validate_public_inputs({"requirements.txt": b"unlocked-package"})


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("analysis.ipynb", b"{}"),
        ("demo.MP4", b"sample"),
        ("README.md", b"data:video/" + b"mp4;base64,AAAA"),
        ("report.json", b'{"image/' + b'png": ["AAAA"]}'),
        ("notes.txt", b"binary\0payload"),
        ("highlight_test_players.json", b"[]"),
    ],
)
def test_release_rejects_unreviewed_media_and_private_rosters(name, content):
    from scripts.build_workflow_release import validate_public_inputs

    with pytest.raises(ValueError):
        validate_public_inputs({name: content, "requirements.txt": b""})
