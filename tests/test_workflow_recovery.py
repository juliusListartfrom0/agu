# ruff: noqa: E402, F401, F811
"""Recovery, restart and budget tests with tiny synthetic variable-rate footage."""

import json
from pathlib import Path

import pytest

pytest.importorskip("av")
pytest.importorskip("PIL")
from test_workflow import fact, game, review

from app.workflow.checkpoints import Checkpoint, receipt, resume_review, save_checkpoint
from app.workflow.evidence import extract
from app.workflow.review import PAGE_BYTES, Snapshot, page
from app.workflow.store import Store


def checkpoint(**kwargs):
    return Checkpoint(
        **{
            "next_frame": 5,
            "viewed": [0, 2, 4],
            "listened": [[0, 5]],
            "note": "left corner",
            "reviewer": "fixture",
            "facts": [fact(outcome="made", value=2)],
            **kwargs,
        }
    )


def test_compare_and_swap_and_restart(game):
    w = game.claim("g")
    claim = w["claim"]
    r = game.evidence(claim)
    first = save_checkpoint(game, claim, "first", 0, checkpoint())
    seq = first["checkpoint"]
    assert first == save_checkpoint(game, claim, "first", 0, checkpoint())
    assert not game.report("g")["teams"]
    with pytest.raises(ValueError, match="conflicting"):
        save_checkpoint(game, claim, "first", 0, checkpoint(note="different"))
    with pytest.raises(ValueError, match="stale"):
        save_checkpoint(game, claim, "another", 0, checkpoint())
    again = Store(game.root, game.media)
    assert "claim" not in resume_review(again, "g")
    state = resume_review(again, "g", request_id="first")
    assert state["claim"] == claim and state["next_pts"] == 510 and state["draft"]["viewed"] == [0, 2, 4]
    second = save_checkpoint(again, claim, "second", seq, checkpoint(next_frame=10))
    assert resume_review(again, "g")["previous"] == seq
    older = resume_review(again, "g", request_id="first")
    assert older["checkpoint"] == seq and "claim" not in older and older["latest_open"] == second["checkpoint"]
    with pytest.raises(ValueError, match="stale"):
        again.commit(claim, review(r, fact()), expected_checkpoint=seq)
    assert receipt(game, "g", claim)["status"] == "leased"
    actual = review(r, fact(outcome="made", value=2))
    rev = again.commit(claim, actual, expected_checkpoint=second["checkpoint"])
    assert receipt(game, "g", claim)["revision"] == rev
    assert game.commit(claim, actual, expected_checkpoint=second["checkpoint"]) == rev
    assert save_checkpoint(game, claim, "first", 0, checkpoint())["closed_by"] == rev
    assert resume_review(game, "g")["checkpoint"] is None
    assert resume_review(game, "g", checkpoint=seq)["closed_by"] == rev
    assert game.report("g")["teams"]["home"]["points"] == 2


@pytest.mark.parametrize(
    "invalid",
    [
        {"next_frame": 11},
        {"viewed": [1, 10]},
        {"viewed": [1, 1]},
        {"crop": [0, 0, 0, 1]},
        {"listened": [[0, 11]]},
        {"facts": [fact(frame=10)]},
        {"note": "  "},
    ],
)
def test_checkpoint_outside_scope(game, invalid):
    w = game.claim("g")
    with pytest.raises(ValueError):
        save_checkpoint(game, w["claim"], "bad", 0, checkpoint(**invalid))
    assert not resume_review(game, "g")["checkpoint"]


def test_recheck_survives_expiry_and_cancel(game, monkeypatch):
    import app.workflow.store as ws

    now = ws.time.time()
    monkeypatch.setattr(ws.time, "time", lambda: now)
    w = game.claim("g")
    old = w["claim"]
    r = game.evidence(old)
    first = game.commit(old, review(r, fact()))
    pending = game.claim("g", 2, retry=old)["claim"]
    assert not game.claim("g", retry=old)
    baseline = game.report("g", detail=True)
    assert baseline["submitted"] == 1 and baseline["reviewed"] == 0
    assert baseline["reviews"][0]["evidence"] == r["sha256"]
    assert baseline["reviews"][0]["disposition"] == "uncertain"
    assert baseline["facts"][0]["version"] == first
    with pytest.raises(ValueError, match="under review"):
        game.revise("g", first, fact(), "another")
    draft = save_checkpoint(game, pending, "recover", 0, checkpoint())
    now += 3
    assert receipt(game, "g", pending)["status"] == "unknown_or_expired"
    assert resume_review(game, "g")["leased"] is False
    recovered = game.claim("g", source=w["source"], start=w["start"])
    assert recovered["recheck"] and recovered["claim"] != pending
    with pytest.raises(ValueError):
        game.commit(pending, review(r, fact()), expected_checkpoint=draft["checkpoint"])
    game.release(recovered["claim"])
    assert game.report("g")["reviewed"] == 1
    second = game.claim("g", retry=old)["claim"]
    assert game.evidence(second)["cached"]
    new = game.commit(second, review(r, fact()), expected_checkpoint=draft["checkpoint"])
    assert new > first and len(game.page("g", history=True)["items"]) == 1
    assert game.page("g")["items"][0]["claim"] == second
    assert receipt(game, "g", old)["revision"] == first
    assert Snapshot(game, "g").delta(game, "windows", since=first)["total"] == 1
    assert Snapshot(game, "g").delta(game, "facts", since=first)["total"] == 0


def test_sparse_cannot_be_promoted_and_revisions_page(game):
    w = game.claim("g")
    r = game.evidence(w["claim"])
    sparse = review(r, fact())
    sparse.reads[0].samples = 1
    with pytest.raises(ValueError, match="coverage gap"):
        game.commit(w["claim"], sparse)
    sparse.disposition = "uncertain"
    rev = game.commit(w["claim"], sparse)
    snap = Snapshot(game, "g", [0, 0])
    assert snap.summary["samples"] == 1 and snap.summary["reviewed"] == 0
    a = snap.delta(game, "windows", limit=1)
    b = snap.delta(game, "windows", cursor=a["next"])
    assert b["next"] is None and b["items"][0]["start"] == 10
    game.revise("g", rev, fact(actor="22", value=3, outcome="made"), "new")
    current = Snapshot(game, "g", [3, 0])
    assert current.delta(game, "facts", rev)["items"][0]["actor"] == "22"
    with pytest.raises(ValueError, match="stale"):
        current.delta(game, "windows", cursor=a["next"])


def test_byte_budgets_and_unicode():
    rows = [{"val": "汉" * 950, "id": i} for i in range(57)]
    collected = []
    cursor = None
    while True:
        result = page(rows, 5, "items", cursor, 50)
        assert len(json.dumps(result).encode()) <= PAGE_BYTES
        collected.extend(result["items"])
        cursor = result["next"]
        if not cursor:
            break
    assert collected == rows
    with pytest.raises(ValueError, match="too large"):
        page(["a" * 40000], 1, "test")
    with pytest.raises(ValueError, match="cursor"):
        page(rows, 1, "test", "bad")


def test_cache_invalidated_when_corrupt(game):
    w = game.claim("g")
    args = game, "g", w["source"], 0, 10
    preview = extract(*args, frames=[0, 3, 9])
    assert preview["pts"] == [0, 310, 910]
    assert extract(*args, frames=[0, 3, 9])["cached"]
    receipt_file = Path(preview["path"]).with_name("receipt.json")
    metadata = json.loads(receipt_file.read_text())
    metadata["data"]["pts"][0] = 555
    receipt_file.write_text(json.dumps(metadata))
    assert extract(*args, frames=[0, 3, 9]) == preview
    assert not extract(*args, frames=[0, 3, 9], width=240)["cached"]
    assert not game.report("g")["submitted"]
    r = game.evidence(w["claim"], padding=0)
    Path(r["path"]).write_bytes(b"corrupt")
    rebuilt = game.evidence(w["claim"])
    assert not rebuilt["cached"] and rebuilt["sha256"] == r["sha256"]
    assert game.evidence(w["claim"])["cached"]
    with pytest.raises(ValueError, match="no audio"):
        extract(*args, mode="audio")
    with pytest.raises(ValueError, match="outside"):
        extract(*args, crop=[1, 1, 40, 40])
    with pytest.raises(ValueError, match="ordered"):
        extract(*args, frames=[0, 10])
    (game.media / "a.mkv").touch()
    with pytest.raises(ValueError, match="changed"):
        extract(*args, frames=[0, 3, 9])


def test_read_only_verifier_legacy_schema_private_copy(game, tmp_path_factory):
    from scripts.verify_workflow_copy import copy_game, verify

    scratch = tmp_path_factory.mktemp("external")
    other = "other"
    game.create(other, "test")
    w = game.claim("g")
    r = game.evidence(w["claim"])
    game.commit(w["claim"], review(r, fact(value=2, actor="b")))
    ref = game.report("g", [0, 0])
    with game.connect(True) as db:
        for table in ("review_notes", "checkpoints", "patches", "rechecks"):
            db.execute("DROP TABLE " + table)
    original = game.root / "review.db"
    raw = original.read_bytes()
    target = scratch / "output"
    data = verify(game.root, game.media, "g", target, [0, 0], ref)
    assert data["reference_differences"] == [] and data["blockers"] == ["coverage", "issues"]
    assert (target / "review" / "index.html").is_file() and not list(target.rglob("*.db"))
    assert raw == original.read_bytes()
    with pytest.raises(ValueError, match="destination"):
        verify(game.root, game.media, "g", target)
    bad = verify(game.root, game.media, "g", scratch / "wrong", [0, 0], {**ref, "revision": 999})
    assert bad["reference_differences"] == ["revision"]
    selected = copy_game(game.root, game.media, "g", scratch / "isolated")
    assert selected.report("g", [0, 0]) == ref
    with pytest.raises(ValueError):
        selected.report(other)
    assert raw == original.read_bytes()


def test_snapshot_cache_detects_external_changes_and_expired_leases(game, monkeypatch):
    import time

    from app.workflow.review import ReviewReader

    reader = ReviewReader(game)
    try:
        start = reader.read("g")
        assert reader.read("g") is start
        writer = Store(game.root, game.media)
        now = time.time()
        monkeypatch.setattr(time, "time", lambda: now)
        w = writer.claim("g", ttl=3)
        leased = reader.read("g")
        assert leased.revision == start.revision and leased is not start
        assert leased.windows[0]["leased"] and reader.read("g") is leased
        now += 4
        assert not reader.read("g").windows[0]["leased"]
        second = writer.claim("g", source=w["source"], start=w["start"])
        token = second["claim"]
        save_checkpoint(writer, token, "a", 0, checkpoint())
        assert reader.read("g").summary["draft_windows"] == 1
        assert reader.read("g", [3, 0]).summary["final_gap"] == [3, 0]
        (game.media / "a.mkv").touch()
        with pytest.raises(ValueError, match="changed"):
            reader.read("g", [3, 0])
    finally:
        reader.close()


def test_read_intervals_are_a_partition(game):
    w = game.claim("g")
    review_body = review(game.evidence(w["claim"]), fact())
    review_body.reads[0].samples = 2
    review_body.disposition = "uncertain"
    game.commit(w["claim"], review_body)
    s = Snapshot(game, "g")
    page = s.delta(game, "reads")
    assert [r["scope"] for r in page["items"]] == ["sparse", "unread"]
    assert sum(r["stop"] - r["start"] for r in page["items"]) == s.summary["frames"]
    assert s.delta(game, "reads", source=w["source"], start=4, stop=7)["total"] == 1


def test_process_loss_in_encoder_preserves_prior_commit(game):
    import subprocess
    import sys

    first = game.claim("g")
    original = game.evidence(first["claim"])
    game.commit(first["claim"], review(original, fact()))
    again = game.claim("g", retry=first["claim"])
    before = game.report("g")
    program = """
import os,sys
from pathlib import Path
from app.workflow.store import Store
db=Store(Path(sys.argv[1]),Path(sys.argv[2]))
db.evidence(sys.argv[3],padding=1,progress=lambda _:os._exit(73))
"""
    child = subprocess.run(
        [sys.executable, "-B", "-c", program, str(game.root), str(game.media), again["claim"]], timeout=30
    )
    assert child.returncode == 73
    new = Store(game.root, game.media)
    assert before == new.report("g")
    assert receipt(new, "g", again["claim"])["evidence"] is None
    rebuilt = new.evidence(again["claim"], padding=1)
    assert not rebuilt["cached"] and new.evidence(again["claim"], padding=1)["cached"]
    new.release(again["claim"])
    assert new.report("g")["reviewed"] == 1
