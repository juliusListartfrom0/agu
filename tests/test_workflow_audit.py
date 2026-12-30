# ruff: noqa: E402,F401,F811
"""Synthetic assisted games only. No detector, private material or network required."""

import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("av")
pytest.importorskip("PIL")
from test_workflow import fact, game, review

from app.workflow.audit import reconcile
from app.workflow.candidates import TrackHint, identity_candidates, shot_candidates
from app.workflow.export import export_review
from app.workflow.facts import Fact, ReadRange
from app.workflow.intervals import CandidateMinutes, estimate
from app.workflow.patches import Patch, commit_patch, merge_reads
from app.workflow.review import Snapshot


def action(kind, frame, **kw):
    return Fact.model_validate(
        dict(id="f" + str(frame), kind=kind, frame=frame, reason="fixture", state="observed", **kw)
    )


def submit(game, *items, reads=None):
    w = game.claim("g")
    body = review(game.evidence(w["claim"]), *items)
    if reads is not None:
        body.disposition = "uncertain"
        body.reads = reads
    rev = game.commit(w["claim"], body)
    return w, rev


def test_patch_compare_and_swap_no_duplicate_counts(game):
    w, rev = submit(
        game,
        fact(actor="a1", value=2),
        fact(id="b", frame=1, actor="a2"),
        reads=[ReadRange(first=1, stop=3, samples=2)],
    )
    claim = game.claim("g", retry=w["claim"])["claim"]
    r = game.evidence(claim)
    patch = Patch(
        reviewer="tester",
        origin="human",
        evidence=r["sha256"],
        prior_submission=rev,
        versions={"a": rev, "b": rev},
        new_frames=[0, 1, 2, 3, 7],
        changes=[fact(outcome="made", value=2, actor="a1")],
    )
    for change in (
        dict(versions={"a": rev}),
        dict(versions={"a": rev, "b": 1}),
        dict(new_frames=[10]),
        dict(prior_submission=rev + 1),
        dict(changes=patch.changes * 2),
    ):
        with pytest.raises(ValueError):
            commit_patch(game, claim, patch.model_copy(update=change))
        assert game.report("g")["events"] == 2
    v = commit_patch(game, claim, patch)
    assert v == commit_patch(game, claim, patch)
    with pytest.raises(ValueError, match="conflicting"):
        commit_patch(game, claim, patch.model_copy(update={"new_frames": []}))
    snap = Snapshot(game, "g", [2, 0])
    assert snap.summary["observed_score"] == [2, 0]
    assert snap.summary["samples"] == 5 and snap.summary["reviewed"] == 0
    assert snap.delta(game, "history")["total"] == 3
    assert [f["id"] for f in snap.delta(game, since=rev)["items"]] == ["a"]
    assert not snap.disagreements
    second = game.claim("g", retry=claim)["claim"]
    assert game.evidence(second)["cached"]
    commit_patch(
        game,
        second,
        Patch(
            reviewer="tester",
            origin="human",
            evidence=r["sha256"],
            prior_submission=v,
            versions={"a": v, "b": rev},
            changes=[fact(state="void")],
        ),
    )
    assert Snapshot(game, "g").summary["observed_score"] == [0, 0]
    with pytest.raises(ValueError, match="ambiguous sparse"):
        merge_reads([ReadRange(first=2, stop=9, samples=3)], [5])


def test_scoreboard_deficit_not_double_counted_or_assigned(game):
    w, rev = submit(
        game,
        action("scoreboard", 0, score=[0, 0]),
        fact(frame=2, value=2, outcome="made", actor="1"),
        action("scoreboard", 3, score=[2, 0]),
        action("scoreboard", 4, score=[5, 0]),
        action("scoreboard", 6, score=[5, 0]),
        action("scoreboard", 7, score=[5, 1]),
    )
    s = Snapshot(game, "g", [5, 1])
    assert [g["change"] for g in s.gaps] == [[3, 0], [0, 1]] and not s.disagreements
    assert s.summary["observed_score"] == [2, 0] and s.summary["final_gap"] == [3, 1]
    assert not s.report["players"] and s.queue("identity")["items"][0]["points"] == 2
    assert len(s.queue("scoring")["items"]) == 1
    assert s.score_gaps(limit=1)["next"] is not None
    target = s.queue("gap")["items"][0]["task"]
    s.note(game, target, rev, "waiting", "missing part")
    after = Snapshot(game, "g", [5, 1])
    assert after.summary["waiting"] == 1 and after.queue("gap")["total"] == 1
    assert after.queue("gap", include_deferred=True)["total"] == 2
    assert s.report == after.report
    game.bind("g", rev, "home", "1", "p1", "verified independent")
    with pytest.raises(ValueError, match="stale"):
        s.note(game, target, rev, "checked", "old")
    active = Snapshot(game, "g", [5, 1])
    assert active.queue("gap")["total"] == 2 and active.queue("identity")["total"] == 0
    assert active.delta(game, "bindings", since=rev)["items"][0]["bound"] is True
    assert reconcile({**s.report, "teams": {}}, s.facts, s.timeline)[1] == ["teams"]


def test_rulings_pairs_and_control(game):
    submit(
        game,
        fact(frame=0, actor="1", value=2, outcome="made", ruling="and_one"),
        action("assist", 1, team="home", actor="1", related="a"),
        action("free_throw", 2, team="home", actor="1", value=1, outcome="missed", ruling="cancelled"),
        action("rebound", 3, team="away", actor="b", rebound="defensive"),
        fact(id="m", frame=4, actor="3", value=3),
        action("block", 5, team="away", actor="b", related="m"),
        action("rebound", 6, team="home", actor="3", rebound="offensive"),
        action("turnover", 7, team="home", actor="1"),
        action("steal", 8, team="away", actor="b", related="f7"),
    )
    snap = Snapshot(game, "g", [2, 0])
    assert snap.summary["observed_score"] == [2, 0] and not snap.disagreements
    assert {f["check"] for f in snap.analysis["checks"]} == {"invalid_assist", "rebound_control"}
    assert [f["kind"] for f in snap.analysis["links"]] == ["block", "steal", "rebound"]
    assert snap.analysis["free_throws"][0]["rulings"] == ["cancelled"]
    assert sum(g["points"] for g in snap.analysis["sequences"]) == 2
    with pytest.raises(ValueError):
        action("free_throw", 3, team="home", value=1, outcome="made", ruling="cancelled")


def lineup(frame, players="abcde"):
    return action(
        "lineup", frame, team="home", players=list(players), continuous_from_previous=True, clock_ms=1000 - frame * 100
    )


def intervals(source, **kw):
    return CandidateMinutes(
        period_ms=[1000],
        intervals=[
            dict(
                {
                    "source": source,
                    "first": 0,
                    "last": 8,
                    "home": list("abcde"),
                    "away": list("abcde"),
                    "start_clock_ms": 900,
                    "end_clock_ms": 300,
                    "evidence": "clock",
                },
                **kw,
            )
        ],
    )


def test_conflicts_and_aliases_exclude_minutes(game):
    w, rev = submit(game, lineup(0), fact(actor="other"), lineup(8))
    source = w["source"]
    s = Snapshot(game, "g")
    assert s.summary["verified_intervals"] == 0 and not s.report["observed_lineup_ms"]
    assert s.analysis["checks"][0]["check"] == "lineup_conflict"
    assert estimate(s, intervals(source))["unallocated_ms"] == 1000
    v = game.bind("g", rev, "home", "a", "p", "confirmed")
    v = game.bind("g", v, "home", "other", "p", "also confirmed")
    s = Snapshot(game, "g")
    assert s.summary["verified_intervals"] == 1 and sum(s.report["observed_lineup_ms"].values()) == 4000
    c = estimate(s, intervals(source))
    assert c["candidate_only"] and c["allocated_ms"] == 600 and c["unallocated_ms"] == 400
    assert sum(c["conditional_actor_ms"].values()) == 6000
    with pytest.raises(ValueError, match="inconsistent"):
        estimate(s, intervals(source, end_clock_ms=950))
    game.bind("g", v, "home", "b", "p", "alias")
    s = Snapshot(game, "g")
    assert not s.report["observed_lineup_ms"] and s.summary["verified_intervals"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        estimate(s, intervals(source))


def test_private_bundle_and_identity_hints(game):
    w, v = submit(game, fact(value=3, actor="b", outcome="made", reason="=test <script>"))
    game.bind("g", v, "home", "b", "secret_pseudonym", "fixture")
    s = Snapshot(game, "g", [3, 0])
    kw = dict(team="home", source=w["source"], jersey="9", jersey_confidence=0.99)
    r = identity_candidates(
        s, [TrackHint(**kw, actor="b", first=1, stop=5), TrackHint(**kw, actor="c", first=3, stop=8)]
    )
    assert r["candidate_only"] and r["simultaneous_conflicts"] == [[0, 1]]
    assert len(r["candidates"]) == 2 and "secret_pseudonym" not in json.dumps(r)
    assert game.report("g")["revision"] == s.revision
    assert shot_candidates(s, w["source"], 0, 10, [])["candidate_only"]
    with pytest.raises(ValueError):
        shot_candidates(s, w["source"], 0, 30, [])
    out = export_review(game, s, intervals(w["source"]))
    folder = Path(out["path"]).parent
    assert out["files"] == len(list(folder.iterdir()))
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        data = (folder / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        assert b"secret_pseudonym" not in data and w["claim"].encode() not in data
    payload = json.loads((folder / "audit.json").read_text())
    assert payload["periods"][0]["assigned"] == 3
    assert payload["players"][0]["player"] == "P001"
    assert "'=test" in (folder / "facts.csv").read_text()
    assert "<script>" not in Path(out["path"]).read_text()
    assert not out["independent_acceptance_passed"]


def test_sparse_review_cannot_credit_a_declared_lineup(game):
    submit(game, lineup(0), lineup(8), reads=[ReadRange(first=0, stop=9, samples=2)])
    s = Snapshot(game, "g")
    assert s.summary["verified_intervals"] == 0
    assert s.report["observed_lineup_ms"] == {}
    assert s.summary["issue_counts"] == {"unproven_lineup_interval": 1}


def test_physical_hint_stays_out_of_the_ledger(game):
    s = Snapshot(game, "g")
    source = s.timeline[0]["source"]

    def detection(kind, i, x, y):
        return dict(
            detection_id=kind + str(i),
            frame=i,
            object_type=kind,
            bbox=dict(x1=x, y1=y, x2=x + 8, y2=y + 8),
            confidence=0.95,
            backend="fixture",
        )

    detections = [detection("basketball", i, x, y) for i, x, y in ((1, 30, 50), (3, 35, 38), (5, 40, 24))]
    detections.append(detection("rim", 5, 42, 22))
    info = shot_candidates(s, source, 0, 10, detections)
    if info["status"] == "inference_extra_unavailable":
        assert not info["proposals"]
    else:
        assert info["status"] == "complete" and info["proposals"]
        assert all(0 <= r["first"] < r["stop"] <= 10 for r in info["proposals"])
    assert not game.report("g")["events"]
    with pytest.raises(ValueError, match="outside"):
        shot_candidates(s, source, 0, 5, detections)
