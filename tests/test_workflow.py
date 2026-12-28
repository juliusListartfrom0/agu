# ruff: noqa: E402 -- optional dependencies must be checked before importing the workflow.
import json
from fractions import Fraction

import pytest

av = pytest.importorskip("av")
from app.workflow import store as ws
from app.workflow.facts import Fact, Review, aggregate
from app.workflow.media import inspect
from app.workflow.store import Store


def video(path):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("ffv1", rate=10)
        stream.codec_context.width = stream.codec_context.height = 32
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for i in range(20):
            frame = av.VideoFrame(32, 32, format="yuv420p")
            for plane in frame.planes:
                plane.update(bytes([i]) * plane.buffer_size)
            frame.pts = i * 100 + (10 if i % 2 else 0)
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


@pytest.fixture
def game(tmp_path):
    video(tmp_path / "a.mkv")
    s = Store(tmp_path / "db", tmp_path)
    s.create("g", "v1")
    s.register("g", "a.mkv", 1, 1, 1)
    return s


def fact(**kw):
    return Fact.model_validate(
        dict(dict(id="a", frame=3, kind="shot", team="home", state="observed", reason="rim", outcome="missed"), **kw)
    )


def review(r, *facts):
    return Review(
        reviewer="fixture",
        origin="human",
        disposition="events" if facts else "empty",
        facts=list(facts),
        evidence=r["sha256"],
        reads=[dict(first=0, stop=10, samples=10)],
    )


def test_pts_and_recovery(game, tmp_path):
    idx = inspect(tmp_path / "a.mkv")
    assert idx.frame_at(0.31) == 3 and idx.seconds(3) == 0.31
    claim = game.claim("g")
    token = claim["claim"]
    r = game.evidence(token)
    assert r["end_frame"] == 10
    with pytest.raises(ValueError, match="receipt"):
        game.commit(token, review({"sha256": "fake"}))
    with pytest.raises(ValueError, match="anchor"):
        game.commit(token, review(r, fact(), fact(id="b", frame=10)))
    assert game.report("g")["events"] == 0
    revision = game.commit(token, review(r, fact()))
    again = Store(game.root, game.media)
    assert again.commit(token, review(r, fact())) == revision
    with pytest.raises(ValueError, match="retry"):
        game.commit(token, review(r))
    assert again.claim("g")["start"] == 10
    assert again.report("g")["reviewed"] == 1


def test_claim_expiry(game, monkeypatch):
    now = ws.time.time()
    a, b = game.claim("g", 1), game.claim("g", 100)
    assert a["start"] != b["start"] and game.claim("g") is None
    monkeypatch.setattr(ws.time, "time", lambda: now + 2)
    assert game.claim("g")["start"] == a["start"]
    with pytest.raises(ValueError):
        game.release(a["claim"])
    game.release(b["claim"])


def test_partial_and_rebind(game):
    token = game.claim("g")["claim"]
    rev = game.commit(
        token, review(game.evidence(token), fact(), fact(id="b", frame=4, actor="x", value=2, outcome="made"))
    )
    r = game.report("g", [5, 1])
    assert r["teams"]["home"] == {
        "points": 2,
        "fg_attempted": 2,
        "fg_made": 1,
        "two_attempted": 1,
        "two_made": 1,
        "unknown_range_attempted": 1,
    }
    assert r["unassigned"]["home"]["fg_attempted"] == 1 and r["final_gap"] == [3, 1]
    v = game.bind("g", rev, "home", "x", "p", "confirmed")
    with pytest.raises(ValueError):
        game.bind("g", v, "away", "x", "p", "conflict")
    with pytest.raises(ValueError):
        game.bind("g", rev, "home", "x", "q", "stale")
    game.bind("g", v, "home", "x", "q", "corrected")
    assert set(game.report("g")["players"]) == {"q"}
    game.revise("g", rev, fact(id="b", frame=4, state="void"), "test")
    assert game.report("g")["teams"]["home"]["fg_attempted"] == 1
    with pytest.raises(ValueError):
        game.revise("g", rev, fact(id="b"), "test")


def test_unproven_intervals():
    def lineup(t, actors):
        return Fact(
            id="l" + str(t),
            frame=100 - t,
            kind="lineup",
            team="home",
            state="observed",
            players=list(actors),
            clock_ms=t,
            continuous_from_previous=True,
            reason="test",
        )

    r = aggregate([("s", 1, f) for f in [lineup(100, "abcde"), lineup(90, "abcde"), lineup(80, "abcdz")]], {})
    assert sum(r["observed_lineup_ms"].values()) == 50
    assert r["issues"] == [["l80", "unproven_lineup_interval"]]


def test_registration(game, tmp_path):
    assert game.register("g", "a.mkv", 1, 1, 1)["frames"] == 20
    with pytest.raises(ValueError):
        game.register("g", "a.mkv", 2, 2)
    with pytest.raises(ValueError):
        game.create("g", "newrules")
    (tmp_path / "a.mkv").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        game.claim("g")


def test_ambiguous_coverage(game):
    token = game.claim("g")["claim"]
    data = dict(reviewer="test", origin="historical", facts=[], evidence="old")
    with pytest.raises(ValueError):
        game.commit(token, Review(**data, disposition="empty"))
    game.commit(token, Review(**data, disposition="uncertain"))
    assert game.report("g")["reviewed"] == 0
    assert game.report("g")["submitted"] == 1
    assert json.dumps(game.report("g"))


def test_reopen_requires_explicit_decisions(game):
    a = game.claim("g")["claim"]
    game.commit(a, review(game.evidence(a), fact()))
    b = game.claim("g", retry=a)["claim"]
    assert game.report("g")["reviewed"] == 0
    receipt = game.evidence(b)
    with pytest.raises(ValueError, match="explicitly"):
        game.commit(b, review(receipt))
    game.commit(b, review(receipt, fact(state="void")))
    assert not game.report("g")["teams"]
    assert len(game.page("g", history=True)["items"]) == 2


def test_replay(tmp_path):
    import csv

    from app.workflow.replay import replay

    video(tmp_path / "a.mkv")
    table = tmp_path / "import.csv"
    with table.open("w") as handle:
        w = csv.writer(handle)
        w.writerow(["序号", "原片", "片内秒", "队别", "动作结果", "口径", "录像依据与限制"])
        w.writerow(["one", "a.mkv", ".3", "a", "两分球命中", "球队计入，未归人", "basket"])
    data = replay(
        tmp_path / "state",
        tmp_path,
        table,
        dict(game="g", teams=["a", "b"], score=[3, 2], sources=[dict(file="a.mkv", period=1)]),
    )
    assert data["reviewed"] == 0 and data["unassigned"]["home"]["points"] == 2 and data["final_gap"] == [1, 2]


def test_read_receipt_cannot_close_gap(game):
    token = game.claim("g")["claim"]
    clip = game.evidence(token)
    partial = Review(
        reviewer="codex",
        origin="codex",
        disposition="empty",
        facts=[],
        evidence=clip["sha256"],
        reads=[dict(first=0, stop=3, samples=1), dict(first=4, stop=10, samples=2)],
    )
    with pytest.raises(ValueError, match="gap"):
        game.commit(token, partial)
    game.commit(token, partial.model_copy(update={"disposition": "uncertain"}))
    r = game.report("g", detail=True)
    assert r["reviewed"] == 0 and len(r["reviews"][0]["reads"]) == 2


def test_board_difference_and_id_reuse(tmp_path):
    from app.workflow.replay import reconcile

    r = dict(facts=[dict(id="a", state="observed", outcome="made", team="away", value=2)], final_score=[0, 3])
    board = tmp_path / "b.csv"
    body = "读牌时刻,星鸡累计,星差,鸡差,进球编号\n00:03,0–3,0,1,a\n"
    board.write_text(body)
    assert reconcile(r, board)[0]["difference"] == [0, 1]
    board.write_text(body + "00:04,0–3,0,0,a\n")
    with pytest.raises(ValueError, match="duplicate"):
        reconcile(r, board)
