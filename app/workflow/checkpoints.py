"""Small, append-only private notes. Checkpoints do not create observations."""

from __future__ import annotations

import json
import time
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from .facts import Fact, Key
from .store import Store, key, one


class Checkpoint(BaseModel):
    """One incremental decision, with a pointer to the next part to inspect."""

    model_config = ConfigDict(extra="forbid", strict=True)
    next_frame: int = Field(ge=0)
    reviewer: Key
    note: str = Field(min_length=1, max_length=1000)
    carry: str = Field(default="", max_length=500)
    viewed: list[int] = Field(default_factory=list, max_length=1200)
    crop: list[Annotated[int, Field(ge=0)]] | None = Field(default=None, min_length=4, max_length=4)
    listened: list[list[int]] = Field(default_factory=list, max_length=16)
    facts: list[Fact] = Field(default_factory=list, max_length=32)


def _validate(body: Checkpoint, window, idx):
    first, stop = window["start"], window["stop"]
    if not body.note.strip() or not first <= body.next_frame <= stop:
        raise ValueError("invalid checkpoint note or next frame")
    if sorted(set(body.viewed)) != body.viewed or any(not first <= f < stop for f in body.viewed):
        raise ValueError("viewed frames must be unique, ordered and in the window")
    if body.crop and (not body.viewed or min(body.crop[2:]) == 0):
        raise ValueError("invalid crop")
    for interval in body.listened:
        if len(interval) != 2 or not first <= interval[0] < interval[1] <= stop:
            raise ValueError("listened intervals must be half-open original frame ranges")
    if len({f.id for f in body.facts}) != len(body.facts) or any(not first <= f.frame < stop for f in body.facts):
        raise ValueError("invalid draft fact ID or frame")
    if len(json.dumps(body.model_dump()).encode()) > 24 * 1024:
        raise ValueError("save a smaller checkpoint")
    return idx.timestamp(body.next_frame)


def save_checkpoint(store: Store, claim: str, request_id: Key, previous: int, draft: Checkpoint) -> dict:
    """Compare-and-swap drafts per window. A replay after a lost response is harmless."""
    key(request_id)
    raw = draft.model_dump_json()
    with store.connect(True) as db:
        old = db.execute("SELECT * FROM checkpoints WHERE claim=? AND request=?", (claim, request_id)).fetchone()
        if old:
            if old["body"] != raw or old["base"] != previous:
                raise ValueError("conflicting checkpoint retry")
            return {"checkpoint": old["seq"], "closed_by": old["closed"]}
        w = store.lease(db, claim)
        target = (w["game"], w["sha"], w["start"])
        _, idx = store.source(db, *target[:2])
        _validate(draft, w, idx)
        if db.execute("SELECT 1 FROM checkpoints WHERE game=? AND request=?", (target[0], request_id)).fetchone():
            raise ValueError("checkpoint request already used")
        head = db.execute(
            """SELECT max(seq) FROM checkpoints WHERE game=? AND sha=? AND start=? AND closed IS NULL""", target
        ).fetchone()[0]
        if previous != (head or 0):
            raise ValueError("stale checkpoint")
        seq = db.execute(
            """INSERT INTO checkpoints(game,sha,start,request,claim,base,body,created)
                          VALUES(?,?,?,?,?,?,?,?)""",
            (*target, request_id, claim, previous, raw, time.time()),
        ).lastrowid
        return {"checkpoint": seq, "closed_by": None}


def resume_review(
    store: Store,
    game: str,
    source: str | None = None,
    start: int | None = None,
    request_id: str | None = None,
    checkpoint: int | None = None,
) -> dict:
    """Recover a single page. Only a matching request ID can recover a live writer's claim."""
    if (source is None) != (start is None):
        raise ValueError("provide both source and start")
    with store.connect() as db:
        context = dict(one(db, "SELECT * FROM games WHERE game=?", game))
        row = db.execute(
            """SELECT c.*,w.stop,w.completed,w.claim AS wc,w.expires AS we,
                          r.claim AS rc,r.expires AS re,d.revision AS submitted
                          FROM checkpoints c JOIN windows w USING(game,sha,start)
                          LEFT JOIN rechecks r USING(game,sha,start)
                          LEFT JOIN decisions d ON w.claim=d.claim
                          WHERE c.game=? AND (? IS NULL OR (c.sha=? AND c.start=?))
                          AND (? IS NULL OR c.seq=?) AND (? IS NULL OR c.request=?)
                          AND (? IS NOT NULL OR ? IS NOT NULL OR c.closed IS NULL)
                          ORDER BY seq DESC LIMIT 1""",
            (game, source, source, start, checkpoint, checkpoint, request_id, request_id, checkpoint, request_id),
        ).fetchone()
        if not row:
            if checkpoint is not None:
                raise ValueError("unknown checkpoint")
            return {**context, "checkpoint": None}
        _, idx = store.source(db, game, row["sha"])
        draft = Checkpoint.model_validate_json(row["body"])
        pts = _validate(draft, row, idx)
        lease = row["rc"] if row["completed"] else row["wc"]
        expiry = row["re"] if row["completed"] else row["we"]
        active = bool(lease and expiry > time.time())
        result = {
            **context,
            "source": row["sha"],
            "start": row["start"],
            "stop": row["stop"],
            "next_pts": pts,
            "time_base": [idx.num, idx.den],
            "checkpoint": row["seq"],
            "latest_open": db.execute(
                "SELECT max(seq) FROM checkpoints WHERE game=? AND sha=? AND start=? AND closed IS NULL",
                (game, row["sha"], row["start"]),
            ).fetchone()[0],
            "previous": row["base"],
            "closed_by": row["closed"],
            "draft": draft.model_dump(exclude_none=True),
            "leased": active,
            "last_submitted": row["submitted"],
        }
        if result["latest_open"] == row["seq"] and active and request_id == row["request"] and lease == row["claim"]:
            result["claim"] = lease
        return result


def receipt(store: Store, game: str, claim: str) -> dict:
    with store.connect() as db:
        one(db, "SELECT * FROM games WHERE game=?", game)
        row = db.execute("SELECT sha,start,revision FROM decisions WHERE game=? AND claim=?", (game, claim)).fetchone()
        if row:
            return {"status": "committed", **dict(row)}
        try:
            active = store.lease(db, claim)
        except ValueError:
            active = None
        if active and active["game"] == game:
            return {"status": "leased", "expires": active["expires"], "evidence": active["receipt"]}
        return {"status": "unknown_or_expired"}
