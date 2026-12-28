"""Transactional, single-host review queue. All window intervals are half open."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from .facts import Fact, Key, Review, Team, aggregate
from .media import Index, clip, fingerprint, inspect

DDL = """
CREATE TABLE IF NOT EXISTS games(game TEXT PRIMARY KEY, rules TEXT NOT NULL, revision INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS sources(
 game TEXT, sha TEXT, path TEXT, period INTEGER, ordinal INTEGER, excluded TEXT, width INTEGER,
 PRIMARY KEY(game,sha), UNIQUE(game,ordinal));
CREATE TABLE IF NOT EXISTS windows(
 game TEXT,sha TEXT,start INTEGER,stop INTEGER,claim TEXT UNIQUE,expires REAL,receipt TEXT,
 completed INTEGER DEFAULT 0,PRIMARY KEY(game,sha,start));
CREATE TABLE IF NOT EXISTS decisions(
 claim TEXT PRIMARY KEY,game TEXT,sha TEXT,start INTEGER,body TEXT,revision INTEGER);
CREATE TABLE IF NOT EXISTS events(
 game TEXT, id TEXT, version INTEGER,sha TEXT,start INTEGER,body TEXT,reviewer TEXT,
 PRIMARY KEY(game,id,version));
CREATE TABLE IF NOT EXISTS mappings(
 game TEXT,actor TEXT,version INTEGER,player TEXT,reason TEXT,PRIMARY KEY(game,actor,version));
"""
key = TypeAdapter(Key).validate_python


def one(db, sql, *args):
    row = db.execute(sql, args).fetchone()
    if row is None:
        raise ValueError("unknown game, source, window or event")
    return row


def bump(db, game):
    return one(db, "UPDATE games SET revision=revision+1 WHERE game=? RETURNING revision", game)[0]


class Store:
    def __init__(self, root: Path, media: Path):
        self.root = root.resolve()
        self.media = media.resolve(strict=True)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(DDL)

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.root / "review.db", timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        finally:
            db.close()

    def create(self, game: str, rules: str):
        with self.connect(True) as db:
            db.execute("INSERT OR IGNORE INTO games(game,rules) VALUES (?,?)", (key(game), key(rules)))
            row = one(db, "SELECT * FROM games WHERE game=?", game)
            if row["rules"] != rules:
                raise ValueError("rules changed, use a new game ID")
            return dict(row)

    def resolve(self, path):
        p = (self.media / path).resolve(strict=True)
        if (
            not p.is_relative_to(self.media)
            or not p.is_file()
            or p.suffix.lower() not in {".mov", ".mp4", ".mkv", ".webm"}
        ):
            raise ValueError("file outside allowed video root or format")
        return p

    def register(self, game, path, period, ordinal, width=30, excluded="", *, verified: Index | None = None):
        if period < 1 or ordinal < 1 or not 1 <= width <= 120:
            raise ValueError("invalid period, ordinal or window")
        p = self.resolve(path)
        idx = verified or inspect(p)
        if idx.signature != fingerprint(p):
            raise ValueError("source changed")
        with self.connect(True) as db:
            one(db, "SELECT game FROM games WHERE game=?", game)
            target = self.root / (idx.sha + ".json")
            if not target.exists():
                tmp = self.root / (uuid4().hex + ".tmp")
                idx.save(tmp)
                tmp.replace(target)
            elif Index.load(target) != idx:
                raise ValueError("existing source has a different signature")
            row = (game, idx.sha, str(p), period, ordinal, excluded, width)
            found = db.execute("SELECT * FROM sources WHERE game=? AND sha=?", row[:2]).fetchone()
            if found and tuple(found) != row:
                raise ValueError("duplicate footage or conflicting metadata")
            if not found:
                db.execute("INSERT INTO sources VALUES(?,?,?,?,?,?,?)", row)
                if not excluded:
                    db.executemany(
                        "INSERT INTO windows(game,sha,start,stop) VALUES(?,?,?,?)",
                        ((game, idx.sha, a, b) for a, b in idx.windows(width)),
                    )
                bump(db, game)
        return dict(
            source=idx.sha,
            bytes=idx.signature[2],
            frames=len(idx.pts),
            seconds=idx.seconds(len(idx.pts)),
            excluded=excluded,
        )

    def source(self, db, game, sha):
        path = self.resolve(one(db, "SELECT path FROM sources WHERE game=? AND sha=?", game, sha)[0])
        idx = Index.load(self.root / (sha + ".json"))
        if idx.sha != sha or idx.signature != fingerprint(path):
            raise ValueError("source has changed since indexing")
        return path, idx

    def claim(self, game, ttl=900, *, retry=None):
        if not 1 <= ttl <= 7200:
            raise ValueError("invalid lease duration")
        with self.connect(True) as db:
            one(db, "SELECT game FROM games WHERE game=?", game)
            if retry is not None:
                old = one(db, "SELECT * FROM windows WHERE game=? AND claim=? AND completed=1", game, retry)
                db.execute("UPDATE windows SET claim=NULL,completed=0 WHERE claim=?", (retry,))
                bump(db, game)
            row = db.execute(
                """SELECT w.*,s.period,s.ordinal FROM windows w JOIN sources s USING(game,sha)
                WHERE w.game=? AND completed=0 AND (claim IS NULL OR expires<=?)
                AND (? IS NULL OR (w.sha=? AND w.start=?)) ORDER BY ordinal,start LIMIT 1""",
                (game, time.time(), retry, old["sha"] if retry else None, old["start"] if retry else None),
            ).fetchone()
            if not row:
                return None
            _, idx = self.source(db, game, row["sha"])
            token = uuid4().hex
            expires = time.time() + ttl
            db.execute(
                "UPDATE windows SET claim=?,expires=?,receipt=NULL WHERE game=? AND sha=? AND start=?",
                (token, expires, game, row["sha"], row["start"]),
            )
            return dict(
                game=game,
                claim=token,
                expires=expires,
                source=row["sha"],
                period=row["period"],
                start=row["start"],
                stop=row["stop"],
                start_sec=idx.seconds(row["start"]),
                stop_sec=idx.seconds(row["stop"]),
            )

    @staticmethod
    def lease(db, token):
        return one(db, "SELECT * FROM windows WHERE claim=? AND expires>? AND completed=0", token, time.time())

    def release(self, token):
        with self.connect(True) as db:
            self.lease(db, token)
            db.execute("UPDATE windows SET claim=NULL,expires=NULL,receipt=NULL WHERE claim=?", (token,))
        return {"released": True}

    def evidence(self, token, padding=0):
        if not 0 <= padding <= 5:
            raise ValueError("invalid context padding")
        with self.connect() as db:
            w = self.lease(db, token)
            path, idx = self.source(db, w["game"], w["sha"])
        start = idx.frame_at(max(0, idx.seconds(w["start"]) - padding))
        finish = idx.seconds(w["stop"]) + padding
        stop = idx.frame_at(finish) if finish < idx.seconds(len(idx.pts)) else len(idx.pts)
        data = clip(path, idx, start, max(stop, w["stop"]), self.root / "clips")
        with self.connect(True) as db:
            self.lease(db, token)
            db.execute("UPDATE windows SET receipt=? WHERE claim=?", (data["sha256"], token))
        return data

    def commit(self, token, review: Review):
        body = review.model_dump_json()
        with self.connect(True) as db:
            old = db.execute("SELECT body,revision FROM decisions WHERE claim=?", (token,)).fetchone()
            if old:
                if body != old[0]:
                    raise ValueError("conflicting retry")
                return old[1]
            w = self.lease(db, token)
            game = w["game"]
            self.source(db, game, w["sha"])
            if review.origin != "historical" and review.evidence != w["receipt"]:
                raise ValueError("missing or mismatched clip receipt")
            if review.origin == "historical" and review.disposition != "uncertain":
                raise ValueError("historical imports cannot close video coverage")
            cursor = w["start"]
            for span in sorted(review.reads, key=lambda item: item.first):
                if span.first < w["start"] or span.stop > w["stop"] or span.first < cursor:
                    raise ValueError("read outside lease or overlapping read")
                if review.disposition != "uncertain" and span.first != cursor:
                    raise ValueError("coverage gap")
                cursor = span.stop
            if review.disposition != "uncertain" and cursor != w["stop"]:
                raise ValueError("missing read coverage")
            prior = {
                r["id"]: r["body"]
                for r in db.execute(
                    """SELECT * FROM events WHERE game=? AND sha=? AND start=? ORDER BY version""",
                    (game, w["sha"], w["start"]),
                )
            }
            missing = {k for k, v in prior.items() if json.loads(v)["state"] != "void"} - {f.id for f in review.facts}
            if missing:
                raise ValueError("repeat review must explicitly keep or void existing facts")
            rev = bump(db, game)
            for f in review.facts:
                if not w["start"] <= f.frame < w["stop"]:
                    raise ValueError("anchor outside owning window")
                if (
                    f.id not in prior
                    and db.execute("SELECT 1 FROM events WHERE game=? AND id=?", (game, f.id)).fetchone()
                ):
                    raise ValueError("duplicate event ID")
                db.execute(
                    "INSERT INTO events VALUES (?,?,?,?,?,?,?)",
                    (game, f.id, rev, w["sha"], w["start"], f.model_dump_json(), review.reviewer),
                )
            db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?)", (token, game, w["sha"], w["start"], body, rev))
            db.execute("UPDATE windows SET completed=1 WHERE claim=?", (token,))
            return rev

    def revise(self, game, expected: int, fact: Fact, reviewer: str):
        with self.connect(True) as db:
            row = one(db, "SELECT * FROM events WHERE game=? AND id=? ORDER BY version DESC LIMIT 1", game, fact.id)
            one(
                db,
                "SELECT * FROM windows WHERE game=? AND sha=? AND start=? AND completed=1",
                game,
                row["sha"],
                row["start"],
            )
            if expected != row["version"]:
                raise ValueError("stale event version")
            stop = one(
                db, "SELECT stop FROM windows WHERE game=? AND sha=? AND start=?", game, row["sha"], row["start"]
            )[0]
            if not row["start"] <= fact.frame < stop:
                raise ValueError("revision outside window")
            rev = bump(db, game)
            db.execute(
                "INSERT INTO events VALUES (?,?,?,?,?,?,?)",
                (game, fact.id, rev, row["sha"], row["start"], fact.model_dump_json(), key(reviewer)),
            )
            return rev

    def bind(self, game, expected: int, team: Team, actor: str, player: str | None, reason: str):
        if not reason.strip() or len(reason) > 1000:
            raise ValueError("binding evidence required")
        name = TypeAdapter(Team).validate_python(team) + "/" + key(actor)
        with self.connect(True) as db:
            if one(db, "SELECT revision FROM games WHERE game=?", game)[0] != expected:
                raise ValueError("stale game revision")
            if player is not None:
                key(player)
                if any(v == player and not k.startswith(team + "/") for k, v in self.bindings(db, game).items()):
                    raise ValueError("one player cannot play on both teams")
            rev = bump(db, game)
            db.execute("INSERT INTO mappings VALUES(?,?,?,?,?)", (game, name, rev, player, reason))
            return rev

    @staticmethod
    def bindings(db, game):
        return {
            k: v
            for k, v in dict(
                db.execute("SELECT actor,player FROM mappings WHERE game=? ORDER BY version", (game,))
            ).items()
            if v
        }

    def report(self, game, final_score=None, *, detail=False):
        if final_score is not None and (
            len(final_score) != 2 or any(type(s) is not int or not 0 <= s <= 999 for s in final_score)
        ):
            raise ValueError("invalid final score")
        with self.connect() as db:
            report = dict(one(db, "SELECT * FROM games WHERE game=?", game))
            bindings = self.bindings(db, game)
            sources = [
                dict(r)
                for r in db.execute(
                    "SELECT ordinal,sha,period,excluded FROM sources WHERE game=? ORDER BY ordinal", (game,)
                )
            ]
            windows = db.execute(
                """SELECT w.completed,d.body FROM windows w LEFT JOIN decisions d ON w.claim=d.claim
                           WHERE w.game=?""",
                (game,),
            ).fetchall()
            reviews = [Review.model_validate_json(w["body"]) for w in windows if w["completed"]]
            rows = db.execute(
                """SELECT e.*,s.period FROM events e JOIN sources s USING(game,sha)
               WHERE e.game=? AND version=(SELECT max(version) FROM events f WHERE e.game=f.game AND e.id=f.id)
               ORDER BY s.ordinal,json_extract(e.body,'$.frame'),e.id""",
                (game,),
            ).fetchall()
            events = [(r["sha"], r["period"], Fact.model_validate_json(r["body"])) for r in rows]
            report.update(aggregate(events, bindings, final_score))
            report.update(
                sources=sources,
                bindings=bindings,
                windows=len(windows),
                submitted=len(reviews),
                reviewed=sum(r.disposition != "uncertain" for r in reviews),
                events=len(rows),
                final_score=final_score,
                independent_acceptance_passed=False,
            )
            if detail:
                for source in sources:
                    idx = Index.load(self.root / (source["sha"] + ".json"))
                    if idx.sha != source["sha"]:
                        raise ValueError("inconsistent source manifest")
                    source.update(frames=len(idx.pts), bytes=idx.signature[2], time_base=[idx.num, idx.den])
                report["reviews"] = [
                    {
                        "source": r["sha"],
                        "start": r["start"],
                        "stop": r["stop"],
                        **{
                            k: v
                            for k, v in json.loads(r["body"] or "{}").items()
                            if k in ("origin", "reads", "evidence", "disposition")
                        },
                    }
                    for r in db.execute(
                        """SELECT w.*,d.body FROM windows w LEFT JOIN decisions d ON w.claim=d.claim
                           WHERE w.game=? ORDER BY w.sha,w.start""",
                        (game,),
                    )
                ]
                report["facts"] = [
                    dict(source=r["sha"], version=r["version"], period=r["period"], **json.loads(r["body"]))
                    for r in rows
                ]
            return report

    def page(self, game, offset=0, history=False):
        if offset < 0:
            raise ValueError("invalid offset")
        with self.connect() as db:
            one(db, "SELECT * FROM games WHERE game=?", game)
            if history:
                rows = db.execute(
                    "SELECT * FROM events WHERE game=? ORDER BY version,id LIMIT 51 OFFSET ?", (game, offset)
                )
            else:
                rows = db.execute(
                    """SELECT w.*,s.ordinal,d.body FROM windows w JOIN sources s USING(game,sha)
                     LEFT JOIN decisions d ON w.claim=d.claim WHERE w.game=? ORDER BY ordinal,start LIMIT 51 OFFSET ?""",
                    (game, offset),
                )
            items = []
            for row in rows:
                item = dict(row)
                body = json.loads(item.pop("body") or "{}")
                if history:
                    item["fact"] = body
                else:
                    if not item["completed"]:
                        item.pop("claim")
                    item["status"] = body.get("disposition", "unreviewed")
                    item["reads"] = body.get("reads", [])
                    item["event_ids"] = [x["id"] for x in body.get("facts", [])]
                items.append(item)
            return {"items": items[:50], "next": offset + 50 if len(items) > 50 else None}
