"""Read-side projections of the local ledger, with bounded, snapshot-aware MCP pages."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import weakref
from collections import Counter, defaultdict
from typing import Literal

from .audit import SIDES, location, reconcile, relationships, rotation_checks, source_timeline
from .media import fingerprint
from .store import Store, one

PAGE_BYTES = 32 * 1024
SUMMARY_BYTES = 8 * 1024
View = Literal[
    "facts",
    "history",
    "reads",
    "windows",
    "issues",
    "bindings",
    "checkpoints",
    "timeline",
    "links",
    "checks",
    "without_rebound",
    "free_throws",
    "sequences",
    "rotations",
    "scores",
]
Kind = Literal[
    "all",
    "gap",
    "pending",
    "scoring",
    "identity",
    "unassigned",
    "distance",
    "relationship",
    "coverage",
    "rotation",
    "outcome",
    "duplicate",
]


def _size(data):
    return len(json.dumps(data).encode())


def page(rows, revision, scope, cursor=None, limit=10):
    if not 1 <= limit <= 50:
        raise ValueError("page size must be 1..50")
    # Bind the cursor to the selected data, including non-scoring lease/draft changes.
    key = hashlib.sha256(json.dumps([revision, scope, rows], sort_keys=True).encode()).hexdigest()[:24]
    start = 0
    if cursor is not None:
        token, _, offset = cursor.partition(".")
        if key != token or not offset.isdecimal() or len(offset) > 10 or int(offset) >= len(rows):
            raise ValueError("stale or incompatible cursor, restart from summary")
        start = int(offset)
    result = dict(revision=revision, total=len(rows), items=[], next=None)
    size = _size(result) + 80
    for row in rows[start : start + limit]:
        size += _size(row) + 2
        if size > PAGE_BYTES:
            if not result["items"]:
                raise ValueError("single row too large, inspect the private export")
            break
        result["items"].append(row)
    end = start + len(result["items"])
    if end < len(rows):
        result["next"] = key + "." + str(end)
    return result


def _windows(db, game, report):
    entries = {(w["source"], w["start"]): w for w in report["reviews"]}
    result = []
    for row in db.execute(
        """SELECT w.sha,w.start,w.stop,w.completed,w.claim,w.expires,s.ordinal,
           d.revision,r.claim AS recheck,r.expires AS retry_expiry FROM windows w JOIN sources s USING(game,sha)
           LEFT JOIN decisions d ON d.claim=w.claim LEFT JOIN rechecks r USING(game,sha,start)
           WHERE w.game=? ORDER BY s.ordinal,w.start""",
        (game,),
    ):
        review = entries[row["sha"], row["start"]]
        count = sum(r["samples"] for r in review.get("reads", []))
        lease = row["recheck"] if row["completed"] else row["claim"]
        expires = row["retry_expiry"] if row["completed"] else row["expires"]
        item = dict(
            source=row["sha"],
            ordinal=row["ordinal"],
            start=row["start"],
            stop=row["stop"],
            version=row["revision"],
            samples=count,
            frames=row["stop"] - row["start"],
            status=review.get("disposition", "unreviewed"),
            rechecking=bool(row["recheck"]),
            leased=bool(lease and expires > time.time()),
        )
        if row["completed"] and not item["leased"]:
            item["reopen_completed_claim"] = row["claim"]
        result.append(item)
    return result


def read_intervals(reviews):
    """Partition the source windows. A sparse legacy interval has no known interior indices."""
    for w in reviews:
        cursor = w["start"]
        common = dict(source=w["source"], window_start=w["start"])
        for r in sorted(w.get("reads", []), key=lambda x: x["first"]):
            if cursor < r["first"]:
                yield dict(**common, start=cursor, stop=r["first"], samples=0, scope="unread")
            yield dict(
                **common,
                start=r["first"],
                stop=r["stop"],
                samples=r["samples"],
                scope="declared" if r["samples"] == r["stop"] - r["first"] else "sparse",
            )
            cursor = r["stop"]
        if cursor < w["stop"]:
            yield dict(**common, start=cursor, stop=w["stop"], samples=0, scope="unread")


def _issues(report, by_id):
    return [
        dict(**location(by_id[k]), issue=issue, kind=by_id[k]["kind"], team=by_id[k]["team"], actor=by_id[k]["actor"])
        for k, issue in report["issues"]
    ]


class Snapshot:
    """All joins use one SQLite read transaction. Raw media remains under the configured root."""

    def __init__(self, store: Store, game: str, final_score=None):
        self.game = game
        with store.connect() as db:
            self.report = r = store.report(game, final_score, detail=True, snapshot=db)
            self.revision = r["revision"]
            now = time.time()
            self.windows = _windows(db, game, r)
            self.lease_until = db.execute(
                """SELECT min(expires) FROM (
                  SELECT expires FROM windows WHERE game=? AND completed=0
                  UNION ALL SELECT expires FROM rechecks WHERE game=?
                  ) WHERE expires>?""",
                (game, game, now),
            ).fetchone()[0]
            self.checkpoints = [
                dict(row)
                for row in db.execute(
                    """SELECT sha AS source,start,max(seq) AS checkpoint,
                count(*) AS entries FROM checkpoints WHERE game=? AND closed IS NULL GROUP BY sha,start
                ORDER BY checkpoint DESC""",
                    (game,),
                )
            ]
            self.notes = {
                row["task"]: dict(status=row["status"], note=row["note"])
                for row in db.execute("SELECT * FROM review_notes WHERE game=? AND revision=?", (game, self.revision))
            }
            self.paths = {}
            self.indices = {}
            self.index_stamps = {}
            for src in r["sources"]:
                sha = src["sha"]
                index = store.root / (sha + ".json")
                self.index_stamps[index] = fingerprint(index)
                self.paths[sha], self.indices[sha] = store.source(db, game, sha)
        self.facts = r["facts"]
        for f in self.facts:
            idx = self.indices[f["source"]]
            f.update(pts=idx.pts[f["frame"]], second=round(idx.seconds(f["frame"]), 6))
        self.by_id = {f["id"]: f for f in self.facts}
        self.issues = _issues(r, self.by_id)
        self.timeline = source_timeline(r["sources"], self.paths, self.indices)
        self.gaps, self.disagreements = reconcile(r, self.facts, self.timeline)
        duplicates = {event for event, issue in r["issues"] if issue == "duplicate_anchor"}
        self.analysis = relationships([f for f in self.facts if f["id"] not in duplicates], r["bindings"])
        self.rotations, flags = rotation_checks(self.facts, r["bindings"], self.windows)
        self.analysis["checks"].extend(flags)
        self.tasks = self._tasks()
        self.summary = self._summary()

    def _tasks(self):
        tasks = []

        def add(kind, ref, **payload):
            task = f"{kind}-{ref}"
            tasks.append(dict(task=task, kind=kind, **payload, **self.notes.get(task, {"status": "open"})))

        for g in self.gaps:
            ref = hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()[:18]
            add("gap", ref, change=g["change"], before=g["before"], after=g["after"], check=g["check"])
        scenes = defaultdict(list)
        for f in self.facts:
            if f["state"] == "pending":
                scenes[f["source"], f["frame"]].append(f)
        for group in scenes.values():
            add("pending", group[0]["id"], anchor=location(group[0]), events=[f["id"] for f in group])
        for flag in self.analysis["checks"]:
            add(
                "relationship",
                flag["event"] + "-" + flag["check"],
                anchor=location(self.by_id[flag["event"]]),
                check=flag["check"],
            )
        duplicates = {event for event, issue in self.report["issues"] if issue == "duplicate_anchor"}
        for f in self.facts:
            if f["state"] == "observed" and f["outcome"] == "made" and f["id"] not in duplicates:
                add("scoring", f["id"], anchor=location(f), team=f["team"], actor=f["actor"], value=f["value"])
        unbound = defaultdict(list)
        for item in self.issues:
            if item["issue"] == "unmapped_actor":
                unbound[item["team"] + "/" + item["actor"]].append(item)
        for key in sorted(unbound, key=lambda k: (-self.report["actors"].get(k, {}).get("points", 0), k)):
            examples = unbound[key]
            strongest = next((s for s in examples if self.by_id[s["id"]]["outcome"] == "made"), examples[0])
            add(
                "identity",
                key.replace("/", "-"),
                actor=key,
                points=self.report["actors"].get(key, {}).get("points", 0),
                actions=len(examples),
                anchor=location(strongest),
            )
        for item in self.issues:
            kind = {
                "no_actor": "unassigned",
                "unknown_distance": "distance",
                "unproven_lineup_interval": "rotation",
                "no_team": "unassigned",
                "unknown_outcome": "outcome",
                "duplicate_anchor": "duplicate",
                "duplicate_link": "duplicate",
            }.get(item["issue"])
            if kind:
                add(kind, item["id"], anchor=location(item), action=item["kind"])
        for w in self.windows:
            if w["status"] in ("uncertain", "unreviewed"):
                add("coverage", f"{w['ordinal']}-{w['start']}", window={k: v for k, v in w.items() if k != "status"})
        return tasks

    def _summary(self):
        r = self.report
        changed = [w for w in self.windows if w["version"] is not None]
        latest = max(changed, key=lambda w: w["version"], default=None)
        active = [t for t in self.tasks if t["status"] == "open"]
        focus = next((t for t in active if not t.get("window", {}).get("leased")), None)
        blockers = []
        for condition, code in (
            (not self.windows or r["reviewed"] != len(self.windows), "coverage"),
            (r.get("rechecking") or self.checkpoints, "in_progress"),
            (r["final_score"] is None, "no_final_board"),
            (self.gaps or any(r["final_gap"] or []), "scoring"),
            (r["issues"], "issues"),
            (self.analysis["checks"], "relationships"),
            (self.disagreements, "recount"),
        ):
            if condition:
                blockers.append(code)
        summary = dict(
            game=self.game,
            rules=r["rules"],
            revision=self.revision,
            sources=len(self.timeline),
            excluded_sources=len(r["sources"]) - len(self.timeline),
            manifest_sha256=hashlib.sha256(json.dumps(r["sources"], sort_keys=True).encode()).hexdigest(),
            blockers=blockers,
            windows=r["windows"],
            submitted=r["submitted"],
            reviewed=r["reviewed"],
            rechecking=r.get("rechecking", 0),
            draft_windows=len(self.checkpoints),
            latest_checkpoint=self.checkpoints[0] if self.checkpoints else None,
            last_submission=latest,
            events=r["events"],
            issue_counts=dict(Counter(i[1] for i in r["issues"])),
            pending_scenes=sum(t["kind"] == "pending" for t in self.tasks),
            samples=sum(x["samples"] for x in self.windows),
            frames=sum(x["frames"] for x in self.windows),
            observed_score=[r["teams"].get(t, {}).get("points", 0) for t in SIDES],
            final_score=r["final_score"],
            final_gap=r["final_gap"],
            board_reads=len(r["scoreboard"]),
            gap_changes=len(self.gaps),
            bound_players=len(set(r["bindings"].values())),
            bound_actors=len(r["bindings"]),
            unbound_actors=sum(t["kind"] == "identity" for t in self.tasks),
            independent_recount_differences=self.disagreements,
            relationship_flags=len(self.analysis["checks"]),
            lineup_intervals=len(self.rotations),
            verified_intervals=sum(x["continuous"] for x in self.rotations),
            queue=dict(Counter(t["kind"] for t in active)),
            waiting=sum(t["status"] == "waiting" for t in self.tasks),
            next_task={k: v for k, v in focus.items() if k not in {"note", "events"}} if focus else None,
            independent_acceptance_passed=False,
        )
        if _size(summary) > SUMMARY_BYTES:
            raise ValueError("summary budget exceeded")
        return summary

    def queue(self, kind: Kind = "all", cursor=None, limit=5, include_deferred=False):
        rows = [
            t
            for t in self.tasks
            if (kind == "all" or t["kind"] == kind)
            and (include_deferred or t["status"] == "open" and not t.get("window", {}).get("leased"))
        ]
        return page(rows, self.revision, [self.game, kind, include_deferred], cursor, limit)

    def score_gaps(self, cursor=None, limit=5):
        return page(self.gaps, self.revision, [self.game, "gaps"], cursor, limit)

    def note(self, store, task, expected_revision, status: Literal["waiting", "checked", "open"], reason):
        """Annotating a work item never accepts footage or changes a box score."""
        if not reason.strip() or len(reason) > 500 or not any(t["task"] == task for t in self.tasks):
            raise ValueError("invalid task or missing reason")
        with store.connect(True) as db:
            if (
                self.revision != expected_revision
                or one(db, "SELECT revision FROM games WHERE game=?", self.game)[0] != expected_revision
            ):
                raise ValueError("stale review task")
            db.execute(
                "INSERT OR REPLACE INTO review_notes VALUES(?,?,?,?,?,?)",
                (self.game, self.revision, task, status, reason, time.time()),
            )
        return {"revision": self.revision, "task": task, "status": status}

    def delta(self, store, view: View = "facts", since=0, cursor=None, limit=10, source=None, start=None, stop=None):
        if not 0 <= since <= self.revision or (start is not None or stop is not None) and not source:
            raise ValueError("invalid revision or missing source filter")
        if source and (
            source not in self.indices
            or not 0
            <= (start or 0)
            < (stop if stop is not None else len(self.indices[source].pts))
            <= len(self.indices[source].pts)
        ):
            raise ValueError("invalid source interval")
        if view in ("history", "bindings"):
            with store.connect() as db:
                if view == "history":
                    rows = [
                        dict(version=r["version"], source=r["sha"], **json.loads(r["body"]))
                        for r in db.execute(
                            "SELECT * FROM events WHERE game=? AND version>? AND version<=? ORDER BY version,id",
                            (self.game, since, self.revision),
                        )
                    ]
                else:
                    rows = [
                        dict(actor=r["actor"], version=r["version"], bound=r["player"] is not None)
                        for r in db.execute(
                            "SELECT * FROM mappings WHERE game=? AND version>? AND version<=? ORDER BY version",
                            (self.game, since, self.revision),
                        )
                    ]
        elif view == "facts":
            rows = [f for f in self.facts if f["version"] > since]
        elif view == "windows":
            rows = [w for w in self.windows if not since or (w["version"] or 0) > since]
        elif since:
            raise ValueError("since applies to facts, history, bindings or window submissions")
        elif view == "reads":
            rows = list(
                read_intervals(
                    w
                    for w in self.report["reviews"]
                    if not source
                    or w["source"] == source
                    and w["stop"] > (start or 0)
                    and (stop is None or w["start"] < stop)
                )
            )
        else:
            rows = {
                **self.analysis,
                "scores": self.report["scoreboard"],
                "timeline": self.timeline,
                "rotations": self.rotations,
                "checkpoints": self.checkpoints,
                "issues": self.issues,
            }[view]
        if source:
            if view not in ("history", "facts", "windows", "issues", "checkpoints", "reads"):
                raise ValueError("unsupported source filter")
            rows = [
                row
                for row in rows
                if row["source"] == source
                and (
                    start is None
                    or (
                        row["stop"] > start
                        if view in ("reads", "windows")
                        else row.get("frame", row.get("start")) >= start
                    )
                )
                and (stop is None or row.get("frame", row.get("start")) < stop)
            ]
        return page(rows, self.revision, [self.game, view, since, source, start, stop], cursor, limit)


class ReviewReader:
    """Reuse a single projection while paging. The observer never holds an open read transaction."""

    def __init__(self, store: Store):
        self.store = store
        self._path = store.root / "review.db"
        self._identity = fingerprint(self._path)[:2]
        self._watch = sqlite3.connect(self._path.as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        self.close = weakref.finalize(self, self._watch.close)
        self._lock = threading.Lock()
        self._snapshot = None
        self._key = None

    def _version(self):
        if self._identity != fingerprint(self._path)[:2]:
            raise ValueError("ledger file replaced, restart the review process")
        return self._watch.execute("PRAGMA data_version").fetchone()[0]

    @staticmethod
    def _current(view):
        if view.lease_until and view.lease_until <= time.time():
            return False
        if any(fingerprint(k) != v for k, v in view.index_stamps.items()):
            return False
        return all(fingerprint(path) == view.indices[sha].signature for sha, path in view.paths.items())

    def read(self, game: str, final_score: list[int] | None = None):
        # data_version is meaningful only on the same observer connection. All writes use other connections.
        with self._lock:
            version = self._version()
            key = (version, game, None if final_score is None else tuple(final_score))
            if key == self._key and self._current(self._snapshot):
                return self._snapshot
            fresh = Snapshot(self.store, game, list(final_score) if final_score is not None else None)
            if self._version() == version:
                self._key = key
                self._snapshot = fresh
            return fresh
