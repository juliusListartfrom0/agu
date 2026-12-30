"""Incremental rechecks retain explicit versions without resending unchanged facts."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .facts import Fact, Key, ReadRange, Review
from .store import Store, one


class Patch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    reviewer: Key
    origin: Literal["codex", "human"]
    evidence: Key
    prior_submission: int = Field(gt=0)
    # All retained/replaced non-void facts must be acknowledged with their current versions.
    versions: dict[Key, int] = Field(max_length=300)
    changes: list[Fact] = Field(default_factory=list, max_length=300)
    new_frames: list[int] = Field(default_factory=list, max_length=1200)
    expected_checkpoint: int = Field(default=0, ge=0)


def merge_reads(reads, extra):
    """Union exact frames. Sparse legacy spans do not identify their interior samples."""
    if extra != sorted(set(extra)):
        raise ValueError("new_frames must be unique and ordered")
    result = []
    for item in sorted(
        [*reads, *(ReadRange(first=i, stop=i + 1, samples=1) for i in extra)], key=lambda s: (s.first, -s.stop)
    ):
        if result:
            last = result[-1]
            if last.stop >= item.first:
                if last.stop - last.first == last.samples and item.stop - item.first == item.samples:
                    end = max(last.stop, item.stop)
                    result[-1] = ReadRange(first=last.first, stop=end, samples=end - last.first)
                    continue
                if last.stop > item.first:
                    raise ValueError("ambiguous sparse overlap; submit explicit verified reads")
        result.append(item)
    return result


def commit_patch(store: Store, claim: str, patch: Patch):
    """Supplemental reads alone cannot promote coverage. Full attestation uses submit_window."""
    req = hashlib.sha256(json.dumps(patch.model_dump(), sort_keys=True).encode()).hexdigest()
    with store.connect(True) as db:
        saved = db.execute("SELECT * FROM patches WHERE claim=?", (claim,)).fetchone()
        if saved:
            if req != saved["request_hash"]:
                raise ValueError("conflicting patch retry")
            return saved["revision"]
        w = store.lease(db, claim)
        if not w["completed"]:
            raise ValueError("a patch requires a recheck")
        target = (w["game"], w["sha"], w["start"])
        old = one(
            db,
            """SELECT d.revision,d.body FROM windows w JOIN decisions d ON w.claim=d.claim
                      WHERE w.game=? AND w.sha=? AND w.start=?""",
            *target,
        )
        prior = Review.model_validate_json(old["body"])
        if prior.origin == "historical" or old["revision"] != patch.prior_submission:
            raise ValueError("historical or stale submission requires a fresh review")
        rows = {
            r["id"]: r
            for r in db.execute("SELECT * FROM events WHERE game=? AND sha=? AND start=? ORDER BY version", target)
        }
        facts = {k: Fact.model_validate_json(r["body"]) for k, r in rows.items()}
        changed = {item.id: item for item in patch.changes}
        if len(changed) != len(patch.changes):
            raise ValueError("duplicate event ID")
        expected = {k: r["version"] for k, r in rows.items() if facts[k].state != "void" or k in changed}
        if expected != patch.versions:
            raise ValueError("stale or missing event version")
        retained = [f for k, f in facts.items() if k in expected and k not in changed]
        review = Review(
            reviewer=patch.reviewer,
            origin=patch.origin,
            disposition="uncertain",
            evidence=patch.evidence,
            reads=merge_reads(prior.reads, patch.new_frames),
            facts=sorted(retained + patch.changes, key=lambda f: (f.frame, f.id)),
        )
        rev = store.commit(claim, review, expected_checkpoint=patch.expected_checkpoint, transaction=db)
        db.execute("INSERT INTO patches VALUES(?,?,?)", (claim, req, rev))
        return rev
