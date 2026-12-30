"""Compare clock evidence and conditional rotations without promoting candidate minutes."""

from __future__ import annotations

from collections import Counter
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from .audit import SIDES
from .facts import Key

Five = Annotated[list[Key], Field(min_length=5, max_length=5)]


class Interval(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source: Key
    first: int = Field(ge=0)
    last: int = Field(gt=0)
    start_clock_ms: int = Field(gt=0)
    end_clock_ms: int = Field(ge=0)
    home: Five
    away: Five
    evidence: str = Field(min_length=1, max_length=500)


class CandidateMinutes(BaseModel):
    """Explicit clock budgets in period order. No defaults for regulation or overtime."""

    model_config = ConfigDict(extra="forbid", strict=True)
    period_ms: list[Annotated[int, Field(gt=0, le=7200000)]] = Field(min_length=1, max_length=32)
    intervals: list[Interval] = Field(max_length=256)


def estimate(snap, data: CandidateMinutes):
    source_map = {s["source"]: s for s in snap.timeline}
    if any(s["period"] > len(data.period_ms) for s in snap.timeline):
        raise ValueError("clock budget missing a period")
    bindings = snap.report["bindings"]

    def player(side, k):
        actor = side + "/" + k
        return bindings.get(actor, actor)

    allocated = Counter()
    remaining = list(data.period_ms)
    cursor = list(data.period_ms)
    gaps = []
    rows = []
    previous = None
    for interval in data.intervals:
        source = interval.source
        if source not in source_map:
            raise ValueError("unknown or excluded source")
        manifest = source_map[source]
        period = manifest["period"]
        j = period - 1
        if (
            j >= len(data.period_ms)
            or not interval.first < interval.last < len(snap.indices[source].pts)
            or not interval.end_clock_ms < interval.start_clock_ms <= cursor[j]
            or not interval.evidence.strip()
            or previous
            and previous >= (manifest["ordinal"], interval.first)
        ):
            raise ValueError("inconsistent clock, frames or interval order")
        previous = (manifest["ordinal"], interval.last)
        if interval.start_clock_ms < cursor[j]:
            gaps.append(dict(period=period, start_ms=cursor[j], end_ms=interval.start_clock_ms))
        cursor[j] = interval.end_clock_ms
        candidates = {s: {player(s, a) for a in getattr(interval, s)} for s in SIDES}
        if any(len(group) != 5 for group in candidates.values()) or candidates["home"] & candidates["away"]:
            raise ValueError("duplicate candidate identity")
        conflicts = [
            f["id"]
            for f in snap.facts
            if f["source"] == source
            and interval.first <= f["frame"] <= interval.last
            and f["state"] == "observed"
            and f["team"]
            and f["actor"]
            and f["kind"] not in {"note", "scoreboard", "lineup"}
            and player(f["team"], f["actor"]) not in candidates[f["team"]]
        ]
        ms = interval.start_clock_ms - interval.end_clock_ms
        if conflicts:
            gaps.append(dict(period=period, start_ms=interval.start_clock_ms, end_ms=interval.end_clock_ms))
        else:
            remaining[j] -= ms
            for side in SIDES:
                for actor in getattr(interval, side):
                    allocated[side + "/" + actor] += ms
        rows.append(
            dict(**interval.model_dump(), period=period, conflicts=conflicts, allocated_ms=0 if conflicts else ms)
        )
    for j, ms in enumerate(cursor):
        if ms:
            gaps.append(dict(period=j + 1, start_ms=ms, end_ms=0))
    unallocated = sum(remaining)
    assigned = sum(data.period_ms) - unallocated
    if sum(g["start_ms"] - g["end_ms"] for g in gaps) != unallocated or any(
        sum(ms for key, ms in allocated.items() if key.startswith(s + "/")) != assigned * 5 for s in SIDES
    ):
        raise ValueError("rotation reconciliation failed")
    return dict(
        candidate_only=True,
        period_ms=data.period_ms,
        allocated_ms=assigned,
        unallocated_ms=unallocated,
        conditional_actor_ms=dict(allocated),
        unallocated_by_period_ms=remaining,
        gaps=sorted(gaps, key=lambda g: (g["period"], -g["start_ms"])),
        intervals=rows,
    )
