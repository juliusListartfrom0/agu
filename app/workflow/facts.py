"""Assisted observations, distinct from the autonomous benchmark."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Key = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,96}$")]
Team = Literal["home", "away"]
Kind = Literal[
    "shot", "free_throw", "rebound", "assist", "steal", "block", "turnover", "foul", "scoreboard", "lineup", "note"
]


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    id: Key
    frame: int = Field(ge=0)
    kind: Kind
    team: Team | None = None
    actor: Key | None = None
    state: Literal["observed", "pending", "void"] = "pending"
    outcome: Literal["made", "missed"] | None = None
    value: Literal[1, 2, 3] | None = None
    rebound: Literal["offensive", "defensive"] | None = None
    related: Key | None = None
    score: list[Annotated[int, Field(ge=0, le=999)]] | None = Field(None, min_length=2, max_length=2)
    players: list[Key] | None = Field(None, min_length=5, max_length=5)
    continuous_from_previous: bool = False
    clock_ms: int | None = Field(None, ge=0, le=7200000)
    reason: str = Field(min_length=1, max_length=1000)
    ruling: Literal["cancelled", "retained", "and_one", "next_attempt", "dead_ball"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def valid(self):
        if not self.reason.strip() or (self.actor and not self.team):
            raise ValueError("evidence and actor team required")
        if self.ruling:
            if self.ruling == "and_one":
                if self.kind != "shot" or self.outcome != "made":
                    raise ValueError("and_one requires a made field goal")
            elif self.ruling == "dead_ball":
                if self.kind not in ("shot", "free_throw") or self.outcome != "missed":
                    raise ValueError("dead_ball requires an unsuccessful attempt")
            elif self.kind != "free_throw" or (self.ruling == "cancelled" and self.outcome != "missed"):
                raise ValueError("invalid free throw ruling")
        if self.kind == "shot" and self.value == 1 or self.kind == "free_throw" and self.value != 1:
            raise ValueError("invalid shot value")
        if self.kind not in ("shot", "free_throw") and (self.outcome or self.value):
            raise ValueError("unexpected shot fields")
        if self.kind != "rebound" and self.rebound:
            raise ValueError("unexpected rebound")
        if (self.score is not None) != (self.kind == "scoreboard"):
            raise ValueError("scoreboard requires [home,away]")
        if self.kind == "lineup":
            if not self.players or len(set(self.players)) != 5 or not self.team or self.clock_ms is None:
                raise ValueError("lineup needs five distinct actors and game clock")
        elif self.players is not None or self.continuous_from_previous:
            raise ValueError("unexpected lineup")
        return self


class ReadRange(BaseModel):
    """Reviewer-attested interval of source frames. Sample count is distinct from elapsed coverage."""

    model_config = ConfigDict(extra="forbid", strict=True)
    first: int = Field(ge=0)
    stop: int = Field(gt=0)
    samples: int = Field(gt=0)

    @model_validator(mode="after")
    def valid(self):
        if self.samples > self.stop - self.first:
            raise ValueError("invalid read range or sample count")
        return self


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    reviewer: Key
    origin: Literal["codex", "human", "historical"]
    disposition: Literal["events", "empty", "uncertain"]
    facts: list[Fact] = Field(max_length=300)
    evidence: Key
    reads: list[ReadRange] = Field(default_factory=list, max_length=512)

    @model_validator(mode="after")
    def valid(self):
        if (self.disposition == "events" and not self.facts) or (self.disposition == "empty" and self.facts):
            raise ValueError("empty review must be explicit")
        return self


def complete(review: Review, start: int, stop: int):
    if review.origin == "historical" or review.disposition == "uncertain":
        return False
    cursor = start
    for span in sorted(review.reads, key=lambda r: r.first):
        if span.first != cursor or span.samples != span.stop - span.first:
            return False
        cursor = span.stop
    return cursor == stop


def covers(windows, source, first, last):
    """Require both lineup observations and every intervening window to be reviewed."""
    if first >= last:
        return False
    if windows is None:
        return True
    cursor = first
    for start, stop in windows.get(source, []):
        if start > cursor:
            break
        cursor = max(cursor, stop)
        if cursor > last:
            return True
    return False


def counts(f: Fact) -> Counter:
    c = Counter()
    if f.kind in ("shot", "free_throw"):
        prefixes = ["ft"] if f.kind == "free_throw" else ["fg", {2: "two", 3: "three", None: "unknown_range"}[f.value]]
        for prefix in prefixes:
            c[prefix + "_attempted"] += 1
            if f.outcome == "made":
                c[prefix + "_made"] += 1
        if f.outcome == "made" and f.value:
            c["points"] += f.value
    elif f.kind == "rebound":
        c["rebounds"] += 1
        if f.rebound:
            c[f.rebound + "_rebounds"] += 1
    else:
        c[f.kind + "s"] += 1
    return c


def aggregate(rows, bindings, final_score=None, *, reviewed_windows=None):
    """Observed counts only. Missing counters are unavailable, not measured zero."""
    teams = defaultdict(Counter)
    anonymous = defaultdict(Counter)
    periods = defaultdict(Counter)
    actors = defaultdict(Counter)
    players = defaultdict(Counter)
    issues = []
    scores = []
    previous = {}
    participants = defaultdict(set)
    seconds = Counter()
    seen = set()
    linked = set()
    # Children can appear before their parent. Resolve the first observation at
    # each anchor before crediting any links, keeping all later copies for review.
    by_id = {}
    for source, _, f in rows:
        if f.state != "observed" or not f.team or f.kind in {"note", "scoreboard", "lineup"}:
            continue
        anchor = (source, f.frame, f.team, f.kind, f.actor)
        if anchor not in seen:
            by_id[f.id] = (source, f)
            seen.add(anchor)

    def participant(f):
        actor = f.team + "/" + f.actor if f.actor else None
        return bindings.get(actor, actor)

    for source, period, f in rows:
        if f.state == "void":
            continue
        if f.state == "pending":
            issues.append([f.id, "pending"])
            continue
        if f.kind == "note":
            continue
        if f.kind == "scoreboard":
            scores.append(
                {
                    "period": period,
                    "event": f.id,
                    "score": f.score,
                    "delta": [s - teams[t]["points"] for s, t in zip(f.score, ("home", "away"))],
                }
            )
            continue
        if not f.team:
            issues.append([f.id, "no_team"])
            continue
        if f.kind == "lineup":
            k = (source, period, f.team)
            prior = previous.get(k)
            previous[k] = f
            members = {bindings.get(f.team + "/" + a, f.team + "/" + a) for a in f.players}
            if len(members) != 5:
                issues.append([f.id, "duplicate_lineup_identity"])
            if prior:
                delta = prior.clock_ms - f.clock_ms
                if delta < 0 or (
                    delta
                    and (
                        not f.continuous_from_previous
                        or not covers(reviewed_windows, source, prior.frame, f.frame)
                        or set(prior.players) != set(f.players)
                        or len(members) != 5
                        or not participants[k] <= members
                    )
                ):
                    issues.append([f.id, "unproven_lineup_interval"])
                elif delta:
                    for person in prior.players:
                        seconds[f.team + "/" + person] += delta
            participants[k].clear()
            continue
        if f.actor:
            person = f.team + "/" + f.actor
            participants[source, period, f.team].add(bindings.get(person, person))
        if f.id not in by_id:
            issues.append([f.id, "duplicate_anchor"])
            continue
        if f.kind in ("assist", "steal", "block"):
            parent_source, other = by_id.get(f.related, (None, None))
            valid = (
                other
                and parent_source == source
                and not (f.actor and participant(f) == participant(other))
                and (
                    f.kind == "assist"
                    and other.team == f.team
                    and other.kind == "shot"
                    and other.outcome == "made"
                    or f.kind == "steal"
                    and other.team != f.team
                    and other.kind == "turnover"
                    or f.kind == "block"
                    and other.team != f.team
                    and other.kind == "shot"
                    and other.outcome == "missed"
                )
            )
            link = (f.kind, f.related)
            if valid and link in linked:
                issues.append([f.id, "duplicate_link"])
                continue
            if valid:
                linked.add(link)
            if not valid:
                issues.append([f.id, "check_relationship"])
                continue
        if f.kind in ("shot", "free_throw") and (not f.outcome or not f.value):
            issues.append([f.id, "unknown_outcome" if not f.outcome else "unknown_distance"])
        c = counts(f)
        teams[f.team].update(c)
        periods[str(period) + "/" + f.team].update(c)
        if f.actor:
            key = f.team + "/" + f.actor
            actors[key].update(c)
            if key in bindings:
                players[bindings[key]].update(c)
            else:
                issues.append([f.id, "unmapped_actor"])
        else:
            anonymous[f.team].update(c)
            issues.append([f.id, "no_actor"])
    gap = None if final_score is None else [s - teams[t]["points"] for s, t in zip(final_score, ("home", "away"))]
    return dict(
        teams=dict(teams),
        unassigned=dict(anonymous),
        periods=dict(periods),
        actors=dict(actors),
        players=dict(players),
        issues=issues,
        scoreboard=scores,
        final_gap=gap,
        observed_lineup_ms=dict(seconds),
    )
