"""Independent reconciliation of an assisted snapshot. No inferred scores or bindings."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import av

from .facts import covers

SIDES = ("home", "away")
OTHER = {"home": "away", "away": "home"}
PASSIVE = {"scoreboard", "lineup", "note"}


def recording_start(path: Path):
    """A container date is a lead for locating other recordings, never a game clock."""
    with av.open(str(path), options={"protocol_whitelist": "file"}) as src:
        tags = src.metadata
    for key in ("com.apple.quicktime.creationdate", "creation_time"):
        try:
            t = datetime.fromisoformat(tags.get(key, "").replace("Z", "+00:00"))
        except ValueError:
            continue
        if t.tzinfo is not None:
            return t
    return None


def source_timeline(sources, paths, indices):
    timeline = []
    previous = None
    for source in sources:
        if source["excluded"]:
            continue
        sha = source["sha"]
        start = recording_start(paths[sha])
        idx = indices[sha]
        duration = idx.seconds(len(idx.pts))
        end = start + timedelta(seconds=duration) if start else None
        gap = round((start - previous).total_seconds(), 3) if previous and start else None
        timeline.append(
            dict(
                source=sha,
                ordinal=source["ordinal"],
                period=source["period"],
                recorded_start=start.isoformat() if start else None,
                recorded_end=end.isoformat() if end else None,
                elapsed_gap_seconds=gap,
                duration_seconds=round(duration, 3),
            )
        )
        previous = end
    return timeline


def _box(f):
    """Separate implementation, intentionally independent from facts.counts/aggregate."""
    row = Counter()
    t = f["kind"]
    if t in {"shot", "free_throw"}:
        made = f["outcome"] == "made"
        prefixes = ["ft"] if t == "free_throw" else ["fg", {2: "two", 3: "three", None: "unknown_range"}[f["value"]]]
        for p in prefixes:
            row[p + "_attempted"] += 1
            if made:
                row[p + "_made"] += 1
        if made and f["value"]:
            row["points"] += f["value"]
    elif t == "rebound":
        row["rebounds"] = 1
        if f["rebound"]:
            row[f["rebound"] + "_rebounds"] = 1
    else:
        row[t + "s"] = 1
    return row


def location(f):
    return {k: f[k] for k in ("id", "source", "period", "frame", "second", "pts")}


def reconcile(report, facts, timeline):
    """Track changes in the *cumulative* deficit, not every subsequent unchanged reading."""
    dims = {d: defaultdict(Counter) for d in ("teams", "actors", "players", "periods", "unassigned")}
    boards = []
    gaps = []
    bindings = report["bindings"]
    timeline_index = {s["source"]: i for i, s in enumerate(timeline)}
    last = None
    delta = [0, 0]
    makes = []

    def compare(score, here):
        nonlocal delta, last, makes
        total = [dims["teams"].get(side, {}).get("points", 0) for side in SIDES]
        difference = [a - b for a, b in zip(score, total)]
        jump = [d - c for d, c in zip(difference, delta)]
        if any(jump):
            seams = []
            if last and here:
                a = timeline_index[last["source"]]
                b = timeline_index[here["source"]]
                seams = [
                    dict(
                        before=timeline[i - 1]["source"],
                        after=timeline[i]["source"],
                        search_from=timeline[i - 1]["recorded_end"],
                        search_to=timeline[i]["recorded_start"],
                        elapsed_gap_seconds=timeline[i]["elapsed_gap_seconds"],
                    )
                    for i in range(a + 1, b + 1)
                ]
            gaps.append(
                dict(
                    before=last,
                    after=here,
                    change=jump,
                    remaining=difference,
                    score=score,
                    known_makes=makes,
                    seams=seams,
                    check="cross_source" if seams else "terminal" if not here else "timing_or_ruling",
                )
            )
        if here:
            boards.append(dict(event=here["id"], period=here["period"], score=score, delta=difference))
        last = here
        delta = difference
        makes = []

    # Recompute eligibility from raw observations, without trusting aggregate's issue list.
    anchors = set()
    candidates = []
    for f in facts:
        anchor = (f["source"], f["team"], f["kind"], f["frame"], f["actor"])
        if f["state"] == "observed" and f["team"] and f["kind"] not in PASSIVE:
            if anchor in anchors:
                continue
            anchors.add(anchor)
        candidates.append(f)
    links = relationships(candidates, bindings)["links"]
    valid_children = {link["event"] for link in links}
    for f in candidates:
        if f["state"] != "observed":
            continue
        if f["kind"] == "scoreboard":
            compare(f["score"], location(f))
            continue
        team = f["team"]
        if f["kind"] in PASSIVE or not team:
            continue
        if f["kind"] in {"assist", "steal", "block"} and f["id"] not in valid_children:
            continue
        contribution = _box(f)
        if contribution["points"]:
            makes.append(f["id"])
        dims["teams"][team].update(contribution)
        dims["periods"][f"{f['period']}/{team}"].update(contribution)
        if f["actor"]:
            actor = team + "/" + f["actor"]
            dims["actors"][actor].update(contribution)
            if actor in bindings:
                dims["players"][bindings[actor]].update(contribution)
        else:
            dims["unassigned"][team].update(contribution)
    if report["final_score"] is not None:
        compare(report["final_score"], None)
    # A board lookup can materialize an empty team counter without a recorded action.
    errors = [k for k, v in dims.items() if v != {name: Counter(row) for name, row in report[k].items() if row}]
    if boards != report["scoreboard"]:
        errors.append("scoreboard")
    if report["final_score"] is not None and delta != report["final_gap"]:
        errors.append("final_gap")
    return gaps, errors


def _group_throws(roots):
    groups = []
    for i, f in enumerate(roots):
        if f["kind"] != "free_throw":
            continue
        prev = roots[i - 1] if i else None
        if (
            not prev
            or prev["kind"] != "free_throw"
            or prev["team"] != f["team"]
            or not f["actor"]
            or prev["actor"] != f["actor"]
            or prev["source"] != f["source"]
            or prev.get("ruling") in {"cancelled", "retained", "dead_ball"}
            or f["second"] - prev["second"] > 40
        ):
            groups.append([])
        groups[-1].append(f)
    return groups


def _chains(roots, children, first_throws):
    """Tentative attacking segments only. Carry a retained ball across neither clips nor unknown changes."""
    result = []
    current = []
    side = None

    def end(why):
        if current:
            ordered = sorted(current, key=lambda x: (x["frame"], x["id"]))
            result.append(
                dict(
                    source=ordered[0]["source"],
                    period=ordered[0]["period"],
                    attack=side,
                    first=ordered[0]["frame"],
                    last=ordered[-1]["frame"],
                    points=sum((x["value"] or 0) for x in ordered if x["outcome"] == "made"),
                    events=[x["id"] for x in ordered],
                    boundary=why,
                )
            )
            current.clear()

    for f in roots:
        defense = f["kind"] == "foul" or f["rebound"] == "defensive"
        attack = OTHER[f["team"]] if defense else f["team"]
        if current and current[0]["source"] != f["source"]:
            end("source_cut")
        if current and side != attack:
            end("unobserved_change")
        side = attack
        current.append(f)
        current.extend(children[f["id"]])
        rule = f.get("ruling")
        if f["kind"] == "turnover":
            end("turnover")
        elif f["rebound"] == "defensive":
            end("defensive_rebound")
        elif rule == "cancelled":
            end("cancelled")
        elif (
            f["outcome"] == "made"
            and f["id"] not in first_throws
            and rule not in {"retained", "and_one", "next_attempt"}
        ):
            end("made")
    end("end_of_record")
    return result


def relationships(facts, bindings):
    """One control per miss. Never award a rebound for a tip, whistle or an unseen interval."""
    actions = [f for f in facts if f["state"] == "observed" and f["team"] and f["kind"] not in PASSIVE]
    by_id = {f["id"]: f for f in actions}
    roots = []
    children = defaultdict(list)
    flags = []
    linked = []

    def person(f):
        key = f["team"] + "/" + f["actor"] if f["actor"] else None
        return bindings.get(key) or key

    for f in actions:
        kind = f["kind"]
        if kind not in ("steal", "assist", "block"):
            roots.append(f)
            continue
        parent = by_id.get(f["related"])
        expected = {"assist": ("shot", "made"), "steal": ("turnover", None), "block": ("shot", "missed")}
        if (
            not parent
            or parent["source"] != f["source"]
            or (parent["kind"], parent["outcome"]) != expected[kind]
            or (parent["team"] == f["team"]) != (kind == "assist")
            or (person(f) and person(f) == person(parent))
            or any(x["kind"] == kind for x in children[f["related"]])
        ):
            flags.append(dict(event=f["id"], check="invalid_" + kind))
            roots.append(f)
        else:
            children[f["related"]].append(f)
            linked.append(dict(event=f["id"], kind=kind, parent=parent["id"]))
    groups = _group_throws(roots)
    first = {f["id"] for g in groups for f in g[:-1]}
    ft = [
        dict(
            source=g[0]["source"],
            actor=g[0]["actor"],
            team=g[0]["team"],
            events=[f["id"] for f in g],
            made=sum(f["outcome"] == "made" for f in g),
            rulings=[f.get("ruling") for f in g],
        )
        for g in groups
    ]
    for group in groups:
        if len(group) > 3 or group[-1].get("ruling") == "next_attempt":
            flags.append(dict(event=group[-1]["id"], check="free_throw_group"))
    misses = []
    previous = None
    for f in roots + [None]:
        if f and f["kind"] not in {"rebound", "turnover", "shot", "free_throw"}:
            continue
        miss = previous and previous["outcome"] == "missed"
        same = f and previous and f["source"] == previous["source"]
        board = f and f["kind"] == "rebound"
        if miss and not (board and same):
            reason = previous.get("ruling") or (
                "first_attempt"
                if previous["id"] in first
                else "source_boundary"
                if not same
                else "control_or_dead_ball"
            )
            misses.append(dict(event=previous["id"], following=f["id"] if f else None, check=reason))
        if board:
            if (
                not miss
                or not same
                or previous.get("ruling") in {"cancelled", "dead_ball", "retained", "next_attempt"}
                or f["rebound"] != ("offensive" if f["team"] == previous["team"] else "defensive")
            ):
                flags.append(dict(event=f["id"], check="rebound_control"))
            else:
                linked.append(dict(event=f["id"], kind="rebound", parent=previous["id"]))
        previous = f
    return dict(
        links=linked, checks=flags, without_rebound=misses, free_throws=ft, sequences=_chains(roots, children, first)
    )


def rotation_checks(facts, bindings, windows):
    previous = {}
    reviewed = defaultdict(list)
    for window in windows:
        if window["status"] in {"events", "empty"}:
            reviewed[window["source"]].append((window["start"], window["stop"]))
    participants = defaultdict(set)
    intervals = []
    flags = []
    for f in facts:
        if f["state"] != "observed" or not f["team"]:
            continue
        key = (f["source"], f["period"], f["team"])
        if f["kind"] != "lineup":
            if f["actor"] and f["kind"] not in PASSIVE:
                actor = f["team"] + "/" + f["actor"]
                participants[key].add(bindings.get(actor, actor))
            continue
        ids = [f["team"] + "/" + k for k in f["players"]]
        ids = {bindings.get(k, k) for k in ids}
        if len(ids) != 5:
            flags.append(dict(event=f["id"], check="duplicate_lineup_identity"))
        if key in previous:
            prev, prior = previous[key]
            ms = prev["clock_ms"] - f["clock_ms"]
            if ms:
                conflict = bool(participants[key] - ids)
                if conflict:
                    flags.append(dict(event=f["id"], check="lineup_conflict"))
                verified = (
                    ms > 0
                    and f["continuous_from_previous"]
                    and covers(reviewed, f["source"], prev["frame"], f["frame"])
                    and prior == ids
                    and len(ids) == 5
                    and set(prev["players"]) == set(f["players"])
                    and not conflict
                )
                intervals.append(
                    dict(
                        first=prev["id"],
                        last=f["id"],
                        team=f["team"],
                        period=f["period"],
                        clock_delta_ms=ms,
                        continuous=verified,
                    )
                )
        participants[key].clear()
        previous[key] = (f, ids)
    return intervals, flags
