"""Replay a prior event CSV for regression only. Never issue video coverage receipts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .facts import Fact, Review
from .media import Index, fingerprint
from .store import Store

ACTIONS = {"两分球": ("shot", 2), "三分球": ("shot", 3), "投篮距离未定": ("shot", None), "罚球": ("free_throw", 1)}
OTHER = {
    "防守篮板": "rebound",
    "进攻篮板": "rebound",
    "篮板": "rebound",
    "助攻": "assist",
    "封盖": "block",
    "失误": "turnover",
    "犯规": "foul",
    "抢断": "steal",
}


def convert(row, frame, team):
    label = row["动作结果"].removesuffix("待核")
    scope = row["口径"]
    if scope not in ("观察", "待核", "按场上标识计入", "球队计入，未归人"):
        raise ValueError("unknown counting scope")
    state = "pending" if scope == "待核" else "observed"
    actor = None
    if scope == "按场上标识计入":
        actor = "a" + row["球衣或特征"].encode().hex()
    kw = {}
    prefix = label.removesuffix("命中").removesuffix("未中")
    if scope == "观察":
        kind = "note"
    elif prefix in ACTIONS:
        kind, value = ACTIONS[prefix]
        kw = {
            "value": value,
            "outcome": "made" if label.endswith("命中") else "missed" if label.endswith("未中") else None,
        }
    else:
        kind = OTHER[label]
        if kind == "rebound":
            kw["rebound"] = {"防守篮板": "defensive", "进攻篮板": "offensive"}.get(label)
    return Fact(
        id=row["序号"],
        kind=kind,
        frame=frame,
        team=team,
        actor=actor,
        state=state,
        reason=row["动作结果"] + " " + row["录像依据与限制"],
        **kw,
    )


def reconcile(report, board: Path):
    """Cross-check each scoreboard increase against distinct recorded makes."""
    made = {f["id"]: f for f in report["facts"] if f["state"] == "observed" and f["outcome"] == "made"}
    checkpoints = []
    last = [0, 0]
    with board.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            score = list(map(int, row["星鸡累计"].split("–")))
            if len(score) != 2 or any(s < 0 for s in score):
                raise ValueError("invalid scoreboard")
            ids = row["进球编号"].split()
            located = [0, 0]
            for event in ids:
                if event not in made:
                    raise ValueError("duplicate or unknown made event")
                f = made.pop(event)
                located[("home", "away").index(f["team"])] += f["value"]
            diff = [s - prev - points for s, prev, points in zip(score, last, located)]
            if diff != [int(row["星差"]), int(row["鸡差"])]:
                raise ValueError("checkpoint disagrees with ledger")
            checkpoints.append(dict(label=row["读牌时刻"], score=score, events=ids, difference=diff))
            last = score
    if made or last != report["final_score"]:
        raise ValueError("unreconciled events or final score")
    return checkpoints


def replay(root: Path, media: Path, table: Path, manifest: dict, cache: Path | None = None, board: Path | None = None):
    store = Store(root, media)
    game = manifest["game"]
    teams = dict(zip(manifest["teams"], ("home", "away"), strict=True))
    if len(teams) != 2 or store.create(game, "csv-replay-v1")["revision"]:
        raise ValueError("two teams and a fresh game required")
    indexes = {}
    for ordinal, item in enumerate(manifest["sources"], 1):
        p = store.resolve(item["file"])
        index = None
        if cache:
            index = next(i for i in map(Index.load, cache.glob("*.json")) if i.signature == fingerprint(p))
            with p.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != index.sha:
                    raise ValueError("source hash mismatch")
        result = store.register(game, p, item["period"], ordinal, excluded=item.get("exclude", ""), verified=index)
        if not result["excluded"]:
            if p.name in indexes:
                raise ValueError("ambiguous source basename")
            indexes[p.name] = Index.load(root / (result["source"] + ".json"))
    grouped = defaultdict(list)
    scopes = Counter()
    with table.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            idx = indexes[row["原片"]]
            frame = idx.frame_at(float(row["片内秒"]))
            fact = convert(row, frame, teams[row["队别"]])
            grouped[idx.sha].append(fact)
            scopes[row["口径"]] += 1
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    while w := store.claim(game):
        facts = [f for f in grouped[w["source"]] if w["start"] <= f.frame < w["stop"]]
        store.commit(
            w["claim"],
            Review(reviewer="csv", origin="historical", disposition="uncertain", evidence=digest, facts=facts),
        )
    r = store.report(game, manifest.get("score"), detail=True)
    if r["events"] != sum(scopes.values()):
        raise ValueError("replay lost events")
    r.update(historical_only=True, source_counts=scopes, table_sha256=digest)
    if board:
        r["checkpoints"] = reconcile(r, board)
    with (root / "replay.json").open("x") as out:
        json.dump(r, out, ensure_ascii=False, indent=2)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "media", "table", "manifest"):
        p.add_argument(key, type=Path)
    p.add_argument("--cache", type=Path, help="trusted local index directory")
    p.add_argument("--board", type=Path, help="optional scoreboard checkpoint CSV")
    a = p.parse_args()
    result = replay(a.root, a.media, a.table, json.loads(a.manifest.read_text()), a.cache, a.board)
    print({key: result[key] for key in ("events", "reviewed", "teams", "final_gap")})
