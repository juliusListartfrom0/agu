"""Versioned private audit exports, deliberately independent from publication."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import tempfile
from pathlib import Path
from uuid import uuid4

from .audit import SIDES
from .intervals import CandidateMinutes, estimate
from .review import Snapshot, read_intervals
from .store import key

LABELS = {
    "home": "主队",
    "away": "客队",
    "source": "原片摘要",
    "first": "起帧",
    "last": "末帧",
    "frame": "帧",
    "period": "节",
    "kind": "动作",
    "id": "事件",
    "clock_ms": "赛钟毫秒",
    "second": "片内秒",
    "value": "分值",
    "actor": "场上标记",
    "team": "队",
    "state": "状态",
    "reason": "依据",
    "events": "涉及事件",
    "ruling": "判罚",
    "points": "得分",
    "rebounds": "篮板",
    "assists": "助攻",
    "blocks": "盖帽",
    "steals": "抢断",
    "fouls": "犯规",
    "turnovers": "失误",
    "status": "状态",
    "task": "任务",
    "note": "复核意见",
    "actions": "动作数",
    "issue": "待核类型",
    "attack": "推定进攻",
    "boundary": "边界",
    "player": "本地球员代号",
    "assigned": "已绑定得分",
    "unassigned": "只计球队得分",
    "anonymous": "未绑定轨迹得分",
    "outcome": "结果",
    "ordinal": "原片序号",
    "recorded_start": "元数据起点",
    "recorded_end": "推算终点",
    "elapsed_gap_seconds": "片间秒差",
    "duration_seconds": "时长秒",
    "change": "区间差额",
    "remaining": "累计差额",
    "score": "牌面",
    "check": "核查方向",
    "known_makes": "区间已记命中",
    "start": "起帧",
    "stop": "止帧不含",
    "samples": "登记帧数",
    "window_start": "主窗口起帧",
    "scope": "覆盖类型",
    "evidence": "证据",
    "previous": "上次版本",
    "fields": "变化字段",
    "origin": "来源",
    "frames": "总帧",
    "version": "版本",
    "fg_attempted": "出手",
    "fg_made": "命中",
    "ft_attempted": "罚球出手",
    "ft_made": "罚球中",
    "unknown_range_attempted": "距离未知",
}


def _text(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return "" if value is None else str(value)


def _cell(value):
    text = _text(value)
    # Open safely in spreadsheets without evaluating ledger text as formulas.
    if isinstance(value, str) and text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def write_table(file: Path, rows, columns=None):
    keys = columns or list(dict.fromkeys(k for row in rows for k in row))
    with file.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([LABELS.get(k, k) for k in keys])
        for row in rows:
            writer.writerow([_cell(row.get(k)) for k in keys])


def table(rows, keys):
    if not rows:
        return "<p>没有对应记录</p>"
    head = "".join(f"<th>{html.escape(LABELS.get(k, k))}</th>" for k in keys)
    lines = []
    for row in rows:
        lines.append("<tr>" + "".join(f"<td>{html.escape(_text(row.get(k)))}</td>" for k in keys) + "</tr>")
    return (
        '<div class="scroll"><table><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + "".join(lines)
        + "</tbody></table></div>"
    )


def _periods(snapshot):
    totals = {}
    report = snapshot.report
    for period_key, counts in report["periods"].items():
        p, t = period_key.split("/")
        totals[(int(p), t)] = dict(period=int(p), team=t, **counts, assigned=0, anonymous=0, unassigned=0)
    duplicates = {event for event, issue in report["issues"] if issue == "duplicate_anchor"}
    for f in snapshot.facts:
        if f["id"] in duplicates:
            continue
        if f["state"] != "observed" or f["outcome"] != "made" or not f["team"] or not f["value"]:
            continue
        k = (
            "unassigned"
            if not f["actor"]
            else "assigned"
            if f["team"] + "/" + f["actor"] in report["bindings"]
            else "anonymous"
        )
        totals[f["period"], f["team"]][k] += f["value"]
    return [totals[k] for k in sorted(totals, key=lambda k: (k[0], SIDES.index(k[1])))]


def _public_task(item):
    if "window" not in item:
        return item
    return {**item, "window": _without_claim(item["window"])}


def _without_claim(row):
    return {k: v for k, v in row.items() if k != "reopen_completed_claim"}


def revision_index(store, snapshot):
    """Compare event bodies through the frozen revision, retaining identical legacy resubmissions."""
    history = []
    prior = {}
    with store.connect() as db:
        for row in db.execute(
            """SELECT version,id,sha,start,body FROM events WHERE game=? AND version<=? ORDER BY version,id""",
            (snapshot.game, snapshot.revision),
        ):
            fact = json.loads(row["body"])
            version, old = prior.get(row["id"], (None, {}))
            fields = sorted(k for k in old.keys() | fact.keys() if old.get(k) != fact.get(k)) if version else None
            history.append(
                dict(
                    id=row["id"],
                    source=row["sha"],
                    window_start=row["start"],
                    frame=fact["frame"],
                    version=row["version"],
                    previous=version,
                    fields=fields,
                    state=fact["state"],
                )
            )
            prior[row["id"]] = row["version"], fact
    return history


def _tables(snapshot):
    r = snapshot.report
    actors = [dict(actor=k, **v) for k, v in r["actors"].items()]
    reviewed = {(row["source"], row["start"]): row for row in r["reviews"]}
    windows = []
    for w in snapshot.windows:
        record = reviewed[w["source"], w["start"]]
        windows.append(dict(**_without_claim(w), origin=record.get("origin"), evidence=record.get("evidence")))
    # Aliases can be reconciled without printing any private account IDs.
    slots = {p: f"P{n:03d}" for n, p in enumerate(sorted(r["players"]), 1)}
    players = [
        dict(player=slots[k], actor=[a for a, p in r["bindings"].items() if p == k], **v)
        for k, v in r["players"].items()
    ]
    return {
        "teams": [dict(team=k, **v) for k, v in r["teams"].items()],
        "periods": _periods(snapshot),
        "actors": actors,
        "players": players,
        "unassigned": [dict(team=k, **v) for k, v in r["unassigned"].items()],
        "sources": [{**row, "excluded": bool(row["excluded"])} for row in r["sources"]],
        "timeline": snapshot.timeline,
        "windows": windows,
        "reads": list(read_intervals(r["reviews"])),
        "facts": snapshot.facts,
        "issues": snapshot.issues,
        "scores": r["scoreboard"],
        "gaps": snapshot.gaps,
        "tasks": [_public_task(t) for t in snapshot.tasks],
        "rotations": snapshot.rotations,
        **snapshot.analysis,
    }


def _score(values):
    return "–".join(str(n) for n in values) if values is not None else "未提供"


def render(snapshot, tables, minutes, files):
    s = snapshot.summary
    result = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AGU 本地比赛复核</title><style>
body{background:#f4f8ff;color:#0f213a;margin:0;font:15px/1.6 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:1rem}
header,section{background:white;border:1px solid #dce5f1;border-radius:16px;padding:1rem;margin:0 0 1rem}
header{background:#102956;color:white}h1{font-size:1.5rem}h2{font-size:1.12rem}a{color:#1652f0}p,h1,h2{margin:0 0 .6rem}
.scroll{overflow:auto;max-height:58vh}table{border-collapse:separate;border-spacing:0;width:100%}
td,th{text-align:left;border-bottom:1px solid #dce5f1;padding:.5rem;max-width:25rem;min-width:3rem;overflow-wrap:anywhere}
th{top:0;position:sticky;background:#e9f1ff}td:last-child{min-width:8rem}summary{cursor:pointer}strong{font-size:1.6rem}
nav{display:flex;flex-wrap:wrap;gap:1rem}aside{background:#fff5de;color:#6b4108;padding:.6rem}</style><main>"""
    ]
    result.append(
        f"<header>AGU　/　本地复核　/　版本 {s['revision']}<h1>{html.escape(s['game'])}</h1>"
        f"<strong>{_score(s['observed_score'])}</strong>　已记得分　　对照比分 {_score(s['final_score'])}　　差额 {_score(s['final_gap'])}"
        f"<p>提交 {s['submitted']}/{s['windows']} 窗口，满足连续读帧声明 {s['reviewed']} 个。"
        f"登记 {s['samples']:,}/{s['frames']:,} 帧。此报告不能用于自主模型验收。</p></header>"
    )
    result.append(
        "<section><h2>复算与证据范围</h2><aside>缺失字段留空。重复版本仅取最新判断，待核与已撤动作不计。"
        "导出、解码和抽样无法证明已经连续看完。命中与牌面一致也不能证明球员身份或正式判罚。</aside>"
    )
    result.append(
        f"<p>独立复算差异 {len(snapshot.disagreements)} 项，读牌 {s['board_reads']} 次，分差变化 {len(snapshot.gaps)} 处。"
        f"待核现场 {s['pending_scenes']} 处，未绑定轨迹 {s['unbound_actors']} 组，动作关系疑点 {s['relationship_flags']} 项。</p>"
    )
    result.append(
        table(
            tables["teams"],
            "team points fg_made fg_attempted ft_made ft_attempted rebounds assists steals blocks turnovers fouls".split(),
        )
        + "</section>"
    )
    result.append(
        "<section><h2>按节核对</h2>"
        + table(tables["periods"], "period team points assigned anonymous unassigned".split())
        + "</section>"
    )
    result.append("<section><h2>比分差额</h2><p>按主队、客队排列，跨片差额有待取证。拍摄时间受设备时钟和剪辑影响。</p>")
    result.append(table(tables["gaps"], "score change remaining known_makes check".split()))
    result.append(
        table(tables["timeline"], "ordinal period recorded_start recorded_end elapsed_gap_seconds".split())
        + "</section>"
    )
    result.append("<section><h2>按场上轨迹统计</h2>")
    result.append(table(tables["actors"], "actor points rebounds assists steals blocks turnovers fouls".split()))
    result.append(
        "<h2>已绑定身份合并</h2>"
        + table(tables["players"], "player actor points rebounds assists steals blocks".split())
        + "</section>"
    )
    result.append(f"<section><h2>换人与时间</h2><p>账本记录 {s['verified_intervals']} 段有连续阵容声明的赛钟区间。</p>")
    if minutes:
        result.append(
            f"<aside>候选阵容假定段内无漏换，分配 {minutes['allocated_ms'] / 1000:g} 秒，仍有 {minutes['unallocated_ms'] / 1000:g} 秒未分配。个人时间仅供估算。</aside>"
        )
    result.append("</section><section><h2>逐条待核</h2>")
    result.append(
        table([f for f in snapshot.facts if f["state"] == "pending"], "period id second actor kind reason".split())
    )
    result.append(
        "<details><summary>逐回合动作索引（按事件推定）</summary>"
        + table(tables["sequences"], "period first last attack points events boundary".split())
        + "</details></section>"
    )
    result.append(
        "<section><h2>本地文件</h2><p>按来源摘要和主窗口起帧串联 windows、reads 与 facts。区间止帧不含。"
        "declared 为已登记，unread 为未登记，sparse 只有样本数。revisions 列出事件修订，首次没有前版，变化字段为空数组表示原内容重复提交。"
        "球员代号只在本次导出内使用。资料含私有证据，请留在授权范围内。</p><nav>"
        + "".join(f'<a href="{name}">{name}</a>' for name in files)
        + "</nav></section></main></html>"
    )
    return "".join(result)


def export_review(store, snapshot: Snapshot, candidates: CandidateMinutes | None = None):
    tables = _tables(snapshot)
    tables["revisions"] = revision_index(store, snapshot)
    minutes = estimate(snapshot, candidates) if candidates is not None else None
    summary = {**snapshot.summary}
    if summary["last_submission"]:
        summary["last_submission"] = _without_claim(summary["last_submission"])
    if summary["next_task"]:
        summary["next_task"] = _public_task(summary["next_task"])
    private = store.root / "exports" / key(snapshot.game)
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = private / f"r{snapshot.revision}-{uuid4().hex[:10]}"
    with tempfile.TemporaryDirectory(dir=private) as tmp:
        stage = Path(tmp) / "audit"
        stage.mkdir(mode=0o700)
        if minutes:
            tables["candidate_intervals"] = minutes["intervals"]
            tables["clock_gaps"] = minutes["gaps"]
        data = dict(
            summary=summary,
            observed_lineup_ms=snapshot.report["observed_lineup_ms"],
            candidate_minutes=minutes,
            **tables,
        )
        (stage / "audit.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        for name, rows in tables.items():
            if rows:
                write_table(stage / (name + ".csv"), rows)
        files = sorted(p.name for p in stage.iterdir()) + ["SHA256SUMS"]
        (stage / "index.html").write_text(render(snapshot, tables, minutes, files), encoding="utf-8")
        manifest = "".join(
            hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n" for p in sorted(stage.iterdir())
        )
        (stage / "SHA256SUMS").write_text(manifest, encoding="utf-8")
        stage.rename(target)
    return dict(
        revision=snapshot.revision,
        path=str(target / "index.html"),
        files=len(files) + 1,
        manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
        independent_recount_differences=snapshot.disagreements,
        independent_acceptance_passed=False,
    )
