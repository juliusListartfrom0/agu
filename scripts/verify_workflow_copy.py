"""Verify a private review snapshot and export a new local bundle without upgrading the source DB."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.workflow.export import export_review
from app.workflow.intervals import CandidateMinutes
from app.workflow.review import Snapshot
from app.workflow.store import Store, key, one
from app.workflow.transport import client_score


def copy_game(state: Path, media: Path, game: str, target: Path):
    """Copy only the requested game, including older ledgers without the optional tables."""
    key(game)
    db = state / "review.db"
    if db.is_symlink():
        raise ValueError("expected a local database file")
    target = target.resolve()
    if target.is_relative_to(state.resolve()) or target.is_relative_to(media.resolve()):
        raise ValueError("use a separate private workspace")
    target.mkdir(mode=0o700, parents=False, exist_ok=False)
    copy = Store(target, media)
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as src, copy.connect(True) as dst:
        src.execute("BEGIN")
        one(src, "SELECT revision FROM games WHERE game=?", game)
        tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = ("games", "sources", "windows", "decisions", "events", "mappings")
        if not tables.issuperset(required):
            raise ValueError("incomplete source ledger")
        for table in (*required, "rechecks", "checkpoints", "review_notes", "patches"):
            if table not in tables:
                continue
            condition = "game=?" if table != "patches" else "claim IN (SELECT claim FROM decisions WHERE game=?)"
            selected = src.execute(f"SELECT * FROM {table} WHERE {condition}", (game,))
            expected = dst.execute(f"SELECT * FROM {table} LIMIT 0").description
            if [r[0] for r in selected.description] != [r[0] for r in expected]:
                raise ValueError("unexpected ledger schema")
            placeholders = ",".join("?" for _ in expected)
            dst.executemany(f"INSERT INTO {table} VALUES ({placeholders})", selected)
        for (sha,) in dst.execute("SELECT sha FROM sources WHERE game=?", (game,)):
            if not re.fullmatch("[0-9a-f]{64}", sha):
                raise ValueError("invalid source digest")
            index = state / (sha + ".json")
            if index.is_symlink():
                raise ValueError("expected a local index file")
            shutil.copyfile(index, target / index.name)
    return copy


def _size(row):
    return len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode())


def verify(state: Path, media: Path, game: str, output: Path, final_score=None, reference=None, candidates=None):
    output = output.resolve()
    if output.exists() or output.is_relative_to(state.resolve()) or output.is_relative_to(media.resolve()):
        raise ValueError("choose a new private destination outside the ledger and media roots")
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        store = copy_game(state, media, game, Path(scratch) / "state")
        snap = Snapshot(store, game, final_score)
        current = store.report(game, final_score)
        if reference is not None and reference.get("identity_scope") == "revision":
            current = client_score(current)
        diffs = (
            None
            if reference is None
            else sorted(
                k
                for k in set(current) | set(reference)
                if k not in current or k not in reference or current[k] != reference[k]
            )
        )
        offset = cursor = None
        legacy = []
        compact = []
        for bucket in (legacy, compact):
            while True:
                if bucket is legacy:
                    page = store.page(game, offset or 0)
                    offset = page["next"]
                else:
                    page = snap.delta(store, "windows", cursor=cursor)
                    cursor = page["next"]
                bucket.append(_size(page))
                if page["next"] is None:
                    break
        with store.connect() as db:
            versions = one(db, "SELECT count(*) FROM events WHERE game=?", game)[0]
        bundle = export_review(store, snap, candidates)
        private = Path(bundle.pop("path")).parent
        result = dict(
            **bundle,
            summary_bytes=_size(snap.summary),
            history_rows=versions,
            legacy_windows_bytes=sum(legacy),
            legacy_max_bytes=max(legacy),
            compact_windows_bytes=sum(compact),
            compact_max_bytes=max(compact),
            reference_differences=diffs,
            blockers=snap.summary["blockers"],
            windows=current["windows"],
            reviewed=current["reviewed"],
            events=current["events"],
            observed_score=snap.summary["observed_score"],
            final_gap=current["final_gap"],
        )
        stage = Path(scratch) / "out"
        stage.mkdir(mode=0o700)
        private.rename(stage / "review")
        (stage / "comparison.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game")
    parser.add_argument("output", type=Path)
    parser.add_argument("--final-score", type=int, nargs=2, metavar=("HOME", "AWAY"))
    parser.add_argument("--reference", type=Path, help="Saved box_score JSON at the same revision and score")
    parser.add_argument(
        "--candidates", type=Path, help="CandidateMinutes JSON for a separate conditional time estimate"
    )
    args = parser.parse_args()
    cfg = Settings(_env_file=None)
    if not cfg.media_root or not cfg.workflow_root:
        parser.error("set BASKETBALL_MEDIA_ROOT and BASKETBALL_WORKFLOW_ROOT")
    result = verify(
        Path(cfg.workflow_root).resolve(),
        Path(cfg.media_root).resolve(),
        args.game,
        args.output,
        args.final_score,
        json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None,
        CandidateMinutes.model_validate_json(args.candidates.read_bytes()) if args.candidates else None,
    )
    print(json.dumps(result, ensure_ascii=False))
    if result["reference_differences"] or result["independent_recount_differences"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
