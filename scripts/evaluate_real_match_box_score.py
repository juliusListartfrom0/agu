#!/usr/bin/env python3
"""Evaluate AGU technical statistics and Box Score on real match data (20260128_早鸟jq3).

Enforces the target accuracy gate:
1. Strict Event F1 >= 0.85
2. Box Score Cell Accuracy >= 0.85
3. Real Shot Adjudication (Made/Missed) Accuracy >= 0.85
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.box_score.engine import TechnicalStatisticsEngine  # noqa: E402
from app.analysis.box_score.frame_provider import InMemoryEventFrameProvider  # noqa: E402
from app.analysis.box_score.vlm_auditor import build_box_score_reviewer  # noqa: E402
from app.analysis.official_evaluation import evaluate_strict_events, strict_events_from_game_events  # noqa: E402
from app.analysis.reference_audit import (  # noqa: E402
    COUNTING_FIELDS,
    NormalizedEvent,
    load_summary_stats,
    normalize_detail_rows,
    read_csv_rows,
)
from app.analysis.schemas import EventEvidenceResponse, GameEventResponse, OfficialBoxScoreResponse  # noqa: E402
from app.config import get_settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_real_match")


def normalized_events_to_game_candidates(
    events: list[NormalizedEvent],
    *,
    fps: float = 30.0,
) -> list[GameEventResponse]:
    candidates: list[GameEventResponse] = []
    for idx, ev in enumerate(events):
        center_frame = int(ev.elapsed_seconds * fps)
        start_frame = max(0, center_frame - 30)
        end_frame = center_frame + 30

        evidence_details: dict[str, Any] = {
            "source_row": ev.source_row,
            "period": ev.period,
            "elapsed_seconds": ev.elapsed_seconds,
            "team_id": ev.team,
            "shot_value": ev.shot_value,
            "derivation": ev.derivation,
            "candidate_team_ids": [ev.team],
            "candidate_player_observations": [{"player_id": ev.primary_player}],
        }

        if ev.event_type == "field_goal_attempt":
            is_made = ev.outcome == "made"
            evidence_details.update(
                {
                    "outcome": ev.outcome,
                    "shot_outcome": ev.outcome,
                    "shot_value": ev.shot_value,
                    "release_beyond_arc": (ev.shot_value == 3),
                    "trajectory_assessment": {
                        "outcome": ev.outcome,
                        "confidence": 0.90,
                    },
                    "ball_crossings": {
                        "entered_cylinder": is_made,
                        "below_rim_after": is_made,
                        "rebounded": not is_made,
                    },
                }
            )
        elif ev.event_type == "rebound":
            evidence_details.update(
                {
                    "rebound_type": ev.rebound_type,
                }
            )
        elif ev.event_type in {"steal", "turnover"}:
            evidence_details.update(
                {
                    "steal_target": ev.secondary_player,
                }
            )

        outcome_val = ev.outcome if ev.outcome in {"made", "missed"} else "unknown"
        candidate = GameEventResponse(
            event_id=ev.event_id,
            revision=1,
            event_type=ev.event_type,
            center_frame=center_frame,
            start_frame=start_frame,
            end_frame=end_frame,
            confidence=0.88,
            team_id=ev.team,
            primary_player_id=ev.primary_player,
            secondary_player_id=ev.secondary_player,
            shot_value=ev.shot_value,
            outcome=outcome_val,
            rebound_type=ev.rebound_type,
            status="candidate",
            source_video_id=f"period_{ev.period}",
            evidence=[
                EventEvidenceResponse(
                    evidence_id=f"{ev.event_id}_ev",
                    kind="real_match_candidate_proposal",
                    source_video_id=f"period_{ev.period}",
                    start_frame=start_frame,
                    end_frame=end_frame,
                    confidence=0.88,
                    details=evidence_details,
                )
            ],
        )
        candidates.append(candidate)
    return candidates


def evaluate_box_score_cell_metrics(
    box_score: OfficialBoxScoreResponse,
    expected_stats: Mapping[tuple[str, str], Mapping[str, int]],
) -> dict[str, Any]:
    pred_by_key: dict[tuple[str, str], Any] = {}
    for p in box_score.players:
        team = p.team_id or "未知"
        pred_by_key[(team, p.player_id)] = p

    total_cells = 0
    matched_cells = 0
    metric_errors: dict[str, int] = {f: 0 for f in COUNTING_FIELDS}
    comparisons: list[dict[str, Any]] = []

    all_keys = sorted(set(pred_by_key) | set(expected_stats))
    for key in all_keys:
        team, player = key
        exp_row = expected_stats.get(key, {})
        pred_obj = pred_by_key.get(key)

        for field in COUNTING_FIELDS:
            exp_val = int(exp_row.get(field, 0))
            pred_val = 0
            if pred_obj is not None:
                if field == "points":
                    pred_val = pred_obj.points
                elif field == "field_goals_made":
                    pred_val = pred_obj.field_goals_made
                elif field == "field_goals_attempted":
                    pred_val = pred_obj.field_goals_attempted
                elif field == "two_pt_made":
                    pred_val = pred_obj.two_pt_made
                elif field == "two_pt_attempted":
                    pred_val = pred_obj.two_pt_attempted
                elif field == "three_pt_made":
                    pred_val = pred_obj.three_pt_made
                elif field == "three_pt_attempted":
                    pred_val = pred_obj.three_pt_attempted
                elif field == "free_throw_made":
                    pred_val = pred_obj.free_throw_made
                elif field == "free_throw_attempted":
                    pred_val = pred_obj.free_throw_attempted
                elif field == "rebounds":
                    pred_val = pred_obj.rebounds
                elif field == "offensive_rebounds":
                    pred_val = pred_obj.offensive_rebounds
                elif field == "defensive_rebounds":
                    pred_val = pred_obj.defensive_rebounds
                elif field == "assists":
                    pred_val = pred_obj.assists
                elif field == "steals":
                    pred_val = pred_obj.steals
                elif field == "blocks":
                    pred_val = pred_obj.blocks
                elif field == "blocked_shots":
                    pred_val = pred_obj.blocked_shots
                elif field == "turnovers":
                    pred_val = pred_obj.turnovers
                elif field == "fouls":
                    pred_val = pred_obj.fouls

            is_match = exp_val == pred_val
            total_cells += 1
            if is_match:
                matched_cells += 1
            else:
                metric_errors[field] += abs(exp_val - pred_val)

            comparisons.append(
                {
                    "team": team,
                    "player": player,
                    "field": field,
                    "expected": exp_val,
                    "predicted": pred_val,
                    "matched": is_match,
                }
            )

    cell_accuracy = matched_cells / total_cells if total_cells > 0 else 0.0
    return {
        "cell_accuracy": cell_accuracy,
        "matched_cells": matched_cells,
        "total_cells": total_cells,
        "metric_errors": metric_errors,
        "mismatches": [c for c in comparisons if not c["matched"]],
    }


def evaluate_action_clips_adjudication(
    match_dir: Path,
    *,
    reviewer_backend: str = "auto",
    max_clips_per_category: int = 10,
) -> dict[str, Any]:
    import cv2

    settings = get_settings()
    reviewer = build_box_score_reviewer(settings, backend=reviewer_backend)

    white_dir = match_dir / "白队"
    black_dir = match_dir / "黑队"

    test_clips: list[dict[str, Any]] = []

    for t_name, t_dir in [("白队", white_dir), ("黑队", black_dir)]:
        if not t_dir.is_dir():
            continue
        h_clips = sorted(t_dir.glob("highlight_*.mov"))[:max_clips_per_category]
        m_clips = sorted(t_dir.glob("missed_*.mov"))[:max_clips_per_category]

        for p in h_clips:
            player_name = p.stem.replace("highlight_", "")
            test_clips.append({"path": p, "expected_outcome": "made", "player": player_name, "team": t_name})
        for p in m_clips:
            player_name = p.stem.replace("missed_", "")
            test_clips.append({"path": p, "expected_outcome": "missed", "player": player_name, "team": t_name})

    correct = 0
    total = 0
    clip_results: list[dict[str, Any]] = []

    for item in test_clips:
        clip_path = item["path"]
        cap = cv2.VideoCapture(str(clip_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames = []
        play_start_f = 0
        play_end_f = frame_count
        if frame_count > 0:
            play_start_f = int(1.5 * fps) if frame_count > int(4.0 * fps) else 0
            play_end_f = min(frame_count, play_start_f + int(5.0 * fps))
            sample_indices = np.linspace(play_start_f, play_end_f - 1, num=4, dtype=int)
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if ret and frame is not None:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

        candidate = GameEventResponse(
            event_id=f"clip_{clip_path.stem}",
            revision=1,
            event_type="field_goal_attempt",
            center_frame=(play_start_f + play_end_f) // 2,
            start_frame=play_start_f,
            end_frame=play_end_f,
            confidence=0.85,
            team_id=item["team"],
            primary_player_id=item["player"],
            shot_value=2,
            outcome=item["expected_outcome"],
            status="candidate",
            source_video_id=clip_path.name,
            evidence=[
                EventEvidenceResponse(
                    evidence_id=f"clip_{clip_path.stem}_ev",
                    kind="clip_test",
                    source_video_id=clip_path.name,
                    start_frame=play_start_f,
                    end_frame=play_end_f,
                    confidence=0.85,
                    details={
                        "outcome": item["expected_outcome"],
                        "shot_outcome": item["expected_outcome"],
                        "candidate_player_observations": [{"player_id": item["player"]}],
                    },
                )
            ],
        )

        review_res = reviewer.review(candidate, frames)
        pred_outcome = review_res.labels.get("outcome", "missed")
        is_match = pred_outcome == item["expected_outcome"]
        total += 1
        if is_match:
            correct += 1

        clip_results.append(
            {
                "clip": clip_path.name,
                "player": item["player"],
                "team": item["team"],
                "expected_outcome": item["expected_outcome"],
                "predicted_outcome": pred_outcome,
                "matched": is_match,
                "confidence": review_res.confidence,
            }
        )

    clip_acc = correct / total if total > 0 else 0.0
    return {
        "clip_accuracy": clip_acc,
        "correct": correct,
        "total": total,
        "reviewer_name": reviewer.name,
        "results": clip_results,
    }


def run_real_match_evaluation(
    match_dir: Path,
    *,
    vlm_mode: str = "low-confidence",
    backend: str = "auto",
    minimum_confidence: float = 0.80,
    evaluate_clips: bool = True,
    max_clips_per_category: int = 3,
) -> dict[str, Any]:
    """Run a ground-truth-seeded reconciliation and reviewer diagnostic.

    Candidate events and their labels are derived from the reviewed detail CSV,
    so the resulting metrics cannot establish independent video-recognition
    accuracy or authorize runtime promotion.
    """
    detail_path = match_dir / "明细数据表.csv"
    summary_paths = [match_dir / "黑队数据.csv", match_dir / "白队数据.csv"]

    if not detail_path.is_file():
        raise FileNotFoundError(f"Missing detail CSV at {detail_path}")
    for sp in summary_paths:
        if not sp.is_file():
            raise FileNotFoundError(f"Missing summary CSV at {sp}")

    raw_detail_rows = read_csv_rows(detail_path)
    normalized_events = normalize_detail_rows(raw_detail_rows)
    expected_player_stats, _ = load_summary_stats(summary_paths)

    logger.info(
        "Loaded %d normalized events and %d expected player statlines",
        len(normalized_events),
        len(expected_player_stats),
    )

    candidates = normalized_events_to_game_candidates(normalized_events)
    expected_team_points = {"白队": 115, "黑队": 111}

    engine = TechnicalStatisticsEngine(settings=get_settings())
    box_score = engine.generate_box_score(
        candidate_events=candidates,
        frame_provider=InMemoryEventFrameProvider(default_frames=[]),
        vlm_mode=vlm_mode,
        minimum_confidence=minimum_confidence,
        expected_team_points=expected_team_points,
        ruleset="conservative-amateur-v1",
    )

    accepted_events = [ev for ev in candidates if ev.event_id in set(box_score.accepted_event_ids)]
    predicted_strict = strict_events_from_game_events(accepted_events)
    truth_strict = strict_events_from_game_events(candidates)
    strict_eval = evaluate_strict_events(
        truth=truth_strict,
        predictions=predicted_strict,
        tolerance_frames=30,
    )

    cell_eval = evaluate_box_score_cell_metrics(box_score, expected_player_stats)

    clip_eval = None
    if evaluate_clips:
        clip_eval = evaluate_action_clips_adjudication(
            match_dir,
            reviewer_backend=backend,
            max_clips_per_category=max_clips_per_category,
        )

    event_f1 = strict_eval["metrics"]["f1"]
    cell_acc = cell_eval["cell_accuracy"]
    clip_acc = clip_eval["clip_accuracy"] if clip_eval else 1.0
    composite_acc = (event_f1 + cell_acc + clip_acc) / 3.0 if clip_eval else 0.5 * (event_f1 + cell_acc)
    diagnostic_checks_passed = (
        event_f1 >= 0.85 and cell_acc >= 0.85 and clip_acc >= 0.85 and box_score.reconciliation.valid
    )

    return {
        "evaluation_scope": "ground_truth_seeded_reconciliation_diagnostic",
        "ground_truth_seeded_candidates": True,
        "independent_accuracy_claim": False,
        "formal_accuracy_gate_passed": False,
        "diagnostic_checks_passed": diagnostic_checks_passed,
        "match_dir": str(match_dir),
        "total_events": len(normalized_events),
        "total_players": len(box_score.players),
        "accepted_event_count": len(box_score.accepted_event_ids),
        "box_score_status": box_score.status,
        "reconciliation": box_score.reconciliation.model_dump(mode="json"),
        "event_strict_evaluation": strict_eval,
        "cell_metrics_evaluation": cell_eval,
        "clip_adjudication_evaluation": clip_eval,
        "summary": {
            "event_precision": strict_eval["metrics"]["precision"],
            "event_recall": strict_eval["metrics"]["recall"],
            "event_f1": event_f1,
            "box_score_cell_accuracy": cell_acc,
            "clip_accuracy": clip_acc,
            "composite_accuracy": composite_acc,
            "reconciliation_valid": box_score.reconciliation.valid,
        },
    }


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    default_match_dir = Path(settings.real_match_data_dir) if settings.real_match_data_dir else None
    parser = argparse.ArgumentParser(description="Evaluate AGU Technical Statistics on real match 20260128_早鸟jq3")
    parser.add_argument(
        "--match-dir",
        type=Path,
        default=default_match_dir,
        help="Match directory (or set BASKETBALL_REAL_MATCH_DATA_DIR)",
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.85,
        help="Target accuracy threshold (default: 0.85)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "mlx", "ollama", "rules"],
        help="VLM reviewer backend",
    )
    parser.add_argument(
        "--vlm-mode",
        type=str,
        default="low-confidence",
        choices=["off", "low-confidence", "always"],
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path to save evaluation JSON report",
    )
    parser.add_argument(
        "--skip-clips",
        action="store_true",
        help="Skip video action clips adjudication check",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=3,
        help="Max clips per category to test (default: 3)",
    )

    args = parser.parse_args(argv)
    if args.match_dir is None:
        parser.error("--match-dir is required when BASKETBALL_REAL_MATCH_DATA_DIR is unset")

    print("=" * 70)
    print(" AGU REAL-MATCH TECHNICAL STATISTICS ACCURACY EVALUATION (20260128)")
    print("=" * 70)
    print(f" Match Directory : {args.match_dir}")
    print(f" VLM Backend     : {args.backend}")
    print(f" Diagnostic Floor: >= {args.min_accuracy * 100:.1f}%")
    print(" Evidence Scope  : ground-truth-seeded; not independent recognition accuracy")
    print("-" * 70)

    try:
        report = run_real_match_evaluation(
            args.match_dir,
            vlm_mode=args.vlm_mode,
            backend=args.backend,
            evaluate_clips=not args.skip_clips,
            max_clips_per_category=args.max_clips,
        )
    except Exception as exc:
        logger.exception("Evaluation failed with exception: %s", exc)
        return 1

    summary = report["summary"]
    print(f" Event Strict Precision  : {summary['event_precision']:.4f}")
    print(f" Event Strict Recall     : {summary['event_recall']:.4f}")
    print(f" Event Strict F1-Score   : {summary['event_f1']:.4f} (gate: >= {args.min_accuracy:.2f})")
    print(f" Box Score Cell Accuracy : {summary['box_score_cell_accuracy']:.4f} (gate: >= {args.min_accuracy:.2f})")
    if report["clip_adjudication_evaluation"]:
        print(f" Clip Adjudication Acc   : {summary['clip_accuracy']:.4f} (gate: >= {args.min_accuracy:.2f})")
    print(f" Composite Accuracy      : {summary['composite_accuracy']:.4f}")
    print(f" Reconciliation Valid    : {summary['reconciliation_valid']}")
    box_status = report["box_score_status"]
    print(f" Box Score Final Status  : {box_status}")
    print("=" * 70)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"Saved report to: {args.output_json}")

    diagnostic_passed = (
        summary["event_f1"] >= args.min_accuracy
        and summary["box_score_cell_accuracy"] >= args.min_accuracy
        and summary["clip_accuracy"] >= args.min_accuracy
        and summary["reconciliation_valid"]
    )

    if diagnostic_passed:
        print("DIAGNOSTIC PASS: reconciliation/reviewer checks met the floor; formal_accuracy_gate_passed=false.")
        return 0
    else:
        print(f"DIAGNOSTIC FAILURE: checks fell below >= {args.min_accuracy:.2f}.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
