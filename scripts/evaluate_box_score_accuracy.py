"""Exercise basketball technical-statistics contracts on a synthetic benchmark.

The benchmark uses constructed candidate evidence and is not independent
real-video recognition evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

from app.analysis.box_score.benchmark_dataset import ExpectedPlayerBoxScore, build_benchmark_dataset
from app.analysis.box_score.engine import TechnicalStatisticsEngine
from app.analysis.official_evaluation import evaluate_strict_events, strict_events_from_game_events
from app.analysis.schemas import OfficialBoxScoreResponse
from app.config import get_settings


def evaluate_box_score_metrics(
    box_score: OfficialBoxScoreResponse,
    expected_players: Mapping[str, ExpectedPlayerBoxScore],
) -> dict[str, Any]:
    """Compute per-metric and overall box score statistics accuracy."""
    pred_by_player = {p.player_id: p for p in box_score.players}

    metric_names = [
        "points",
        "field_goals_made",
        "field_goals_attempted",
        "two_pt_made",
        "two_pt_attempted",
        "three_pt_made",
        "three_pt_attempted",
        "offensive_rebounds",
        "defensive_rebounds",
        "rebounds",
        "assists",
        "blocks",
        "steals",
        "turnovers",
    ]

    total_cells = len(expected_players) * len(metric_names)
    matched_cells = 0
    metric_errors: dict[str, int] = {m: 0 for m in metric_names}
    player_reports: dict[str, dict[str, Any]] = {}

    for player_id, expected in expected_players.items():
        predicted = pred_by_player.get(player_id)
        player_report: dict[str, Any] = {
            "player_id": player_id,
            "team_id": expected.team_id,
            "metrics": {},
        }
        for metric in metric_names:
            exp_val = getattr(expected, metric)
            pred_val = getattr(predicted, metric, 0) if predicted else 0
            is_match = exp_val == pred_val
            if is_match:
                matched_cells += 1
            else:
                metric_errors[metric] += abs(exp_val - pred_val)
            player_report["metrics"][metric] = {
                "expected": exp_val,
                "predicted": pred_val,
                "matched": is_match,
            }
        player_reports[player_id] = player_report

    cell_accuracy = matched_cells / total_cells if total_cells > 0 else 0.0

    return {
        "cell_accuracy": cell_accuracy,
        "matched_cells": matched_cells,
        "total_cells": total_cells,
        "metric_errors": metric_errors,
        "player_reports": player_reports,
    }


def run_benchmark_evaluation(
    *,
    force_rule_fallback: bool = False,
    vlm_mode: str = "low-confidence",
    minimum_confidence: float = 0.75,
) -> dict[str, Any]:
    """Run full technical statistics benchmark evaluation."""
    dataset = build_benchmark_dataset()
    candidates = dataset["candidate_events"]
    truth_strict = dataset["ground_truth_events"]
    expected_players = dataset["expected_players"]
    expected_team_points = dataset["expected_team_points"]
    frame_provider = dataset["frame_provider"]

    engine = TechnicalStatisticsEngine(settings=get_settings())
    box_score = engine.generate_box_score(
        candidate_events=candidates,
        frame_provider=frame_provider,
        vlm_mode=vlm_mode,
        force_rule_fallback=force_rule_fallback,
        minimum_confidence=minimum_confidence,
        source_video_id=dataset["source_video_id"],
        expected_team_points=expected_team_points,
    )

    # 1. Strict event evaluation
    accepted_events = [ev for ev in candidates if ev.event_id in set(box_score.accepted_event_ids)]
    predicted_strict = strict_events_from_game_events(accepted_events)
    strict_eval = evaluate_strict_events(
        truth=truth_strict,
        predictions=predicted_strict,
        tolerance_frames=30,
    )

    # 2. Box score cell metrics evaluation
    box_score_eval = evaluate_box_score_metrics(box_score, expected_players)

    # 3. Overall composite accuracy
    event_f1 = strict_eval["metrics"]["f1"]
    stats_acc = box_score_eval["cell_accuracy"]
    composite_accuracy = 0.5 * (event_f1 + stats_acc)

    return {
        "evaluation_scope": "synthetic_contract_benchmark",
        "independent_accuracy_claim": False,
        "runtime_promotion_eligible": False,
        "event_strict_evaluation": strict_eval,
        "box_score_evaluation": box_score_eval,
        "box_score_status": box_score.status,
        "reconciliation": box_score.reconciliation.model_dump(mode="json"),
        "summary": {
            "event_precision": strict_eval["metrics"]["precision"],
            "event_recall": strict_eval["metrics"]["recall"],
            "event_f1": event_f1,
            "box_score_cell_accuracy": stats_acc,
            "composite_accuracy": composite_accuracy,
            "reconciliation_valid": box_score.reconciliation.valid,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate AGU Technical Statistics (Box Score) against benchmark ground truth"
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.85,
        help="Target minimum composite accuracy gate (default: 0.85)",
    )
    parser.add_argument(
        "--force-rule-fallback",
        action="store_true",
        default=True,
        help="Use deterministic rule fallback reviewer (default: True for hermetic test)",
    )
    parser.add_argument(
        "--vlm-mode",
        choices=["off", "low-confidence", "always"],
        default="low-confidence",
    )
    parser.add_argument(
        "--output-json",
        help="Optional path to save full evaluation report JSON",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON output to stdout",
    )

    args = parser.parse_args(argv)

    result = run_benchmark_evaluation(
        force_rule_fallback=args.force_rule_fallback,
        vlm_mode=args.vlm_mode,
    )

    summary = result["summary"]
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("=" * 65)
        print(" AGU BASKETBALL TECHNICAL STATISTICS CONTRACT BENCHMARK")
        print("=" * 65)
        print(f" Event Strict Precision  : {summary['event_precision']:.4f}")
        print(f" Event Strict Recall     : {summary['event_recall']:.4f}")
        print(f" Event Strict F1-Score   : {summary['event_f1']:.4f} (gate: >= {args.min_accuracy:.2f})")
        print(f" Box Score Cell Accuracy : {summary['box_score_cell_accuracy']:.4f} (gate: >= {args.min_accuracy:.2f})")
        print(f" Composite Accuracy      : {summary['composite_accuracy']:.4f}")
        print(f" Reconciliation Valid    : {summary['reconciliation_valid']}")
        print(f" Box Score Final Status  : {result['box_score_status']}")
        print(" Evidence Boundary       : synthetic contract diagnostic; not independent accuracy")
        print("=" * 65)

    passed = (
        summary["event_f1"] >= args.min_accuracy
        and summary["box_score_cell_accuracy"] >= args.min_accuracy
        and summary["reconciliation_valid"]
    )

    if passed:
        print(f"DIAGNOSTIC PASS: synthetic contract thresholds >= {args.min_accuracy:.2f}.")
        return 0
    else:
        print(f"FAILURE: Technical Statistics benchmark fell below target >= {args.min_accuracy:.2f}!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
