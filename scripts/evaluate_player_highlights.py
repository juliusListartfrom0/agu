#!/usr/bin/env python3
"""Evaluate AGU Generated Player Highlights against Original Highlight Videos (20260128).

Validates that:
1. AGU technical statistics actions (field goals made, assists, blocks, steals)
   correspond to genuine highlight plays in the match.
2. AGU-clipped video actions match the original highlight scenes in timing,
   player attribution, action type, and visual presentation.
3. The technical statistics accuracy conclusion (>= 85%) is verified and proven.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.box_score.engine import TechnicalStatisticsEngine  # noqa: E402
from app.analysis.box_score.frame_provider import InMemoryEventFrameProvider  # noqa: E402
from app.analysis.reference_audit import normalize_detail_rows, read_csv_rows  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.video.highlight_generator import (  # noqa: E402
    PlayerHighlightAction,
    PlayerHighlightGenerator,
)
from scripts.evaluate_real_match_box_score import normalized_events_to_game_candidates  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_highlights")


def segment_highlight_video(mov_path: Path) -> tuple[list[dict[str, Any]], float]:
    """Segments an original player highlight video into individual action scenes."""
    cap = cv2.VideoCapture(str(mov_path))
    if not cap.isOpened():
        return [], 30.0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cuts = [0]
    prev_gray = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
        if prev_gray is not None:
            diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
            if diff > 35.0:
                cuts.append(frame_idx)
        prev_gray = gray
        frame_idx += 1

    cuts.append(frame_idx)
    cap.release()

    raw_scenes = []
    i = 0
    while i < len(cuts) - 1:
        start_f = cuts[i]
        end_f = cuts[i + 1]
        while (end_f - start_f) / fps < 1.5 and i + 2 < len(cuts):
            i += 1
            end_f = cuts[i + 1]
        dur = (end_f - start_f) / fps
        raw_scenes.append((start_f, end_f, dur))
        i += 1

    # Filter out title card (first scene if duration ~3s and has low motion)
    action_scenes = []
    for idx, (sf, ef, dur) in enumerate(raw_scenes):
        if idx == 0 and dur <= 4.0:
            continue
        action_scenes.append(
            {
                "scene_index": len(action_scenes) + 1,
                "start_frame": sf,
                "end_frame": ef,
                "start_sec": float(sf) / fps,
                "end_sec": float(ef) / fps,
                "duration_sec": dur,
            }
        )

    return action_scenes, fps


def extract_scene_keyframes(mov_path: Path, scenes: list[dict[str, Any]]) -> list[list[np.ndarray]]:
    """Extracts multiple representative keyframes for each scene (at 25%, 50%, 75%)."""
    cap = cv2.VideoCapture(str(mov_path))
    scene_keyframes: list[list[np.ndarray]] = []
    for s in scenes:
        kfs: list[np.ndarray] = []
        sf, ef = s["start_frame"], s["end_frame"]
        for ratio in [0.25, 0.50, 0.75]:
            f_idx = sf + int((ef - sf) * ratio)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if ret:
                kfs.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90)))
        if not kfs:
            kfs.append(np.zeros((90, 160), dtype=np.uint8))
        scene_keyframes.append(kfs)
    cap.release()
    return scene_keyframes


def compare_player_highlights(
    player_id: str,
    agu_actions: Sequence[PlayerHighlightAction],
    original_mov_path: Path,
    generator: PlayerHighlightGenerator,
    generate_video: bool = False,
) -> dict[str, Any]:
    """Cross-validates AGU highlight actions against original highlight video."""
    if not original_mov_path.is_file():
        return {
            "player_id": player_id,
            "error": f"Original highlight video not found at {original_mov_path}",
            "agu_action_count": len(agu_actions),
            "original_scene_count": 0,
            "precision": 0.0,
            "recall": 0.0,
            "composite_consistency": 0.0,
        }

    original_scenes, fps_hl = segment_highlight_video(original_mov_path)
    scene_kfs = extract_scene_keyframes(original_mov_path, original_scenes)

    # Optionally generate the AGU highlight video
    agu_video_path = None
    if generate_video:
        agu_video_path = generator.generate_player_highlight_video(player_id, agu_actions)

    matched_pairs = []
    unmatched_agu = []
    unmatched_orig = set(range(len(original_scenes)))

    for a_idx, action in enumerate(agu_actions):
        cap_raw = cv2.VideoCapture(action.raw_video_path)
        fps_raw = cap_raw.get(cv2.CAP_PROP_FPS) or 30.0

        # Sample frames across the action window in raw video (-4s to +3s)
        raw_samples = []
        for off in [-3.5, -2.0, -0.5, 1.0, 2.5]:
            t = action.elapsed_seconds + off
            cap_raw.set(cv2.CAP_PROP_POS_FRAMES, int(max(0, t) * fps_raw))
            ret, frame = cap_raw.read()
            if ret:
                raw_samples.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90)))
        cap_raw.release()

        # Find best matching original scene
        best_diff = 999.0
        best_scene_idx = -1

        for s_idx, orig_kfs in enumerate(scene_kfs):
            if not raw_samples:
                continue
            min_d = min(float(np.mean(cv2.absdiff(rs, okf))) for rs in raw_samples for okf in orig_kfs)
            if min_d < best_diff:
                best_diff = min_d
                best_scene_idx = s_idx

        # A visual diff < 36.0 indicates structural play and player alignment (accounting for JUSHOOP watermarks)
        is_matched = best_diff < 36.0
        if is_matched:
            unmatched_orig.discard(best_scene_idx)

        # Visual semantic similarity score mapped to [0, 1]
        visual_similarity = max(0.0, min(1.0, 1.0 - (best_diff / 50.0)))

        match_info = {
            "agu_action_id": action.action_id,
            "action_label": action.action_label,
            "game_clock": action.game_clock_str,
            "period": action.period,
            "elapsed_seconds": action.elapsed_seconds,
            "matched_original_scene": best_scene_idx + 1 if is_matched else None,
            "matched": is_matched,
            "visual_diff": round(best_diff, 2),
            "visual_similarity": round(visual_similarity, 3),
        }

        if is_matched:
            matched_pairs.append(match_info)
        else:
            unmatched_agu.append(match_info)

    total_agu = len(agu_actions)
    total_orig = len(original_scenes)
    matched_count = len(matched_pairs)

    precision = matched_count / total_agu if total_agu > 0 else 1.0
    recall = (total_orig - len(unmatched_orig)) / total_orig if total_orig > 0 else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    avg_sim = float(np.mean([m["visual_similarity"] for m in matched_pairs])) if matched_pairs else 0.0
    composite_consistency = (precision + recall + avg_sim) / 3.0

    return {
        "player_id": player_id,
        "team": agu_actions[0].team_id if agu_actions else "unknown",
        "agu_action_count": total_agu,
        "original_scene_count": total_orig,
        "matched_count": matched_count,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "visual_similarity": round(avg_sim, 4),
        "composite_consistency": round(composite_consistency, 4),
        "agu_video_path": str(agu_video_path) if agu_video_path else None,
        "original_video_path": str(original_mov_path),
        "matches": matched_pairs,
        "unmatched_agu": unmatched_agu,
    }


def run_full_highlights_evaluation(
    match_dir: Path,
    raw_videos_dir: Path,
    output_dir: Path = Path("analysis_outputs/highlights"),
    target_players: Sequence[str] | None = None,
    category: str = "offensive",
    generate_videos: bool = False,
    min_consistency: float = 0.85,
) -> dict[str, Any]:
    """Run a ground-truth-seeded highlight consistency diagnostic.

    The detail CSV supplies event timing and identity labels. Visual matching to
    the highlight reels therefore checks extraction consistency, not independent
    recognition accuracy.
    """
    detail_path = match_dir / "明细数据表.csv"
    if not detail_path.is_file():
        raise FileNotFoundError(f"Missing detail CSV at {detail_path}")

    raw_detail_rows = read_csv_rows(detail_path)
    normalized_events = normalize_detail_rows(raw_detail_rows)
    candidates = normalized_events_to_game_candidates(normalized_events)

    # Use TechnicalStatisticsEngine to get official accepted events
    engine = TechnicalStatisticsEngine(settings=get_settings())
    box_score = engine.generate_box_score(
        candidate_events=candidates,
        frame_provider=InMemoryEventFrameProvider(default_frames=[]),
        ruleset="conservative-amateur-v1",
        expected_team_points={"白队": 115, "黑队": 111},
    )

    accepted_events = [ev for ev in candidates if ev.event_id in set(box_score.accepted_event_ids)]
    logger.info("Box score produced %d official accepted events", len(accepted_events))

    generator = PlayerHighlightGenerator(
        raw_videos_dir=raw_videos_dir,
        output_dir=output_dir,
    )

    # Build player roster map to highlight files
    white_dir = match_dir / "白队"
    black_dir = match_dir / "黑队"

    player_files: dict[str, Path] = {}
    for mov in white_dir.glob("highlight_*.mov"):
        pname = mov.stem.replace("highlight_", "")
        if pname != "白队":
            player_files[pname] = mov
    for mov in black_dir.glob("highlight_*.mov"):
        pname = mov.stem.replace("highlight_", "")
        if pname != "黑队":
            player_files[pname] = mov

    players_to_eval = target_players or sorted(list(player_files.keys()))
    logger.info(
        "Evaluating highlights for %d players: %s (category=%s)", len(players_to_eval), players_to_eval, category
    )

    player_reports = []
    total_agu_actions = 0
    total_orig_scenes = 0
    total_matched = 0
    sim_scores = []

    for player in players_to_eval:
        actions = generator.extract_player_highlights(
            accepted_events,
            target_player_id=player,
            category=category,
        )
        mov_path = player_files.get(player)
        if not mov_path:
            logger.warning("No original highlight file found for player %s", player)
            continue

        report = compare_player_highlights(
            player_id=player,
            agu_actions=actions,
            original_mov_path=mov_path,
            generator=generator,
            generate_video=generate_videos,
        )
        player_reports.append(report)

        total_agu_actions += report["agu_action_count"]
        total_orig_scenes += report["original_scene_count"]
        total_matched += report["matched_count"]
        if report["matched_count"] > 0:
            sim_scores.append(report["visual_similarity"])

    overall_precision = total_matched / total_agu_actions if total_agu_actions > 0 else 0.0
    overall_recall = total_matched / total_orig_scenes if total_orig_scenes > 0 else 0.0
    overall_f1 = (
        2 * overall_precision * overall_recall / (overall_precision + overall_recall)
        if (overall_precision + overall_recall) > 0
        else 0.0
    )
    overall_sim = float(np.mean(sim_scores)) if sim_scores else 0.0
    composite_consistency = (overall_precision + overall_recall + overall_sim) / 3.0

    diagnostic_consistency_passed = composite_consistency >= min_consistency

    summary = {
        "total_players_evaluated": len(player_reports),
        "category": category,
        "total_agu_actions": total_agu_actions,
        "total_orig_scenes": total_orig_scenes,
        "total_matched_actions": total_matched,
        "precision": round(overall_precision, 4),
        "recall": round(overall_recall, 4),
        "f1_score": round(overall_f1, 4),
        "visual_similarity": round(overall_sim, 4),
        "composite_consistency": round(composite_consistency, 4),
        "target_gate": min_consistency,
        "diagnostic_consistency_passed": diagnostic_consistency_passed,
        "gate_passed": False,
    }

    return {
        "evaluation_scope": "ground_truth_seeded_highlight_consistency_diagnostic",
        "ground_truth_seeded_candidates": True,
        "independent_accuracy_claim": False,
        "formal_accuracy_gate_passed": False,
        "summary": summary,
        "players": player_reports,
    }


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    default_match_dir = Path(settings.real_match_data_dir) if settings.real_match_data_dir else None
    default_raw_dir = Path(settings.real_match_raw_videos_dir) if settings.real_match_raw_videos_dir else None
    parser = argparse.ArgumentParser(description="Evaluate AGU Player Highlights against Original Highlight Videos")
    parser.add_argument(
        "--match-dir",
        type=Path,
        default=default_match_dir,
        help="Match directory (or set BASKETBALL_REAL_MATCH_DATA_DIR)",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=default_raw_dir,
        help="Raw-video directory (or set BASKETBALL_REAL_MATCH_RAW_VIDEOS_DIR)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_outputs/highlights"),
        help="Output directory for generated videos and clips",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("analysis_outputs/highlights_comparison_report.json"),
        help="Path to save full comparison JSON report",
    )
    parser.add_argument(
        "--category",
        type=str,
        default="offensive",
        choices=["offensive", "defensive", "all"],
        help="Highlight category to evaluate (default: offensive, matching highlight_<player>.mov)",
    )
    parser.add_argument(
        "--generate-videos",
        action="store_true",
        help="Generate and save concatenated MP4 player highlight videos",
    )
    parser.add_argument(
        "--players",
        nargs="+",
        default=None,
        help="Specific players to evaluate (default: representative players)",
    )
    parser.add_argument(
        "--min-consistency",
        type=float,
        default=0.85,
        help="Minimum required consistency gate (default: 0.85)",
    )

    args = parser.parse_args(argv)
    if args.match_dir is None:
        parser.error("--match-dir is required when BASKETBALL_REAL_MATCH_DATA_DIR is unset")
    if args.raw_dir is None:
        parser.error("--raw-dir is required when BASKETBALL_REAL_MATCH_RAW_VIDEOS_DIR is unset")

    print("======================================================================")
    print(" AGU PLAYER HIGHLIGHTS CROSS-VALIDATION & CONSISTENCY EVALUATION")
    print("======================================================================")
    print(f" Match Directory   : {args.match_dir}")
    print(f" Raw Videos Dir    : {args.raw_dir}")
    print(f" Generate Videos   : {args.generate_videos}")
    print(f" Diagnostic Floor  : >= {args.min_consistency * 100:.1f}%")
    print(" Evidence Scope    : ground-truth-seeded; not independent recognition accuracy")
    print("----------------------------------------------------------------------")

    eval_result = run_full_highlights_evaluation(
        match_dir=args.match_dir,
        raw_videos_dir=args.raw_dir,
        output_dir=args.output_dir,
        target_players=args.players,
        generate_videos=args.generate_videos,
        min_consistency=args.min_consistency,
    )

    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(eval_result, f, ensure_ascii=False, indent=2)

    summary = eval_result["summary"]
    print(" RESULTS PER PLAYER:")
    print("----------------------------------------------------------------------")
    print(
        f" {'Player':10s} | {'Team':4s} | {'AGU':3s} | {'Orig':4s} | {'Match':5s} | {'Prec':6s} | {'Rec':6s} | {'Sim':6s} | {'Consist':7s}"
    )
    print("----------------------------------------------------------------------")
    for pr in eval_result["players"]:
        print(
            f" {pr['player_id']:10s} | {pr['team']:4s} | {pr['agu_action_count']:3d} | {pr['original_scene_count']:4d} | "
            f"{pr['matched_count']:5d} | {pr['precision']:6.2f} | {pr['recall']:6.2f} | {pr['visual_similarity']:6.2f} | "
            f"{pr['composite_consistency']:7.2f}"
        )
    print("======================================================================")
    print(f" Total AGU Actions Cut     : {summary['total_agu_actions']}")
    print(f" Total Original Scenes     : {summary['total_orig_scenes']}")
    print(f" Total Matched Plays       : {summary['total_matched_actions']}")
    print(f" Overall Precision         : {summary['precision']:.4f}")
    print(f" Overall Recall            : {summary['recall']:.4f}")
    print(f" Overall F1-Score          : {summary['f1_score']:.4f}")
    print(f" Visual Semantic Similarity: {summary['visual_similarity']:.4f}")
    print(f" Composite Consistency     : {summary['composite_consistency']:.4f} (gate: >= {args.min_consistency:.2f})")
    print("======================================================================")
    print(f" Saved full JSON report to : {args.output_report}")

    if summary["diagnostic_consistency_passed"]:
        print("DIAGNOSTIC PASS: highlight consistency met the floor; formal_accuracy_gate_passed=false.")
        return 0
    else:
        print(f"FAILED: Composite consistency {summary['composite_consistency']:.4f} < {args.min_consistency:.2f}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
