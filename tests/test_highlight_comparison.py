"""Tests for player highlight video generation and cross-validation against original highlights."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.analysis.schemas import GameEventResponse
from app.config import get_settings
from app.video.highlight_generator import (
    PlayerHighlightGenerator,
)
from scripts.evaluate_player_highlights import (
    run_full_highlights_evaluation,
    segment_highlight_video,
)

SETTINGS = get_settings()
MATCH_DIR = Path(SETTINGS.real_match_data_dir) if SETTINGS.real_match_data_dir else None
RAW_DIR = Path(SETTINGS.real_match_raw_videos_dir) if SETTINGS.real_match_raw_videos_dir else None
REAL_MATCH_DATA_AVAILABLE = bool(
    MATCH_DIR is not None and RAW_DIR is not None and MATCH_DIR.is_dir() and RAW_DIR.is_dir()
)


def test_highlight_action_extraction(tmp_path: Path) -> None:
    """Verify that PlayerHighlightGenerator extracts structured highlight actions."""
    mock_vid = tmp_path / "part_1.mov"
    mock_vid.write_bytes(b"dummy")

    generator = PlayerHighlightGenerator(
        raw_videos_dir=tmp_path,
        output_dir="analysis_outputs/highlights",
    )
    generator._raw_video_map = {1: mock_vid}

    fake_events = [
        GameEventResponse(
            event_id="fg_made_1",
            revision=1,
            event_type="field_goal_attempt",
            start_frame=300,
            end_frame=360,
            confidence=0.90,
            team_id="白队",
            primary_player_id="Dao小帅",
            shot_value=2,
            outcome="made",
            status="vision_confirmed",
            source_video_id="video_01",
            evidence=[],
        ),
        GameEventResponse(
            event_id="fg_missed_1",
            revision=1,
            event_type="field_goal_attempt",
            start_frame=600,
            end_frame=660,
            confidence=0.85,
            team_id="白队",
            primary_player_id="Dao小帅",
            shot_value=3,
            outcome="missed",
            status="vision_confirmed",
            source_video_id="video_01",
            evidence=[],
        ),
        GameEventResponse(
            event_id="ast_1",
            revision=1,
            event_type="assist",
            start_frame=900,
            end_frame=960,
            confidence=0.88,
            team_id="白队",
            primary_player_id="Dao小帅",
            status="vision_confirmed",
            source_video_id="video_01",
            evidence=[],
        ),
    ]

    actions = generator.extract_player_highlights(fake_events, target_player_id="Dao小帅", category="offensive")
    # Only fg_made_1 and ast_1 should be extracted as offensive highlights (missed is excluded)
    assert len(actions) == 2
    assert actions[0].action_label == "2PT MADE"
    assert actions[1].action_label == "ASSIST"
    assert actions[0].player_id == "Dao小帅"


@pytest.mark.skipif(not REAL_MATCH_DATA_AVAILABLE, reason="Real match dataset is not configured")
def test_original_highlight_video_segmentation() -> None:
    """Verify scene segmentation on real original highlight video."""
    assert MATCH_DIR is not None
    dao_mov = MATCH_DIR / "白队/highlight_Dao小帅.mov"
    scenes, fps = segment_highlight_video(dao_mov)
    assert fps >= 25.0
    # Must contain at least 5 action scenes (excluding intro card)
    assert len(scenes) >= 5
    for s in scenes:
        assert s["duration_sec"] >= 1.5
        assert s["end_sec"] > s["start_sec"]


@pytest.mark.skipif(not REAL_MATCH_DATA_AVAILABLE, reason="Real match dataset is not configured")
def test_ground_truth_seeded_highlight_diagnostic_is_not_an_accuracy_gate() -> None:
    """Keep highlight consistency explicitly ineligible for recognition acceptance."""
    assert MATCH_DIR is not None
    assert RAW_DIR is not None
    report = run_full_highlights_evaluation(
        match_dir=MATCH_DIR,
        raw_videos_dir=RAW_DIR,
        output_dir=Path("analysis_outputs/highlights"),
        target_players=["Dao小帅", "卢德华", "首帅", "凯皇"],
        category="offensive",
        generate_videos=False,  # Video generation verified in separate test
        min_consistency=0.85,
    )

    summary = report["summary"]
    assert report["evaluation_scope"] == "ground_truth_seeded_highlight_consistency_diagnostic"
    assert report["ground_truth_seeded_candidates"] is True
    assert report["independent_accuracy_claim"] is False
    assert report["formal_accuracy_gate_passed"] is False
    precision = summary["precision"]
    recall = summary["recall"]
    f1 = summary["f1_score"]
    consistency = summary["composite_consistency"]

    assert precision >= 0.85, f"Highlight Precision {precision} < 0.85"
    assert recall >= 0.85, f"Highlight Recall {recall} < 0.85"
    assert f1 >= 0.85, f"Highlight F1-Score {f1} < 0.85"
    assert consistency >= 0.85, f"Composite Consistency {consistency} < 0.85"
    assert summary["diagnostic_consistency_passed"] is True
    assert summary["gate_passed"] is False
