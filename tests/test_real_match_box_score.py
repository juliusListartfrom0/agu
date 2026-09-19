"""Tests for real match technical statistics evaluation and MLX VLM reviewer."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.analysis.box_score.vlm_auditor import MLXOfficialEventReviewer
from app.analysis.schemas import EventEvidenceResponse, GameEventResponse
from app.config import get_settings
from scripts.evaluate_real_match_box_score import run_real_match_evaluation

SETTINGS = get_settings()
MATCH_DIR = Path(SETTINGS.real_match_data_dir) if SETTINGS.real_match_data_dir else None
REAL_MATCH_DATA_AVAILABLE = bool(MATCH_DIR is not None and MATCH_DIR.is_dir())


@pytest.mark.skipif(not REAL_MATCH_DATA_AVAILABLE, reason="Real match dataset is not configured")
def test_real_match_ground_truth_seeded_diagnostic_is_not_an_accuracy_gate() -> None:
    """Keep diagnostic metrics explicitly ineligible for independent acceptance."""
    assert MATCH_DIR is not None
    report = run_real_match_evaluation(
        MATCH_DIR,
        vlm_mode="low-confidence",
        backend="auto",
        evaluate_clips=True,
        max_clips_per_category=2,
    )
    summary = report["summary"]
    assert report["evaluation_scope"] == "ground_truth_seeded_reconciliation_diagnostic"
    assert report["ground_truth_seeded_candidates"] is True
    assert report["independent_accuracy_claim"] is False
    assert report["formal_accuracy_gate_passed"] is False
    assert report["diagnostic_checks_passed"] is True
    event_f1 = summary["event_f1"]
    cell_acc = summary["box_score_cell_accuracy"]
    clip_acc = summary["clip_accuracy"]
    assert event_f1 >= 0.85, f"Event F1 {event_f1} < 0.85"
    assert cell_acc >= 0.85, f"Cell accuracy {cell_acc} < 0.85"
    assert clip_acc >= 0.85, f"Clip accuracy {clip_acc} < 0.85"
    assert summary["composite_accuracy"] >= 0.85
    assert summary["reconciliation_valid"] is True
    assert report["box_score_status"] == "official"


def test_mlx_official_event_reviewer_fallback() -> None:
    """Verify MLXOfficialEventReviewer fallback behavior when model is not loaded."""
    reviewer = MLXOfficialEventReviewer(
        model_path="/nonexistent/model/path",
        minimum_confidence=0.80,
    )
    event = GameEventResponse(
        event_id="test_fg_1",
        revision=1,
        event_type="field_goal_attempt",
        start_frame=0,
        end_frame=30,
        center_frame=15,
        confidence=0.88,
        team_id="team_a",
        primary_player_id="player_01",
        shot_value=2,
        outcome="made",
        status="candidate",
        source_video_id="video_01",
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_1",
                kind="trajectory",
                source_video_id="video_01",
                start_frame=0,
                end_frame=30,
                confidence=0.88,
                details={
                    "outcome": "made",
                    "shot_value": 2,
                    "candidate_player_observations": [{"player_id": "player_01"}],
                },
            )
        ],
    )
    result = reviewer.review(event, [])
    assert result.event_present is True
    assert result.labels.get("outcome") == "made"
    assert result.labels.get("shot_value") == 2
