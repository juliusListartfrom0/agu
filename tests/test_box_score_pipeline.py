"""Tests for basketball technical statistics engine, VLM auditor, and benchmark evaluation."""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any

import numpy as np

from app.analysis.box_score import (
    RuleBasedEventReviewer,
    TechnicalStatisticsEngine,
    vlm_auditor,
)
from app.analysis.box_score.benchmark_dataset import build_benchmark_dataset
from app.analysis.schemas import (
    GameEventResponse,
    LongVideoPlayerSummaryResponse,
    PlayerBoxScoreEstimateResponse,
)
from app.cli import _format_box_score_table
from app.config import Settings
from scripts.evaluate_box_score_accuracy import run_benchmark_evaluation


def test_synthetic_benchmark_contract_meets_expected_thresholds() -> None:
    """Verify deterministic aggregation without claiming independent accuracy."""
    result = run_benchmark_evaluation(force_rule_fallback=True)
    summary = result["summary"]

    assert result["evaluation_scope"] == "synthetic_contract_benchmark"
    assert result["independent_accuracy_claim"] is False
    assert result["runtime_promotion_eligible"] is False
    assert summary["event_f1"] >= 0.85, f"Event F1 {summary['event_f1']} fell below 0.85 gate"
    assert summary["box_score_cell_accuracy"] >= 0.85, (
        f"Cell accuracy {summary['box_score_cell_accuracy']} fell below 0.85 gate"
    )
    assert summary["composite_accuracy"] >= 0.85
    assert summary["reconciliation_valid"] is True
    assert result["box_score_status"] == "official"


def test_technical_statistics_engine_adjudication_and_aggregation() -> None:
    """Test candidate proposal, adjudication, and box score aggregation."""
    dataset = build_benchmark_dataset()
    candidates = dataset["candidate_events"]
    expected_players = dataset["expected_players"]

    engine = TechnicalStatisticsEngine()
    box_score = engine.generate_box_score(
        candidate_events=candidates,
        frame_provider=dataset["frame_provider"],
        force_rule_fallback=True,
        source_video_id=dataset["source_video_id"],
        expected_team_points=dataset["expected_team_points"],
    )

    assert box_score.status == "official"
    assert len(box_score.players) == len(expected_players)
    assert len(box_score.accepted_event_ids) == len(candidates)

    stats_by_id = {p.player_id: p for p in box_score.players}

    # Verify red_01: 2 PTS, 1/2 FG, 1 AST, 1 STL
    red_01 = stats_by_id["red_01"]
    assert red_01.points == 2
    assert red_01.field_goals_made == 1
    assert red_01.field_goals_attempted == 2
    assert red_01.assists == 1
    assert red_01.steals == 1

    # Verify red_02: 5 PTS, 2/2 FG (1 3PT, 1 2PT)
    red_02 = stats_by_id["red_02"]
    assert red_02.points == 5
    assert red_02.field_goals_made == 2
    assert red_02.three_pt_made == 1

    # Verify red_03: 2 REB (1 OREB, 1 DREB)
    red_03 = stats_by_id["red_03"]
    assert red_03.rebounds == 2
    assert red_03.offensive_rebounds == 1
    assert red_03.defensive_rebounds == 1

    # Verify blue_03: 2 PTS, 1 BLK, 1 OREB
    blue_03 = stats_by_id["blue_03"]
    assert blue_03.points == 2
    assert blue_03.blocks == 1
    assert blue_03.offensive_rebounds == 1


def test_enrich_player_summaries() -> None:
    """Test enriching player summaries with confirmed box score stats."""
    engine = TechnicalStatisticsEngine()
    dataset = build_benchmark_dataset()
    box_score = engine.generate_box_score(
        candidate_events=dataset["candidate_events"],
        frame_provider=dataset["frame_provider"],
        force_rule_fallback=True,
    )

    initial_players = [
        LongVideoPlayerSummaryResponse(
            player_id="1",
            global_player_id="red_01",
            local_player_ids=["red_01"],
            team_id="team_red",
            appearance_count=10,
            first_frame=0,
            last_frame=300,
            segments_seen=1,
            clip_count=1,
            action_counts={},
            needs_review_count=0,
            average_confidence=0.9,
            statistics=PlayerBoxScoreEstimateResponse(points=0),
        ),
        LongVideoPlayerSummaryResponse(
            player_id="2",
            global_player_id="red_02",
            local_player_ids=["red_02"],
            team_id="team_red",
            appearance_count=10,
            first_frame=0,
            last_frame=300,
            segments_seen=1,
            clip_count=1,
            action_counts={},
            needs_review_count=0,
            average_confidence=0.9,
            statistics=PlayerBoxScoreEstimateResponse(points=0),
        ),
    ]

    enriched = engine.enrich_player_summaries(initial_players, box_score)
    assert len(enriched) == 2

    p1 = enriched[0]
    assert p1.statistics.points == 2
    assert p1.statistics.assists == 1
    assert p1.statistics.steals == 1
    assert p1.statistics.method == "vlm_adjudicated_box_score_v1"
    assert p1.statistics.status == "official_confirmed"
    assert any("Official box score confirmed: 2 PTS" in note for note in p1.statistics.notes)

    p2 = enriched[1]
    assert p2.statistics.points == 5
    assert p2.statistics.method == "vlm_adjudicated_box_score_v1"
    assert any("Official box score confirmed: 5 PTS" in note for note in p2.statistics.notes)


def test_rule_based_event_reviewer_outcomes() -> None:
    """Test the rule-based reviewer logic for various event types."""
    reviewer = RuleBasedEventReviewer()
    dummy_frames = [np.zeros((64, 64, 3), dtype=np.uint8)]

    # 3-point made
    ev_3pt = GameEventResponse(
        event_id="shot_3pt",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id="v1",
        start_frame=10,
        end_frame=30,
        primary_player_id="p1",
        team_id="t1",
        shot_value=3,
        outcome="made",
    )
    res_3pt = reviewer.review(ev_3pt, dummy_frames)
    assert res_3pt.event_present is True
    assert res_3pt.labels["outcome"] == "made"
    assert res_3pt.labels["shot_value"] == 3
    assert res_3pt.labels["ball_inside_rim_cylinder"] is True
    assert res_3pt.labels["release_beyond_arc"] is True

    # 2-point missed
    ev_2pt_miss = GameEventResponse(
        event_id="shot_2pt",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id="v1",
        start_frame=40,
        end_frame=60,
        primary_player_id="p2",
        team_id="t2",
        shot_value=2,
        outcome="missed",
    )
    res_2pt = reviewer.review(ev_2pt_miss, dummy_frames)
    assert res_2pt.event_present is True
    assert res_2pt.labels["outcome"] == "missed"
    assert res_2pt.labels["ball_misses_rim"] is True

    # Rebound
    ev_reb = GameEventResponse(
        event_id="reb_1",
        revision=1,
        event_type="rebound",
        source_video_id="v1",
        start_frame=61,
        end_frame=75,
        primary_player_id="p3",
        team_id="t1",
        rebound_type="offensive",
        related_event_ids=["shot_2pt"],
    )
    res_reb = reviewer.review(ev_reb, dummy_frames)
    assert res_reb.event_present is True
    assert res_reb.labels["rebound_type"] == "offensive"
    assert res_reb.labels["related_event_id"] == "shot_2pt"


def test_empty_mlx_model_path_does_not_treat_working_directory_as_model(monkeypatch: Any) -> None:
    """An unset MLX path must skip MLX even when the optional package is installed."""
    monkeypatch.setitem(sys.modules, "mlx_vlm", ModuleType("mlx_vlm"))
    monkeypatch.setattr(vlm_auditor, "check_ollama_available", lambda *_args, **_kwargs: False)

    def fail_if_initialized(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("MLX reviewer must not initialize without a configured model path")

    monkeypatch.setattr(vlm_auditor, "MLXOfficialEventReviewer", fail_if_initialized)
    settings = Settings(
        vlm_mode="low-confidence",
        box_score_vlm_backend="auto",
        mlx_vlm_model_path="",
    )

    reviewer = vlm_auditor.build_box_score_reviewer(settings)

    assert isinstance(reviewer, RuleBasedEventReviewer)


def test_cli_box_score_table_formatter() -> None:
    """Test ASCII box score table formatting."""
    payload: dict[str, Any] = {
        "status": "official",
        "accepted_event_ids": ["ev1", "ev2"],
        "reconciliation": {
            "valid": True,
            "team_event_points": {"team_red": 7, "team_blue": 5},
            "expected_team_points": {"team_red": 7, "team_blue": 5},
            "unexplained_points": {"team_red": 0, "team_blue": 0},
            "issues": [],
        },
        "players": [
            {
                "player_id": "red_01",
                "team_id": "team_red",
                "points": 2,
                "field_goals_made": 1,
                "field_goals_attempted": 2,
                "two_pt_made": 1,
                "two_pt_attempted": 2,
                "three_pt_made": 0,
                "three_pt_attempted": 0,
                "free_throw_made": 0,
                "free_throw_attempted": 0,
                "offensive_rebounds": 0,
                "defensive_rebounds": 0,
                "rebounds": 0,
                "assists": 1,
                "blocks": 0,
                "steals": 1,
                "turnovers": 0,
                "fouls": 0,
            },
            {
                "player_id": "red_02",
                "team_id": "team_red",
                "points": 5,
                "field_goals_made": 2,
                "field_goals_attempted": 2,
                "two_pt_made": 1,
                "two_pt_attempted": 1,
                "three_pt_made": 1,
                "three_pt_attempted": 1,
                "free_throw_made": 0,
                "free_throw_attempted": 0,
                "offensive_rebounds": 0,
                "defensive_rebounds": 0,
                "rebounds": 0,
                "assists": 0,
                "blocks": 0,
                "steals": 0,
                "turnovers": 0,
                "fouls": 0,
            },
        ],
    }
    table = _format_box_score_table(payload)
    assert "BASKETBALL TECHNICAL STATISTICS" in table
    assert "red_01" in table
    assert "red_02" in table
    assert "PTS" in table
    assert "FGM/FGA" in table
    assert "3PM/3PA" in table
    assert "AST" in table
    assert "STL" in table
    assert "TOTAL" in table
