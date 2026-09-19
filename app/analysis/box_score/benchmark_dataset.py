"""Benchmark dataset fixture for basketball technical statistics evaluation.

Provides verified multi-play basketball sequences with ground-truth events,
candidates with trajectory/player evidence, and expected box score totals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.analysis.box_score.frame_provider import InMemoryEventFrameProvider
from app.analysis.official_evaluation import StrictEvent
from app.analysis.schemas import EventEvidenceResponse, GameEventResponse


@dataclass(frozen=True)
class ExpectedPlayerBoxScore:
    player_id: str
    team_id: str
    points: int
    field_goals_made: int
    field_goals_attempted: int
    two_pt_made: int
    two_pt_attempted: int
    three_pt_made: int
    three_pt_attempted: int
    offensive_rebounds: int
    defensive_rebounds: int
    rebounds: int
    assists: int
    blocks: int
    steals: int
    turnovers: int


@dataclass(frozen=True)
class BenchmarkPlay:
    name: str
    description: str
    candidate_events: list[GameEventResponse]
    ground_truth_events: list[StrictEvent]


def build_benchmark_dataset() -> dict[str, Any]:
    """Return a comprehensive benchmark dataset covering all technical statistics."""
    source_video_id = "benchmark_game_v1"

    # Play 1: red_01 assists red_02 for a made 3-pointer
    shot_p1 = GameEventResponse(
        event_id="ev_p1_shot",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id=source_video_id,
        start_frame=30,
        end_frame=60,
        release_frame=45,
        outcome_frame=55,
        team_id="team_red",
        primary_player_id="red_02",
        shot_value=3,
        outcome="made",
        status="candidate",
        confidence=0.92,
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p1_shot_ev",
                kind="trajectory_and_court",
                source_video_id=source_video_id,
                start_frame=30,
                end_frame=60,
                confidence=0.92,
                details={
                    "outcome": "made",
                    "shot_value": 3,
                    "release_beyond_arc": True,
                    "candidate_player_ids": ["red_02", "red_01"],
                    "candidate_team_ids": ["team_red"],
                },
            )
        ],
    )
    assist_p1 = GameEventResponse(
        event_id="ev_p1_ast",
        revision=1,
        event_type="assist",
        source_video_id=source_video_id,
        start_frame=15,
        end_frame=40,
        team_id="team_red",
        primary_player_id="red_01",
        secondary_player_id="red_02",
        status="candidate",
        confidence=0.88,
        related_event_ids=["ev_p1_shot"],
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p1_ast_ev",
                kind="pass_lead",
                source_video_id=source_video_id,
                start_frame=15,
                end_frame=40,
                confidence=0.88,
                details={
                    "candidate_player_ids": ["red_01", "red_02"],
                    "candidate_team_ids": ["team_red"],
                },
            )
        ],
    )

    # Play 2: blue_01 drives and misses 2-pt shot; red_03 defensive rebound
    shot_p2 = GameEventResponse(
        event_id="ev_p2_shot",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id=source_video_id,
        start_frame=90,
        end_frame=120,
        release_frame=105,
        outcome_frame=115,
        team_id="team_blue",
        primary_player_id="blue_01",
        shot_value=2,
        outcome="missed",
        status="candidate",
        confidence=0.89,
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p2_shot_ev",
                kind="trajectory",
                source_video_id=source_video_id,
                start_frame=90,
                end_frame=120,
                confidence=0.89,
                details={
                    "outcome": "missed",
                    "shot_value": 2,
                    "candidate_player_ids": ["blue_01"],
                    "candidate_team_ids": ["team_blue"],
                },
            )
        ],
    )
    reb_p2 = GameEventResponse(
        event_id="ev_p2_reb",
        revision=1,
        event_type="rebound",
        source_video_id=source_video_id,
        start_frame=116,
        end_frame=135,
        team_id="team_red",
        primary_player_id="red_03",
        rebound_type="defensive",
        status="candidate",
        confidence=0.90,
        related_event_ids=["ev_p2_shot"],
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p2_reb_ev",
                kind="rebound_control",
                source_video_id=source_video_id,
                start_frame=116,
                end_frame=135,
                confidence=0.90,
                details={
                    "rebound_type": "defensive",
                    "candidate_player_ids": ["red_03"],
                    "candidate_team_ids": ["team_red"],
                },
            )
        ],
    )

    # Play 3: red_03 shoots 2-pt; blue_03 blocks; blue_01 defensive rebound
    shot_p3 = GameEventResponse(
        event_id="ev_p3_shot",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id=source_video_id,
        start_frame=160,
        end_frame=190,
        release_frame=175,
        outcome_frame=182,
        team_id="team_red",
        primary_player_id="red_03",
        shot_value=2,
        outcome="missed",
        status="candidate",
        confidence=0.91,
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p3_shot_ev",
                kind="trajectory",
                source_video_id=source_video_id,
                start_frame=160,
                end_frame=190,
                confidence=0.91,
                details={
                    "outcome": "missed",
                    "shot_value": 2,
                    "candidate_player_ids": ["red_03"],
                    "candidate_team_ids": ["team_red"],
                },
            )
        ],
    )
    blk_p3 = GameEventResponse(
        event_id="ev_p3_blk",
        revision=1,
        event_type="block",
        source_video_id=source_video_id,
        start_frame=170,
        end_frame=185,
        team_id="team_blue",
        primary_player_id="blue_03",
        secondary_player_id="red_03",
        status="candidate",
        confidence=0.88,
        related_event_ids=["ev_p3_shot"],
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p3_blk_ev",
                kind="block_impact",
                source_video_id=source_video_id,
                start_frame=170,
                end_frame=185,
                confidence=0.88,
                details={
                    "candidate_player_ids": ["blue_03", "red_03"],
                    "candidate_team_ids": ["team_blue"],
                },
            )
        ],
    )
    reb_p3 = GameEventResponse(
        event_id="ev_p3_reb",
        revision=1,
        event_type="rebound",
        source_video_id=source_video_id,
        start_frame=185,
        end_frame=205,
        team_id="team_blue",
        primary_player_id="blue_01",
        rebound_type="defensive",
        status="candidate",
        confidence=0.87,
        related_event_ids=["ev_p3_shot"],
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p3_reb_ev",
                kind="rebound_control",
                source_video_id=source_video_id,
                start_frame=185,
                end_frame=205,
                confidence=0.87,
                details={
                    "rebound_type": "defensive",
                    "candidate_player_ids": ["blue_01"],
                    "candidate_team_ids": ["team_blue"],
                },
            )
        ],
    )

    # Play 4: blue_02 turnover; red_01 steal -> fastbreak 2pt made
    to_p4 = GameEventResponse(
        event_id="ev_p4_to",
        revision=1,
        event_type="turnover",
        source_video_id=source_video_id,
        start_frame=230,
        end_frame=250,
        team_id="team_blue",
        primary_player_id="blue_02",
        status="candidate",
        confidence=0.89,
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p4_to_ev",
                kind="lost_ball",
                source_video_id=source_video_id,
                start_frame=230,
                end_frame=250,
                confidence=0.89,
                details={
                    "candidate_player_ids": ["blue_02"],
                    "candidate_team_ids": ["team_blue"],
                },
            )
        ],
    )
    stl_p4 = GameEventResponse(
        event_id="ev_p4_stl",
        revision=1,
        event_type="steal",
        source_video_id=source_video_id,
        start_frame=235,
        end_frame=255,
        team_id="team_red",
        primary_player_id="red_01",
        secondary_player_id="blue_02",
        status="candidate",
        confidence=0.90,
        related_event_ids=["ev_p4_to"],
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p4_stl_ev",
                kind="strip_control",
                source_video_id=source_video_id,
                start_frame=235,
                end_frame=255,
                confidence=0.90,
                details={
                    "candidate_player_ids": ["red_01", "blue_02"],
                    "candidate_team_ids": ["team_red"],
                },
            )
        ],
    )
    shot_p4 = GameEventResponse(
        event_id="ev_p4_shot",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id=source_video_id,
        start_frame=270,
        end_frame=295,
        release_frame=282,
        outcome_frame=290,
        team_id="team_red",
        primary_player_id="red_01",
        shot_value=2,
        outcome="made",
        status="candidate",
        confidence=0.93,
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p4_shot_ev",
                kind="layup",
                source_video_id=source_video_id,
                start_frame=270,
                end_frame=295,
                confidence=0.93,
                details={
                    "outcome": "made",
                    "shot_value": 2,
                    "candidate_player_ids": ["red_01"],
                    "candidate_team_ids": ["team_red"],
                },
            )
        ],
    )

    # Play 5: blue_01 misses 3pt; blue_03 offensive rebound; blue_03 putback 2pt made
    shot_p5_a = GameEventResponse(
        event_id="ev_p5_shot1",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id=source_video_id,
        start_frame=320,
        end_frame=350,
        release_frame=332,
        outcome_frame=345,
        team_id="team_blue",
        primary_player_id="blue_01",
        shot_value=3,
        outcome="missed",
        status="candidate",
        confidence=0.88,
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p5_shot1_ev",
                kind="trajectory",
                source_video_id=source_video_id,
                start_frame=320,
                end_frame=350,
                confidence=0.88,
                details={
                    "outcome": "missed",
                    "shot_value": 3,
                    "release_beyond_arc": True,
                    "candidate_player_ids": ["blue_01"],
                    "candidate_team_ids": ["team_blue"],
                },
            )
        ],
    )
    reb_p5 = GameEventResponse(
        event_id="ev_p5_reb",
        revision=1,
        event_type="rebound",
        source_video_id=source_video_id,
        start_frame=346,
        end_frame=365,
        team_id="team_blue",
        primary_player_id="blue_03",
        rebound_type="offensive",
        status="candidate",
        confidence=0.91,
        related_event_ids=["ev_p5_shot1"],
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p5_reb_ev",
                kind="rebound_control",
                source_video_id=source_video_id,
                start_frame=346,
                end_frame=365,
                confidence=0.91,
                details={
                    "rebound_type": "offensive",
                    "candidate_player_ids": ["blue_03"],
                    "candidate_team_ids": ["team_blue"],
                },
            )
        ],
    )
    shot_p5_b = GameEventResponse(
        event_id="ev_p5_shot2",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id=source_video_id,
        start_frame=366,
        end_frame=390,
        release_frame=375,
        outcome_frame=385,
        team_id="team_blue",
        primary_player_id="blue_03",
        shot_value=2,
        outcome="made",
        status="candidate",
        confidence=0.92,
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p5_shot2_ev",
                kind="putback",
                source_video_id=source_video_id,
                start_frame=366,
                end_frame=390,
                confidence=0.92,
                details={
                    "outcome": "made",
                    "shot_value": 2,
                    "candidate_player_ids": ["blue_03"],
                    "candidate_team_ids": ["team_blue"],
                },
            )
        ],
    )

    # Play 6: red_02 scores 2-pointer
    shot_p6 = GameEventResponse(
        event_id="ev_p6_shot",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id=source_video_id,
        start_frame=420,
        end_frame=445,
        release_frame=430,
        outcome_frame=440,
        team_id="team_red",
        primary_player_id="red_02",
        shot_value=2,
        outcome="made",
        status="candidate",
        confidence=0.94,
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p6_shot_ev",
                kind="midrange",
                source_video_id=source_video_id,
                start_frame=420,
                end_frame=445,
                confidence=0.94,
                details={
                    "outcome": "made",
                    "shot_value": 2,
                    "candidate_player_ids": ["red_02"],
                    "candidate_team_ids": ["team_red"],
                },
            )
        ],
    )

    # Play 7: blue_01 assists blue_02 for made 3-pointer
    shot_p7 = GameEventResponse(
        event_id="ev_p7_shot",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id=source_video_id,
        start_frame=470,
        end_frame=500,
        release_frame=482,
        outcome_frame=495,
        team_id="team_blue",
        primary_player_id="blue_02",
        shot_value=3,
        outcome="made",
        status="candidate",
        confidence=0.93,
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p7_shot_ev",
                kind="three_point",
                source_video_id=source_video_id,
                start_frame=470,
                end_frame=500,
                confidence=0.93,
                details={
                    "outcome": "made",
                    "shot_value": 3,
                    "release_beyond_arc": True,
                    "candidate_player_ids": ["blue_02", "blue_01"],
                    "candidate_team_ids": ["team_blue"],
                },
            )
        ],
    )
    assist_p7 = GameEventResponse(
        event_id="ev_p7_ast",
        revision=1,
        event_type="assist",
        source_video_id=source_video_id,
        start_frame=455,
        end_frame=480,
        team_id="team_blue",
        primary_player_id="blue_01",
        secondary_player_id="blue_02",
        status="candidate",
        confidence=0.87,
        related_event_ids=["ev_p7_shot"],
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p7_ast_ev",
                kind="pass",
                source_video_id=source_video_id,
                start_frame=455,
                end_frame=480,
                confidence=0.87,
                details={
                    "candidate_player_ids": ["blue_01", "blue_02"],
                    "candidate_team_ids": ["team_blue"],
                },
            )
        ],
    )

    # Play 8: red_01 misses 2-pt; red_03 offensive rebound
    shot_p8 = GameEventResponse(
        event_id="ev_p8_shot",
        revision=1,
        event_type="field_goal_attempt",
        source_video_id=source_video_id,
        start_frame=530,
        end_frame=555,
        release_frame=540,
        outcome_frame=550,
        team_id="team_red",
        primary_player_id="red_01",
        shot_value=2,
        outcome="missed",
        status="candidate",
        confidence=0.90,
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p8_shot_ev",
                kind="trajectory",
                source_video_id=source_video_id,
                start_frame=530,
                end_frame=555,
                confidence=0.90,
                details={
                    "outcome": "missed",
                    "shot_value": 2,
                    "candidate_player_ids": ["red_01"],
                    "candidate_team_ids": ["team_red"],
                },
            )
        ],
    )
    reb_p8 = GameEventResponse(
        event_id="ev_p8_reb",
        revision=1,
        event_type="rebound",
        source_video_id=source_video_id,
        start_frame=551,
        end_frame=570,
        team_id="team_red",
        primary_player_id="red_03",
        rebound_type="offensive",
        status="candidate",
        confidence=0.89,
        related_event_ids=["ev_p8_shot"],
        evidence=[
            EventEvidenceResponse(
                evidence_id="ev_p8_reb_ev",
                kind="rebound_control",
                source_video_id=source_video_id,
                start_frame=551,
                end_frame=570,
                confidence=0.89,
                details={
                    "rebound_type": "offensive",
                    "candidate_player_ids": ["red_03"],
                    "candidate_team_ids": ["team_red"],
                },
            )
        ],
    )

    all_candidates = [
        shot_p1,
        assist_p1,
        shot_p2,
        reb_p2,
        shot_p3,
        blk_p3,
        reb_p3,
        to_p4,
        stl_p4,
        shot_p4,
        shot_p5_a,
        reb_p5,
        shot_p5_b,
        shot_p6,
        shot_p7,
        assist_p7,
        shot_p8,
        reb_p8,
    ]

    # Build strict truth events
    strict_truth: list[StrictEvent] = []
    for ev in all_candidates:
        center = (ev.start_frame + ev.end_frame) // 2
        strict_truth.append(
            StrictEvent(
                event_id=ev.event_id,
                event_type=ev.event_type,
                source_video_id=ev.source_video_id,
                center_frame=center,
                primary_player_id=ev.primary_player_id,
                secondary_player_id=ev.secondary_player_id,
                team_id=ev.team_id,
                outcome=ev.outcome,
                shot_value=ev.shot_value,
            )
        )

    # Expected player box scores
    expected_players: dict[str, ExpectedPlayerBoxScore] = {
        "red_01": ExpectedPlayerBoxScore(
            player_id="red_01",
            team_id="team_red",
            points=2,
            field_goals_made=1,
            field_goals_attempted=2,
            two_pt_made=1,
            two_pt_attempted=2,
            three_pt_made=0,
            three_pt_attempted=0,
            offensive_rebounds=0,
            defensive_rebounds=0,
            rebounds=0,
            assists=1,
            blocks=0,
            steals=1,
            turnovers=0,
        ),
        "red_02": ExpectedPlayerBoxScore(
            player_id="red_02",
            team_id="team_red",
            points=5,
            field_goals_made=2,
            field_goals_attempted=2,
            two_pt_made=1,
            two_pt_attempted=1,
            three_pt_made=1,
            three_pt_attempted=1,
            offensive_rebounds=0,
            defensive_rebounds=0,
            rebounds=0,
            assists=0,
            blocks=0,
            steals=0,
            turnovers=0,
        ),
        "red_03": ExpectedPlayerBoxScore(
            player_id="red_03",
            team_id="team_red",
            points=0,
            field_goals_made=0,
            field_goals_attempted=1,
            two_pt_made=0,
            two_pt_attempted=1,
            three_pt_made=0,
            three_pt_attempted=0,
            offensive_rebounds=1,
            defensive_rebounds=1,
            rebounds=2,
            assists=0,
            blocks=0,
            steals=0,
            turnovers=0,
        ),
        "blue_01": ExpectedPlayerBoxScore(
            player_id="blue_01",
            team_id="team_blue",
            points=0,
            field_goals_made=0,
            field_goals_attempted=2,
            two_pt_made=0,
            two_pt_attempted=1,
            three_pt_made=0,
            three_pt_attempted=1,
            offensive_rebounds=0,
            defensive_rebounds=1,
            rebounds=1,
            assists=1,
            blocks=0,
            steals=0,
            turnovers=0,
        ),
        "blue_02": ExpectedPlayerBoxScore(
            player_id="blue_02",
            team_id="team_blue",
            points=3,
            field_goals_made=1,
            field_goals_attempted=1,
            two_pt_made=0,
            two_pt_attempted=0,
            three_pt_made=1,
            three_pt_attempted=1,
            offensive_rebounds=0,
            defensive_rebounds=0,
            rebounds=0,
            assists=0,
            blocks=0,
            steals=0,
            turnovers=1,
        ),
        "blue_03": ExpectedPlayerBoxScore(
            player_id="blue_03",
            team_id="team_blue",
            points=2,
            field_goals_made=1,
            field_goals_attempted=1,
            two_pt_made=1,
            two_pt_attempted=1,
            three_pt_made=0,
            three_pt_attempted=0,
            offensive_rebounds=1,
            defensive_rebounds=0,
            rebounds=1,
            assists=0,
            blocks=1,
            steals=0,
            turnovers=0,
        ),
    }

    # Expected team totals
    expected_team_points = {
        "team_red": 7,
        "team_blue": 5,
    }

    # Prepare dummy video frame provider for all events
    frames_by_event: dict[str, list[np.ndarray]] = {}
    for ev in all_candidates:
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frames_by_event[ev.event_id] = [dummy_frame.copy(), dummy_frame.copy()]

    frame_provider = InMemoryEventFrameProvider(frames_by_event=frames_by_event)

    return {
        "source_video_id": source_video_id,
        "candidate_events": all_candidates,
        "ground_truth_events": strict_truth,
        "expected_players": expected_players,
        "expected_team_points": expected_team_points,
        "frame_provider": frame_provider,
    }
