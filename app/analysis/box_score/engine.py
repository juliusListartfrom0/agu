"""Technical statistics engine for basketball match video analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from app.analysis.box_score.frame_provider import InMemoryEventFrameProvider, VideoEventFrameProvider
from app.analysis.box_score.ledger import EventLedger
from app.analysis.box_score.vlm_auditor import build_box_score_reviewer
from app.analysis.game_state.candidates import (
    LegacyAnalysisCandidateConfig,
    ShotCandidateConfig,
    link_causal_candidate_relations,
    merge_temporal_review_candidates,
    propose_legacy_analysis_candidates,
    propose_shot_and_rebound_candidates,
)
from app.analysis.official_inference import (
    adjudicate_official_candidates,
)
from app.analysis.schemas import (
    AnalysisRecordResponse,
    GameEventResponse,
    LongVideoAnalysisResponse,
    LongVideoPlayerSummaryResponse,
    OfficialBoxScoreResponse,
    OfficialPlayerBoxScoreResponse,
    PerceptionDetectionResponse,
    PlayerBoxScoreEstimateResponse,
)
from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class TechnicalStatisticsEngine:
    """End-to-end engine producing verified basketball box scores from video and model outputs."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def generate_box_score(
        self,
        *,
        video_path: Optional[str | Path] = None,
        records: Sequence[AnalysisRecordResponse] = (),
        long_video_response: Optional[LongVideoAnalysisResponse] = None,
        candidate_events: Optional[Sequence[GameEventResponse]] = None,
        perception_detections: Optional[Sequence[PerceptionDetectionResponse]] = None,
        vlm_mode: str = "low-confidence",
        force_rule_fallback: bool = False,
        minimum_confidence: Optional[float] = None,
        ruleset: Optional[str] = None,
        source_video_id: str = "video_001",
        frame_provider: Optional[Callable[[GameEventResponse], Sequence[np.ndarray]]] = None,
        expected_team_points: Optional[Mapping[str, int]] = None,
        fps: float = 30.0,
        player_id_map: Optional[Mapping[str, str]] = None,
        team_id_map: Optional[Mapping[str, str]] = None,
        **kwargs: Any,
    ) -> OfficialBoxScoreResponse:
        """Adjudicate candidates and generate a verified official box score."""
        # 1. Resolve candidates
        if candidate_events is not None:
            candidates = list(candidate_events)
        else:
            candidates = self._propose_candidates(
                records=records,
                long_video_response=long_video_response,
                perception_detections=perception_detections,
                source_video_id=source_video_id,
            )

        if candidates:
            if player_id_map or team_id_map:
                p_map = player_id_map or {}
                t_map = team_id_map or {}
                remapped = []
                for c in candidates:
                    new_p = p_map.get(c.primary_player_id, c.primary_player_id)
                    new_s = p_map.get(c.secondary_player_id, c.secondary_player_id) if c.secondary_player_id else None
                    new_t = t_map.get(c.team_id, c.team_id)
                    remapped.append(
                        c.model_copy(
                            update={
                                "primary_player_id": new_p,
                                "secondary_player_id": new_s,
                                "team_id": new_t,
                            }
                        )
                    )
                candidates = remapped
            candidates = link_causal_candidate_relations(candidates, max_gap_frames=180)

        # 2. Setup frame provider
        resolved_frame_provider = frame_provider
        if resolved_frame_provider is None:
            if video_path is not None and Path(video_path).is_file():
                try:
                    resolved_frame_provider = VideoEventFrameProvider(video_path, sample_fps=4.0)
                except Exception as exc:
                    logger.warning("Could not create VideoEventFrameProvider: %s; using in-memory provider", exc)
                    resolved_frame_provider = InMemoryEventFrameProvider()
            else:
                resolved_frame_provider = InMemoryEventFrameProvider()

        # 3. Setup reviewer
        min_conf = minimum_confidence if minimum_confidence is not None else self.settings.box_score_min_confidence
        use_fallback = force_rule_fallback or (vlm_mode == "off")
        reviewer = build_box_score_reviewer(
            self.settings,
            force_rule_fallback=use_fallback,
        )

        # 4. Adjudicate candidates
        ledger = EventLedger(candidates)
        if candidates:
            logger.info("Adjudicating %d candidates for box score...", len(candidates))
            adjudicate_official_candidates(
                candidates,
                reviewer=reviewer,
                frame_provider=resolved_frame_provider,
                minimum_confidence=min_conf,
                ledger=ledger,
            )

        # 5. Aggregate official box score from ledger
        effective_ruleset = ruleset or self.settings.box_score_ruleset
        box_score = ledger.aggregate(
            expected_team_points=expected_team_points,
            ruleset=effective_ruleset,
        )
        logger.info(
            "Generated box score: status=%s, players=%d, accepted_events=%d",
            box_score.status,
            len(box_score.players),
            len(box_score.accepted_event_ids),
        )
        return box_score

    def enrich_player_summaries(
        self,
        player_summaries: Sequence[LongVideoPlayerSummaryResponse],
        box_score: OfficialBoxScoreResponse,
    ) -> list[LongVideoPlayerSummaryResponse]:
        """Update player statistics in long video summaries with verified box score metrics."""
        stats_by_id: dict[str, OfficialPlayerBoxScoreResponse] = {}
        for p in box_score.players:
            stats_by_id[p.player_id] = p

        enriched: list[LongVideoPlayerSummaryResponse] = []
        for player in player_summaries:
            target_id = player.global_player_id or str(player.player_id)
            matched = stats_by_id.get(target_id)
            if matched is None and player.local_player_ids:
                for local_id in player.local_player_ids:
                    if local_id in stats_by_id:
                        matched = stats_by_id[local_id]
                        break

            if matched is not None:
                notes = list(player.statistics.notes)
                notes.append(
                    f"Official box score confirmed: {matched.points} PTS "
                    f"({matched.field_goals_made}/{matched.field_goals_attempted} FG, "
                    f"{matched.three_pt_made}/{matched.three_pt_attempted} 3PT, "
                    f"{matched.rebounds} REB, {matched.assists} AST, "
                    f"{matched.steals} STL, {matched.blocks} BLK)"
                )
                updated_stats = PlayerBoxScoreEstimateResponse(
                    points=matched.points,
                    shot_attempts=matched.field_goals_attempted,
                    point_candidate_count=matched.field_goals_attempted,
                    assists=matched.assists,
                    rebounds=matched.rebounds,
                    blocks=matched.blocks,
                    steals=matched.steals,
                    confidence=0.90,
                    method="vlm_adjudicated_box_score_v1",
                    status="official_confirmed",
                    estimated_fields=[],
                    candidate_fields=[],
                    event_candidate_counts=player.statistics.event_candidate_counts,
                    event_candidate_details=player.statistics.event_candidate_details,
                    notes=notes,
                )
                enriched.append(player.model_copy(update={"statistics": updated_stats}))
            else:
                enriched.append(player)
        return enriched

    def _propose_candidates(
        self,
        *,
        records: Sequence[AnalysisRecordResponse],
        long_video_response: Optional[LongVideoAnalysisResponse],
        perception_detections: Optional[Sequence[PerceptionDetectionResponse]],
        source_video_id: str,
    ) -> list[GameEventResponse]:
        """Propose candidates from action records, long-video candidates, or detections."""
        candidate_groups: list[list[GameEventResponse]] = []

        # From perception detections
        if perception_detections:
            p_candidates = propose_shot_and_rebound_candidates(
                perception_detections,
                source_video_id=source_video_id,
                config=ShotCandidateConfig(),
            )
            if p_candidates:
                candidate_groups.append(p_candidates)

        # From legacy action records & long video
        analysis_payload: dict[str, Any] = {
            "records": [r.model_dump(mode="json") for r in records],
        }
        if long_video_response is not None:
            analysis_payload["long_video"] = long_video_response.model_dump(mode="json")

        legacy_candidates = propose_legacy_analysis_candidates(
            analysis_payload,
            source_video_id=source_video_id,
            config=LegacyAnalysisCandidateConfig(),
        )
        if legacy_candidates:
            candidate_groups.append(legacy_candidates)

        if not candidate_groups:
            return []

        return merge_temporal_review_candidates(candidate_groups, max_center_gap_frames=45)
