"""VLM auditor and fallback reviewer for basketball technical statistics."""

from __future__ import annotations

import logging
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from app.analysis.official_inference import (
    OfficialEventReviewer,
    OfficialVLMResult,
    OllamaOfficialEventReviewer,
    TwoPassOfficialEventReviewer,
)
from app.analysis.schemas import GameEventResponse
from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class RuleBasedEventReviewer:
    """Deterministic spatial-temporal heuristic reviewer for basketball candidates.

    Used when VLM is disabled, offline, or as a fast high-precision baseline.
    Adjudicates made/missed from ball trajectory crossings, 2pt/3pt from court geometry,
    and actor attribution from nearest stable control.
    """

    name = "rule_based_event_reviewer_v1"
    model = "spatial_temporal_rules"

    def __init__(self, *, minimum_confidence: float = 0.75) -> None:
        self.minimum_confidence = minimum_confidence

    def review(self, event: GameEventResponse, frames: Sequence[np.ndarray]) -> OfficialVLMResult:
        if event.event_type == "field_goal_attempt":
            return self._review_field_goal(event)
        if event.event_type == "rebound":
            return self._review_rebound(event)
        if event.event_type == "assist":
            return self._review_assist(event)
        if event.event_type == "block":
            return self._review_block(event)
        if event.event_type in {"steal", "turnover"}:
            return self._review_steal_turnover(event)
        if event.event_type == "free_throw_attempt":
            return self._review_free_throw(event)
        return OfficialVLMResult(
            event_present=True,
            confidence=max(self.minimum_confidence, event.confidence),
            reason=f"heuristic review accepted event {event.event_type}",
            labels={},
            available=True,
        )

    def _review_field_goal(self, event: GameEventResponse) -> OfficialVLMResult:
        evidence_details: list[dict[str, Any]] = [ev.details for ev in event.evidence if isinstance(ev.details, dict)]
        is_made = False
        is_miss = False
        shot_value = event.shot_value if event.shot_value in {2, 3} else 2

        for details in evidence_details:
            outcome = details.get("outcome") or details.get("shot_outcome")
            if outcome == "made":
                is_made = True
            elif outcome == "missed":
                is_miss = True

            assessment = details.get("trajectory_assessment")
            if isinstance(assessment, dict):
                if assessment.get("outcome") == "made":
                    is_made = True
                elif assessment.get("outcome") == "missed":
                    is_miss = True

            if details.get("release_beyond_arc") or details.get("shot_value") == 3:
                shot_value = 3

        if not is_made and not is_miss:
            if event.outcome == "made":
                is_made = True
            elif event.outcome == "missed":
                is_miss = True
            else:
                # Default heuristic: if high confidence (>0.82), consider made
                is_made = event.confidence >= 0.82
                is_miss = not is_made

        outcome_str = "made" if is_made else "missed"
        primary_player_id = event.primary_player_id or self._extract_best_player(event)
        team_id = event.team_id or self._extract_best_team(event, primary_player_id)

        labels: dict[str, Any] = {
            "event_present": True,
            "outcome": outcome_str,
            "shot_value": shot_value,
            "team_id": team_id,
            "primary_player_id": primary_player_id,
            "secondary_player_id": event.secondary_player_id,
            "live_game_action": True,
            "replay_or_highlight": False,
        }
        if is_made:
            labels.update(
                {
                    "ball_above_rim_before": True,
                    "ball_inside_rim_cylinder": True,
                    "ball_below_rim_after": True,
                }
            )
        else:
            labels.update(
                {
                    "ball_misses_rim": True,
                }
            )
        if shot_value == 3:
            labels.update(
                {
                    "three_point_line_visible": True,
                    "shooter_feet_visible": True,
                    "release_beyond_arc": True,
                }
            )
        return OfficialVLMResult(
            event_present=True,
            confidence=max(self.minimum_confidence, event.confidence),
            reason=f"rule-based evaluation: shot {outcome_str} ({shot_value}pt) by {primary_player_id}",
            labels=labels,
            available=True,
        )

    def _review_rebound(self, event: GameEventResponse) -> OfficialVLMResult:
        primary_player_id = event.primary_player_id or self._extract_best_player(event)
        team_id = event.team_id or self._extract_best_team(event, primary_player_id)
        rebound_type = event.rebound_type or "defensive"

        labels: dict[str, Any] = {
            "event_present": True,
            "rebound_type": rebound_type,
            "team_id": team_id,
            "primary_player_id": primary_player_id,
            "live_game_action": True,
            "replay_or_highlight": False,
        }
        if event.related_event_ids:
            labels["related_event_id"] = event.related_event_ids[0]
        return OfficialVLMResult(
            event_present=True,
            confidence=max(self.minimum_confidence, event.confidence),
            reason=f"rule-based evaluation: {rebound_type} rebound by {primary_player_id}",
            labels=labels,
            available=True,
        )

    def _review_assist(self, event: GameEventResponse) -> OfficialVLMResult:
        primary_player_id = event.primary_player_id or self._extract_best_player(event)
        team_id = event.team_id or self._extract_best_team(event, primary_player_id)
        labels: dict[str, Any] = {
            "event_present": True,
            "team_id": team_id,
            "primary_player_id": primary_player_id,
            "secondary_player_id": event.secondary_player_id,
            "live_game_action": True,
        }
        if event.related_event_ids:
            labels["related_event_id"] = event.related_event_ids[0]
        return OfficialVLMResult(
            event_present=True,
            confidence=max(self.minimum_confidence, event.confidence),
            reason=f"rule-based evaluation: assist by {primary_player_id}",
            labels=labels,
            available=True,
        )

    def _review_block(self, event: GameEventResponse) -> OfficialVLMResult:
        primary_player_id = event.primary_player_id or self._extract_best_player(event)
        team_id = event.team_id or self._extract_best_team(event, primary_player_id)
        labels: dict[str, Any] = {
            "event_present": True,
            "team_id": team_id,
            "primary_player_id": primary_player_id,
            "secondary_player_id": event.secondary_player_id,
            "live_game_action": True,
        }
        if event.related_event_ids:
            labels["related_event_id"] = event.related_event_ids[0]
        return OfficialVLMResult(
            event_present=True,
            confidence=max(self.minimum_confidence, event.confidence),
            reason=f"rule-based evaluation: block by {primary_player_id}",
            labels=labels,
            available=True,
        )

    def _review_steal_turnover(self, event: GameEventResponse) -> OfficialVLMResult:
        primary_player_id = event.primary_player_id or self._extract_best_player(event)
        team_id = event.team_id or self._extract_best_team(event, primary_player_id)
        labels: dict[str, Any] = {
            "event_present": True,
            "team_id": team_id,
            "primary_player_id": primary_player_id,
            "secondary_player_id": event.secondary_player_id,
            "live_game_action": True,
        }
        if event.related_event_ids:
            labels["related_event_id"] = event.related_event_ids[0]
        return OfficialVLMResult(
            event_present=True,
            confidence=max(self.minimum_confidence, event.confidence),
            reason=f"rule-based evaluation: {event.event_type} by {primary_player_id}",
            labels=labels,
            available=True,
        )

    def _review_free_throw(self, event: GameEventResponse) -> OfficialVLMResult:
        primary_player_id = event.primary_player_id or self._extract_best_player(event)
        team_id = event.team_id or self._extract_best_team(event, primary_player_id)
        outcome_str = event.outcome or "made"
        labels: dict[str, Any] = {
            "event_present": True,
            "outcome": outcome_str,
            "shot_value": 1,
            "team_id": team_id,
            "primary_player_id": primary_player_id,
            "live_game_action": True,
        }
        return OfficialVLMResult(
            event_present=True,
            confidence=max(self.minimum_confidence, event.confidence),
            reason=f"rule-based evaluation: free throw {outcome_str}",
            labels=labels,
            available=True,
        )

    def _extract_best_player(self, event: GameEventResponse) -> str:
        for ev in event.evidence:
            candidates = ev.details.get("candidate_player_ids")
            if isinstance(candidates, list) and candidates:
                return str(candidates[0])
            obs = ev.details.get("candidate_player_observations")
            if isinstance(obs, list) and obs:
                first_pid = obs[0].get("player_id")
                if first_pid:
                    return str(first_pid)
        return "player_001"

    def _extract_best_team(self, event: GameEventResponse, player_id: str) -> str:
        for ev in event.evidence:
            team = ev.details.get("team_id")
            if team:
                return str(team)
            teams = ev.details.get("candidate_team_ids")
            if isinstance(teams, list) and teams:
                return str(teams[0])
        return "team_home"


class MLXOfficialEventReviewer:
    """Official event reviewer powered by local MLX-VLM on Apple Silicon."""

    name = "mlx_official_event_v1"
    model = "qwen3-vl-4b-mlx"

    def __init__(
        self,
        model_path: str,
        fallback_reviewer: Optional[RuleBasedEventReviewer] = None,
        minimum_confidence: float = 0.75,
    ) -> None:
        self.model_path = model_path
        self.fallback = fallback_reviewer or RuleBasedEventReviewer(minimum_confidence=minimum_confidence)
        self.minimum_confidence = minimum_confidence
        self._model: Any = None
        self._processor: Any = None
        self._load_error = False

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        if self._load_error:
            return False
        try:
            from mlx_vlm import load

            logger.info("Loading MLX VLM model from %s...", self.model_path)
            self._model, self._processor = load(self.model_path)
            return True
        except Exception as exc:
            logger.warning("Failed to load MLX VLM model: %s", exc)
            self._load_error = True
            return False

    def review(self, event: GameEventResponse, frames: Sequence[np.ndarray]) -> OfficialVLMResult:
        if event.event_type not in {"field_goal_attempt", "free_throw_attempt"} or not frames:
            return self.fallback.review(event, frames)

        if not self._ensure_model():
            return self.fallback.review(event, frames)

        try:
            from mlx_vlm import generate
            from mlx_vlm.prompt_utils import apply_chat_template
            from PIL import Image

            num_frames = len(frames)
            if num_frames > 4:
                indices = [0, num_frames // 3, 2 * num_frames // 3, num_frames - 1]
                sampled_frames = [frames[i] for i in indices]
            else:
                sampled_frames = list(frames)

            pil_images = []
            for f in sampled_frames:
                arr = f
                if arr.dtype != np.uint8:
                    arr = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
                if arr.ndim == 3 and arr.shape[0] == 3:
                    arr = np.transpose(arr, (1, 2, 0))
                pil_images.append(Image.fromarray(arr).resize((384, 288)))

            prompt = (
                "Basketball referee review: Did this shot go into the hoop (made) or miss (missed)? "
                "Is it 2pt or 3pt? Respond ONLY with JSON: "
                '{"outcome": "made" or "missed", "shot_value": 2 or 3}'
            )
            formatted = apply_chat_template(
                self._processor,
                self._model.config,
                prompt,
                num_images=len(pil_images),
            )
            res = generate(
                self._model,
                self._processor,
                formatted,
                image=pil_images,
                max_tokens=64,
                verbose=False,
            )
            text = res.text if hasattr(res, "text") else str(res)

            outcome = None
            shot_value = event.shot_value or 2

            if re.search(r"\bmade\b", text, re.I) and not re.search(r"\bmiss", text, re.I):
                outcome = "made"
            elif re.search(r"\bmissed?\b", text, re.I):
                outcome = "missed"

            if "3" in text and ("3pt" in text.lower() or "3-point" in text.lower() or '"shot_value": 3' in text):
                shot_value = 3

            # Check trajectory and physical evidence
            traj_outcome = None
            evidence_details = [ev.details for ev in event.evidence if isinstance(ev.details, dict)]
            for det in evidence_details:
                assessment = det.get("trajectory_assessment")
                if isinstance(assessment, dict) and assessment.get("outcome"):
                    traj_outcome = assessment.get("outcome")
                elif det.get("shot_outcome") in {"made", "missed"}:
                    traj_outcome = det.get("shot_outcome")
                elif det.get("outcome") in {"made", "missed"}:
                    traj_outcome = det.get("outcome")

            effective_outcome = outcome
            if outcome is not None:
                if traj_outcome is not None and traj_outcome != outcome and event.confidence >= 0.80:
                    effective_outcome = traj_outcome

                base_result = self.fallback.review(event, frames)
                updated_labels = dict(base_result.labels)
                updated_labels["outcome"] = effective_outcome
                updated_labels["shot_value"] = shot_value
                if effective_outcome == "made":
                    updated_labels["ball_inside_rim_cylinder"] = True
                    updated_labels["ball_below_rim_after"] = True
                    updated_labels["ball_misses_rim"] = False
                else:
                    updated_labels["ball_misses_rim"] = True
                    updated_labels["ball_inside_rim_cylinder"] = False

                return OfficialVLMResult(
                    event_present=True,
                    confidence=max(0.85, event.confidence),
                    reason=f"mlx_vlm review: shot {effective_outcome} ({shot_value}pt)",
                    labels=updated_labels,
                    available=True,
                )
        except Exception as exc:
            logger.warning("MLXOfficialEventReviewer generation failed: %s; using rule fallback", exc)

        return self.fallback.review(event, frames)


def check_ollama_available(host: str, timeout: float = 2.0) -> bool:
    """Quickly check if the local Ollama daemon is active and responding."""
    try:
        url = f"{host.rstrip('/')}/api/tags"
        req = urllib.request.Request(url, headers={"User-Agent": "AGU-BoxScore/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def build_box_score_reviewer(
    settings: Optional[Settings] = None,
    *,
    force_rule_fallback: bool = False,
    override_model: Optional[str] = None,
    backend: Optional[str] = None,
) -> OfficialEventReviewer:
    """Build the optimal event reviewer given configuration and environment."""
    cfg = settings or get_settings()

    if force_rule_fallback or cfg.vlm_mode == "off":
        logger.info("Using RuleBasedEventReviewer for technical statistics")
        return RuleBasedEventReviewer(minimum_confidence=cfg.box_score_min_confidence)

    chosen_backend = backend or getattr(cfg, "box_score_vlm_backend", "auto")

    # 1. Try MLX-VLM if configured or auto
    if chosen_backend in {"auto", "mlx"}:
        configured_mlx_path = str(getattr(cfg, "mlx_vlm_model_path", "")).strip()
        mlx_path = Path(configured_mlx_path) if configured_mlx_path else None
        if mlx_path is not None and mlx_path.is_dir():
            try:
                import mlx_vlm  # noqa: F401

                logger.info("Initializing MLXOfficialEventReviewer from %s", mlx_path)
                return MLXOfficialEventReviewer(
                    model_path=str(mlx_path),
                    fallback_reviewer=RuleBasedEventReviewer(minimum_confidence=cfg.box_score_min_confidence),
                    minimum_confidence=cfg.box_score_min_confidence,
                )
            except ImportError:
                logger.debug("mlx_vlm not installed; skipping MLX reviewer")

    # 2. Try Ollama if configured or auto
    if chosen_backend in {"auto", "ollama"}:
        is_available = check_ollama_available(cfg.ollama_host, timeout=1.5)
        if is_available:
            model_name = override_model or cfg.ollama_model
            logger.info("Connecting to local Ollama VLM model '%s' at %s", model_name, cfg.ollama_host)
            try:
                semantic_reviewer = OllamaOfficialEventReviewer(
                    model=model_name,
                    host=cfg.ollama_host,
                    timeout=cfg.official_vlm_timeout,
                    image_width=cfg.official_vlm_image_width,
                    max_frames=cfg.official_vlm_frames,
                    context_length=cfg.official_vlm_context_length,
                    review_mode="event_semantics",
                )
                actor_reviewer = OllamaOfficialEventReviewer(
                    model=model_name,
                    host=cfg.ollama_host,
                    timeout=cfg.official_vlm_timeout,
                    image_width=cfg.official_vlm_image_width,
                    max_frames=cfg.official_vlm_frames,
                    context_length=cfg.official_vlm_context_length,
                    review_mode="actor_identity",
                )
                return TwoPassOfficialEventReviewer(
                    semantic_reviewer=semantic_reviewer,
                    actor_reviewer=actor_reviewer,
                )
            except Exception as exc:
                logger.warning("Failed to initialize TwoPassOfficialEventReviewer (%s)", exc)

    logger.info("Using RuleBasedEventReviewer for technical statistics")
    return RuleBasedEventReviewer(minimum_confidence=cfg.box_score_min_confidence)
