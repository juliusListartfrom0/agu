"""Player Highlight Video Generator.

Extracts technical statistics highlight plays (field goals made, assists, blocks, steals)
from match events and cuts annotated clips from raw match videos.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from app.analysis.schemas import GameEventResponse

logger = logging.getLogger("highlight_generator")


@dataclass(frozen=True)
class PlayerHighlightAction:
    """A technical statistics highlight action attributed to a player."""

    action_id: str
    event_id: str
    player_id: str
    team_id: str
    event_type: str
    shot_value: int | None
    action_label: str
    period: int
    elapsed_seconds: float
    game_clock_str: str
    source_video_name: str
    clip_start_sec: float
    clip_end_sec: float
    duration_sec: float
    raw_video_path: str
    details: Mapping[str, Any]


class PlayerHighlightGenerator:
    """Cuts and annotates player highlight videos from raw match footage."""

    def __init__(
        self,
        raw_videos_dir: Path | str,
        output_dir: Path | str = "analysis_outputs/highlights",
        pre_roll_sec: float = 6.0,
        post_roll_sec: float = 3.0,
        render_overlays: bool = True,
    ) -> None:
        self.raw_videos_dir = Path(raw_videos_dir)
        self.output_dir = Path(output_dir)
        self.pre_roll_sec = pre_roll_sec
        self.post_roll_sec = post_roll_sec
        self.render_overlays = render_overlays

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._raw_video_map = self._discover_raw_videos()

    def _discover_raw_videos(self) -> dict[int, Path]:
        """Discovers raw video files in the directory and maps them to Period 1-6."""
        if not self.raw_videos_dir.is_dir():
            return {}
        movs = sorted([f for f in self.raw_videos_dir.glob("*.mov")])
        if not movs:
            movs = sorted([f for f in self.raw_videos_dir.glob("*.mp4")])
        mapping = {}
        for idx, file_path in enumerate(movs, 1):
            mapping[idx] = file_path
        return mapping

    def extract_player_highlights(
        self,
        accepted_events: Sequence[GameEventResponse],
        target_player_id: str | None = None,
        category: str = "offensive",
    ) -> list[PlayerHighlightAction]:
        """Filters positive technical statistics highlight actions from accepted events.

        Args:
            accepted_events: Sequence of official accepted match events.
            target_player_id: Optional specific player ID to filter for.
            category: 'offensive' (scoring + assists, matching highlight_<player>.mov),
                      'defensive' (blocks + steals, matching 防守集锦.mp4), or 'all'.
        """
        actions: list[PlayerHighlightAction] = []
        include_offense = category in {"offensive", "all"}
        include_defense = category in {"defensive", "all"}

        for ev in accepted_events:
            ev_type = ev.event_type
            shot_val = ev.shot_value or 2

            # 1. Field Goal Made
            if include_offense and ev_type == "field_goal_attempt" and ev.outcome == "made":
                p_id = ev.primary_player_id
                if not p_id:
                    continue
                if target_player_id and p_id != target_player_id:
                    continue
                label = f"{shot_val}PT MADE"
                action = self._create_highlight_action(ev, p_id, label, ev_type, shot_val)
                if action:
                    actions.append(action)

            # 2. Assist
            elif include_offense and ev_type == "assist":
                p_id = ev.primary_player_id
                if not p_id:
                    continue
                if target_player_id and p_id != target_player_id:
                    continue
                label = "ASSIST"
                action = self._create_highlight_action(ev, p_id, label, ev_type, None)
                if action:
                    actions.append(action)

            # 3. Block
            elif include_defense and ev_type == "block":
                p_id = ev.primary_player_id
                if not p_id:
                    continue
                if target_player_id and p_id != target_player_id:
                    continue
                label = "BLOCK"
                action = self._create_highlight_action(ev, p_id, label, ev_type, None)
                if action:
                    actions.append(action)

            # 4. Steal
            elif include_defense and ev_type == "steal":
                p_id = ev.primary_player_id
                if not p_id:
                    continue
                if target_player_id and p_id != target_player_id:
                    continue
                label = "STEAL"
                action = self._create_highlight_action(ev, p_id, label, ev_type, None)
                if action:
                    actions.append(action)

        return actions

    def _create_highlight_action(
        self,
        ev: GameEventResponse,
        player_id: str,
        label: str,
        event_type: str,
        shot_val: int | None,
    ) -> PlayerHighlightAction | None:
        period = 1
        mid_frame = ev.outcome_frame or ev.release_frame or ((ev.start_frame + ev.end_frame) // 2)
        elapsed_sec = float(mid_frame) / 30.0
        details: dict[str, Any] = {}

        for evidence in ev.evidence:
            details.update(evidence.details)
            if "period" in evidence.details:
                try:
                    period = int(evidence.details["period"])
                except (ValueError, TypeError):
                    pass
            if "elapsed_seconds" in evidence.details:
                try:
                    elapsed_sec = float(evidence.details["elapsed_seconds"])
                except (ValueError, TypeError):
                    pass

        raw_video = self._raw_video_map.get(period)
        if not raw_video or not raw_video.is_file():
            return None

        clip_start = max(0.0, elapsed_sec - self.pre_roll_sec)
        clip_end = elapsed_sec + self.post_roll_sec
        duration = clip_end - clip_start

        min_part = int(elapsed_sec // 60)
        sec_part = int(elapsed_sec % 60)
        clock_str = f"Q{period} {min_part:02d}:{sec_part:02d}"

        action_id = f"{ev.event_id}_{player_id}_{label.replace(' ', '_')}"

        return PlayerHighlightAction(
            action_id=action_id,
            event_id=ev.event_id,
            player_id=player_id,
            team_id=ev.team_id,
            event_type=event_type,
            shot_value=shot_val,
            action_label=label,
            period=period,
            elapsed_seconds=elapsed_sec,
            game_clock_str=clock_str,
            source_video_name=raw_video.name,
            clip_start_sec=clip_start,
            clip_end_sec=clip_end,
            duration_sec=duration,
            raw_video_path=str(raw_video),
            details=details,
        )

    def generate_player_highlight_video(
        self,
        player_id: str,
        actions: Sequence[PlayerHighlightAction],
        output_filename: str | None = None,
    ) -> Path | None:
        """Cuts action clips and compiles a single player highlight video."""
        if not actions:
            logger.info("No highlight actions found for player %s", player_id)
            return None

        player_dir = self.output_dir / player_id
        player_dir.mkdir(parents=True, exist_ok=True)

        clip_paths: list[Path] = []
        for idx, action in enumerate(actions, 1):
            clip_path = player_dir / f"clip_{idx:02d}_{action.action_label.replace(' ', '_')}.mp4"
            success = self._cut_and_annotate_clip(action, clip_path)
            if success and clip_path.is_file():
                clip_paths.append(clip_path)

        if not clip_paths:
            logger.warning("Failed to generate any clips for %s", player_id)
            return None

        final_name = output_filename or f"agu_highlight_{player_id}.mp4"
        final_video_path = self.output_dir / final_name

        self._concatenate_clips(clip_paths, final_video_path)

        # Write metadata manifest
        manifest_path = self.output_dir / f"agu_highlight_{player_id}_manifest.json"
        manifest = {
            "player_id": player_id,
            "highlight_video": str(final_video_path),
            "action_count": len(actions),
            "actions": [asdict(a) for a in actions],
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        logger.info("Generated highlight video for %s at %s", player_id, final_video_path)
        return final_video_path

    def _cut_and_annotate_clip(
        self,
        action: PlayerHighlightAction,
        output_clip_path: Path,
    ) -> bool:
        """Cuts a video clip and overlays AGU technical statistics badge."""
        cap = cv2.VideoCapture(action.raw_video_path)
        if not cap.isOpened():
            logger.warning("Could not open raw video %s", action.raw_video_path)
            return False

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080

        start_frame = int(action.clip_start_sec * fps)
        end_frame = int(action.clip_end_sec * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_clip_path), fourcc, fps, (w, h))

        curr_frame = start_frame
        while curr_frame <= end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if self.render_overlays:
                self._draw_highlight_badge(frame, action, curr_frame, fps)

            out.write(frame)
            curr_frame += 1

        cap.release()
        out.release()
        return output_clip_path.is_file() and output_clip_path.stat().st_size > 0

    def _draw_highlight_badge(
        self,
        frame: np.ndarray,
        action: PlayerHighlightAction,
        curr_frame: int,
        fps: float,
    ) -> None:
        """Draws clean semi-transparent graphic badge on frame."""
        h, w = frame.shape[:2]

        # Overlay box in top-left
        bx1, by1 = 40, 40
        bx2, by2 = 460, 130

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 165, 255), 2)  # Orange border

        # Action tag color
        badge_color = (0, 255, 128)  # Green for made
        if "BLOCK" in action.action_label:
            badge_color = (255, 128, 0)  # Blue for block
        elif "STEAL" in action.action_label:
            badge_color = (0, 200, 255)  # Yellow for steal
        elif "ASSIST" in action.action_label:
            badge_color = (255, 200, 0)  # Cyan/Sky-blue for assist

        # Text 1: Player Name & Team
        title_text = f"AGU STATS | {action.team_id} {action.player_id}"
        cv2.putText(
            frame,
            title_text,
            (bx1 + 15, by1 + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )

        # Text 2: Action Label & Clock
        action_text = f"{action.action_label}  ({action.game_clock_str})"
        cv2.putText(
            frame,
            action_text,
            (bx1 + 15, by1 + 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            badge_color,
            2,
            cv2.LINE_AA,
        )

    def _concatenate_clips(self, clip_paths: Sequence[Path], output_path: Path) -> bool:
        """Concatenates multiple mp4 clips into a single video."""
        if not clip_paths:
            return False

        # If only one clip, copy or write
        if len(clip_paths) == 1:
            cmd = ["ffmpeg", "-y", "-i", str(clip_paths[0]), "-c", "copy", str(output_path)]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            return output_path.is_file()

        # Build concat list file
        list_file = output_path.parent / f"{output_path.stem}_concat_list.txt"
        with open(list_file, "w", encoding="utf-8") as f:
            for cp in clip_paths:
                f.write(f"file '{cp.resolve()}'\n")

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            str(output_path),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

        if list_file.is_file():
            list_file.unlink()

        return output_path.is_file() and output_path.stat().st_size > 0
