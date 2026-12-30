"""Adapters for existing AGU perception. Results are leads, never ledger writes."""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
from pathlib import Path
from threading import Lock

from pydantic import BaseModel, ConfigDict, Field

from app.analysis.identity_graph import IdentityGraph, IdentityTracklet

from .evidence import decoded
from .facts import Key, Team
from .media import fingerprint


class TrackHint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    team: Team
    source: Key
    actor: Key
    first: int = Field(ge=0)
    stop: int = Field(gt=0)
    jersey: str | None = Field(default=None, pattern=r"^[0-9]{1,3}$")
    jersey_confidence: float = Field(default=0, ge=0, le=1)


def identity_candidates(snapshot, hints: list[TrackHint], *, local_features=None):
    """Optional local-only vectors are consumed in process. Never serialize them via MCP."""
    if not 1 <= len(hints) <= 48:
        raise ValueError("inspect 1..48 track segments at a time")
    allowed = {r["source"] for r in snapshot.timeline}
    bindings = snapshot.report["bindings"]
    graph = IdentityGraph(overlap_tolerance_frames=0)
    tracklets = []
    actors = {}
    overlaps = []
    for n, h in enumerate(hints):
        if h.source not in allowed or not h.first < h.stop <= len(snapshot.indices[h.source].pts):
            raise ValueError("track outside game footage")
        key = h.team + "/" + h.actor
        for i, other in enumerate(hints[:n]):
            if (
                h.source == other.source
                and h.team == other.team
                and max(h.first, other.first) < min(h.stop, other.stop)
            ):
                if (
                    (h.jersey and h.jersey == other.jersey)
                    or key == actors[str(i)]
                    or (bindings.get(key) and bindings[key] == bindings.get(actors[str(i)]))
                ):
                    overlaps.append([i, n])
        actors[str(n)] = key
        feature = local_features(h) if local_features else {}
        tracklets.append(
            IdentityTracklet(
                tracklet_id=str(n),
                team_id=h.team,
                start_frame=h.first,
                end_frame=h.stop,
                source_video_id=h.source,
                jersey_number=h.jersey,
                jersey_confidence=h.jersey_confidence,
                embedding=tuple(feature.get("embedding", ())),
                face_embedding=tuple(feature.get("face_embedding", ())),
                face_embedding_model=feature.get("face_embedding_model"),
                face_quality=feature.get("face_quality", 0.0),
                gallery_person_id=bindings.get(key),
                gallery_confidence=1.0 if key in bindings else 0.0,
            )
        )
    candidates = []
    for match in graph.resolve(tracklets):
        members = sorted({actors[k] for k in match.tracklet_ids})
        candidates.append(
            dict(
                actors=members,
                tracks=[int(k) for k in match.tracklet_ids],
                confirmed_actors=[k for k in members if k in bindings],
                jersey=match.jersey_number,
                review_required=True,
            )
        )
    return dict(revision=snapshot.revision, candidates=candidates, simultaneous_conflicts=overlaps, candidate_only=True)


_ocr_lock = Lock()


def _ocr(payload: bytes):
    # Keep optional OpenCV and PyAV native libraries out of the same process on macOS.
    try:
        run = subprocess.run(
            [sys.executable, "-B", "-m", "app.workflow.ocr_worker"],
            cwd=Path(__file__).resolve().parents[2],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=90,
            check=True,
        )
        return json.loads(run.stdout)
    except subprocess.TimeoutExpired:
        return dict(status="ocr_timeout", reads=[])
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return dict(status="ocr_failed", reads=[])


def scoreboard_candidates(store, game, source, frames, crop=None):
    """OCR left and right as displayed. A change of ends must be checked separately."""
    if not 1 <= len(frames) <= 12 or frames != sorted(set(frames)):
        raise ValueError("select 1..12 ordered distinct scoreboard frames")
    with store.connect() as db:
        path, idx = store.source(db, game, source)
    if frames[0] < 0 or frames[-1] >= len(idx.pts) or idx.seconds(frames[-1]) - idx.seconds(frames[0]) > 130:
        raise ValueError("invalid scoreboard frame range")
    with _ocr_lock, io.BytesIO() as payload:
        for j, frame in decoded(path, idx, frames):
            tile = frame.to_image()
            if crop is not None:
                if len(crop) != 4:
                    raise ValueError("crop is x,y,width,height")
                x, y, w, h = crop
                if x < 0 or y < 0 or min(w, h) <= 0 or x + w > frame.width or y + h > frame.height:
                    raise ValueError("crop outside source")
                tile = tile.crop((x, y, x + w, y + h))
            tile.thumbnail((1280, 720))
            payload.write(struct.pack(">II", tile.width, tile.height))
            payload.write(tile.convert("RGB").tobytes())
        result = _ocr(payload.getvalue())
    if fingerprint(path) != idx.signature:
        raise ValueError("source changed")
    if result["status"] == "complete":
        for j, row in zip(frames, result["reads"], strict=True):
            row.update(frame=j, pts=idx.pts[j])
    return dict(source=source, candidate_only=True, crop=crop, **result)


def shot_candidates(snapshot, source, first, stop, detections):
    """Bridge a local AGU detector output to a single score-change interval."""
    from app.analysis.schemas import GameEventResponse, PerceptionDetectionResponse

    if (
        source not in {s["source"] for s in snapshot.timeline}
        or not 0 <= first < stop <= len(snapshot.indices[source].pts)
        or stop - first > 10000
    ):
        raise ValueError("invalid shot search window")
    parsed = [PerceptionDetectionResponse.model_validate(d) for d in detections]
    if not all(first <= d.frame < stop for d in parsed):
        raise ValueError("detection outside the search window")
    try:
        from app.analysis.scoreboard_causal import attach_scoreboard_causal_evidence
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "cv2", "torch", "scipy"}:
            raise
        return dict(
            source=source,
            first=first,
            stop=stop,
            candidate_only=True,
            status="inference_extra_unavailable",
            proposals=[],
            stats={},
        )
    hint = GameEventResponse(
        event_id="window",
        revision=1,
        source_video_id=source,
        start_frame=first,
        end_frame=stop - 1,
        event_type="field_goal_attempt",
    )
    enriched, stats = attach_scoreboard_causal_evidence([hint], parsed)
    return dict(
        source=source,
        first=first,
        stop=stop,
        candidate_only=True,
        status="complete",
        stats=stats,
        proposals=[
            dict(first=e.start_frame, stop=e.end_frame + 1, confidence=e.confidence) for e in enriched[0].evidence
        ],
    )
