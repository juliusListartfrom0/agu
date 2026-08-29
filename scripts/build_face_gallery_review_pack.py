#!/usr/bin/env python3
"""Build a local, static browser review pack for anonymous face tracks.

The generated HTML never submits data or assigns an identity.  It only helps a
human inspect sampled video frames and download an exhaustive decision JSON
that can later be passed to ``seal_face_gallery_candidate_decisions``.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_roster import FaceDisplayRoster, load_face_display_roster  # noqa: E402

PACK_SCHEMA = "agu.face-gallery-review-pack.v1"
REVIEW_SCHEMA = "agu.face-gallery-candidate-review.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-status", type=Path, required=True)
    parser.add_argument("--candidate-review", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples-per-observation", type=int, default=2)
    parser.add_argument("--crop-margin", type=float, default=0.12)
    return parser.parse_args()


def build_review_pack(
    status_payload: Mapping[str, Any],
    candidate_review: Mapping[str, Any],
    roster: FaceDisplayRoster,
    *,
    output_dir: str | Path,
    max_samples_per_observation: int = 2,
    crop_margin: float = 0.12,
) -> dict[str, Any]:
    """Extract bounded frame evidence and write a review-only HTML package."""

    review_sha = _validated_review_sha(candidate_review)
    if candidate_review.get("review_only") is not True:
        raise ValueError("candidate review must be review-only")
    if candidate_review.get("runtime_consumable") is not False:
        raise ValueError("candidate review must not be runtime-consumable")
    if max_samples_per_observation < 1 or max_samples_per_observation > 4:
        raise ValueError("max samples per observation must be between 1 and 4")
    if not 0.0 <= crop_margin <= 1.0:
        raise ValueError("crop margin must be between 0 and 1")

    result = _analysis_result(status_payload)
    video_value = str(candidate_review.get("video") or result.get("video") or "").strip()
    video_path = Path(video_value).expanduser()
    if not video_path.is_file() or video_path.is_symlink():
        raise ValueError(f"review video must be a regular file: {video_path}")

    segments = _segment_start_frames(result)
    fps = float(result.get("long_video", {}).get("fps") or 30.0)
    if fps <= 0.0:
        fps = 30.0
    output_root = Path(output_dir).expanduser()
    frames_dir = output_root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    observations: list[dict[str, Any]] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"unable to open review video: {video_path}")
        for index, raw_observation in enumerate(candidate_review.get("observations") or [], start=1):
            observation = _build_observation(
                raw_observation,
                index=index,
                cap=cap,
                segments=segments,
                fps=fps,
                frames_dir=frames_dir,
                max_samples=max_samples_per_observation,
                crop_margin=crop_margin,
                roster=roster,
            )
            observations.append(observation)
    finally:
        cap.release()

    payload: dict[str, Any] = {
        "schema_version": PACK_SCHEMA,
        "review_only": True,
        "runtime_consumable": False,
        "identity_verified": False,
        "candidate_review_sha256": review_sha,
        "video_basename": video_path.name,
        "gallery_sha256": candidate_review.get("gallery_sha256"),
        "observation_count": len(observations),
        "observation_with_images": sum(bool(item["images"]) for item in observations),
        "observations": observations,
        "notes": [
            "Frames and candidate scores are review evidence only; they do not assign identity.",
            "Download decisions and pass them through the hash-bound sealing command before use.",
            "This pack performs no external network requests and does not modify the runtime gallery.",
            "The generated manifest and service worker support offline browser/PWA review after local serving.",
        ],
    }
    asset_paths = ["./index.html", "./review-pack.json", "./manifest.webmanifest", "./service-worker.js"]
    asset_paths.extend(
        f"./{item[key]}"
        for observation in observations
        for item in observation["images"]
        for key in ("context", "player_crop")
    )
    payload["pwa_enabled"] = True
    payload["offline_asset_count"] = len(set(asset_paths))
    (output_root / "review-pack.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_root / "index.html").write_text(_render_html(payload, roster), encoding="utf-8")
    _write_pwa_assets(output_root, review_sha, sorted(set(asset_paths)))
    return payload


def _build_observation(
    raw_observation: Mapping[str, Any],
    *,
    index: int,
    cap: cv2.VideoCapture,
    segments: Mapping[int, int],
    fps: float,
    frames_dir: Path,
    max_samples: int,
    crop_margin: float,
    roster: FaceDisplayRoster,
) -> dict[str, Any]:
    segment_value = raw_observation.get("segment_id")
    segment_id = int(segment_value) if segment_value is not None else 0
    start_frame = segments.get(segment_id)
    if start_frame is None:
        raise ValueError(f"candidate observation references unknown segment: {segment_id}")
    boxes = [box for box in raw_observation.get("sampled_boxes") or [] if isinstance(box, Mapping)]
    selected_boxes = _select_boxes(boxes, max_samples)
    images: list[dict[str, Any]] = []
    for image_index, box in enumerate(selected_boxes, start=1):
        global_frame = _resolve_global_frame(box, start_frame=start_frame, fps=fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, global_frame)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        crop, clipped_box = _crop_box(frame, box, crop_margin)
        if crop is None or crop.size == 0:
            continue
        stem = f"observation-{index:03d}-{image_index:02d}"
        full_path = frames_dir / f"{stem}-context.jpg"
        crop_path = frames_dir / f"{stem}-player.jpg"
        context = frame.copy()
        x1, y1, x2, y2 = clipped_box
        cv2.rectangle(context, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(
            context,
            f"obs {index:03d} frame {global_frame}",
            (max(5, x1), max(28, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        if not cv2.imwrite(str(full_path), context, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise ValueError(f"unable to write review context image: {full_path}")
        if not cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise ValueError(f"unable to write review crop image: {crop_path}")
        images.append(
            {
                "context": str(full_path.relative_to(frames_dir.parent)),
                "player_crop": str(crop_path.relative_to(frames_dir.parent)),
                "global_frame": global_frame,
                "time_sec": global_frame / fps,
            }
        )

    candidates = [
        {
            "person_id": str(item.get("person_id") or ""),
            "display_name": roster.get(str(item.get("person_id") or ""))
            or item.get("display_name"),
            "similarity": item.get("similarity"),
            "margin": item.get("margin"),
        }
        for item in (raw_observation.get("candidates") or [])
        if isinstance(item, Mapping) and roster.get(str(item.get("person_id") or "")) is not None
    ]
    local_player_id = str(raw_observation.get("local_player_id") or "").strip()
    if not local_player_id:
        raise ValueError("candidate observation local_player_id is required")
    return {
        "observation_key": f"{segment_id}/{local_player_id}",
        "local_player_id": local_player_id,
        "segment_id": segment_id,
        "start_sec": raw_observation.get("start_sec"),
        "end_sec": raw_observation.get("end_sec"),
        "runtime_gallery_match_status": raw_observation.get("runtime_gallery_match_status"),
        "runtime_gallery_match_reason": raw_observation.get("runtime_gallery_match_reason"),
        "face_sample_count": raw_observation.get("face_sample_count"),
        "face_embedding_quality": raw_observation.get("face_embedding_quality"),
        "candidates": candidates,
        "images": images,
        "default_decision": "unresolved",
    }


def _resolve_global_frame(box: Mapping[str, Any], *, start_frame: int, fps: float) -> int:
    """Resolve a source-video frame from a persisted sample box.

    Segmented analysis may downsample frames for tracking, so ``frame`` can be
    an index in the sampled stream rather than a source-video frame. The
    service persists a global ``time_sec`` for each box; prefer it whenever it
    is finite and fall back to the legacy segment-local frame convention for
    older artifacts.
    """

    raw_time = box.get("time_sec")
    try:
        time_sec = float(raw_time)
    except (TypeError, ValueError):
        time_sec = math.nan
    if math.isfinite(time_sec) and time_sec >= 0.0 and fps > 0.0:
        return max(0, int(round(time_sec * fps)))
    try:
        local_frame = int(round(float(box.get("frame") or 0.0)))
    except (TypeError, ValueError):
        local_frame = 0
    return max(0, start_frame + local_frame)


def _select_boxes(boxes: Sequence[Mapping[str, Any]], maximum: int) -> list[Mapping[str, Any]]:
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda item: float(item.get("frame") or 0.0))
    if len(ordered) <= maximum:
        return ordered
    if maximum == 1:
        return [ordered[len(ordered) // 2]]
    indexes = [round(index * (len(ordered) - 1) / (maximum - 1)) for index in range(maximum)]
    return [ordered[index] for index in indexes]


def _crop_box(
    frame: Any, box: Mapping[str, Any], margin: float
) -> tuple[Any | None, tuple[int, int, int, int]]:
    height, width = frame.shape[:2]
    x = float(box.get("x") or 0.0)
    y = float(box.get("y") or 0.0)
    box_width = max(1.0, float(box.get("w") or 0.0))
    box_height = max(1.0, float(box.get("h") or 0.0))
    x1 = max(0, int(round(x - box_width * margin)))
    y1 = max(0, int(round(y - box_height * margin)))
    x2 = min(width, int(round(x + box_width * (1.0 + margin))))
    y2 = min(height, int(round(y + box_height * (1.0 + margin))))
    if x2 <= x1 or y2 <= y1:
        return None, (x1, y1, x2, y2)
    return frame[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def _segment_start_frames(result: Mapping[str, Any]) -> dict[int, int]:
    segments = result.get("long_video", {}).get("segments") or []
    output: dict[int, int] = {}
    for raw in segments:
        if not isinstance(raw, Mapping) or raw.get("segment_id") is None:
            continue
        output[int(raw["segment_id"])] = int(raw.get("start_frame") or 0)
    return output


def _analysis_result(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    result = payload.get("result") if payload.get("status") == "completed" else payload
    if not isinstance(result, Mapping):
        raise ValueError("analysis status must contain a completed result")
    return result


def _validated_review_sha(payload: Mapping[str, Any]) -> str:
    if payload.get("schema_version") != REVIEW_SCHEMA:
        raise ValueError("unsupported candidate review schema")
    claimed = str(payload.get("review_sha256") or "").strip().lower()
    expected = _canonical_sha256({**dict(payload), "review_sha256": ""})
    if not claimed or claimed != expected:
        raise ValueError("candidate review hash mismatch")
    return claimed


def _render_html(payload: Mapping[str, Any], roster: FaceDisplayRoster) -> str:
    roster_options = "".join(
        f'<option value="{html.escape(person_id, quote=True)}">'
        f"{html.escape(display_name)} ({html.escape(person_id)})</option>"
        for person_id, display_name in sorted(roster.display_names.items())
    )
    cards: list[str] = []
    for index, observation in enumerate(payload["observations"], start=1):
        images = "".join(
            f'<a href="{html.escape(item["player_crop"], quote=True)}">'
            f'<img src="{html.escape(item["context"], quote=True)}" loading="lazy" '
            f'alt="observation {index} context frame {item["global_frame"]}"></a>'
            for item in observation["images"]
        ) or "<em>没有可读取的采样帧</em>"
        candidates = "<br>".join(
            f"{html.escape(str(item.get('display_name') or item['person_id']))}: "
            f"sim={float(item['similarity']):.3f}, margin={float(item['margin']):.3f}"
            for item in observation["candidates"]
        ) or "无候选"
        card_id = f"row-{index}"
        cards.append(
            f'<article class="card" id="{card_id}" data-index="{index - 1}">'
            f"<h2>#{index:03d} {html.escape(observation['local_player_id'])}</h2>"
            f"<p>时间 {observation['start_sec']:.2f}s–{observation['end_sec']:.2f}s；"
            f"状态 {html.escape(str(observation['runtime_gallery_match_status']))}；"
            f"质量 {float(observation['face_embedding_quality'] or 0):.3f}</p>"
            f'<div class="images">{images}</div>'
            f'<p class="candidates"><strong>模型候选：</strong><br>{candidates}</p>'
            f'<label>决策 <select class="decision">'
            f'<option value="unresolved">未决</option>'
            f'<option value="rejected">拒绝</option>'
            f'<option value="confirmed">确认</option>'
            f'</select></label> '
            f'<label>姓名 <select class="person" disabled>'
            f'<option value="">—</option>{roster_options}</select></label> '
            f'<input class="note" placeholder="审核备注（可选）" size="32">'
            "</article>"
        )
    data_json = json.dumps(
        {
            "candidate_review_sha256": payload["candidate_review_sha256"],
            "observations": [
                {
                    "local_player_id": item["local_player_id"],
                    "segment_id": item["segment_id"],
                }
                for item in payload["observations"]
            ],
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="manifest" href="manifest.webmanifest">
<title>AGU Face Gallery Review Pack</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:24px;background:#f5f6f8;color:#202124}}
.toolbar{{position:sticky;top:0;background:white;padding:14px;border:1px solid #ddd;border-radius:10px;z-index:2}}
.card{{background:white;border:1px solid #ddd;border-radius:10px;padding:14px;margin:16px 0;box-shadow:0 1px 2px #0001}}
.images{{display:flex;gap:10px;flex-wrap:wrap}} .images img{{max-width:420px;max-height:240px;object-fit:contain;background:#222}}
.candidates{{background:#fff8dc;padding:8px}} select,input,button{{font-size:15px;padding:6px;margin:4px}} button{{cursor:pointer}}
.muted{{color:#5f6368}} .confirmed{{border-color:#2e7d32}}
</style></head><body>
<div class="toolbar"><h1>AGU 人脸候选人工复核</h1>
<p class="muted">仅供人工查看；不会联网、不会自动命名、不会修改运行时 gallery。候选复核 hash：<code>{html.escape(str(payload['candidate_review_sha256']))}</code></p>
<label>审核人 <input id="reviewer" placeholder="必填"></label>
<button id="download">下载决策 JSON</button>
<span id="count" class="muted"></span></div>
<main>{''.join(cards)}</main>
<script>
const base = {data_json};
const reviewer = document.getElementById('reviewer');
const cards = [...document.querySelectorAll('.card')];
function refresh(card) {{
  const decision = card.querySelector('.decision');
  const person = card.querySelector('.person');
  person.disabled = decision.value !== 'confirmed';
  card.classList.toggle('confirmed', decision.value === 'confirmed');
}}
cards.forEach(card => {{ card.querySelector('.decision').addEventListener('change', () => refresh(card)); refresh(card); }});
document.getElementById('count').textContent = `${{cards.length}} 条观察，默认全部未决`;
document.getElementById('download').addEventListener('click', () => {{
  if (!reviewer.value.trim()) {{ alert('请填写审核人'); return; }}
  const observations = cards.map(card => {{
    const decision = card.querySelector('.decision').value;
    const person = card.querySelector('.person').value;
    return {{local_player_id: base.observations[Number(card.dataset.index)].local_player_id,
      segment_id: base.observations[Number(card.dataset.index)].segment_id,
      decision: decision, person_id: decision === 'confirmed' ? (person || null) : null,
      review_note: card.querySelector('.note').value.trim()}};
  }});
  const output = {{schema_version:'agu.face-gallery-candidate-decisions.v1',
    candidate_review_sha256:base.candidate_review_sha256, reviewer:reviewer.value.trim(), observations}};
  const blob = new Blob([JSON.stringify(output, null, 2)], {{type:'application/json'}});
  const link = document.createElement('a'); link.href = URL.createObjectURL(blob);
  link.download = 'candidate-decisions.from-review-pack.json'; link.click(); URL.revokeObjectURL(link.href);
}});
if ('serviceWorker' in navigator) {{
  navigator.serviceWorker.register('./service-worker.js').catch(() => {{}});
}}
</script></body></html>"""


def _write_pwa_assets(output_root: Path, review_sha: str, asset_paths: Sequence[str]) -> None:
    manifest = {
        "name": "AGU 人脸候选人工复核",
        "short_name": "AGU 复核",
        "lang": "zh-CN",
        "start_url": "./index.html",
        "scope": "./",
        "display": "standalone",
        "background_color": "#f5f6f8",
        "theme_color": "#202124",
        "description": "仅用于本地/局域网人工复核，不自动分配球员身份。",
    }
    (output_root / "manifest.webmanifest").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    cache_name = f"agu-face-review-{review_sha[:16]}"
    assets_json = json.dumps(list(asset_paths), ensure_ascii=False)
    service_worker = f"""const CACHE_NAME = {json.dumps(cache_name)};
const ASSETS = {assets_json};
self.addEventListener('install', (event) => {{
  event.waitUntil(caches.open(CACHE_NAME).then((cache) => cache.addAll(ASSETS)));
  self.skipWaiting();
}});
self.addEventListener('activate', (event) => {{
  event.waitUntil(self.clients.claim());
}});
self.addEventListener('fetch', (event) => {{
  if (event.request.method !== 'GET') return;
  event.respondWith(
    caches.match(event.request).then((cached) => cached || fetch(event.request).then((response) => {{
      if (new URL(event.request.url).origin === self.location.origin) {{
        const copy = response.clone();
        caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
      }}
      return response;
    }}))
  );
}});
"""
    (output_root / "service-worker.js").write_text(service_worker, encoding="utf-8")


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    args = parse_args()
    status = json.loads(args.analysis_status.read_text(encoding="utf-8"))
    review = json.loads(args.candidate_review.read_text(encoding="utf-8"))
    roster = load_face_display_roster(args.roster)
    payload = build_review_pack(
        status,
        review,
        roster,
        output_dir=args.output_dir,
        max_samples_per_observation=args.max_samples_per_observation,
        crop_margin=args.crop_margin,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "observation_count": payload["observation_count"],
                "observation_with_images": payload["observation_with_images"],
                "review_only": payload["review_only"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
