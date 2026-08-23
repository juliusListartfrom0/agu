import json
from pathlib import Path

from app import cli


def test_analyze_preset_builds_accurate_payload(monkeypatch, capsys) -> None:
    captured = {}

    def fake_request(method, url, payload=None):
        captured["method"] = method
        captured["url"] = url
        captured["payload"] = payload
        return {"task_id": "task-1", "status": "pending", "message": "ok"}

    monkeypatch.setattr(cli, "_request_json", fake_request)

    code = cli.main(["analyze", "--video", "examples/lebron_shoots.mp4", "--preset", "accurate", "--summary"])

    assert code == 0
    assert captured["method"] == "POST"
    assert captured["payload"]["video_path"] == "examples/lebron_shoots.mp4"
    assert captured["payload"]["vlm_mode"] == "low-confidence"
    assert captured["payload"]["tracker_backend"] == "botsort"
    assert captured["payload"]["yolo_reid_enabled"] is True
    assert captured["payload"]["segment_duration_sec"] == 30.0
    assert captured["payload"]["segment_overlap_sec"] == 3.0
    assert captured["payload"]["vlm_audit_frames"] == 4
    assert captured["payload"]["scoreboard_audit"] is True
    assert captured["payload"]["scoreboard_audit_max_frames"] == 6
    assert "task-1" in capsys.readouterr().out


def test_analyze_explicit_args_override_preset(monkeypatch) -> None:
    captured = {}

    def fake_request(method, url, payload=None):
        captured["payload"] = payload
        return {"task_id": "task-1", "status": "pending", "message": "ok"}

    monkeypatch.setattr(cli, "_request_json", fake_request)

    code = cli.main(
        [
            "analyze",
            "--video",
            "examples/lebron_shoots.mp4",
            "--preset",
            "vlm-full",
            "--vlm-mode",
            "off",
            "--no-vlm-audit",
            "--max-segments",
            "1",
        ]
    )

    assert code == 0
    assert captured["payload"]["vlm_mode"] == "off"
    assert captured["payload"]["vlm_audit"] is False
    assert captured["payload"]["max_segments"] == 1


def test_status_defaults_to_compact_summary(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "_request_json",
        lambda method, url, payload=None: {
            "task_id": "task-1",
            "status": "completed",
            "progress": 100,
            "result": {"summary": {"clip_count": 2}, "long_video": {"segments": []}},
        },
    )

    code = cli.main(["status", "task-1"])

    assert code == 0
    output = capsys.readouterr().out
    assert "clip_count" in output
    assert "records" not in output


def test_status_compact_summary_includes_player_identity_and_statistics(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "_request_json",
        lambda method, url, payload=None: {
            "task_id": "task-2",
            "status": "completed",
            "progress": 100,
            "result": {
                "summary": {"clip_count": 3},
                "long_video": {
                    "segments": [{"segment_id": "segment-1"}],
                    "players": [
                        {
                            "player_id": "player_001",
                            "global_player_id": "player_001",
                            "identity_method": "gallery_match",
                            "identity_confidence": 0.91,
                            "segments_seen": 2,
                            "clip_count": 3,
                            "action_counts": {"shoot": 2},
                            "statistics": {
                                "points": 3,
                                "shot_attempts": 2,
                                "point_candidate_count": 1,
                                "assists": 1,
                                "rebounds": 0,
                                "blocks": 0,
                                "steals": 0,
                                "confidence": 0.74,
                                "method": "fused",
                                "status": "candidate",
                                "estimated_fields": ["points"],
                                "candidate_fields": ["shot_attempts"],
                                "event_candidate_counts": {"rebound_candidate": 1},
                                "event_candidate_details": [
                                    {
                                        "event_type": "rebound_candidate",
                                        "segment_id": 3,
                                        "start_frame": 120,
                                        "end_frame": 156,
                                        "confidence": 0.35,
                                        "status": "candidate_requires_miss_and_ball_confirmation",
                                        "owner_global_player_id": "player_001",
                                        "owner_local_player_ids": ["segment_3:player_4"],
                                        "owner_rank": 1,
                                        "owner_score": 0.81,
                                        "owner_clip_count": 11,
                                        "owner_action_match_count": 9,
                                        "owner_nearest_frame_gap": 0,
                                        "evidence": ["evidence-1", "evidence-2", "evidence-3", "evidence-4", "evidence-5", "evidence-6", "evidence-7"],
                                    }
                                ],
                            },
                        }
                    ],
                    "raw_response": {"secret": "omit"},
                },
            },
        },
    )

    code = cli.main(["status", "task-2"])

    assert code == 0
    output = capsys.readouterr().out
    payload = json.loads(output)
    player = payload["players"][0]
    assert player["global_player_id"] == "player_001"
    assert player["identity_method"] == "gallery_match"
    assert player["statistics"]["shot_attempts"] == 2
    assert player["statistics"]["point_candidate_count"] == 1
    assert player["statistics"]["status"] == "candidate"
    assert player["statistics"]["candidate_fields"] == ["shot_attempts"]
    assert player["statistics"]["event_candidate_counts"] == {"rebound_candidate": 1}
    details = player["statistics"]["event_candidate_details"]
    assert len(details) == 1
    assert details[0]["event_type"] == "rebound_candidate"
    assert details[0]["start_frame"] == 120
    assert details[0]["end_frame"] == 156
    assert details[0]["owner_score"] == 0.81
    assert details[0]["owner_local_player_ids"] == ["segment_3:player_4"]
    assert details[0]["evidence"] == [
        "evidence-1",
        "evidence-2",
        "evidence-3",
        "evidence-4",
        "evidence-5",
        "evidence-6",
    ]
    assert "records" not in output
    assert "raw_response" not in output


def test_status_compact_summary_maps_top_level_event_candidates_to_owner(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "_request_json",
        lambda method, url, payload=None: {
            "task_id": "task-3",
            "status": "completed",
            "progress": 100,
            "result": {
                "long_video": {
                    "players": [
                        {
                            "global_player_id": "player_002",
                            "statistics": {},
                        }
                    ],
                    "event_candidates": [
                        {
                            "event_type": "steal_candidate",
                            "segment_id": 4,
                            "start_frame": 400,
                            "end_frame": 439,
                            "confidence": 0.3,
                            "method": "possession_switch_pressure_candidate_v1",
                            "status": "candidate_requires_ball_touch_confirmation",
                            "evidence": ["possession switched"],
                            "owner_candidates": [
                                {
                                    "global_player_id": "player_002",
                                    "local_player_ids": ["segment_4:player_2"],
                                    "rank": 1,
                                    "score": 0.77,
                                    "clip_count": 8,
                                    "action_match_count": 6,
                                    "avg_confidence": 0.68,
                                    "nearest_frame_gap": 1,
                                    "evidence": ["pressure action"],
                                }
                            ],
                        }
                    ],
                }
            },
        },
    )

    assert cli.main(["status", "task-3"]) == 0
    payload = json.loads(capsys.readouterr().out)
    detail = payload["players"][0]["statistics"]["event_candidate_details"][0]
    assert detail["event_type"] == "steal_candidate"
    assert detail["start_frame"] == 400
    assert detail["owner_global_player_id"] == "player_002"
    assert detail["owner_score"] == 0.77


def test_evaluate_cli_writes_outputs(tmp_path: Path, capsys) -> None:
    analysis_json = tmp_path / "analysis.json"
    analysis_json.write_text(
        '{"records":[{"start_frame":10,"end_frame":20,"global_player_id":"player_001",'
        '"final":{"action":"shoot","confidence":0.9,"source":"r2plus1d"}}]}',
        encoding="utf-8",
    )
    events_csv = tmp_path / "events.csv"
    events_csv.write_text(
        "event_id,event_type,center_frame,global_player_id\n"
        "e1,shot_attempt,15,player_001\n",
        encoding="utf-8",
    )
    output_json = tmp_path / "eval.json"
    output_md = tmp_path / "eval.md"

    code = cli.main(
        [
            "evaluate",
            "--analysis-json",
            str(analysis_json),
            "--events-csv",
            str(events_csv),
            "--require-player",
            "--output-json",
            str(output_json),
            "--output-md",
            str(output_md),
        ]
    )

    assert code == 0
    assert output_json.exists()
    assert output_md.exists()
    assert "f1" in capsys.readouterr().out
