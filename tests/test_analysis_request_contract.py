from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.analysis.schemas import AnalysisRequest
from app.analysis.task_manager import TaskManager
from app.dependencies import get_analysis_service, get_task_manager_dep
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Only exercise request validation and dispatch. No weights, inference or media required.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.mp4").touch()
    manager = TaskManager()
    monkeypatch.setitem(app.dependency_overrides, get_analysis_service, lambda: object())
    monkeypatch.setitem(app.dependency_overrides, get_task_manager_dep, lambda: manager)
    monkeypatch.setattr("app.analysis.router.bg_run_analysis", lambda *args: None)
    return TestClient(app)


def test_analysis_request_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError) as exc_info:
        AnalysisRequest(
            video_path="input.mp4",
            vlm_enabled=False,
        )

    assert "vlm_enabled" in str(exc_info.value)


def test_analysis_endpoint_rejects_unknown_fields_before_task_creation(client) -> None:
    response = client.post(
        "/api/v1/analysis/run",
        json={
            "video_path": "input.mp4",
            "vlm_enabled": False,
        },
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(item.get("loc", [])[-1] == "vlm_enabled" for item in detail)


def test_analysis_request_rejects_unsupported_vlm_mode() -> None:
    with pytest.raises(ValidationError) as exc_info:
        AnalysisRequest(
            video_path="input.mp4",
            vlm_mode="disabled",
        )

    assert "vlm_mode" in str(exc_info.value)


def test_analysis_endpoint_rejects_unsupported_vlm_mode_before_task_creation(client) -> None:
    response = client.post(
        "/api/v1/analysis/run",
        json={
            "video_path": "input.mp4",
            "vlm_mode": "disabled",
        },
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(item.get("loc", [])[-1] == "vlm_mode" for item in detail)


def test_analysis_request_accepts_box_score_fields() -> None:
    req = AnalysisRequest(
        video_path="input.mp4",
        enable_box_score=True,
        box_score_ruleset="conservative-amateur-v1",
        box_score_min_confidence=0.85,
    )
    assert req.enable_box_score is True
    assert req.box_score_ruleset == "conservative-amateur-v1"
    assert req.box_score_min_confidence == 0.85


def test_analysis_endpoint_accepts_box_score_fields(client) -> None:
    response = client.post(
        "/api/v1/analysis/run",
        json={
            "video_path": "input.mp4",
            "enable_box_score": True,
            "box_score_ruleset": "conservative-amateur-v1",
            "box_score_min_confidence": 0.85,
        },
    )
    # Status code is 200 (created task) or 202
    assert response.status_code == 200
    payload = response.json()
    assert "task_id" in payload
    assert payload["status"] in {"pending", "running", "completed"}
