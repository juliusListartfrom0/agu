from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.analysis.schemas import AnalysisRequest
from app.main import app


def test_analysis_request_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError) as exc_info:
        AnalysisRequest(
            video_path="examples/adam.mp4",
            vlm_enabled=False,
        )

    assert "vlm_enabled" in str(exc_info.value)


def test_analysis_endpoint_rejects_unknown_fields_before_task_creation() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/analysis/run",
            json={
                "video_path": "examples/adam.mp4",
                "vlm_enabled": False,
            },
        )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(item.get("loc", [])[-1] == "vlm_enabled" for item in detail)


def test_analysis_request_rejects_unsupported_vlm_mode() -> None:
    with pytest.raises(ValidationError) as exc_info:
        AnalysisRequest(
            video_path="examples/adam.mp4",
            vlm_mode="disabled",
        )

    assert "vlm_mode" in str(exc_info.value)


def test_analysis_endpoint_rejects_unsupported_vlm_mode_before_task_creation() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/analysis/run",
            json={
                "video_path": "examples/adam.mp4",
                "vlm_mode": "disabled",
            },
        )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(item.get("loc", [])[-1] == "vlm_mode" for item in detail)
