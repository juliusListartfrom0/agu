from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from app.analysis.face_gallery import parse_face_gallery, seal_face_gallery_payload
from app.analysis.face_gallery_evaluation import (
    evaluate_face_gallery_queries,
    parse_face_gallery_query_payload,
    seal_face_gallery_query_payload,
)
from scripts.evaluate_face_gallery import main as evaluate_face_gallery_main


def _gallery():
    return parse_face_gallery(
        seal_face_gallery_payload(
            {
                "model_id": "sface-test",
                "source_manifest_sha256": "manifest",
                "benchmark_disjoint": True,
                "entries": [
                    {
                        "person_id": "player-01",
                        "embedding": [1.0, 0.0],
                        "sample_count": 3,
                        "quality": 0.90,
                    },
                    {
                        "person_id": "player-02",
                        "embedding": [0.0, 1.0],
                        "sample_count": 3,
                        "quality": 0.90,
                    },
                ],
            }
        )
    )


def _query_artifact(*queries):
    return seal_face_gallery_query_payload(
        {
            "model_id": "sface-test",
            "gallery_sha256": _gallery().gallery_sha256,
            "query_manifest_sha256": "query-manifest",
            "benchmark_disjoint": True,
            "queries": list(queries),
        }
    )


def test_face_gallery_evaluation_reports_correct_reject_and_false_accept() -> None:
    gallery = _gallery()
    artifact = _query_artifact(
        {
            "query_id": "known-01",
            "expected_person_id": "player-01",
            "embedding": [1.0, 0.0],
            "sample_count": 3,
            "quality": 0.90,
        },
        {
            "query_id": "known-02",
            "expected_person_id": "player-02",
            "embedding": [0.0, 1.0],
            "sample_count": 3,
            "quality": 0.90,
        },
        {
            "query_id": "known-low-quality",
            "expected_person_id": "player-01",
            "embedding": [1.0, 0.0],
            "sample_count": 1,
            "quality": 0.40,
        },
        {
            "query_id": "unknown-01",
            "expected_person_id": None,
            "embedding": [1.0, 0.0],
            "sample_count": 3,
            "quality": 0.90,
        },
    )

    result = evaluate_face_gallery_queries(
        gallery,
        parse_face_gallery_query_payload(artifact, gallery).queries,
        minimum_known_recall=0.80,
        maximum_false_accept_rate=0.05,
        minimum_known_queries=1,
        minimum_unknown_queries=1,
    )

    assert result["metrics"]["correct_match_count"] == 2
    assert result["metrics"]["rejected_known_count"] == 1
    assert result["metrics"]["false_accept_count"] == 1
    assert result["metrics"]["known_recall"] == pytest.approx(2 / 3)
    assert result["metrics"]["false_accept_rate"] == pytest.approx(1.0)
    assert result["accepted"] is False
    statuses = {row["query_id"]: row["evaluation_status"] for row in result["queries"]}
    assert statuses == {
        "known-01": "correct",
        "known-02": "correct",
        "known-low-quality": "missed_known",
        "unknown-01": "false_accept",
    }


def test_face_gallery_evaluation_accepts_known_queries_when_unknown_is_rejected() -> None:
    gallery = _gallery()
    artifact = _query_artifact(
        {
            "query_id": "known-01",
            "expected_person_id": "player-01",
            "embedding": [1.0, 0.0],
            "sample_count": 3,
            "quality": 0.90,
        },
        {
            "query_id": "unknown-01",
            "expected_person_id": None,
            "embedding": [0.70710678, 0.70710678],
            "sample_count": 3,
            "quality": 0.90,
        },
    )

    result = evaluate_face_gallery_queries(
        gallery,
        parse_face_gallery_query_payload(artifact, gallery).queries,
        minimum_known_recall=0.80,
        maximum_false_accept_rate=0.05,
        minimum_known_queries=1,
        minimum_unknown_queries=1,
    )

    assert result["accepted"] is True
    assert result["metrics"]["true_reject_count"] == 1
    assert result["queries"][1]["match_status"] == "rejected_threshold"


def test_face_gallery_evaluation_rejects_tampered_or_wrong_gallery_artifact() -> None:
    gallery = _gallery()
    artifact = _query_artifact(
        {
            "query_id": "known-01",
            "expected_person_id": "player-01",
            "embedding": [1.0, 0.0],
            "sample_count": 3,
            "quality": 0.90,
        }
    )
    tampered = {**artifact, "queries": [{**artifact["queries"][0], "embedding": [0.0, 1.0]}]}
    with pytest.raises(ValueError, match="query artifact hash mismatch"):
        parse_face_gallery_query_payload(tampered, gallery)

    wrong_gallery = parse_face_gallery(
        seal_face_gallery_payload(
            {
                "model_id": "sface-other",
                "source_manifest_sha256": "manifest",
                "benchmark_disjoint": True,
                "entries": [
                    {
                        "person_id": "player-01",
                        "embedding": [1.0, 0.0],
                        "sample_count": 3,
                        "quality": 0.90,
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="gallery hash does not match"):
        parse_face_gallery_query_payload(artifact, wrong_gallery)


def test_face_gallery_evaluation_default_gate_rejects_tiny_fixture() -> None:
    gallery = _gallery()
    artifact = _query_artifact(
        {
            "query_id": "known-01",
            "expected_person_id": "player-01",
            "embedding": [1.0, 0.0],
            "sample_count": 3,
            "quality": 0.90,
        },
        {
            "query_id": "unknown-01",
            "expected_person_id": None,
            "embedding": [0.70710678, 0.70710678],
            "sample_count": 3,
            "quality": 0.90,
        },
    )

    result = evaluate_face_gallery_queries(
        gallery,
        parse_face_gallery_query_payload(artifact, gallery).queries,
    )

    assert result["accepted"] is False
    assert result["metrics"]["minimum_known_queries"] == 20
    assert result["metrics"]["minimum_unknown_queries"] == 20


def test_face_gallery_evaluation_cli_writes_gated_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gallery_payload = seal_face_gallery_payload(
        {
            "model_id": "sface-test",
            "source_manifest_sha256": "manifest",
            "benchmark_disjoint": True,
            "entries": [
                {
                    "person_id": "player-01",
                    "embedding": [1.0, 0.0],
                    "sample_count": 3,
                    "quality": 0.90,
                },
                {
                    "person_id": "player-02",
                    "embedding": [0.0, 1.0],
                    "sample_count": 3,
                    "quality": 0.90,
                },
            ],
        }
    )
    query_payload = _query_artifact(
        {
            "query_id": "known-01",
            "expected_person_id": "player-01",
            "embedding": [1.0, 0.0],
            "sample_count": 3,
            "quality": 0.90,
        },
        {
            "query_id": "unknown-01",
            "expected_person_id": None,
            "embedding": [0.70710678, 0.70710678],
            "sample_count": 3,
            "quality": 0.90,
        },
    )
    gallery_path = tmp_path / "gallery.json"
    query_path = tmp_path / "queries.json"
    output_path = tmp_path / "evaluation.json"
    gallery_path.write_text(json.dumps(gallery_payload), encoding="utf-8")
    query_path.write_text(json.dumps(query_payload), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_face_gallery",
            "--gallery",
            str(gallery_path),
            "--queries",
            str(query_path),
            "--output",
            str(output_path),
            "--minimum-known-queries",
            "1",
            "--minimum-unknown-queries",
            "1",
        ],
    )

    assert evaluate_face_gallery_main() == 0
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["accepted"] is True
    assert result["metrics"]["known_recall"] == pytest.approx(1.0)
    assert result["metrics"]["false_accept_rate"] == pytest.approx(0.0)
