from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.analysis.face_gallery import parse_face_gallery, seal_face_gallery_payload
from app.analysis.face_gallery_evaluation import (
    build_face_gallery_query_payload,
    calibrate_face_gallery_thresholds,
    evaluate_face_gallery_queries,
    parse_face_gallery_query_manifest_payload,
    parse_face_gallery_query_payload,
    seal_face_gallery_query_manifest_payload,
    seal_face_gallery_query_payload,
)
from app.analysis.face_identity import FaceIdentityResult
from scripts.audit_face_identity_data_readiness import seal_readiness_report_payload
from scripts.build_face_gallery_queries import main as build_face_gallery_queries_main
from scripts.calibrate_face_gallery import main as calibrate_face_gallery_main
from scripts.evaluate_face_gallery import main as evaluate_face_gallery_main


def _gallery():
    return parse_face_gallery(
        seal_face_gallery_payload(
            {
                "model_id": "sface-test",
                "source_manifest_sha256": "a" * 64,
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


def _query_artifact(*queries, evaluation_split: str = "heldout"):
    return seal_face_gallery_query_payload(
        {
            "model_id": "sface-test",
            "gallery_sha256": _gallery().gallery_sha256,
            "query_manifest_sha256": "query-manifest",
            "source_manifest_sha256": "b" * 64,
            "evaluation_split": evaluation_split,
            "benchmark_disjoint": True,
            "queries": list(queries),
        }
    )


def _complete_query_artifact(*, evaluation_split: str = "heldout"):
    queries = []
    for index in range(20):
        person_id = "player-01" if index % 2 == 0 else "player-02"
        embedding = [1.0, 0.0] if person_id == "player-01" else [0.0, 1.0]
        queries.append(
            {
                "query_id": f"known-{index:02d}",
                "expected_person_id": person_id,
                "embedding": embedding,
                "sample_count": 3,
                "quality": 0.90,
            }
        )
    queries.extend(
        {
            "query_id": f"unknown-{index:02d}",
            "expected_person_id": None,
            "embedding": [0.70710678, 0.70710678],
            "sample_count": 3,
            "quality": 0.90,
        }
        for index in range(20)
    )
    return _query_artifact(*queries, evaluation_split=evaluation_split)


class _FakeFaceAdapter:
    model_id = "sface-test"

    def embed_player_crops(self, crops):
        return FaceIdentityResult(
            embedding=np.asarray([1.0, 0.0], dtype=np.float32),
            model_id=self.model_id,
            sample_count=len(crops),
            quality=0.90,
        )


def _query_manifest(
    tmp_path: Path,
    gallery,
    *,
    model_id: str = "sface-test",
    evaluation_split: str = "heldout",
):
    samples = []
    for index in range(2):
        path = tmp_path / f"known-{index}.png"
        image = np.full((24, 24, 3), 30 + index, dtype=np.uint8)
        assert cv2.imwrite(str(path), image)
        samples.append(
            {
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return seal_face_gallery_query_manifest_payload(
        {
            "gallery_sha256": gallery.gallery_sha256,
            "source_manifest_sha256": "b" * 64,
            "evaluation_split": evaluation_split,
            "benchmark_disjoint": True,
            "model_id": model_id,
            "entries": [
                {
                    "query_id": "known-01",
                    "expected_person_id": "player-01",
                    "samples": samples,
                }
            ],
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
    assert result["metrics"]["match_status_counts"] == {
        "matched": 3,
        "rejected_quality": 1,
    }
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
            "query_id": "known-02",
            "expected_person_id": "player-02",
            "embedding": [0.0, 1.0],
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
        minimum_known_queries=2,
        minimum_unknown_queries=1,
        minimum_known_queries_per_person=1,
    )

    assert result["accepted"] is True
    assert result["metrics"]["true_reject_count"] == 1
    assert result["queries"][2]["match_status"] == "rejected_threshold"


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

    invalid_source = dict(artifact)
    invalid_source.pop("source_manifest_sha256")
    invalid_source = seal_face_gallery_query_payload(invalid_source)
    with pytest.raises(ValueError, match="query source manifest hash is required"):
        parse_face_gallery_query_payload(invalid_source, gallery)

    invalid_split = _query_artifact(
        {
            "query_id": "known-01",
            "expected_person_id": "player-01",
            "embedding": [1.0, 0.0],
            "sample_count": 3,
            "quality": 0.90,
        },
        evaluation_split="test",
    )
    with pytest.raises(ValueError, match="evaluation_split"):
        parse_face_gallery_query_payload(invalid_split, gallery)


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
            "query_id": "known-02",
            "expected_person_id": "player-02",
            "embedding": [0.0, 1.0],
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


def test_face_gallery_evaluation_default_gate_accepts_complete_synthetic_fixture() -> None:
    gallery = _gallery()
    artifact = _complete_query_artifact()

    result = evaluate_face_gallery_queries(
        gallery,
        parse_face_gallery_query_payload(artifact, gallery).queries,
    )

    assert result["accepted"] is True
    assert result["metrics"]["known_query_count"] == 20
    assert result["metrics"]["unknown_query_count"] == 20
    assert result["metrics"]["known_recall"] == pytest.approx(1.0)
    assert result["metrics"]["false_accept_rate"] == pytest.approx(0.0)


def test_face_gallery_evaluation_rejects_roster_incomplete_fixture() -> None:
    gallery = _gallery()
    known = [
        {
            "query_id": f"known-{index:02d}",
            "expected_person_id": "player-01",
            "embedding": [1.0, 0.0],
            "sample_count": 3,
            "quality": 0.90,
        }
        for index in range(20)
    ]
    unknown = [
        {
            "query_id": f"unknown-{index:02d}",
            "expected_person_id": None,
            "embedding": [0.70710678, 0.70710678],
            "sample_count": 3,
            "quality": 0.90,
        }
        for index in range(20)
    ]
    artifact = _query_artifact(*(known + unknown))

    result = evaluate_face_gallery_queries(
        gallery,
        parse_face_gallery_query_payload(artifact, gallery).queries,
    )

    assert result["accepted"] is False
    assert result["metrics"]["known_recall"] == pytest.approx(1.0)
    assert result["metrics"]["missing_gallery_person_ids"] == ["player-02"]
    assert result["metrics"]["covered_person_count"] == 1


def test_face_gallery_threshold_calibration_is_development_only() -> None:
    gallery = _gallery()
    artifact = _complete_query_artifact(evaluation_split="development")
    result = calibrate_face_gallery_thresholds(
        gallery,
        parse_face_gallery_query_payload(artifact, gallery).queries,
        evaluation_split="development",
        similarity_thresholds=[0.40, 0.80],
        minimum_margins=[0.00, 0.10],
    )

    assert result["schema_version"] == "agu.face-gallery-calibration.v1"
    assert result["calibration_only"] is True
    assert result["runtime_promotion_allowed"] is False
    assert result["candidate_count"] == 4
    assert result["accepted_candidate_count"] == 3
    assert result["selected"]["accepted"] is True
    assert result["selected"]["similarity_threshold"] == pytest.approx(0.80)
    assert result["selected"]["minimum_margin"] == pytest.approx(0.10)
    with pytest.raises(ValueError, match="requires evaluation_split=development"):
        calibrate_face_gallery_thresholds(
            gallery,
            parse_face_gallery_query_payload(artifact, gallery).queries,
            evaluation_split="heldout",
            similarity_thresholds=[0.40],
            minimum_margins=[0.10],
        )


def test_face_gallery_threshold_calibration_reports_no_passing_candidate() -> None:
    gallery = _gallery()
    known = [
        {
            "query_id": f"known-{index:02d}",
            "expected_person_id": "player-01",
            "embedding": [1.0, 0.0],
            "sample_count": 3,
            "quality": 0.90,
        }
        for index in range(20)
    ]
    unknown = [
        {
            "query_id": f"unknown-{index:02d}",
            "expected_person_id": None,
            "embedding": [1.0, 0.0],
            "sample_count": 3,
            "quality": 0.90,
        }
        for index in range(20)
    ]
    artifact = _query_artifact(*(known + unknown), evaluation_split="development")
    result = calibrate_face_gallery_thresholds(
        gallery,
        parse_face_gallery_query_payload(artifact, gallery).queries,
        evaluation_split="development",
        similarity_thresholds=[0.40, 0.80],
        minimum_margins=[0.00, 0.10],
    )

    assert result["accepted_candidate_count"] == 0
    assert result["selected"]["accepted"] is False
    assert result["selected"]["metrics"]["false_accept_rate"] == pytest.approx(1.0)


def test_face_gallery_query_builder_seals_manifest_and_model_output(tmp_path: Path) -> None:
    gallery = _gallery()
    manifest_payload = _query_manifest(tmp_path, gallery)
    manifest = parse_face_gallery_query_manifest_payload(manifest_payload, gallery)

    artifact = build_face_gallery_query_payload(
        manifest,
        gallery,
        _FakeFaceAdapter(),
        resolve_path=lambda raw_path: tmp_path / raw_path,
        read_image=lambda path: cv2.imread(str(path)),
    )
    parsed = parse_face_gallery_query_payload(artifact, gallery)

    assert parsed.query_manifest_sha256 == manifest.manifest_sha256
    assert parsed.evaluation_split == "heldout"
    assert parsed.queries[0].expected_person_id == "player-01"
    assert parsed.queries[0].sample_count == 2
    assert parsed.queries[0].quality == pytest.approx(0.90)


def test_face_gallery_query_builder_applies_optional_sample_bbox(tmp_path: Path) -> None:
    gallery = _gallery()
    manifest_payload = _query_manifest(tmp_path, gallery)
    first_entry = manifest_payload["entries"][0]
    manifest_payload = seal_face_gallery_query_manifest_payload(
        {
            **manifest_payload,
            "manifest_sha256": "",
            "entries": [
                {
                    **first_entry,
                    "samples": [
                        {**first_entry["samples"][0], "bbox": [1, 2, 10, 12]},
                        first_entry["samples"][1],
                    ],
                }
            ],
        }
    )
    manifest = parse_face_gallery_query_manifest_payload(manifest_payload, gallery)
    assert manifest.entries[0].samples[0].bbox == (1, 2, 10, 12)

    class _RecordingFaceAdapter(_FakeFaceAdapter):
        def __init__(self) -> None:
            self.crop_shapes = []

        def embed_player_crops(self, crops):
            self.crop_shapes.append([tuple(crop.shape) for crop in crops])
            return super().embed_player_crops(crops)

    adapter = _RecordingFaceAdapter()
    build_face_gallery_query_payload(
        manifest,
        gallery,
        adapter,
        resolve_path=lambda raw_path: tmp_path / raw_path,
        read_image=lambda path: cv2.imread(str(path)),
    )

    assert adapter.crop_shapes == [[(10, 9, 3), (24, 24, 3)]]


def test_face_gallery_query_manifest_rejects_gallery_enrollment_overlap(tmp_path: Path) -> None:
    gallery = parse_face_gallery(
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
                        "sample_sha256": ["a" * 64],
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
    manifest_payload = _query_manifest(tmp_path, gallery)
    manifest_payload = seal_face_gallery_query_manifest_payload(
        {
            **manifest_payload,
            "manifest_sha256": "",
            "entries": [
                {
                    **manifest_payload["entries"][0],
                    "samples": [
                        {**manifest_payload["entries"][0]["samples"][0], "sha256": "a" * 64},
                        manifest_payload["entries"][0]["samples"][1],
                    ],
                }
            ],
        }
    )

    with pytest.raises(ValueError, match="overlaps face gallery enrollment"):
        parse_face_gallery_query_manifest_payload(manifest_payload, gallery)


def test_face_gallery_query_manifest_rejects_same_source_manifest(tmp_path: Path) -> None:
    gallery = parse_face_gallery(
        seal_face_gallery_payload(
            {
                "model_id": "sface-test",
                "source_manifest_sha256": "b" * 64,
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
    manifest_payload = _query_manifest(tmp_path, gallery)
    manifest_payload = seal_face_gallery_query_manifest_payload(
        {
            **manifest_payload,
            "manifest_sha256": "",
            "source_manifest_sha256": gallery.source_manifest_sha256,
        }
    )

    with pytest.raises(ValueError, match="source manifest must differ"):
        parse_face_gallery_query_manifest_payload(manifest_payload, gallery)


def test_face_gallery_query_builder_rejects_changed_crop_and_model(tmp_path: Path) -> None:
    gallery = _gallery()
    manifest_payload = _query_manifest(tmp_path, gallery)
    manifest = parse_face_gallery_query_manifest_payload(manifest_payload, gallery)
    changed_path = tmp_path / "known-0.png"
    assert cv2.imwrite(str(changed_path), np.full((24, 24, 3), 99, dtype=np.uint8))
    with pytest.raises(ValueError, match="query sample hash mismatch"):
        build_face_gallery_query_payload(
            manifest,
            gallery,
            _FakeFaceAdapter(),
            resolve_path=lambda raw_path: tmp_path / raw_path,
            read_image=lambda path: cv2.imread(str(path)),
        )

    original_manifest = _query_manifest(tmp_path, gallery)
    original_manifest = {
        **original_manifest,
        "gallery_sha256": gallery.gallery_sha256,
    }
    # The model check is deliberately before crop reads so a mismatched adapter
    # cannot partially process a benchmark artifact.
    manifest = parse_face_gallery_query_manifest_payload(original_manifest, gallery)
    wrong_adapter = _FakeFaceAdapter()
    wrong_adapter.model_id = "sface-other"
    with pytest.raises(ValueError, match="adapter model does not match"):
        build_face_gallery_query_payload(
            manifest,
            gallery,
            wrong_adapter,
            resolve_path=lambda raw_path: tmp_path / raw_path,
            read_image=lambda path: cv2.imread(str(path)),
        )


def test_face_gallery_query_builder_cli_writes_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gallery = _gallery()
    gallery_payload = seal_face_gallery_payload(
        {
            "model_id": "sface-test",
            "source_manifest_sha256": "a" * 64,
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
    manifest_payload = _query_manifest(tmp_path, gallery)
    gallery_path = tmp_path / "gallery.json"
    manifest_path = tmp_path / "query_manifest.json"
    output_path = tmp_path / "queries.json"
    gallery_path.write_text(json.dumps(gallery_payload), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
    monkeypatch.setattr(
        "scripts.build_face_gallery_queries.OpenCvSFaceIdentityAdapter",
        lambda *args, **kwargs: _FakeFaceAdapter(),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_face_gallery_queries",
            "--manifest",
            str(manifest_path),
            "--gallery",
            str(gallery_path),
            "--detector-model",
            str(tmp_path / "detector.onnx"),
            "--recognizer-model",
            str(tmp_path / "recognizer.onnx"),
            "--output",
            str(output_path),
        ],
    )

    assert build_face_gallery_queries_main() == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["gallery_sha256"] == gallery.gallery_sha256
    assert len(payload["queries"]) == 1


def test_face_gallery_evaluation_cli_writes_gated_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gallery_payload = seal_face_gallery_payload(
        {
            "model_id": "sface-test",
            "source_manifest_sha256": "a" * 64,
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
            "query_id": "known-02",
            "expected_person_id": "player-02",
            "embedding": [0.0, 1.0],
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
    readiness_path = tmp_path / "readiness.json"
    output_path = tmp_path / "evaluation.json"
    readiness_payload = seal_readiness_report_payload(
        {
            "enrollment_source_manifest_sha256": "a" * 64,
            "heldout_source_manifest_sha256": "b" * 64,
            "enrollment_person_count": 2,
            "enrollment_sample_count": 6,
            "heldout_query_sample_count": 6,
            "known_query_count": 2,
            "unknown_query_count": 1,
            "known_query_counts_by_person": {"player-01": 1, "player-02": 1},
            "sample_hash_overlap_count": 0,
            "rights_ledger_sha256": "d" * 64,
            "checks": {"all_required_checks": True},
        }
    )
    gallery_path.write_text(json.dumps(gallery_payload), encoding="utf-8")
    query_path.write_text(json.dumps(query_payload), encoding="utf-8")
    readiness_path.write_text(json.dumps(readiness_payload), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_face_gallery",
            "--gallery",
            str(gallery_path),
            "--queries",
            str(query_path),
            "--readiness-report",
            str(readiness_path),
            "--output",
            str(output_path),
            "--minimum-known-queries",
            "2",
            "--minimum-unknown-queries",
            "1",
            "--minimum-known-queries-per-person",
            "1",
        ],
    )

    assert evaluate_face_gallery_main() == 0
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["accepted"] is True
    assert result["metrics"]["known_recall"] == pytest.approx(1.0)
    assert result["metrics"]["false_accept_rate"] == pytest.approx(0.0)


def test_face_gallery_evaluation_cli_requires_and_binds_readiness_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enrollment_source_sha = "a" * 64
    heldout_source_sha = "b" * 64
    gallery_payload = seal_face_gallery_payload(
        {
            "model_id": "sface-test",
            "source_manifest_sha256": enrollment_source_sha,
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
    gallery = parse_face_gallery(gallery_payload)
    query_payload = seal_face_gallery_query_payload(
        {
            "model_id": gallery.model_id,
            "gallery_sha256": gallery.gallery_sha256,
            "query_manifest_sha256": "c" * 64,
            "source_manifest_sha256": heldout_source_sha,
            "evaluation_split": "heldout",
            "benchmark_disjoint": True,
            "queries": [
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
                    "query_id": "unknown-01",
                    "expected_person_id": None,
                    "embedding": [0.70710678, 0.70710678],
                    "sample_count": 3,
                    "quality": 0.90,
                },
            ],
        }
    )
    readiness_payload = seal_readiness_report_payload(
        {
            "enrollment_source_manifest_sha256": enrollment_source_sha,
            "heldout_source_manifest_sha256": heldout_source_sha,
            "enrollment_person_count": 2,
            "enrollment_sample_count": 6,
            "heldout_query_sample_count": 6,
            "known_query_count": 2,
            "unknown_query_count": 1,
            "known_query_counts_by_person": {"player-01": 1, "player-02": 1},
            "sample_hash_overlap_count": 0,
            "rights_ledger_sha256": "d" * 64,
            "checks": {
                "enrollment_identity_manifest": True,
                "rights_cleared": True,
                "independent_source_manifests": True,
                "sample_hash_disjoint": True,
                "heldout_split": True,
                "heldout_labels_sealed_before_inference": True,
                "known_query_count": True,
                "unknown_query_count": True,
                "per_person_known_query_coverage": True,
            },
        }
    )
    gallery_path = tmp_path / "gallery.json"
    query_path = tmp_path / "queries.json"
    readiness_path = tmp_path / "readiness.json"
    output_path = tmp_path / "evaluation.json"
    gallery_path.write_text(json.dumps(gallery_payload), encoding="utf-8")
    query_path.write_text(json.dumps(query_payload), encoding="utf-8")
    readiness_path.write_text(json.dumps(readiness_payload), encoding="utf-8")
    base_argv = [
        "evaluate_face_gallery",
        "--gallery",
        str(gallery_path),
        "--queries",
        str(query_path),
        "--output",
        str(output_path),
        "--minimum-known-queries",
        "2",
        "--minimum-unknown-queries",
        "1",
        "--minimum-known-queries-per-person",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", base_argv)
    with pytest.raises(ValueError, match="readiness report"):
        evaluate_face_gallery_main()

    monkeypatch.setattr(sys, "argv", base_argv + ["--readiness-report", str(readiness_path)])
    assert evaluate_face_gallery_main() == 0
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["readiness_report_sha256"] == readiness_payload["readiness_sha256"]

    mismatched_readiness = seal_readiness_report_payload(
        {**readiness_payload, "heldout_source_manifest_sha256": "e" * 64}
    )
    readiness_path.write_text(json.dumps(mismatched_readiness), encoding="utf-8")
    with pytest.raises(ValueError, match="readiness held-out source"):
        evaluate_face_gallery_main()


def test_face_gallery_calibration_cli_writes_development_only_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gallery_payload = seal_face_gallery_payload(
        {
            "model_id": "sface-test",
            "source_manifest_sha256": "a" * 64,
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
    gallery_path = tmp_path / "gallery.json"
    query_path = tmp_path / "development_queries.json"
    output_path = tmp_path / "calibration.json"
    gallery_path.write_text(json.dumps(gallery_payload), encoding="utf-8")
    query_path.write_text(
        json.dumps(_complete_query_artifact(evaluation_split="development")), encoding="utf-8"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibrate_face_gallery",
            "--gallery",
            str(gallery_path),
            "--queries",
            str(query_path),
            "--similarity-threshold-grid",
            "0.40,0.80",
            "--minimum-margin-grid",
            "0.00,0.10",
            "--output",
            str(output_path),
        ],
    )

    assert calibrate_face_gallery_main() == 0
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["input_role"] == "development_only"
    assert result["evaluation_split"] == "development"
    assert result["calibration_only"] is True
    assert result["runtime_promotion_allowed"] is False
    assert result["selected"]["accepted"] is True

    query_path.write_text(json.dumps(_complete_query_artifact()), encoding="utf-8")
    with pytest.raises(ValueError, match="requires evaluation_split=development"):
        calibrate_face_gallery_main()


def test_evaluate_face_gallery_queries_with_prototype_support() -> None:
    gallery = parse_face_gallery(
        seal_face_gallery_payload(
            {
                "model_id": "sface-test",
                "source_manifest_sha256": "a" * 64,
                "benchmark_disjoint": True,
                "entries": [
                    {
                        "person_id": "player-01",
                        "embedding": [1.0, 0.0],
                        "sample_count": 4,
                        "quality": 0.90,
                        "sample_sha256": ["a" * 64, "b" * 64, "c" * 64, "d" * 64],
                        "prototypes": [[1.0, 0.0], [0.0, 1.0]],
                        "prototype_qualities": [0.90, 0.90],
                        "prototype_sample_counts": [2, 2],
                    },
                ],
            }
        )
    )

    artifact = seal_face_gallery_query_payload(
        {
            "model_id": "sface-test",
            "gallery_sha256": gallery.gallery_sha256,
            "query_manifest_sha256": "query-manifest",
            "source_manifest_sha256": "b" * 64,
            "evaluation_split": "heldout",
            "benchmark_disjoint": True,
            "queries": [
                {
                    "query_id": "query-01",
                    "expected_person_id": "player-01",
                    "embedding": [0.707, 0.707],
                    "prototypes": [[0.05, 0.99]],
                    "sample_count": 2,
                    "quality": 0.85,
                }
            ],
        }
    )
    parsed = parse_face_gallery_query_payload(artifact, gallery=gallery)
    assert len(parsed.queries[0].prototypes) == 1

    report = evaluate_face_gallery_queries(
        gallery,
        parsed.queries,
        similarity_threshold=0.90,
        minimum_margin=0.00,
        minimum_entry_quality=0.60,
        minimum_query_quality=0.60,
        minimum_known_recall=0.0,
        maximum_false_accept_rate=1.0,
        minimum_known_queries=1,
        minimum_unknown_queries=1,
        minimum_known_queries_per_person=1,
    )
    assert report["queries"][0]["evaluation_status"] == "correct"
    assert report["metrics"]["correct_match_count"] == 1
