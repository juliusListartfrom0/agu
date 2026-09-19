"""Lightweight, deterministic unit tests for highlight face gallery builder and evaluation contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.analysis.face_gallery import (
    FaceGallery,
)
from app.analysis.face_gallery_builder import (
    ExtractedPlayerGalleryEntry,
    HighlightFaceGalleryBuilder,
)
from app.analysis.face_gallery_evaluation import (
    seal_face_gallery_query_manifest_payload,
)
from scripts.evaluate_match_face_recognition import (
    MatchFaceQuery,
    MatchVideoFaceEvaluator,
)


class FakePlayerFaceExtractor:
    """Deterministic fake extractor that requires no ONNX models or video decoding."""

    def __init__(
        self,
        model_id: str = "opencv_yunet_2023mar+sface_2021dec_embedding_v1",
        samples_by_player: dict[str, ExtractedPlayerGalleryEntry] | None = None,
    ) -> None:
        self.model_id = model_id
        self.samples_by_player = samples_by_player or {}

    def extract_player_from_video(
        self,
        video_path: str | Path,
        player_id: str,
        *,
        team_id: str | None = None,
        jersey_number: str | None = None,
        reference_embedding: np.ndarray | None = None,
        **kwargs: Any,
    ) -> ExtractedPlayerGalleryEntry | None:
        if player_id in self.samples_by_player:
            return self.samples_by_player[player_id]

        emb = np.zeros(128, dtype=np.float32)
        emb[0] = 1.0
        proto1 = np.zeros(128, dtype=np.float32)
        proto1[0] = 1.0
        proto2 = np.zeros(128, dtype=np.float32)
        proto2[1] = 1.0
        crop = np.zeros((64, 64, 3), dtype=np.uint8)
        sha1 = hashlib.sha256(f"{player_id}_crop_01".encode("utf-8")).hexdigest()
        sha2 = hashlib.sha256(f"{player_id}_crop_02".encode("utf-8")).hexdigest()

        return ExtractedPlayerGalleryEntry(
            person_id=player_id,
            team_id=team_id,
            jersey_number=jersey_number,
            embedding=tuple(float(v) for v in emb),
            sample_count=4,
            quality=0.88,
            sample_sha256=(sha1, sha2),
            prototypes=(tuple(float(v) for v in proto1), tuple(float(v) for v in proto2)),
            prototype_qualities=(0.90, 0.86),
            prototype_sample_counts=(2, 2),
            crops=(crop, crop),
        )


def _make_dummy_video(path: Path, content: bytes = b"dummy video bytes 1") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_highlight_builder_default_review_only_and_not_consumable(tmp_path: Path) -> None:
    """Highlight-derived gallery must default to review_only=True, benchmark_disjoint=False,

    runtime_consumable=False, source_role='target_video_review_only'.
    """
    video_file = _make_dummy_video(tmp_path / "player_a.mp4")
    extractor = FakePlayerFaceExtractor()
    builder = HighlightFaceGalleryBuilder(extractor=extractor)

    specs = [{"player_id": "player_a", "video_path": video_file}]
    gallery, out_path = builder.build_and_save_gallery(specs, tmp_path / "gallery_out")

    assert out_path.is_file()
    assert isinstance(gallery, FaceGallery)
    assert gallery.benchmark_disjoint is False
    assert gallery.review_only is True
    assert gallery.runtime_consumable is False
    assert gallery.source_role == "target_video_review_only"

    # Also verify raw JSON on disk
    raw_payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert raw_payload["benchmark_disjoint"] is False
    assert raw_payload["review_only"] is True
    assert raw_payload["runtime_consumable"] is False
    assert raw_payload["source_role"] == "target_video_review_only"


def test_highlight_builder_binds_real_source_file_sha256(tmp_path: Path) -> None:
    """Builder must bind actual file SHA-256 and fail if source file is missing."""
    video_file_1 = _make_dummy_video(tmp_path / "v1.mp4", b"original content")
    extractor = FakePlayerFaceExtractor()
    builder = HighlightFaceGalleryBuilder(extractor=extractor)

    # 1. Non-existent source file must fail closed
    missing_file = tmp_path / "does_not_exist.mp4"
    specs_missing = [{"player_id": "player_a", "video_path": missing_file}]
    with pytest.raises((FileNotFoundError, ValueError)):
        builder.build_and_save_gallery(specs_missing, tmp_path / "out_missing")

    # 2. Real file SHA-256 is bound: changing file content changes source_manifest_sha256
    specs_1 = [{"player_id": "player_a", "video_path": video_file_1}]
    gallery_1, _ = builder.build_and_save_gallery(specs_1, tmp_path / "out_1")

    video_file_2 = _make_dummy_video(tmp_path / "v2.mp4", b"different content completely")
    specs_2 = [{"player_id": "player_a", "video_path": video_file_2}]
    gallery_2, _ = builder.build_and_save_gallery(specs_2, tmp_path / "out_2")

    assert gallery_1.source_manifest_sha256 != gallery_2.source_manifest_sha256


def test_highlight_builder_rejects_duplicate_crop_content_hash(tmp_path: Path) -> None:
    """Duplicate crop content hashes must be rejected; salted hashes are forbidden."""
    video_file = _make_dummy_video(tmp_path / "v.mp4")
    dup_hash = "d" * 64
    crop = np.zeros((64, 64, 3), dtype=np.uint8)
    emb = tuple(float(v) for v in np.eye(128)[0])

    duplicate_entry = ExtractedPlayerGalleryEntry(
        person_id="player_dup",
        team_id=None,
        jersey_number=None,
        embedding=emb,
        sample_count=4,
        quality=0.85,
        sample_sha256=(dup_hash, dup_hash),  # Duplicate within same entry!
        prototypes=(emb, emb),
        prototype_qualities=(0.85, 0.85),
        prototype_sample_counts=(2, 2),
        crops=(crop, crop),
    )

    extractor = FakePlayerFaceExtractor(samples_by_player={"player_dup": duplicate_entry})
    builder = HighlightFaceGalleryBuilder(extractor=extractor)

    specs = [{"player_id": "player_dup", "video_path": video_file}]
    with pytest.raises(ValueError, match="duplicate.*hash"):
        builder.build_and_save_gallery(specs, tmp_path / "out_dup")


def test_evaluator_rejects_without_independent_heldout_manifest(tmp_path: Path) -> None:
    """Evaluator must fail closed if manifest is missing, not heldout, or lacks labels."""
    # Build a valid review-only gallery
    video_file = _make_dummy_video(tmp_path / "v.mp4")
    builder = HighlightFaceGalleryBuilder(extractor=FakePlayerFaceExtractor())
    gallery, gallery_file = builder.build_and_save_gallery(
        [{"player_id": "player_a", "video_path": video_file}],
        tmp_path / "gallery",
    )
    evaluator = MatchVideoFaceEvaluator(gallery)

    # 1. Non-existent manifest file fails closed
    with pytest.raises((FileNotFoundError, ValueError)):
        evaluator.evaluate_manifest(tmp_path / "non_existent_manifest.json")

    # 2. Manifest without heldout split (e.g. development or missing) fails closed
    dev_manifest_payload = seal_face_gallery_query_manifest_payload(
        {
            "gallery_sha256": gallery.gallery_sha256,
            "source_manifest_sha256": "f" * 64,
            "evaluation_split": "development",
            "benchmark_disjoint": True,
            "entries": [
                {
                    "query_id": "q1",
                    "expected_person_id": "player_a",
                    "samples": [
                        {"path": "c1.jpg", "sha256": "1" * 64},
                        {"path": "c2.jpg", "sha256": "2" * 64},
                    ],
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="heldout"):
        evaluator.evaluate_manifest(dev_manifest_payload)

    # 3. Manifest without annotated labels fails closed
    unlabeled_manifest_payload = seal_face_gallery_query_manifest_payload(
        {
            "gallery_sha256": gallery.gallery_sha256,
            "source_manifest_sha256": "f" * 64,
            "evaluation_split": "heldout",
            "benchmark_disjoint": True,
            "entries": [
                {
                    "query_id": "q1",
                    "expected_person_id": None,
                    "samples": [
                        {"path": "c1.jpg", "sha256": "1" * 64},
                        {"path": "c2.jpg", "sha256": "2" * 64},
                    ],
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="label"):
        evaluator.evaluate_manifest(unlabeled_manifest_payload)


def test_evaluator_rejects_gallery_overlap_and_circular_labels(tmp_path: Path) -> None:
    """Evaluator must reject query manifests that overlap with gallery enrollment samples or sources."""
    video_file = _make_dummy_video(tmp_path / "v.mp4")
    builder = HighlightFaceGalleryBuilder(extractor=FakePlayerFaceExtractor())
    gallery, _ = builder.build_and_save_gallery(
        [{"player_id": "player_a", "video_path": video_file}],
        tmp_path / "gallery",
    )
    evaluator = MatchVideoFaceEvaluator(gallery)

    # Overlap with gallery enrolled sample hash
    enrolled_sample_sha = gallery.entries[0].sample_sha256[0]
    overlapping_manifest_payload = seal_face_gallery_query_manifest_payload(
        {
            "gallery_sha256": gallery.gallery_sha256,
            "source_manifest_sha256": "e" * 64,
            "evaluation_split": "heldout",
            "benchmark_disjoint": True,
            "entries": [
                {
                    "query_id": "q_overlap",
                    "expected_person_id": "player_a",
                    "samples": [
                        {"path": "c1.jpg", "sha256": enrolled_sample_sha},
                        {"path": "c2.jpg", "sha256": "3" * 64},
                    ],
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="overlap"):
        evaluator.evaluate_manifest(overlapping_manifest_payload)

    # Overlap with gallery source manifest hash
    same_source_manifest_payload = seal_face_gallery_query_manifest_payload(
        {
            "gallery_sha256": gallery.gallery_sha256,
            "source_manifest_sha256": gallery.source_manifest_sha256,
            "evaluation_split": "heldout",
            "benchmark_disjoint": True,
            "entries": [
                {
                    "query_id": "q_same_source",
                    "expected_person_id": "player_a",
                    "samples": [
                        {"path": "c1.jpg", "sha256": "4" * 64},
                        {"path": "c2.jpg", "sha256": "5" * 64},
                    ],
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="differ"):
        evaluator.evaluate_manifest(same_source_manifest_payload)


def test_evaluator_matching_mechanics_with_explicit_relaxed_thresholds_unit_test(tmp_path: Path) -> None:
    """Unit test verifying evaluator scoring mechanics when caller EXPLICITLY passes relaxed thresholds.

    This is an isolated algorithmic unit test for matching mathematics, NOT formal acceptance.
    Formal acceptance requires canonical thresholds (20 known / 20 unknown / 2 per person) and
    full benchmark disjointness.
    """
    video_file = _make_dummy_video(tmp_path / "v.mp4")
    builder = HighlightFaceGalleryBuilder(extractor=FakePlayerFaceExtractor())
    gallery, _ = builder.build_and_save_gallery(
        [{"player_id": "player_a", "video_path": video_file}],
        tmp_path / "gallery",
    )
    evaluator = MatchVideoFaceEvaluator(gallery)

    # Known query aligned with player_a prototype
    target_emb = tuple(float(v) for v in np.eye(128)[0])
    known_query = MatchFaceQuery(
        query_id="independent_q1",
        expected_person_id="player_a",
        embedding=target_emb,
        confidence=1.0,
        quality=0.90,
    )

    # Unknown query orthogonal to player_a
    unknown_emb = tuple(float(v) for v in np.eye(128)[5])
    unknown_query = MatchFaceQuery(
        query_id="unknown_q1",
        expected_person_id=None,
        embedding=unknown_emb,
        confidence=1.0,
        quality=0.90,
    )

    report = evaluator.evaluate_queries(
        [known_query, unknown_query],
        similarity_threshold=0.40,
        minimum_margin=0.04,
        minimum_entry_quality=0.0,
        minimum_query_quality=0.0,
        minimum_known_queries=1,
        minimum_unknown_queries=1,
        minimum_known_queries_per_person=1,
    )
    assert report["total_queries"] == 2
    assert report["correct_matches"] == 1
    assert report["top1_accuracy"] == 1.0
    assert report["target_threshold_met"] is True
    # Ensure report clearly records the relaxed thresholds
    assert report["evaluation_thresholds"]["minimum_known_queries"] == 1
    assert report["evaluation_thresholds"]["minimum_unknown_queries"] == 1
    assert report["evaluation_thresholds"]["minimum_known_queries_per_person"] == 1


def test_evaluator_default_canonical_thresholds_reject_insufficient_queries(tmp_path: Path) -> None:
    """Default canonical thresholds (20 known / 20 unknown / 2 per person) must fail closed on insufficient queries."""
    video_file = _make_dummy_video(tmp_path / "v.mp4")
    builder = HighlightFaceGalleryBuilder(extractor=FakePlayerFaceExtractor())
    gallery, _ = builder.build_and_save_gallery(
        [{"player_id": "player_a", "video_path": video_file}],
        tmp_path / "gallery",
    )
    evaluator = MatchVideoFaceEvaluator(gallery)

    # 1 known + 1 unknown query
    known_emb = tuple(float(v) for v in np.eye(128)[0])
    unknown_emb = tuple(float(v) for v in np.eye(128)[5])
    queries = [
        MatchFaceQuery(query_id="k1", expected_person_id="player_a", embedding=known_emb, quality=0.9),
        MatchFaceQuery(query_id="u1", expected_person_id=None, embedding=unknown_emb, quality=0.9),
    ]

    # Run with default thresholds (no explicit overrides)
    report = evaluator.evaluate_queries(queries)
    assert report["total_queries"] == 2
    assert report["target_threshold_met"] is False
    assert report["accepted"] is False


def test_highlight_builder_source_manifest_hash_exact_match_enforced(tmp_path: Path) -> None:
    """Builder must reject arbitrary 64-hex hashes and only accept the exact canonical hash."""
    video_file = _make_dummy_video(tmp_path / "v.mp4", b"canonical video bytes")
    builder = HighlightFaceGalleryBuilder(extractor=FakePlayerFaceExtractor())
    specs = [{"player_id": "player_a", "video_path": video_file}]

    # 1. Arbitrary 64-hex string must be rejected
    arbitrary_hash = "a" * 64
    with pytest.raises(ValueError, match="does not match canonical source video content hash"):
        builder.build_and_save_gallery(specs, tmp_path / "out_arbitrary", source_manifest_sha256=arbitrary_hash)

    # 2. Omitting hash computes canonical hash
    gallery_default, _ = builder.build_and_save_gallery(specs, tmp_path / "out_default")
    canonical_hash = gallery_default.source_manifest_sha256

    # 3. Providing the exact canonical hash succeeds
    gallery_exact, _ = builder.build_and_save_gallery(
        specs, tmp_path / "out_exact", source_manifest_sha256=canonical_hash
    )
    assert gallery_exact.source_manifest_sha256 == canonical_hash
