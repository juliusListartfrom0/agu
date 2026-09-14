"""Unit tests for T6 independent scoring gate, per-source verification, and truth isolation."""

import hashlib
import json

import pytest

from app.analysis.evidence_authorization import (
    create_noapple_run_authorization,
)
from app.analysis.evidence_manifest import (
    parse_noapple_data_manifest,
    project_noapple_worker_input,
)
from app.analysis.evidence_prediction import (
    AssetPrediction,
    DetectedEvent,
    DetectedIdentity,
    PredictionExecutionError,
    PredictionResourceUsage,
    seal_noapple_predictions,
)
from app.analysis.evidence_scoring import (
    NoAppleTruthCommitment,
    ScoringExecutionError,
    compute_wilson_ci_95,
    parse_noapple_scoring_report,
    parse_noapple_truth_commitment,
    score_noapple_run,
)


def canonical_encode(payload: dict) -> tuple[bytes, str]:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return raw, hashlib.sha256(raw).hexdigest()


@pytest.fixture
def policy_payload():
    return {
        "schema_version": "agu.noapple-evidence-policy.v1",
        "policy_id": "noapple-v1",
        "evidence_class": "policy_definition_only",
        "threat_model": "trusted_linux_runner_not_kernel_attestation",
        "roles": {
            "developer": "developer-1",
            "data_custodian": "custodian-1",
            "runner_operator": "operator-1",
            "scorer": "scorer-1",
            "reviewer": "reviewer-1",
        },
        "independence_record_sha256": "a" * 64,
        "data_protocol_sha256": "b" * 64,
        "vlm_protocol_sha256": "c" * 64,
        "event_precision_min": 0.85,
        "event_recall_min": 0.85,
        "identity_known_recall_min": 0.80,
        "identity_unknown_far_max": 0.05,
        "known_queries_min": 20,
        "unknown_queries_min": 20,
        "known_queries_per_person_min": 2,
        "source_scope": "every_required_production",
        "truth_access": "scorer_only_after_predictions_sealed",
        "vlm_review": "independent_required",
    }


def make_asset(
    name: str,
    split: str,
    production_id: str,
    kind: str = "video",
) -> dict:
    return {
        "asset_id": name,
        "split": split,
        "media_kind": kind,
        "source_id": f"source-{name}",
        "production_id": production_id,
        "session_id": f"session-{name}",
        "near_duplicate_group": f"group-{name}",
        "original_source_sha256": hashlib.sha256(f"source-{name}".encode()).hexdigest(),
        "content_sha256": hashlib.sha256(name.encode()).hexdigest(),
        "rights_record_sha256": "d" * 64,
        "start_ms": 0 if kind == "video" else None,
        "end_ms": 30000 if kind == "video" else None,
    }


@pytest.fixture
def base_setup(policy_payload):
    policy_raw, policy_digest = canonical_encode(policy_payload)

    # 2 required productions: production-chi-uta and production-lal-bos
    assets = [
        make_asset("enrolled-1", "enrollment", "production-enrolled", kind="image"),
        make_asset("held-video-chi", "heldout", "production-chi-uta", kind="video"),
        make_asset("held-video-lal", "heldout", "production-lal-bos", kind="video"),
        make_asset("held-image-chi", "heldout", "production-chi-uta", kind="image"),
        make_asset("held-image-lal", "heldout", "production-lal-bos", kind="image"),
    ]

    # Ground truth commitment
    # 20 known queries: 10 person-a (held-image-chi), 10 person-b (held-image-lal)
    # 20 unknown queries: 10 held-image-chi, 10 held-image-lal
    # Events: 10 events in held-video-chi, 10 events in held-video-lal
    truth_assets = [
        {
            "asset_id": "held-video-chi",
            "media_kind": "video",
            "events": [
                {
                    "event_id": f"chi-ev-{i}",
                    "event_type": "shoot",
                    "start_ms": i * 2000,
                    "end_ms": i * 2000 + 500,
                    "player_id": "person-a",
                }
                for i in range(10)
            ],
            "identities": [],
        },
        {
            "asset_id": "held-video-lal",
            "media_kind": "video",
            "events": [
                {
                    "event_id": f"lal-ev-{i}",
                    "event_type": "pass",
                    "start_ms": i * 2000,
                    "end_ms": i * 2000 + 500,
                    "player_id": "person-b",
                }
                for i in range(10)
            ],
            "identities": [],
        },
        {
            "asset_id": "held-image-chi",
            "media_kind": "image",
            "events": [],
            "identities": [{"track_id": f"track-known-a-{i}", "expected_person_id": "person-a"} for i in range(10)]
            + [{"track_id": f"track-unknown-chi-{i}", "expected_person_id": None} for i in range(10)],
        },
        {
            "asset_id": "held-image-lal",
            "media_kind": "image",
            "events": [],
            "identities": [{"track_id": f"track-known-b-{i}", "expected_person_id": "person-b"} for i in range(10)]
            + [{"track_id": f"track-unknown-lal-{i}", "expected_person_id": None} for i in range(10)],
        },
    ]

    manifest_template = {
        "schema_version": "agu.noapple-data-manifest.v1",
        "evidence_class": "data_manifest_declaration_only",
        "policy_sha256": policy_digest,
        "custodian_id": "custodian-1",
        "truth_commitment_sha256": "0" * 64,  # to fill
        "dedup_review_sha256": "f" * 64,
        "rights_ledger_sha256": "a" * 64,
        "required_productions": ["production-chi-uta", "production-lal-bos"],
        "assets": assets,
        "identity_support": {
            "known_queries": 20,
            "unknown_queries": 20,
            "per_person": [
                {"person_id": "person-a", "known_queries": 10},
                {"person_id": "person-b", "known_queries": 10},
            ],
        },
    }

    truth_payload = {
        "schema_version": "agu.noapple-truth-commitment.v1",
        "evidence_class": "truth_commitment_unsealed_only",
        "policy_sha256": policy_digest,
        "custodian_id": "custodian-1",
        "salt": "salt-1234567890abcdef",
        "assets": truth_assets,
    }
    truth_raw, truth_digest = canonical_encode(truth_payload)

    manifest_template["truth_commitment_sha256"] = truth_digest
    manifest_raw, manifest_digest = canonical_encode(manifest_template)

    # Parse manifest
    manifest_obj = parse_noapple_data_manifest(
        manifest_raw,
        expected_sha256=manifest_digest,
        policy_raw=policy_raw,
        expected_policy_sha256=policy_digest,
    )

    worker_input_obj, worker_input_raw, worker_input_digest = project_noapple_worker_input(
        manifest_obj,
        expected_manifest_sha256=manifest_digest,
    )

    auth_obj, auth_raw, auth_digest = create_noapple_run_authorization(
        run_id="run-scoring-001",
        policy_sha256=policy_digest,
        manifest_sha256=manifest_digest,
        worker_input_sha256=worker_input_digest,
        code_commit_sha="1" * 40,
        dependency_lock_sha256="2" * 64,
        runner_image_id="sha256:" + "3" * 64,
        model_weights_sha256="4" * 64,
        checkpoint_a_review_sha256="5" * 64,
        resource_budget={
            "timeout_seconds": 60,
            "memory_mb": 4096,
            "pids_limit": 128,
            "cpus": 2,
        },
        authorized_by="reviewer-1",
        operator_id="operator-1",
        created_at_iso="2026-09-14T00:00:00Z",
        expires_at_iso="2026-09-15T00:00:00Z",
    )

    return {
        "policy_raw": policy_raw,
        "policy_digest": policy_digest,
        "manifest_raw": manifest_raw,
        "manifest_digest": manifest_digest,
        "manifest_obj": manifest_obj,
        "worker_input_raw": worker_input_raw,
        "worker_input_digest": worker_input_digest,
        "worker_input_obj": worker_input_obj,
        "auth_raw": auth_raw,
        "auth_digest": auth_digest,
        "auth_obj": auth_obj,
        "truth_raw": truth_raw,
        "truth_digest": truth_digest,
        "truth_payload": truth_payload,
    }


def make_perfect_predictions() -> list[AssetPrediction]:
    return [
        AssetPrediction(
            asset_id="held-video-chi",
            media_kind="video",
            events=tuple(
                DetectedEvent(
                    event_type="shoot",
                    start_ms=i * 2000,
                    end_ms=i * 2000 + 500,
                    confidence=0.95,
                )
                for i in range(10)
            ),
            identities=(),
        ),
        AssetPrediction(
            asset_id="held-video-lal",
            media_kind="video",
            events=tuple(
                DetectedEvent(
                    event_type="pass",
                    start_ms=i * 2000,
                    end_ms=i * 2000 + 500,
                    confidence=0.92,
                )
                for i in range(10)
            ),
            identities=(),
        ),
        AssetPrediction(
            asset_id="held-image-chi",
            media_kind="image",
            events=(),
            identities=tuple(
                DetectedIdentity(
                    track_id=f"track-known-a-{i}",
                    matched_person_id="person-a",
                    confidence=0.90,
                )
                for i in range(10)
            )
            + tuple(
                DetectedIdentity(
                    track_id=f"track-unknown-chi-{i}",
                    matched_person_id=None,
                    confidence=0.90,
                )
                for i in range(10)
            ),
        ),
        AssetPrediction(
            asset_id="held-image-lal",
            media_kind="image",
            events=(),
            identities=tuple(
                DetectedIdentity(
                    track_id=f"track-known-b-{i}",
                    matched_person_id="person-b",
                    confidence=0.90,
                )
                for i in range(10)
            )
            + tuple(
                DetectedIdentity(
                    track_id=f"track-unknown-lal-{i}",
                    matched_person_id=None,
                    confidence=0.90,
                )
                for i in range(10)
            ),
        ),
    ]


def test_score_noapple_run_end_to_end_pass(base_setup):
    ctx = base_setup
    predictions = make_perfect_predictions()
    pred_record, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=ctx["auth_obj"],
        auth_sha256=ctx["auth_digest"],
        worker_input=ctx["worker_input_obj"],
        worker_input_sha256=ctx["worker_input_digest"],
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    report, report_raw, report_digest = score_noapple_run(
        prediction_raw=pred_raw,
        expected_prediction_sha256=pred_digest,
        truth_raw=ctx["truth_raw"],
        expected_truth_sha256=ctx["truth_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        scorer_id="scorer-1",
    )

    assert report.gate_passed is True
    assert report.gate_details["all_productions_passed"] is True
    assert report.gate_details["identity_passed"] is True
    assert len(report.production_results) == 2

    # Check chi production
    chi = next(p for p in report.production_results if p.production_id == "production-chi-uta")
    assert chi.passed is True
    assert chi.event_metrics.precision == 1.0
    assert chi.event_metrics.recall == 1.0
    assert chi.event_metrics.f1 == 1.0
    assert chi.event_metrics.has_empty_denominator is False

    # Check lal production
    lal = next(p for p in report.production_results if p.production_id == "production-lal-bos")
    assert lal.passed is True
    assert lal.event_metrics.precision == 1.0
    assert lal.event_metrics.recall == 1.0

    # Check identity metrics
    id_m = report.identity_metrics
    assert id_m.passed is True
    assert id_m.known_recall == 1.0
    assert id_m.false_accept_rate == 0.0
    assert id_m.sample_gate_passed is True
    assert len(id_m.per_person) == 2
    assert all(p.covered and p.recall == 1.0 for p in id_m.per_person)

    # Verify report parsing
    parsed = parse_noapple_scoring_report(report_raw, expected_sha256=report_digest)
    assert parsed.report_sha256 == report.report_sha256
    assert parsed.gate_passed is True


def test_score_noapple_empty_denominator_rejection(base_setup):
    ctx = base_setup
    # Predict 0 events in chi production
    predictions = [
        AssetPrediction(
            asset_id="held-video-chi",
            media_kind="video",
            events=(),  # 0 predictions!
            identities=(),
        ),
        AssetPrediction(
            asset_id="held-video-lal",
            media_kind="video",
            events=tuple(
                DetectedEvent(
                    event_type="pass",
                    start_ms=i * 1000,
                    end_ms=i * 1000 + 800,
                    confidence=0.92,
                )
                for i in range(10)
            ),
            identities=(),
        ),
        AssetPrediction(
            asset_id="held-image-chi",
            media_kind="image",
            events=(),
            identities=tuple(
                DetectedIdentity(
                    track_id=f"track-known-a-{i}",
                    matched_person_id="person-a",
                    confidence=0.90,
                )
                for i in range(10)
            )
            + tuple(
                DetectedIdentity(
                    track_id=f"track-unknown-chi-{i}",
                    matched_person_id=None,
                    confidence=0.90,
                )
                for i in range(10)
            ),
        ),
        AssetPrediction(
            asset_id="held-image-lal",
            media_kind="image",
            events=(),
            identities=tuple(
                DetectedIdentity(
                    track_id=f"track-known-b-{i}",
                    matched_person_id="person-b",
                    confidence=0.90,
                )
                for i in range(10)
            )
            + tuple(
                DetectedIdentity(
                    track_id=f"track-unknown-lal-{i}",
                    matched_person_id=None,
                    confidence=0.90,
                )
                for i in range(10)
            ),
        ),
    ]

    _, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=ctx["auth_obj"],
        auth_sha256=ctx["auth_digest"],
        worker_input=ctx["worker_input_obj"],
        worker_input_sha256=ctx["worker_input_digest"],
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    report, _, _ = score_noapple_run(
        prediction_raw=pred_raw,
        expected_prediction_sha256=pred_digest,
        truth_raw=ctx["truth_raw"],
        expected_truth_sha256=ctx["truth_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        scorer_id="scorer-1",
    )

    chi = next(p for p in report.production_results if p.production_id == "production-chi-uta")
    assert chi.event_metrics.has_empty_denominator is True
    assert chi.passed is False
    assert report.gate_passed is False
    assert "production-chi-uta" in report.gate_details["failed_productions"]


def test_score_noapple_duplicate_predictions_penalty(base_setup):
    ctx = base_setup
    # held-video-chi has 10 GT events at i * 2000. Let's predict 1 GT event correctly at 0..500,
    # but repeat it 10 times with high confidence, and predict nothing for the other 9 events!
    # TP should be 1, FP should be 9, FN should be 9.
    # Precision = 1 / (1 + 9) = 0.10 (< 0.85).
    repeated_events = [
        DetectedEvent(
            event_type="shoot",
            start_ms=0,
            end_ms=500,
            confidence=0.90 + (i * 0.005),
        )
        for i in range(10)
    ]
    predictions = make_perfect_predictions()
    predictions[0] = AssetPrediction(
        asset_id="held-video-chi",
        media_kind="video",
        events=tuple(repeated_events),
        identities=(),
    )

    _, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=ctx["auth_obj"],
        auth_sha256=ctx["auth_digest"],
        worker_input=ctx["worker_input_obj"],
        worker_input_sha256=ctx["worker_input_digest"],
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    report, _, _ = score_noapple_run(
        prediction_raw=pred_raw,
        expected_prediction_sha256=pred_digest,
        truth_raw=ctx["truth_raw"],
        expected_truth_sha256=ctx["truth_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        scorer_id="scorer-1",
        tolerance_ms=500,
    )

    chi = next(p for p in report.production_results if p.production_id == "production-chi-uta")
    assert chi.event_metrics.true_positives == 1
    assert chi.event_metrics.false_positives == 9
    assert chi.event_metrics.false_negatives == 9
    assert chi.event_metrics.precision == 0.10
    assert chi.passed is False
    assert report.gate_passed is False


def test_score_noapple_average_masking_rejected(base_setup):
    ctx = base_setup
    # Production 1 (chi): 10 GT events, 10 perfect predictions -> P=1.0, R=1.0
    # Production 2 (lal): 10 GT events. Let's predict 7 correctly (i=0..6), 3 missed (i=7..9),
    # and 3 false alarms at 24000+ ms far away from all GT events.
    # P = 7/10 = 0.70 (< 0.85), R = 7/10 = 0.70 (< 0.85).
    # Combined: TP = 17, FP = 3, FN = 3 -> Pooled Precision = 17/20 = 0.85, Recall = 17/20 = 0.85.
    # Overall pooled meets 0.85, BUT lal MUST fail the gate!
    lal_events = [
        DetectedEvent(
            event_type="pass",
            start_ms=i * 2000,
            end_ms=i * 2000 + 500,
            confidence=0.90,
        )
        for i in range(7)
    ] + [
        # 3 false positive events far away in time
        DetectedEvent(
            event_type="pass",
            start_ms=24000 + i * 1000,
            end_ms=24000 + i * 1000 + 500,
            confidence=0.80,
        )
        for i in range(3)
    ]
    predictions = make_perfect_predictions()
    predictions[1] = AssetPrediction(
        asset_id="held-video-lal",
        media_kind="video",
        events=tuple(lal_events),
        identities=(),
    )

    _, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=ctx["auth_obj"],
        auth_sha256=ctx["auth_digest"],
        worker_input=ctx["worker_input_obj"],
        worker_input_sha256=ctx["worker_input_digest"],
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    report, _, _ = score_noapple_run(
        prediction_raw=pred_raw,
        expected_prediction_sha256=pred_digest,
        truth_raw=ctx["truth_raw"],
        expected_truth_sha256=ctx["truth_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        scorer_id="scorer-1",
        tolerance_ms=500,
    )

    # Check overall
    assert report.overall_event_metrics.precision == 0.85
    assert report.overall_event_metrics.recall == 0.85
    assert report.overall_event_metrics.passed is True  # Overall average passes 0.85

    # But per-production gate:
    chi = next(p for p in report.production_results if p.production_id == "production-chi-uta")
    lal = next(p for p in report.production_results if p.production_id == "production-lal-bos")
    assert chi.passed is True
    assert lal.passed is False  # Fails!
    assert report.gate_passed is False
    assert report.gate_details["all_productions_passed"] is False
    assert report.gate_details["failed_productions"] == ["production-lal-bos"]


def test_score_noapple_identity_far_exceeded(base_setup):
    ctx = base_setup
    # In held-image-chi: 10 unknown queries. Let's make 2 of them match a person (false accept!).
    # Total unknown = 20, false accepts = 2 -> FAR = 2/20 = 0.10 (> 0.05).
    predictions = make_perfect_predictions()
    chi_idents = list(predictions[2].identities)
    # Replace two unknown predictions with a matched person
    chi_idents[10] = DetectedIdentity(track_id="track-unknown-chi-0", matched_person_id="person-a", confidence=0.88)
    chi_idents[11] = DetectedIdentity(track_id="track-unknown-chi-1", matched_person_id="person-b", confidence=0.88)
    predictions[2] = AssetPrediction(
        asset_id="held-image-chi",
        media_kind="image",
        events=(),
        identities=tuple(chi_idents),
    )

    _, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=ctx["auth_obj"],
        auth_sha256=ctx["auth_digest"],
        worker_input=ctx["worker_input_obj"],
        worker_input_sha256=ctx["worker_input_digest"],
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    report, _, _ = score_noapple_run(
        prediction_raw=pred_raw,
        expected_prediction_sha256=pred_digest,
        truth_raw=ctx["truth_raw"],
        expected_truth_sha256=ctx["truth_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        scorer_id="scorer-1",
    )

    assert report.identity_metrics.false_accept_rate == 0.10
    assert report.identity_metrics.threshold_passed is False
    assert report.identity_metrics.passed is False
    assert report.gate_passed is False


def test_score_noapple_identity_recall_below_threshold(base_setup):
    ctx = base_setup
    # Known queries: 20 total. Miss 5 of them -> 15/20 = 0.75 (< 0.80).
    predictions = make_perfect_predictions()
    chi_idents = list(predictions[2].identities)
    for i in range(5):
        chi_idents[i] = DetectedIdentity(track_id=f"track-known-a-{i}", matched_person_id=None, confidence=0.0)
    predictions[2] = AssetPrediction(
        asset_id="held-image-chi",
        media_kind="image",
        events=(),
        identities=tuple(chi_idents),
    )

    _, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=ctx["auth_obj"],
        auth_sha256=ctx["auth_digest"],
        worker_input=ctx["worker_input_obj"],
        worker_input_sha256=ctx["worker_input_digest"],
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    report, _, _ = score_noapple_run(
        prediction_raw=pred_raw,
        expected_prediction_sha256=pred_digest,
        truth_raw=ctx["truth_raw"],
        expected_truth_sha256=ctx["truth_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        scorer_id="scorer-1",
    )

    assert report.identity_metrics.known_recall == 0.75
    assert report.identity_metrics.threshold_passed is False
    assert report.gate_passed is False


def test_score_noapple_truth_access_isolated_before_prediction_verification(base_setup):
    ctx = base_setup
    predictions = make_perfect_predictions()
    _, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=ctx["auth_obj"],
        auth_sha256=ctx["auth_digest"],
        worker_input=ctx["worker_input_obj"],
        worker_input_sha256=ctx["worker_input_digest"],
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    # Tamper prediction raw
    tampered_raw = pred_raw.replace(b"succeeded", b"tampered_")

    with pytest.raises(PredictionExecutionError, match="hash mismatch"):
        score_noapple_run(
            prediction_raw=tampered_raw,
            expected_prediction_sha256=pred_digest,
            truth_raw=ctx["truth_raw"],
            expected_truth_sha256=ctx["truth_digest"],
            auth_raw=ctx["auth_raw"],
            expected_auth_sha256=ctx["auth_digest"],
            worker_input_raw=ctx["worker_input_raw"],
            expected_worker_input_sha256=ctx["worker_input_digest"],
            manifest_raw=ctx["manifest_raw"],
            expected_manifest_sha256=ctx["manifest_digest"],
            policy_raw=ctx["policy_raw"],
            expected_policy_sha256=ctx["policy_digest"],
            scorer_id="scorer-1",
        )


def test_score_noapple_truth_commitment_hash_mismatch(base_setup):
    ctx = base_setup
    predictions = make_perfect_predictions()
    _, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=ctx["auth_obj"],
        auth_sha256=ctx["auth_digest"],
        worker_input=ctx["worker_input_obj"],
        worker_input_sha256=ctx["worker_input_digest"],
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    with pytest.raises(ScoringExecutionError, match="truth commitment hash mismatch"):
        score_noapple_run(
            prediction_raw=pred_raw,
            expected_prediction_sha256=pred_digest,
            truth_raw=ctx["truth_raw"],
            expected_truth_sha256="f" * 64,  # wrong expected digest!
            auth_raw=ctx["auth_raw"],
            expected_auth_sha256=ctx["auth_digest"],
            worker_input_raw=ctx["worker_input_raw"],
            expected_worker_input_sha256=ctx["worker_input_digest"],
            manifest_raw=ctx["manifest_raw"],
            expected_manifest_sha256=ctx["manifest_digest"],
            policy_raw=ctx["policy_raw"],
            expected_policy_sha256=ctx["policy_digest"],
            scorer_id="scorer-1",
        )


def test_score_noapple_role_separation(base_setup):
    ctx = base_setup
    predictions = make_perfect_predictions()
    _, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=ctx["auth_obj"],
        auth_sha256=ctx["auth_digest"],
        worker_input=ctx["worker_input_obj"],
        worker_input_sha256=ctx["worker_input_digest"],
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    # Developer cannot score
    with pytest.raises(ScoringExecutionError, match="does not match policy scorer"):
        score_noapple_run(
            prediction_raw=pred_raw,
            expected_prediction_sha256=pred_digest,
            truth_raw=ctx["truth_raw"],
            expected_truth_sha256=ctx["truth_digest"],
            auth_raw=ctx["auth_raw"],
            expected_auth_sha256=ctx["auth_digest"],
            worker_input_raw=ctx["worker_input_raw"],
            expected_worker_input_sha256=ctx["worker_input_digest"],
            manifest_raw=ctx["manifest_raw"],
            expected_manifest_sha256=ctx["manifest_digest"],
            policy_raw=ctx["policy_raw"],
            expected_policy_sha256=ctx["policy_digest"],
            scorer_id="developer-1",
        )

    # Runner operator cannot score
    with pytest.raises(ScoringExecutionError, match="does not match policy scorer"):
        score_noapple_run(
            prediction_raw=pred_raw,
            expected_prediction_sha256=pred_digest,
            truth_raw=ctx["truth_raw"],
            expected_truth_sha256=ctx["truth_digest"],
            auth_raw=ctx["auth_raw"],
            expected_auth_sha256=ctx["auth_digest"],
            worker_input_raw=ctx["worker_input_raw"],
            expected_worker_input_sha256=ctx["worker_input_digest"],
            manifest_raw=ctx["manifest_raw"],
            expected_manifest_sha256=ctx["manifest_digest"],
            policy_raw=ctx["policy_raw"],
            expected_policy_sha256=ctx["policy_digest"],
            scorer_id="operator-1",
        )


def test_wilson_ci_computation():
    assert compute_wilson_ci_95(0, 0) == (0.0, 0.0)
    assert compute_wilson_ci_95(0, 10) == (0.0, 0.277533)
    assert compute_wilson_ci_95(10, 10) == (0.722467, 1.0)
    low, high = compute_wilson_ci_95(50, 100)
    assert 0.0 <= low < 0.5 < high <= 1.0
    assert low == pytest.approx(0.4038, abs=0.01)
    assert high == pytest.approx(0.5962, abs=0.01)


def test_scoring_report_tamper_detected(base_setup):
    ctx = base_setup
    predictions = make_perfect_predictions()
    _, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=ctx["auth_obj"],
        auth_sha256=ctx["auth_digest"],
        worker_input=ctx["worker_input_obj"],
        worker_input_sha256=ctx["worker_input_digest"],
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    report, report_raw, report_digest = score_noapple_run(
        prediction_raw=pred_raw,
        expected_prediction_sha256=pred_digest,
        truth_raw=ctx["truth_raw"],
        expected_truth_sha256=ctx["truth_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        scorer_id="scorer-1",
    )

    tampered_raw = report_raw.replace(b'"gate_passed":true', b'"gate_passed":false')
    with pytest.raises(ScoringExecutionError, match="hash mismatch"):
        parse_noapple_scoring_report(tampered_raw, expected_sha256=report_digest)


def test_parse_noapple_truth_commitment_direct(base_setup):
    ctx = base_setup
    truth = parse_noapple_truth_commitment(
        ctx["truth_raw"],
        expected_sha256=ctx["truth_digest"],
        manifest=ctx["manifest_obj"],
    )
    assert isinstance(truth, NoAppleTruthCommitment)
    assert truth.custodian_id == "custodian-1"
    assert len(truth.assets) == 4

    # Test policy mismatch
    tampered = dict(ctx["truth_payload"])
    tampered["policy_sha256"] = "9" * 64
    raw_tampered, digest_tampered = canonical_encode(tampered)
    with pytest.raises(ScoringExecutionError, match="truth commitment policy hash mismatch"):
        parse_noapple_truth_commitment(
            raw_tampered,
            expected_sha256=digest_tampered,
            manifest=ctx["manifest_obj"],
        )
