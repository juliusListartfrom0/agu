"""Unit tests for T4/T5 unlabelled prediction run, sealing, verification, and anti-overwrite protection."""

import hashlib
import json
import time
from pathlib import Path

import pytest

from app.analysis.evidence_authorization import (
    RunAuthorizationLedger,
    RunAuthorizationReplayError,
    create_noapple_run_authorization,
)
from app.analysis.evidence_manifest import parse_noapple_data_manifest, project_noapple_worker_input
from app.analysis.evidence_prediction import (
    AssetPrediction,
    DetectedEvent,
    DetectedIdentity,
    NoApplePredictionRecord,
    PredictionExecutionError,
    PredictionOverwriteError,
    PredictionResourceUsage,
    run_noapple_prediction_task,
    seal_noapple_predictions,
    verify_noapple_sealed_predictions,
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


def make_asset(name: str, split: str, kind: str = "video") -> dict:
    return {
        "asset_id": name,
        "split": split,
        "media_kind": kind,
        "source_id": f"source-{name}",
        "production_id": f"production-{name}",
        "session_id": f"session-{name}",
        "near_duplicate_group": f"group-{name}",
        "original_source_sha256": hashlib.sha256(f"source-{name}".encode()).hexdigest(),
        "content_sha256": hashlib.sha256(name.encode()).hexdigest(),
        "rights_record_sha256": "d" * 64,
        "start_ms": 0 if kind == "video" else None,
        "end_ms": 1000 if kind == "video" else None,
    }


@pytest.fixture
def manifest_payload(policy_payload):
    _, policy_digest = canonical_encode(policy_payload)
    return {
        "schema_version": "agu.noapple-data-manifest.v1",
        "evidence_class": "data_manifest_declaration_only",
        "policy_sha256": policy_digest,
        "custodian_id": "custodian-1",
        "truth_commitment_sha256": "e" * 64,
        "dedup_review_sha256": "f" * 64,
        "rights_ledger_sha256": "a" * 64,
        "required_productions": ["production-held"],
        "assets": [
            make_asset("enrolled", "enrollment", "image"),
            make_asset("dev", "dev"),
            make_asset("held", "heldout"),
        ],
        "identity_support": {
            "known_queries": 20,
            "unknown_queries": 20,
            "per_person": [
                {"person_id": "person-a", "known_queries": 10},
                {"person_id": "person-b", "known_queries": 10},
            ],
        },
    }


@pytest.fixture
def full_context(policy_payload, manifest_payload):
    policy_raw, policy_digest = canonical_encode(policy_payload)
    manifest_raw, manifest_digest = canonical_encode(manifest_payload)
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
        run_id="run-predict-001",
        policy_sha256=policy_digest,
        manifest_sha256=manifest_digest,
        worker_input_sha256=worker_input_digest,
        code_commit_sha="a" * 40,
        dependency_lock_sha256="b" * 64,
        runner_image_id="sha256:" + "c" * 64,
        model_weights_sha256="d" * 64,
        checkpoint_a_review_sha256="e" * 64,
        resource_budget={
            "timeout_seconds": 10,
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
        "worker_input_obj": worker_input_obj,
        "worker_input_raw": worker_input_raw,
        "worker_input_digest": worker_input_digest,
        "auth_obj": auth_obj,
        "auth_raw": auth_raw,
        "auth_digest": auth_digest,
    }


def dummy_predict_fn(asset):
    return {
        "events": [
            {"event_type": "shoot", "start_ms": 100, "end_ms": 500, "confidence": 0.92},
        ],
        "identities": [
            {"track_id": "track_1", "matched_person_id": "person-a", "confidence": 0.88},
        ],
    }


def test_end_to_end_prediction_run_and_sealing(full_context, tmp_path: Path):
    ledger = RunAuthorizationLedger(tmp_path / "ledger")
    output_path = tmp_path / "predictions.sealed.json"

    record, raw, digest = run_noapple_prediction_task(
        auth=full_context["auth_obj"],
        auth_raw=full_context["auth_raw"],
        auth_sha256=full_context["auth_digest"],
        worker_input=full_context["worker_input_obj"],
        worker_input_raw=full_context["worker_input_raw"],
        worker_input_sha256=full_context["worker_input_digest"],
        ledger=ledger,
        predict_fn=dummy_predict_fn,
        output_path=output_path,
        operator_id="operator-1",
        current_time_iso="2026-09-14T01:00:00Z",
    )

    assert isinstance(record, NoApplePredictionRecord)
    assert record.run_id == "run-predict-001"
    assert isinstance(record.resource_usage, PredictionResourceUsage)
    assert record.resource_usage.status == "succeeded"
    assert record.resource_usage.exit_code == 0
    assert len(record.predictions) == 1
    assert record.predictions[0].asset_id == "held"
    assert len(record.predictions[0].events) == 1
    assert len(record.predictions[0].identities) == 1
    assert isinstance(record.predictions[0].identities[0], DetectedIdentity)
    assert output_path.is_file()
    assert output_path.read_bytes() == raw
    assert ledger.is_consumed("run-predict-001")

    # Verify sealed predictions via scorer verifier
    verified = verify_noapple_sealed_predictions(
        raw,
        expected_sha256=digest,
        auth_raw=full_context["auth_raw"],
        expected_auth_sha256=full_context["auth_digest"],
        worker_input_raw=full_context["worker_input_raw"],
        expected_worker_input_sha256=full_context["worker_input_digest"],
        policy_raw=full_context["policy_raw"],
        expected_policy_sha256=full_context["policy_digest"],
        manifest_raw=full_context["manifest_raw"],
        expected_manifest_sha256=full_context["manifest_digest"],
    )
    assert verified == record


def test_tampered_sealed_predictions_rejected(full_context, tmp_path: Path):
    ledger = RunAuthorizationLedger(tmp_path / "ledger")
    output_path = tmp_path / "predictions.sealed.json"

    _, raw, digest = run_noapple_prediction_task(
        auth=full_context["auth_obj"],
        auth_raw=full_context["auth_raw"],
        auth_sha256=full_context["auth_digest"],
        worker_input=full_context["worker_input_obj"],
        worker_input_raw=full_context["worker_input_raw"],
        worker_input_sha256=full_context["worker_input_digest"],
        ledger=ledger,
        predict_fn=dummy_predict_fn,
        output_path=output_path,
        operator_id="operator-1",
        current_time_iso="2026-09-14T01:00:00Z",
    )

    # Digest mismatch
    with pytest.raises(PredictionExecutionError, match="prediction record hash mismatch"):
        verify_noapple_sealed_predictions(
            raw,
            expected_sha256="0" * 64,
            auth_raw=full_context["auth_raw"],
            expected_auth_sha256=full_context["auth_digest"],
            worker_input_raw=full_context["worker_input_raw"],
            expected_worker_input_sha256=full_context["worker_input_digest"],
            policy_raw=full_context["policy_raw"],
            expected_policy_sha256=full_context["policy_digest"],
            manifest_raw=full_context["manifest_raw"],
            expected_manifest_sha256=full_context["manifest_digest"],
        )

    # Internal tampered payload with claimed sealed_sha256
    parsed = json.loads(raw.decode("utf-8"))
    parsed["predictions"][0]["events"][0]["confidence"] = 0.99
    tampered_raw = json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with pytest.raises(PredictionExecutionError, match="sealed content hash mismatch"):
        verify_noapple_sealed_predictions(
            tampered_raw,
            expected_sha256=hashlib.sha256(tampered_raw).hexdigest(),
            auth_raw=full_context["auth_raw"],
            expected_auth_sha256=full_context["auth_digest"],
            worker_input_raw=full_context["worker_input_raw"],
            expected_worker_input_sha256=full_context["worker_input_digest"],
            policy_raw=full_context["policy_raw"],
            expected_policy_sha256=full_context["policy_digest"],
            manifest_raw=full_context["manifest_raw"],
            expected_manifest_sha256=full_context["manifest_digest"],
        )


def test_reused_authorization_rejected(full_context, tmp_path: Path):
    ledger = RunAuthorizationLedger(tmp_path / "ledger")
    output_path = tmp_path / "predictions.sealed.json"

    # First run succeeds
    run_noapple_prediction_task(
        auth=full_context["auth_obj"],
        auth_raw=full_context["auth_raw"],
        auth_sha256=full_context["auth_digest"],
        worker_input=full_context["worker_input_obj"],
        worker_input_raw=full_context["worker_input_raw"],
        worker_input_sha256=full_context["worker_input_digest"],
        ledger=ledger,
        predict_fn=dummy_predict_fn,
        output_path=output_path,
        operator_id="operator-1",
        current_time_iso="2026-09-14T01:00:00Z",
    )

    # Second run with same auth fails
    output_path2 = tmp_path / "predictions2.sealed.json"
    with pytest.raises(RunAuthorizationReplayError, match="already been consumed"):
        run_noapple_prediction_task(
            auth=full_context["auth_obj"],
            auth_raw=full_context["auth_raw"],
            auth_sha256=full_context["auth_digest"],
            worker_input=full_context["worker_input_obj"],
            worker_input_raw=full_context["worker_input_raw"],
            worker_input_sha256=full_context["worker_input_digest"],
            ledger=ledger,
            predict_fn=dummy_predict_fn,
            output_path=output_path2,
            operator_id="operator-1",
            current_time_iso="2026-09-14T02:00:00Z",
        )


def test_output_overwrite_forbidden(full_context, tmp_path: Path):
    ledger = RunAuthorizationLedger(tmp_path / "ledger")
    output_path = tmp_path / "existing.json"
    output_path.write_text("existing content", encoding="utf-8")

    with pytest.raises(PredictionOverwriteError, match="already exists"):
        run_noapple_prediction_task(
            auth=full_context["auth_obj"],
            auth_raw=full_context["auth_raw"],
            auth_sha256=full_context["auth_digest"],
            worker_input=full_context["worker_input_obj"],
            worker_input_raw=full_context["worker_input_raw"],
            worker_input_sha256=full_context["worker_input_digest"],
            ledger=ledger,
            predict_fn=dummy_predict_fn,
            output_path=output_path,
            operator_id="operator-1",
            current_time_iso="2026-09-14T01:00:00Z",
        )


def test_incomplete_asset_coverage_rejected(full_context):
    # Predict function omits the required asset
    with pytest.raises(PredictionExecutionError, match="predictions must exactly cover query assets"):
        seal_noapple_predictions(
            predictions=[],
            auth=full_context["auth_obj"],
            auth_sha256=full_context["auth_digest"],
            worker_input=full_context["worker_input_obj"],
            worker_input_sha256=full_context["worker_input_digest"],
            resource_usage={
                "duration_seconds": 1.0,
                "exit_code": 0,
                "peak_memory_mb": 0.0,
                "status": "succeeded",
            },
        )


def test_event_interval_validation():
    with pytest.raises(ValueError, match="strictly less than"):
        DetectedEvent(event_type="shoot", start_ms=500, end_ms=500, confidence=0.9)

    with pytest.raises(ValueError, match="strictly less than"):
        DetectedEvent(event_type="shoot", start_ms=600, end_ms=500, confidence=0.9)


def test_duplicate_prediction_asset_rejected(full_context):
    pred = AssetPrediction(asset_id="held", media_kind="video")
    with pytest.raises(PredictionExecutionError, match="duplicate prediction"):
        seal_noapple_predictions(
            predictions=[pred, pred],
            auth=full_context["auth_obj"],
            auth_sha256=full_context["auth_digest"],
            worker_input=full_context["worker_input_obj"],
            worker_input_sha256=full_context["worker_input_digest"],
            resource_usage={
                "duration_seconds": 1.0,
                "exit_code": 0,
                "peak_memory_mb": 0.0,
                "status": "succeeded",
            },
        )


def test_auth_worker_input_mismatch_rejected(full_context):
    pred = AssetPrediction(asset_id="held", media_kind="video")
    with pytest.raises(PredictionExecutionError, match="worker input hash does not match"):
        seal_noapple_predictions(
            predictions=[pred],
            auth=full_context["auth_obj"],
            auth_sha256=full_context["auth_digest"],
            worker_input=full_context["worker_input_obj"],
            worker_input_sha256="0" * 64,
            resource_usage={
                "duration_seconds": 1.0,
                "exit_code": 0,
                "peak_memory_mb": 0.0,
                "status": "succeeded",
            },
        )


def test_prediction_timeout_handling(full_context, tmp_path: Path):
    ledger = RunAuthorizationLedger(tmp_path / "ledger")
    output_path = tmp_path / "timeout.sealed.json"

    # Create authorization with 1 second timeout
    timeout_auth, timeout_raw, timeout_digest = create_noapple_run_authorization(
        run_id="run-timeout-001",
        policy_sha256=full_context["policy_digest"],
        manifest_sha256=full_context["manifest_digest"],
        worker_input_sha256=full_context["worker_input_digest"],
        code_commit_sha="a" * 40,
        dependency_lock_sha256="b" * 64,
        runner_image_id="sha256:" + "c" * 64,
        model_weights_sha256="d" * 64,
        checkpoint_a_review_sha256="e" * 64,
        resource_budget={
            "timeout_seconds": 1,
            "memory_mb": 4096,
            "pids_limit": 128,
            "cpus": 2,
        },
        authorized_by="reviewer-1",
        operator_id="operator-1",
        created_at_iso="2026-09-14T00:00:00Z",
        expires_at_iso="2026-09-15T00:00:00Z",
    )

    def slow_predict_fn(asset):
        time.sleep(1.05)
        return {"events": [], "identities": []}

    with pytest.raises(PredictionExecutionError, match="timeout budget"):
        run_noapple_prediction_task(
            auth=timeout_auth,
            auth_raw=timeout_raw,
            auth_sha256=timeout_digest,
            worker_input=full_context["worker_input_obj"],
            worker_input_raw=full_context["worker_input_raw"],
            worker_input_sha256=full_context["worker_input_digest"],
            ledger=ledger,
            predict_fn=slow_predict_fn,
            output_path=output_path,
            operator_id="operator-1",
            current_time_iso="2026-09-14T01:00:00Z",
        )
    # The authorization was consumed even when timeout occurred
    assert ledger.is_consumed("run-timeout-001")
