"""Unit tests for T7 independent VLM review protocol, raw audit sealing, and conflict adjudication."""

import hashlib
import json

import pytest

from app.analysis.evidence_authorization import create_noapple_run_authorization
from app.analysis.evidence_manifest import (
    parse_noapple_data_manifest,
    project_noapple_worker_input,
)
from app.analysis.evidence_prediction import (
    AssetPrediction,
    DetectedEvent,
    DetectedIdentity,
    PredictionResourceUsage,
    seal_noapple_predictions,
)
from app.analysis.evidence_vlm_review import (
    ClipSamplingConfig,
    NoAppleVlmAdjudicationReport,
    NoAppleVlmAuditRecord,
    NoAppleVlmProtocol,
    VlmAuditItem,
    VlmReviewExecutionError,
    adjudicate_noapple_vlm_conflicts,
    parse_noapple_vlm_adjudication_report,
    parse_noapple_vlm_audit_record,
    parse_noapple_vlm_protocol,
    seal_noapple_vlm_audit_record,
)


def canonical_encode(payload: dict) -> tuple[bytes, str]:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return raw, hashlib.sha256(raw).hexdigest()


@pytest.fixture
def base_context():
    vlm_protocol_template = {
        "schema_version": "agu.noapple-vlm-protocol.v1",
        "evidence_class": "vlm_protocol_definition_only",
        "model_name": "Qwen2.5-VL-7B-Instruct",
        "model_weights_sha256": "e" * 64,
        "license_spdx": "Apache-2.0",
        "prompt_template": "Analyze this basketball action sequence. Output JSON with 'action', 'confidence', 'rationale'.",
        "clip_sampling": {
            "max_frames": 5,
            "target_fps": 30.0,
            "resolution_width": 384,
            "resolution_height": 384,
        },
        "audited_productions": ["production-chi-uta", "production-lal-bos"],
        "coverage_rate_min": 0.20,
    }
    vlm_protocol_raw, vlm_protocol_digest = canonical_encode(vlm_protocol_template)

    # Policy template
    policy_payload = {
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
        "vlm_protocol_sha256": vlm_protocol_digest,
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
    policy_raw, policy_digest = canonical_encode(policy_payload)

    # Manifest
    def make_asset(name, split, prod, kind="video"):
        return {
            "asset_id": name,
            "split": split,
            "media_kind": kind,
            "source_id": f"src-{name}",
            "production_id": prod,
            "session_id": f"sess-{name}",
            "near_duplicate_group": f"ndg-{name}",
            "original_source_sha256": hashlib.sha256(f"src-{name}".encode()).hexdigest(),
            "content_sha256": hashlib.sha256(name.encode()).hexdigest(),
            "rights_record_sha256": "d" * 64,
            "start_ms": 0 if kind == "video" else None,
            "end_ms": 30000 if kind == "video" else None,
        }

    manifest_template = {
        "schema_version": "agu.noapple-data-manifest.v1",
        "evidence_class": "data_manifest_declaration_only",
        "policy_sha256": policy_digest,
        "custodian_id": "custodian-1",
        "truth_commitment_sha256": "f" * 64,
        "dedup_review_sha256": "f" * 64,
        "rights_ledger_sha256": "a" * 64,
        "required_productions": ["production-chi-uta", "production-lal-bos"],
        "assets": [
            make_asset("enrolled-1", "enrollment", "production-enrolled", kind="image"),
            make_asset("held-video-chi", "heldout", "production-chi-uta", kind="video"),
            make_asset("held-video-lal", "heldout", "production-lal-bos", kind="video"),
            make_asset("held-image-chi", "heldout", "production-chi-uta", kind="image"),
            make_asset("held-image-lal", "heldout", "production-lal-bos", kind="image"),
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
    manifest_raw, manifest_digest = canonical_encode(manifest_template)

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
        run_id="run-vlm-001",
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

    # Predictions
    predictions = [
        AssetPrediction(
            asset_id="held-video-chi",
            media_kind="video",
            events=(
                DetectedEvent(event_type="shoot", start_ms=1000, end_ms=2000, confidence=0.92),
                DetectedEvent(event_type="pass", start_ms=3000, end_ms=4000, confidence=0.88),
            ),
            identities=(),
        ),
        AssetPrediction(
            asset_id="held-video-lal",
            media_kind="video",
            events=(
                DetectedEvent(event_type="pass", start_ms=1000, end_ms=2000, confidence=0.90),
                DetectedEvent(event_type="shoot", start_ms=5000, end_ms=6000, confidence=0.94),
            ),
            identities=(),
        ),
        AssetPrediction(
            asset_id="held-image-chi",
            media_kind="image",
            events=(),
            identities=(DetectedIdentity(track_id="t1", matched_person_id="person-a", confidence=0.9),),
        ),
        AssetPrediction(
            asset_id="held-image-lal",
            media_kind="image",
            events=(),
            identities=(DetectedIdentity(track_id="t2", matched_person_id="person-b", confidence=0.9),),
        ),
    ]

    _, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=auth_obj,
        auth_sha256=auth_digest,
        worker_input=worker_input_obj,
        worker_input_sha256=worker_input_digest,
        resource_usage=PredictionResourceUsage(
            duration_seconds=5.0,
            exit_code=0,
            peak_memory_mb=1024.0,
            status="succeeded",
        ),
    )

    return {
        "policy_raw": policy_raw,
        "policy_digest": policy_digest,
        "vlm_protocol_raw": vlm_protocol_raw,
        "vlm_protocol_digest": vlm_protocol_digest,
        "manifest_obj": manifest_obj,
        "manifest_raw": manifest_raw,
        "manifest_digest": manifest_digest,
        "worker_input_obj": worker_input_obj,
        "worker_input_raw": worker_input_raw,
        "worker_input_digest": worker_input_digest,
        "auth_obj": auth_obj,
        "auth_raw": auth_raw,
        "auth_digest": auth_digest,
        "pred_raw": pred_raw,
        "pred_digest": pred_digest,
    }


def test_parse_noapple_vlm_protocol_success(base_context):
    ctx = base_context
    protocol = parse_noapple_vlm_protocol(
        ctx["vlm_protocol_raw"],
        expected_sha256=ctx["vlm_protocol_digest"],
    )
    assert isinstance(protocol, NoAppleVlmProtocol)
    assert protocol.model_name == "Qwen2.5-VL-7B-Instruct"
    assert protocol.license_spdx == "Apache-2.0"
    assert protocol.coverage_rate_min == 0.20


def test_vlm_protocol_rejects_ground_truth_leakage():
    with pytest.raises(ValueError, match="cannot contain ground truth token"):
        NoAppleVlmProtocol(
            schema_version="agu.noapple-vlm-protocol.v1",
            evidence_class="vlm_protocol_definition_only",
            model_name="Qwen2.5-VL-7B-Instruct",
            model_weights_sha256="b" * 64,
            license_spdx="Apache-2.0",
            prompt_template="The expected_action is {ground_truth}. Does the player do this?",
            clip_sampling=ClipSamplingConfig(
                max_frames=5,
                target_fps=30.0,
                resolution_width=384,
                resolution_height=384,
            ),
            audited_productions=("production-1",),
            coverage_rate_min=0.20,
        )


def test_seal_noapple_vlm_audit_record_success(base_context):
    ctx = base_context
    items = [
        VlmAuditItem(
            asset_id="held-video-chi",
            event_id="chi-ev-0",
            start_ms=1000,
            end_ms=2000,
            raw_prompt="Analyze action",
            raw_response='{"action": "shoot", "confidence": 0.92}',
            parsed_response={"action": "shoot", "confidence": 0.92},
            vlm_status="success",
            observed_action="shoot",
            confidence=0.92,
            rationale="Jump shot seen",
        ),
    ]

    record, raw, digest = seal_noapple_vlm_audit_record(
        run_id="run-vlm-001",
        vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        prediction_sha256=ctx["pred_digest"],
        audit_items=items,
        manifest=ctx["manifest_obj"],
    )
    assert isinstance(record, NoAppleVlmAuditRecord)
    assert record.sealed_sha256 is not None

    parsed = parse_noapple_vlm_audit_record(raw, expected_sha256=digest)
    assert parsed.sealed_sha256 == record.sealed_sha256


def test_seal_noapple_vlm_audit_input_pollution_rejected(base_context):
    ctx = base_context
    # asset-not-in-heldout is not in manifest heldout!
    items = [
        VlmAuditItem(
            asset_id="asset-not-in-heldout",
            event_id="ev-0",
            start_ms=1000,
            end_ms=2000,
            raw_prompt="Analyze action",
            raw_response='{"action": "shoot"}',
            vlm_status="success",
        ),
    ]

    with pytest.raises(VlmReviewExecutionError, match="not an authorized heldout asset"):
        seal_noapple_vlm_audit_record(
            run_id="run-vlm-001",
            vlm_protocol_sha256=ctx["vlm_protocol_digest"],
            prediction_sha256=ctx["pred_digest"],
            audit_items=items,
            manifest=ctx["manifest_obj"],
        )


def test_adjudicate_noapple_vlm_conflicts_end_to_end_no_conflicts(base_context):
    ctx = base_context
    # Audit items match predictions perfectly:
    # held-video-chi: 1000..2000 is shoot
    # held-video-lal: 1000..2000 is pass
    items = [
        VlmAuditItem(
            asset_id="held-video-chi",
            event_id="chi-ev-0",
            start_ms=1000,
            end_ms=2000,
            raw_prompt="Analyze action",
            raw_response='{"action": "shoot", "confidence": 0.92}',
            parsed_response={"action": "shoot", "confidence": 0.92},
            vlm_status="success",
            observed_action="shoot",
            confidence=0.92,
        ),
        VlmAuditItem(
            asset_id="held-video-lal",
            event_id="lal-ev-0",
            start_ms=1000,
            end_ms=2000,
            raw_prompt="Analyze action",
            raw_response='{"action": "pass", "confidence": 0.90}',
            parsed_response={"action": "pass", "confidence": 0.90},
            vlm_status="success",
            observed_action="pass",
            confidence=0.90,
        ),
    ]

    _, vlm_audit_raw, vlm_audit_digest = seal_noapple_vlm_audit_record(
        run_id="run-vlm-001",
        vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        prediction_sha256=ctx["pred_digest"],
        audit_items=items,
        manifest=ctx["manifest_obj"],
    )

    report, raw_report, report_digest = adjudicate_noapple_vlm_conflicts(
        vlm_audit_raw=vlm_audit_raw,
        expected_vlm_audit_sha256=vlm_audit_digest,
        prediction_raw=ctx["pred_raw"],
        expected_prediction_sha256=ctx["pred_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        vlm_protocol_raw=ctx["vlm_protocol_raw"],
        expected_vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        adjudicator_id="reviewer-1",
    )

    assert isinstance(report, NoAppleVlmAdjudicationReport)
    assert report.total_audited == 2
    assert report.conflict_count == 0
    assert report.unresolved_conflict_count == 0
    assert report.gate_passed is True

    parsed = parse_noapple_vlm_adjudication_report(raw_report, expected_sha256=report_digest)
    assert parsed.gate_passed is True


def test_adjudicate_noapple_vlm_conflicts_resolved_by_human(base_context):
    ctx = base_context
    # held-video-lal predicted "pass" at 1000..2000, but VLM says "dribble"!
    items = [
        VlmAuditItem(
            asset_id="held-video-lal",
            event_id="lal-ev-0",
            start_ms=1000,
            end_ms=2000,
            raw_prompt="Analyze action",
            raw_response='{"action": "dribble", "confidence": 0.85}',
            parsed_response={"action": "dribble", "confidence": 0.85},
            vlm_status="success",
            observed_action="dribble",
            confidence=0.85,
        ),
    ]

    _, vlm_audit_raw, vlm_audit_digest = seal_noapple_vlm_audit_record(
        run_id="run-vlm-001",
        vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        prediction_sha256=ctx["pred_digest"],
        audit_items=items,
        manifest=ctx["manifest_obj"],
    )

    # Human adjudication is supplied: reviewer confirms model
    human_adjudications = {
        ("held-video-lal", "lal-ev-0"): (
            "confirmed_model",
            "Chest pass clearly initiated and caught at t=1.8s; VLM confused preliminary dribble.",
        )
    }

    report, _, _ = adjudicate_noapple_vlm_conflicts(
        vlm_audit_raw=vlm_audit_raw,
        expected_vlm_audit_sha256=vlm_audit_digest,
        prediction_raw=ctx["pred_raw"],
        expected_prediction_sha256=ctx["pred_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        vlm_protocol_raw=ctx["vlm_protocol_raw"],
        expected_vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        adjudicator_id="reviewer-1",
        human_adjudications=human_adjudications,
    )

    assert report.total_audited == 1
    assert report.conflict_count == 1
    assert report.resolved_conflict_count == 1
    assert report.unresolved_conflict_count == 0
    assert report.gate_passed is True

    conflict = report.conflicts[0]
    assert conflict.conflict_reason == "action_mismatch"
    assert conflict.human_adjudication == "confirmed_model"
    assert "Chest pass clearly" in (conflict.adjudication_notes or "")


def test_adjudicate_noapple_vlm_unresolved_conflicts_gate_failed(base_context):
    ctx = base_context
    # Action mismatch, but NO human adjudication provided -> MUST FAIL!
    items = [
        VlmAuditItem(
            asset_id="held-video-lal",
            event_id="lal-ev-0",
            start_ms=1000,
            end_ms=2000,
            raw_prompt="Analyze action",
            raw_response='{"action": "dribble"}',
            vlm_status="success",
            observed_action="dribble",
        ),
    ]

    _, vlm_audit_raw, vlm_audit_digest = seal_noapple_vlm_audit_record(
        run_id="run-vlm-001",
        vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        prediction_sha256=ctx["pred_digest"],
        audit_items=items,
        manifest=ctx["manifest_obj"],
    )

    report, _, _ = adjudicate_noapple_vlm_conflicts(
        vlm_audit_raw=vlm_audit_raw,
        expected_vlm_audit_sha256=vlm_audit_digest,
        prediction_raw=ctx["pred_raw"],
        expected_prediction_sha256=ctx["pred_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        vlm_protocol_raw=ctx["vlm_protocol_raw"],
        expected_vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        adjudicator_id="reviewer-1",
        human_adjudications=None,  # Not adjudicated!
    )

    assert report.conflict_count == 1
    assert report.resolved_conflict_count == 0
    assert report.unresolved_conflict_count == 1
    assert report.gate_passed is False  # Gate strictly blocks!


def test_adjudicate_noapple_vlm_bad_json_parse_error_handled(base_context):
    ctx = base_context
    items = [
        VlmAuditItem(
            asset_id="held-video-chi",
            event_id="chi-ev-0",
            start_ms=1000,
            end_ms=2000,
            raw_prompt="Analyze action",
            raw_response="This is a bad json string {{{ not valid",
            parsed_response=None,
            vlm_status="parse_error",
        ),
    ]

    _, vlm_audit_raw, vlm_audit_digest = seal_noapple_vlm_audit_record(
        run_id="run-vlm-001",
        vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        prediction_sha256=ctx["pred_digest"],
        audit_items=items,
        manifest=ctx["manifest_obj"],
    )

    # Human adjudicator resolves the parse error
    human_adjudications = {
        ("held-video-chi", "chi-ev-0"): (
            "confirmed_model",
            "Visual verification confirms shoot event occurred.",
        )
    }

    report, _, _ = adjudicate_noapple_vlm_conflicts(
        vlm_audit_raw=vlm_audit_raw,
        expected_vlm_audit_sha256=vlm_audit_digest,
        prediction_raw=ctx["pred_raw"],
        expected_prediction_sha256=ctx["pred_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        vlm_protocol_raw=ctx["vlm_protocol_raw"],
        expected_vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        adjudicator_id="reviewer-1",
        human_adjudications=human_adjudications,
    )

    assert report.conflict_count == 1
    assert report.conflicts[0].conflict_reason == "parse_error"
    assert report.resolved_conflict_count == 1
    assert report.gate_passed is True


def test_adjudicate_noapple_vlm_resource_failure_handled(base_context):
    ctx = base_context
    items = [
        VlmAuditItem(
            asset_id="held-video-chi",
            event_id="chi-ev-0",
            start_ms=1000,
            end_ms=2000,
            raw_prompt="Analyze action",
            raw_response="",
            vlm_status="timeout",
        ),
    ]

    _, vlm_audit_raw, vlm_audit_digest = seal_noapple_vlm_audit_record(
        run_id="run-vlm-001",
        vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        prediction_sha256=ctx["pred_digest"],
        audit_items=items,
        manifest=ctx["manifest_obj"],
    )

    # Human resolves the timeout
    human_adjudications = {
        ("held-video-chi", "chi-ev-0"): (
            "confirmed_model",
            "Timeout during VLM inference; manual visual verification confirms shoot action.",
        )
    }

    report, _, _ = adjudicate_noapple_vlm_conflicts(
        vlm_audit_raw=vlm_audit_raw,
        expected_vlm_audit_sha256=vlm_audit_digest,
        prediction_raw=ctx["pred_raw"],
        expected_prediction_sha256=ctx["pred_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        vlm_protocol_raw=ctx["vlm_protocol_raw"],
        expected_vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        adjudicator_id="reviewer-1",
        human_adjudications=human_adjudications,
    )

    assert report.conflict_count == 1
    assert report.conflicts[0].conflict_reason == "resource_error"
    assert report.gate_passed is True


def test_adjudicate_noapple_vlm_role_separation(base_context):
    ctx = base_context
    items = [
        VlmAuditItem(
            asset_id="held-video-chi",
            event_id="chi-ev-0",
            start_ms=1000,
            end_ms=2000,
            raw_prompt="Analyze action",
            raw_response='{"action": "shoot"}',
            vlm_status="success",
            observed_action="shoot",
        ),
    ]
    _, vlm_audit_raw, vlm_audit_digest = seal_noapple_vlm_audit_record(
        run_id="run-vlm-001",
        vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        prediction_sha256=ctx["pred_digest"],
        audit_items=items,
        manifest=ctx["manifest_obj"],
    )

    # Developer cannot adjudicate
    with pytest.raises(VlmReviewExecutionError, match="does not match policy reviewer"):
        adjudicate_noapple_vlm_conflicts(
            vlm_audit_raw=vlm_audit_raw,
            expected_vlm_audit_sha256=vlm_audit_digest,
            prediction_raw=ctx["pred_raw"],
            expected_prediction_sha256=ctx["pred_digest"],
            auth_raw=ctx["auth_raw"],
            expected_auth_sha256=ctx["auth_digest"],
            worker_input_raw=ctx["worker_input_raw"],
            expected_worker_input_sha256=ctx["worker_input_digest"],
            manifest_raw=ctx["manifest_raw"],
            expected_manifest_sha256=ctx["manifest_digest"],
            policy_raw=ctx["policy_raw"],
            expected_policy_sha256=ctx["policy_digest"],
            vlm_protocol_raw=ctx["vlm_protocol_raw"],
            expected_vlm_protocol_sha256=ctx["vlm_protocol_digest"],
            adjudicator_id="developer-1",
        )

    # Runner operator cannot adjudicate
    with pytest.raises(VlmReviewExecutionError, match="does not match policy reviewer"):
        adjudicate_noapple_vlm_conflicts(
            vlm_audit_raw=vlm_audit_raw,
            expected_vlm_audit_sha256=vlm_audit_digest,
            prediction_raw=ctx["pred_raw"],
            expected_prediction_sha256=ctx["pred_digest"],
            auth_raw=ctx["auth_raw"],
            expected_auth_sha256=ctx["auth_digest"],
            worker_input_raw=ctx["worker_input_raw"],
            expected_worker_input_sha256=ctx["worker_input_digest"],
            manifest_raw=ctx["manifest_raw"],
            expected_manifest_sha256=ctx["manifest_digest"],
            policy_raw=ctx["policy_raw"],
            expected_policy_sha256=ctx["policy_digest"],
            vlm_protocol_raw=ctx["vlm_protocol_raw"],
            expected_vlm_protocol_sha256=ctx["vlm_protocol_digest"],
            adjudicator_id="operator-1",
        )


def test_parse_noapple_vlm_adjudication_report_tamper_detected(base_context):
    ctx = base_context
    items = [
        VlmAuditItem(
            asset_id="held-video-chi",
            event_id="chi-ev-0",
            start_ms=1000,
            end_ms=2000,
            raw_prompt="Analyze action",
            raw_response='{"action": "shoot"}',
            vlm_status="success",
            observed_action="shoot",
        ),
    ]
    _, vlm_audit_raw, vlm_audit_digest = seal_noapple_vlm_audit_record(
        run_id="run-vlm-001",
        vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        prediction_sha256=ctx["pred_digest"],
        audit_items=items,
        manifest=ctx["manifest_obj"],
    )

    report, raw_report, report_digest = adjudicate_noapple_vlm_conflicts(
        vlm_audit_raw=vlm_audit_raw,
        expected_vlm_audit_sha256=vlm_audit_digest,
        prediction_raw=ctx["pred_raw"],
        expected_prediction_sha256=ctx["pred_digest"],
        auth_raw=ctx["auth_raw"],
        expected_auth_sha256=ctx["auth_digest"],
        worker_input_raw=ctx["worker_input_raw"],
        expected_worker_input_sha256=ctx["worker_input_digest"],
        manifest_raw=ctx["manifest_raw"],
        expected_manifest_sha256=ctx["manifest_digest"],
        policy_raw=ctx["policy_raw"],
        expected_policy_sha256=ctx["policy_digest"],
        vlm_protocol_raw=ctx["vlm_protocol_raw"],
        expected_vlm_protocol_sha256=ctx["vlm_protocol_digest"],
        adjudicator_id="reviewer-1",
    )

    tampered_raw = raw_report.replace(b'"gate_passed":true', b'"gate_passed":false')
    with pytest.raises(VlmReviewExecutionError, match="hash mismatch"):
        parse_noapple_vlm_adjudication_report(tampered_raw, expected_sha256=report_digest)
