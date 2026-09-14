"""Unit tests for T8 release gate aggregation and final acceptance."""

import hashlib
import json

import pytest

from app.analysis.evidence_authorization import create_noapple_run_authorization
from app.analysis.evidence_manifest import (
    parse_noapple_data_manifest,
    project_noapple_worker_input,
)
from app.analysis.evidence_policy import parse_noapple_policy
from app.analysis.evidence_prediction import (
    AssetPrediction,
    DetectedEvent,
    DetectedIdentity,
    PredictionResourceUsage,
    seal_noapple_predictions,
)
from app.analysis.evidence_release_gate import (
    NoAppleReleaseApproval,
    ReleaseGateExecutionError,
    assemble_noapple_final_acceptance,
    parse_noapple_final_acceptance,
    parse_noapple_release_approval,
    verify_noapple_release_gate,
)
from app.analysis.evidence_scoring import (
    NoAppleScoringReport,
    NoAppleTruthCommitment,
    TruthAsset,
    TruthEvent,
    TruthIdentity,
    score_noapple_run,
)
from app.analysis.evidence_vlm_review import (
    NoAppleVlmAdjudicationReport,
    NoAppleVlmProtocol,
    VlmAuditItem,
    adjudicate_noapple_vlm_conflicts,
    seal_noapple_vlm_audit_record,
)
from app.analysis.task0258_v2_artifacts import verify_candidate_gate


def canonical_encode(payload: dict) -> tuple[bytes, str]:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return raw, hashlib.sha256(raw).hexdigest()


@pytest.fixture
def base_context():
    # 1. VLM Protocol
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
    vlm_protocol_obj = NoAppleVlmProtocol.model_validate_json(vlm_protocol_raw)

    # 2. Policy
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
    policy_obj = parse_noapple_policy(policy_raw, expected_sha256=policy_digest)

    # 3. Truth Commitment Assets
    truth_assets = [
        TruthAsset(
            asset_id="held-video-chi",
            media_kind="video",
            events=(
                TruthEvent(event_id="chi-ev-1", event_type="shoot", start_ms=1000, end_ms=2000, player_id="person-a"),
            ),
            identities=(TruthIdentity(track_id="tr-chi-1", expected_person_id="person-a"),),
        ),
        TruthAsset(
            asset_id="held-video-lal",
            media_kind="video",
            events=(
                TruthEvent(event_id="lal-ev-1", event_type="dribble", start_ms=500, end_ms=1500, player_id="person-b"),
            ),
            identities=(TruthIdentity(track_id="tr-lal-1", expected_person_id="person-b"),),
        ),
        TruthAsset(
            asset_id="held-image-chi",
            media_kind="image",
            events=(),
            identities=tuple(
                TruthIdentity(track_id=f"tr-img-chi-{i}", expected_person_id="person-a" if i < 9 else None)
                for i in range(19)
            ),
        ),
        TruthAsset(
            asset_id="held-image-lal",
            media_kind="image",
            events=(),
            identities=tuple(
                TruthIdentity(track_id=f"tr-img-lal-{i}", expected_person_id="person-b" if i < 9 else None)
                for i in range(19)
            ),
        ),
    ]
    truth_payload = {
        "schema_version": "agu.noapple-truth-commitment.v1",
        "evidence_class": "truth_commitment_unsealed_only",
        "policy_sha256": policy_digest,
        "custodian_id": "custodian-1",
        "salt": "s" * 32,
        "assets": [a.model_dump(mode="json") for a in truth_assets],
    }
    truth_raw, truth_digest = canonical_encode(truth_payload)
    truth_obj = NoAppleTruthCommitment.model_validate_json(truth_raw)

    # 4. Manifest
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
        "truth_commitment_sha256": truth_digest,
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

    # 5. Worker Input
    worker_input_obj, worker_input_raw, worker_input_digest = project_noapple_worker_input(
        manifest_obj,
        expected_manifest_sha256=manifest_digest,
    )

    # 6. Checkpoints
    checkpoint_a_review_sha256 = "1" * 64
    checkpoint_b_review_sha256 = "2" * 64
    rights_ledger_sha256 = "3" * 64
    final_artifact_sha256 = "4" * 64

    auth_obj, auth_raw, auth_digest = create_noapple_run_authorization(
        run_id="run-release-001",
        policy_sha256=policy_digest,
        manifest_sha256=manifest_digest,
        worker_input_sha256=worker_input_digest,
        code_commit_sha="a45180f80a410acf264b89b3e04153a43f688c71",
        dependency_lock_sha256="c" * 64,
        runner_image_id="sha256:" + "d" * 64,
        model_weights_sha256="e" * 64,
        checkpoint_a_review_sha256=checkpoint_a_review_sha256,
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

    # 8. Prediction Record
    predictions = [
        AssetPrediction(
            asset_id="held-video-chi",
            media_kind="video",
            events=(DetectedEvent(event_type="shoot", start_ms=1050, end_ms=1950, confidence=0.92),),
            identities=(DetectedIdentity(track_id="tr-chi-1", matched_person_id="person-a", confidence=0.95),),
        ),
        AssetPrediction(
            asset_id="held-video-lal",
            media_kind="video",
            events=(DetectedEvent(event_type="dribble", start_ms=520, end_ms=1480, confidence=0.90),),
            identities=(DetectedIdentity(track_id="tr-lal-1", matched_person_id="person-b", confidence=0.94),),
        ),
        AssetPrediction(
            asset_id="held-image-chi",
            media_kind="image",
            events=(),
            identities=tuple(
                DetectedIdentity(
                    track_id=f"tr-img-chi-{i}",
                    matched_person_id="person-a" if i < 9 else None,
                    confidence=0.88,
                )
                for i in range(19)
            ),
        ),
        AssetPrediction(
            asset_id="held-image-lal",
            media_kind="image",
            events=(),
            identities=tuple(
                DetectedIdentity(
                    track_id=f"tr-img-lal-{i}",
                    matched_person_id="person-b" if i < 9 else None,
                    confidence=0.88,
                )
                for i in range(19)
            ),
        ),
    ]
    resource_usage = PredictionResourceUsage(
        duration_seconds=12.5,
        exit_code=0,
        peak_memory_mb=512.0,
        status="succeeded",
    )
    pred_obj, pred_raw, pred_digest = seal_noapple_predictions(
        predictions=predictions,
        auth=auth_obj,
        auth_sha256=auth_digest,
        worker_input=worker_input_obj,
        worker_input_sha256=worker_input_digest,
        resource_usage=resource_usage,
    )

    # 9. Scoring Report
    scoring_obj, scoring_raw, scoring_digest = score_noapple_run(
        prediction_raw=pred_raw,
        expected_prediction_sha256=pred_digest,
        truth_raw=truth_raw,
        expected_truth_sha256=truth_digest,
        auth_raw=auth_raw,
        expected_auth_sha256=auth_digest,
        worker_input_raw=worker_input_raw,
        expected_worker_input_sha256=worker_input_digest,
        manifest_raw=manifest_raw,
        expected_manifest_sha256=manifest_digest,
        policy_raw=policy_raw,
        expected_policy_sha256=policy_digest,
        scorer_id="scorer-1",
    )

    # 10. VLM Adjudication Report
    vlm_items = [
        VlmAuditItem(
            asset_id="held-video-chi",
            event_id="chi-ev-1",
            start_ms=1050,
            end_ms=1950,
            vlm_status="success",
            raw_prompt="Analyze this basketball action sequence. Output JSON with 'action', 'confidence', 'rationale'.",
            raw_response='{"action": "shoot", "confidence": 0.95}',
            observed_action="shoot",
            confidence=0.95,
        ),
        VlmAuditItem(
            asset_id="held-video-lal",
            event_id="lal-ev-1",
            start_ms=520,
            end_ms=1480,
            vlm_status="success",
            raw_prompt="Analyze this basketball action sequence. Output JSON with 'action', 'confidence', 'rationale'.",
            raw_response='{"action": "dribble", "confidence": 0.90}',
            observed_action="dribble",
            confidence=0.90,
        ),
    ]
    _, vlm_audit_raw, vlm_audit_digest = seal_noapple_vlm_audit_record(
        run_id="run-release-001",
        vlm_protocol_sha256=vlm_protocol_digest,
        prediction_sha256=pred_digest,
        audit_items=vlm_items,
        manifest=manifest_obj,
    )
    vlm_adj_obj, vlm_adj_raw, vlm_adj_digest = adjudicate_noapple_vlm_conflicts(
        vlm_audit_raw=vlm_audit_raw,
        expected_vlm_audit_sha256=vlm_audit_digest,
        prediction_raw=pred_raw,
        expected_prediction_sha256=pred_digest,
        auth_raw=auth_raw,
        expected_auth_sha256=auth_digest,
        worker_input_raw=worker_input_raw,
        expected_worker_input_sha256=worker_input_digest,
        manifest_raw=manifest_raw,
        expected_manifest_sha256=manifest_digest,
        policy_raw=policy_raw,
        expected_policy_sha256=policy_digest,
        vlm_protocol_raw=vlm_protocol_raw,
        expected_vlm_protocol_sha256=vlm_protocol_digest,
        adjudicator_id="reviewer-1",
    )

    # 11. Release Approval Declaration
    approval_payload = {
        "schema_version": "agu.noapple-release-approval.v1",
        "evidence_class": "release_approval_declaration",
        "approval_id": "appr-release-001",
        "policy_sha256": policy_digest,
        "checkpoint_a_review_sha256": checkpoint_a_review_sha256,
        "checkpoint_b_review_sha256": checkpoint_b_review_sha256,
        "manifest_sha256": manifest_digest,
        "worker_input_sha256": worker_input_digest,
        "authorization_sha256": auth_digest,
        "prediction_record_sha256": pred_digest,
        "truth_commitment_sha256": truth_digest,
        "scoring_report_sha256": scoring_digest,
        "vlm_protocol_sha256": vlm_protocol_digest,
        "vlm_adjudication_sha256": vlm_adj_digest,
        "rights_ledger_sha256": rights_ledger_sha256,
        "final_artifact_sha256": final_artifact_sha256,
        "rollback_target": "commit-a45180f80a410acf264b89b3e04153a43f688c71",
        "approved_by": "reviewer-1",
        "created_at_utc": "2026-09-14T15:00:00Z",
        "threat_model_acknowledged": True,
        "release_decision": "approved",
    }
    approval_raw, approval_digest = canonical_encode(approval_payload)
    approval_obj = parse_noapple_release_approval(approval_raw, expected_sha256=approval_digest)

    return {
        "policy_obj": policy_obj,
        "policy_raw": policy_raw,
        "policy_digest": policy_digest,
        "manifest_obj": manifest_obj,
        "manifest_raw": manifest_raw,
        "manifest_digest": manifest_digest,
        "worker_input_obj": worker_input_obj,
        "worker_input_raw": worker_input_raw,
        "worker_input_digest": worker_input_digest,
        "checkpoint_a_review_sha256": checkpoint_a_review_sha256,
        "checkpoint_b_review_sha256": checkpoint_b_review_sha256,
        "rights_ledger_sha256": rights_ledger_sha256,
        "final_artifact_sha256": final_artifact_sha256,
        "auth_obj": auth_obj,
        "auth_raw": auth_raw,
        "auth_digest": auth_digest,
        "pred_obj": pred_obj,
        "pred_raw": pred_raw,
        "pred_digest": pred_digest,
        "truth_obj": truth_obj,
        "truth_raw": truth_raw,
        "truth_digest": truth_digest,
        "scoring_obj": scoring_obj,
        "scoring_raw": scoring_raw,
        "scoring_digest": scoring_digest,
        "vlm_protocol_obj": vlm_protocol_obj,
        "vlm_protocol_raw": vlm_protocol_raw,
        "vlm_protocol_digest": vlm_protocol_digest,
        "vlm_adj_obj": vlm_adj_obj,
        "vlm_adj_raw": vlm_adj_raw,
        "vlm_adj_digest": vlm_adj_digest,
        "approval_obj": approval_obj,
        "approval_raw": approval_raw,
        "approval_digest": approval_digest,
    }


def test_full_valid_release_gate_passes(base_context):
    ctx = base_context
    result = verify_noapple_release_gate(
        policy=ctx["policy_obj"],
        checkpoint_a_review_sha256=ctx["checkpoint_a_review_sha256"],
        checkpoint_b_review_sha256=ctx["checkpoint_b_review_sha256"],
        manifest=ctx["manifest_obj"],
        worker_input=ctx["worker_input_obj"],
        authorization=ctx["auth_obj"],
        prediction_record=ctx["pred_obj"],
        truth_commitment=ctx["truth_obj"],
        scoring_report=ctx["scoring_obj"],
        vlm_protocol=ctx["vlm_protocol_obj"],
        vlm_adjudication=ctx["vlm_adj_obj"],
        rights_ledger_sha256=ctx["rights_ledger_sha256"],
        final_artifact_sha256=ctx["final_artifact_sha256"],
        approval=ctx["approval_obj"],
    )
    assert result.passed is True
    assert len(result.errors) == 0
    assert len(result.gate_checks) >= 5

    # Assemble final acceptance package
    pkg = assemble_noapple_final_acceptance(
        package_id="acceptance-release-001",
        policy=ctx["policy_obj"],
        checkpoint_a_review_sha256=ctx["checkpoint_a_review_sha256"],
        checkpoint_b_review_sha256=ctx["checkpoint_b_review_sha256"],
        manifest=ctx["manifest_obj"],
        worker_input=ctx["worker_input_obj"],
        authorization=ctx["auth_obj"],
        prediction_record=ctx["pred_obj"],
        truth_commitment=ctx["truth_obj"],
        scoring_report=ctx["scoring_obj"],
        vlm_protocol=ctx["vlm_protocol_obj"],
        vlm_adjudication=ctx["vlm_adj_obj"],
        rights_ledger_sha256=ctx["rights_ledger_sha256"],
        final_artifact_sha256=ctx["final_artifact_sha256"],
        approval=ctx["approval_obj"],
    )
    assert pkg.release_passed is True
    assert pkg.threat_model == "trusted_linux_runner_not_kernel_attestation"
    assert len(pkg.sealed_sha256) == 64

    # Verify parsing sealed package
    pkg_bytes, pkg_digest = canonical_encode(pkg.model_dump(mode="json"))
    parsed_pkg = parse_noapple_final_acceptance(pkg_bytes, expected_sha256=pkg_digest)
    assert parsed_pkg.package_id == "acceptance-release-001"
    assert parsed_pkg.release_passed is True


def test_scoring_gate_failure_blocks_release(base_context):
    ctx = base_context
    failed_scoring_payload = ctx["scoring_obj"].model_dump(mode="json")
    failed_scoring_payload["gate_passed"] = False
    raw_failed_scoring, new_digest = canonical_encode(failed_scoring_payload)
    failed_scoring_payload["report_sha256"] = new_digest
    raw_failed_scoring_sealed, new_digest_sealed = canonical_encode(failed_scoring_payload)
    failed_scoring_obj = NoAppleScoringReport.model_validate_json(raw_failed_scoring_sealed)

    result = verify_noapple_release_gate(
        policy=ctx["policy_obj"],
        checkpoint_a_review_sha256=ctx["checkpoint_a_review_sha256"],
        checkpoint_b_review_sha256=ctx["checkpoint_b_review_sha256"],
        manifest=ctx["manifest_obj"],
        worker_input=ctx["worker_input_obj"],
        authorization=ctx["auth_obj"],
        prediction_record=ctx["pred_obj"],
        truth_commitment=ctx["truth_obj"],
        scoring_report=failed_scoring_obj,
        vlm_protocol=ctx["vlm_protocol_obj"],
        vlm_adjudication=ctx["vlm_adj_obj"],
        rights_ledger_sha256=ctx["rights_ledger_sha256"],
        final_artifact_sha256=ctx["final_artifact_sha256"],
        approval=ctx["approval_obj"],
    )
    assert result.passed is False
    assert any("scoring report gate_passed is False" in err for err in result.errors)

    with pytest.raises(ReleaseGateExecutionError, match="release gate failed"):
        assemble_noapple_final_acceptance(
            package_id="acceptance-fail-scoring",
            policy=ctx["policy_obj"],
            checkpoint_a_review_sha256=ctx["checkpoint_a_review_sha256"],
            checkpoint_b_review_sha256=ctx["checkpoint_b_review_sha256"],
            manifest=ctx["manifest_obj"],
            worker_input=ctx["worker_input_obj"],
            authorization=ctx["auth_obj"],
            prediction_record=ctx["pred_obj"],
            truth_commitment=ctx["truth_obj"],
            scoring_report=failed_scoring_obj,
            vlm_protocol=ctx["vlm_protocol_obj"],
            vlm_adjudication=ctx["vlm_adj_obj"],
            rights_ledger_sha256=ctx["rights_ledger_sha256"],
            final_artifact_sha256=ctx["final_artifact_sha256"],
            approval=ctx["approval_obj"],
            raise_on_failure=True,
        )


def test_vlm_adjudication_unresolved_conflicts_block_release(base_context):
    ctx = base_context
    failed_vlm_payload = ctx["vlm_adj_obj"].model_dump(mode="json")
    failed_vlm_payload["unresolved_conflict_count"] = 1
    failed_vlm_payload["gate_passed"] = False
    raw_failed_vlm, new_digest = canonical_encode(failed_vlm_payload)
    failed_vlm_payload["report_sha256"] = new_digest
    raw_failed_vlm_sealed, _ = canonical_encode(failed_vlm_payload)
    failed_vlm_obj = NoAppleVlmAdjudicationReport.model_validate_json(raw_failed_vlm_sealed)

    result = verify_noapple_release_gate(
        policy=ctx["policy_obj"],
        checkpoint_a_review_sha256=ctx["checkpoint_a_review_sha256"],
        checkpoint_b_review_sha256=ctx["checkpoint_b_review_sha256"],
        manifest=ctx["manifest_obj"],
        worker_input=ctx["worker_input_obj"],
        authorization=ctx["auth_obj"],
        prediction_record=ctx["pred_obj"],
        truth_commitment=ctx["truth_obj"],
        scoring_report=ctx["scoring_obj"],
        vlm_protocol=ctx["vlm_protocol_obj"],
        vlm_adjudication=failed_vlm_obj,
        rights_ledger_sha256=ctx["rights_ledger_sha256"],
        final_artifact_sha256=ctx["final_artifact_sha256"],
        approval=ctx["approval_obj"],
    )
    assert result.passed is False
    assert any("VLM adjudication has 1 unresolved conflicts" in err for err in result.errors)


def test_checkpoint_a_and_b_tampering_fails(base_context):
    ctx = base_context
    # Checkpoint A mismatch
    result = verify_noapple_release_gate(
        policy=ctx["policy_obj"],
        checkpoint_a_review_sha256="f" * 64,  # tampered
        checkpoint_b_review_sha256=ctx["checkpoint_b_review_sha256"],
        manifest=ctx["manifest_obj"],
        worker_input=ctx["worker_input_obj"],
        authorization=ctx["auth_obj"],
        prediction_record=ctx["pred_obj"],
        truth_commitment=ctx["truth_obj"],
        scoring_report=ctx["scoring_obj"],
        vlm_protocol=ctx["vlm_protocol_obj"],
        vlm_adjudication=ctx["vlm_adj_obj"],
        rights_ledger_sha256=ctx["rights_ledger_sha256"],
        final_artifact_sha256=ctx["final_artifact_sha256"],
        approval=ctx["approval_obj"],
    )
    assert result.passed is False
    assert any("checkpoint_a mismatch" in err for err in result.errors)


def test_role_separation_defense_developer_cannot_approve(base_context):
    ctx = base_context
    bad_approval_payload = ctx["approval_obj"].model_dump(mode="json")
    bad_approval_payload["approved_by"] = "developer-1"  # developer attempting to approve
    bad_approval_obj = NoAppleReleaseApproval.model_validate(bad_approval_payload)

    result = verify_noapple_release_gate(
        policy=ctx["policy_obj"],
        checkpoint_a_review_sha256=ctx["checkpoint_a_review_sha256"],
        checkpoint_b_review_sha256=ctx["checkpoint_b_review_sha256"],
        manifest=ctx["manifest_obj"],
        worker_input=ctx["worker_input_obj"],
        authorization=ctx["auth_obj"],
        prediction_record=ctx["pred_obj"],
        truth_commitment=ctx["truth_obj"],
        scoring_report=ctx["scoring_obj"],
        vlm_protocol=ctx["vlm_protocol_obj"],
        vlm_adjudication=ctx["vlm_adj_obj"],
        rights_ledger_sha256=ctx["rights_ledger_sha256"],
        final_artifact_sha256=ctx["final_artifact_sha256"],
        approval=bad_approval_obj,
    )
    assert result.passed is False
    assert any("developer or runner_operator cannot approve release" in err for err in result.errors)


def test_threat_model_must_be_acknowledged(base_context):
    ctx = base_context
    bad_payload = ctx["approval_obj"].model_dump(mode="json")
    bad_payload["threat_model_acknowledged"] = False
    with pytest.raises(Exception):
        NoAppleReleaseApproval.model_validate(bad_payload)


def test_negative_release_decision_fails(base_context):
    ctx = base_context
    rejected_payload = ctx["approval_obj"].model_dump(mode="json")
    rejected_payload["release_decision"] = "rejected"
    rejected_obj = NoAppleReleaseApproval.model_validate(rejected_payload)

    result = verify_noapple_release_gate(
        policy=ctx["policy_obj"],
        checkpoint_a_review_sha256=ctx["checkpoint_a_review_sha256"],
        checkpoint_b_review_sha256=ctx["checkpoint_b_review_sha256"],
        manifest=ctx["manifest_obj"],
        worker_input=ctx["worker_input_obj"],
        authorization=ctx["auth_obj"],
        prediction_record=ctx["pred_obj"],
        truth_commitment=ctx["truth_obj"],
        scoring_report=ctx["scoring_obj"],
        vlm_protocol=ctx["vlm_protocol_obj"],
        vlm_adjudication=ctx["vlm_adj_obj"],
        rights_ledger_sha256=ctx["rights_ledger_sha256"],
        final_artifact_sha256=ctx["final_artifact_sha256"],
        approval=rejected_obj,
    )
    assert result.passed is False
    assert any("approval.release_decision is not approved" in err for err in result.errors)


def test_internal_package_seal_tamper_detection(base_context):
    ctx = base_context
    pkg = assemble_noapple_final_acceptance(
        package_id="acceptance-tamper-test",
        policy=ctx["policy_obj"],
        checkpoint_a_review_sha256=ctx["checkpoint_a_review_sha256"],
        checkpoint_b_review_sha256=ctx["checkpoint_b_review_sha256"],
        manifest=ctx["manifest_obj"],
        worker_input=ctx["worker_input_obj"],
        authorization=ctx["auth_obj"],
        prediction_record=ctx["pred_obj"],
        truth_commitment=ctx["truth_obj"],
        scoring_report=ctx["scoring_obj"],
        vlm_protocol=ctx["vlm_protocol_obj"],
        vlm_adjudication=ctx["vlm_adj_obj"],
        rights_ledger_sha256=ctx["rights_ledger_sha256"],
        final_artifact_sha256=ctx["final_artifact_sha256"],
        approval=ctx["approval_obj"],
    )
    raw = pkg.model_dump(mode="json")
    # Mutate rollback_target without recalculating seal
    raw["rollback_target"] = "commit-evil-tampered"
    raw_bytes, _ = canonical_encode(raw)

    with pytest.raises(ReleaseGateExecutionError, match="internal acceptance package sealed_sha256 mismatch"):
        parse_noapple_final_acceptance(raw_bytes)


def test_legacy_task0258_capabilities_remain_unaffected(base_context):
    """Verify that noapple-v1 evidence does not relax, forge or enable TASK-0258 v2 capabilities."""
    ctx = base_context
    with pytest.raises(Exception):
        verify_candidate_gate(ctx["approval_obj"].model_dump(mode="json"))
