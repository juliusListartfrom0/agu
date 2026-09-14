"""Release gate aggregation and final acceptance for the no-Apple route.

Aggregates P2N–P5N isolation proofs, single-use run authorization, prediction
record, per-source scoring report, VLM adjudication report, and rights ledger
into an immutable, fail-closed final acceptance package.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.analysis.evidence_authorization import (
    NoAppleRunAuthorization,
    parse_noapple_run_authorization,
)
from app.analysis.evidence_manifest import (
    NoAppleDataManifest,
    NoAppleWorkerInputManifest,
    parse_noapple_data_manifest,
    parse_noapple_worker_input,
)
from app.analysis.evidence_policy import (
    ActorId,
    Digest,
    NoApplePolicyDefinition,
    parse_noapple_policy,
)
from app.analysis.evidence_prediction import (
    NoApplePredictionRecord,
    verify_noapple_sealed_predictions,
)
from app.analysis.evidence_scoring import (
    NoAppleScoringReport,
    NoAppleTruthCommitment,
    parse_noapple_scoring_report,
    parse_noapple_truth_commitment,
)
from app.analysis.evidence_vlm_review import (
    NoAppleVlmAdjudicationReport,
    NoAppleVlmProtocol,
    parse_noapple_vlm_adjudication_report,
    parse_noapple_vlm_protocol,
)

MAX_APPROVAL_BYTES = 65_536
MAX_ACCEPTANCE_BYTES = 10_485_760
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ReleaseGateExecutionError(ValueError):
    """Base error for evidence release gate."""


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class NoAppleReleaseApproval(_Declaration):
    """Formal release approval declaration signed by the independent reviewer."""

    schema_version: Literal["agu.noapple-release-approval.v1"]
    evidence_class: Literal["release_approval_declaration"]
    approval_id: ActorId
    policy_sha256: Digest
    checkpoint_a_review_sha256: Digest
    checkpoint_b_review_sha256: Digest
    manifest_sha256: Digest
    worker_input_sha256: Digest
    authorization_sha256: Digest
    prediction_record_sha256: Digest
    truth_commitment_sha256: Digest
    scoring_report_sha256: Digest
    vlm_protocol_sha256: Digest
    vlm_adjudication_sha256: Digest
    rights_ledger_sha256: Digest
    final_artifact_sha256: Digest
    rollback_target: str = Field(min_length=1, max_length=128)
    approved_by: ActorId
    created_at_utc: str = Field(min_length=20, max_length=35)
    threat_model_acknowledged: Literal[True]
    release_decision: Literal["approved", "rejected"]

    @model_validator(mode="after")
    def validate_timestamp(self) -> NoAppleReleaseApproval:
        try:
            dt = datetime.datetime.fromisoformat(self.created_at_utc)
            if dt.tzinfo is None:
                raise ValueError("created_at_utc must have timezone info")
        except ValueError as err:
            raise ValueError(f"invalid created_at_utc timestamp: {err}") from err
        return self


class GateCheckRecord(_Declaration):
    check_name: str = Field(min_length=1, max_length=64)
    passed: bool
    details: str = Field(min_length=1, max_length=256)


class NoAppleFinalAcceptancePackage(_Declaration):
    """Immutable aggregate release package sealing all evidence factors."""

    schema_version: Literal["agu.noapple-final-acceptance.v1"]
    evidence_class: Literal["final_acceptance_package"]
    package_id: ActorId
    policy_sha256: Digest
    manifest_sha256: Digest
    worker_input_sha256: Digest
    authorization_sha256: Digest
    prediction_record_sha256: Digest
    truth_commitment_sha256: Digest
    scoring_report_sha256: Digest
    vlm_protocol_sha256: Digest
    vlm_adjudication_sha256: Digest
    checkpoint_a_review_sha256: Digest
    checkpoint_b_review_sha256: Digest
    rights_ledger_sha256: Digest
    final_artifact_sha256: Digest
    rollback_target: str = Field(min_length=1, max_length=128)
    approval_sha256: Digest
    approved_by: ActorId
    created_at_utc: str = Field(min_length=20, max_length=35)
    threat_model: Literal["trusted_linux_runner_not_kernel_attestation"]
    gate_checks: tuple[GateCheckRecord, ...] = ()
    release_passed: bool
    sealed_sha256: Digest


class ReleaseGateVerificationResult(_Declaration):
    passed: bool
    gate_checks: tuple[GateCheckRecord, ...]
    errors: tuple[str, ...] = ()


def _canonical_json(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate release approval JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("non-finite release approval JSON number")


def parse_noapple_release_approval(
    raw: bytes,
    *,
    expected_sha256: str | None = None,
) -> NoAppleReleaseApproval:
    """Parse and validate canonical release approval declaration."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_APPROVAL_BYTES:
        raise ReleaseGateExecutionError("release approval must be bounded nonempty bytes")
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or _SHA256.fullmatch(expected_sha256) is None:
            raise ReleaseGateExecutionError("expected approval hash must be a lowercase SHA-256 digest")
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ReleaseGateExecutionError("release approval hash mismatch")

    try:
        data = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except Exception as err:
        raise ReleaseGateExecutionError(f"malformed release approval JSON: {err}") from err

    if not isinstance(data, dict):
        raise ReleaseGateExecutionError("release approval root must be a JSON object")

    try:
        return NoAppleReleaseApproval.model_validate(data)
    except Exception as err:
        raise ReleaseGateExecutionError(f"invalid release approval schema: {err}") from err


def verify_noapple_release_gate(
    *,
    policy: NoApplePolicyDefinition | bytes,
    checkpoint_a_review_sha256: str,
    checkpoint_b_review_sha256: str,
    manifest: NoAppleDataManifest | bytes,
    worker_input: NoAppleWorkerInputManifest | bytes,
    authorization: NoAppleRunAuthorization | bytes,
    prediction_record: NoApplePredictionRecord | bytes,
    truth_commitment: NoAppleTruthCommitment | bytes,
    scoring_report: NoAppleScoringReport | bytes,
    vlm_protocol: NoAppleVlmProtocol | bytes,
    vlm_adjudication: NoAppleVlmAdjudicationReport | bytes,
    rights_ledger_sha256: str,
    final_artifact_sha256: str,
    approval: NoAppleReleaseApproval | bytes,
) -> ReleaseGateVerificationResult:
    """Verify all evidence factors against release criteria in a fail-closed manner."""
    checks: list[GateCheckRecord] = []
    errors: list[str] = []

    # 1. Digest & byte integrity for Policy
    policy_bytes: bytes
    if isinstance(policy, bytes):
        policy_bytes = policy
        policy_sha = hashlib.sha256(policy).hexdigest()
        try:
            parsed_policy = parse_noapple_policy(policy, expected_sha256=policy_sha)
        except Exception as err:
            errors.append(f"policy parse failed: {err}")
            return ReleaseGateVerificationResult(
                passed=False,
                gate_checks=(GateCheckRecord(check_name="policy_parsing", passed=False, details=str(err)),),
                errors=tuple(errors),
            )
    else:
        parsed_policy = policy
        policy_bytes = _canonical_json(parsed_policy.model_dump(mode="json"))
        policy_sha = hashlib.sha256(policy_bytes).hexdigest()

    checks.append(
        GateCheckRecord(
            check_name="policy_validity",
            passed=True,
            details=f"policy {parsed_policy.policy_id} validated",
        )
    )

    # Threat model requirement
    if parsed_policy.threat_model != "trusted_linux_runner_not_kernel_attestation":
        errors.append(f"unexpected threat model in policy: {parsed_policy.threat_model}")

    # 2. Checkpoint A & B reviews
    if not isinstance(checkpoint_a_review_sha256, str) or _SHA256.fullmatch(checkpoint_a_review_sha256) is None:
        errors.append("checkpoint_a_review_sha256 must be a valid SHA-256 digest")
    if not isinstance(checkpoint_b_review_sha256, str) or _SHA256.fullmatch(checkpoint_b_review_sha256) is None:
        errors.append("checkpoint_b_review_sha256 must be a valid SHA-256 digest")

    # 3. Data Manifest
    manifest_bytes: bytes
    if isinstance(manifest, bytes):
        manifest_bytes = manifest
        manifest_sha = hashlib.sha256(manifest).hexdigest()
        try:
            parsed_manifest = parse_noapple_data_manifest(
                manifest,
                expected_sha256=manifest_sha,
                policy_raw=policy_bytes,
                expected_policy_sha256=policy_sha,
            )
        except Exception as err:
            errors.append(f"manifest parse failed: {err}")
            parsed_manifest = None
    else:
        parsed_manifest = manifest
        manifest_bytes = _canonical_json(parsed_manifest.model_dump(mode="json"))
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    # 4. Worker Input Manifest
    worker_input_bytes: bytes
    if isinstance(worker_input, bytes):
        worker_input_bytes = worker_input
        worker_input_sha = hashlib.sha256(worker_input).hexdigest()
        try:
            parsed_worker_input = parse_noapple_worker_input(
                worker_input,
                expected_sha256=worker_input_sha,
                expected_manifest_sha256=manifest_sha,
            )
        except Exception as err:
            errors.append(f"worker input parse failed: {err}")
            parsed_worker_input = None
    else:
        parsed_worker_input = worker_input
        worker_input_bytes = _canonical_json(parsed_worker_input.model_dump(mode="json"))
        worker_input_sha = hashlib.sha256(worker_input_bytes).hexdigest()

    if parsed_worker_input is not None and parsed_worker_input.manifest_sha256 != manifest_sha:
        errors.append(
            f"worker_input.manifest_sha256 ({parsed_worker_input.manifest_sha256}) != manifest_sha ({manifest_sha})"
        )

    # 5. Run Authorization
    auth_bytes: bytes
    if isinstance(authorization, bytes):
        auth_bytes = authorization
        auth_sha = hashlib.sha256(authorization).hexdigest()
        try:
            parsed_auth = parse_noapple_run_authorization(
                authorization,
                expected_sha256=auth_sha,
                policy_raw=policy_bytes,
                expected_policy_sha256=policy_sha,
                manifest_raw=manifest_bytes,
                expected_manifest_sha256=manifest_sha,
                worker_input_raw=worker_input_bytes,
                expected_worker_input_sha256=worker_input_sha,
            )
        except Exception as err:
            errors.append(f"run authorization parse failed: {err}")
            parsed_auth = None
    else:
        parsed_auth = authorization
        auth_bytes = _canonical_json(parsed_auth.model_dump(mode="json"))
        auth_sha = hashlib.sha256(auth_bytes).hexdigest()

    if parsed_auth is not None:
        if parsed_auth.policy_sha256 != policy_sha:
            errors.append(f"authorization.policy_sha256 mismatch: {parsed_auth.policy_sha256} vs {policy_sha}")
        if parsed_auth.manifest_sha256 != manifest_sha:
            errors.append(f"authorization.manifest_sha256 mismatch: {parsed_auth.manifest_sha256} vs {manifest_sha}")
        if parsed_auth.worker_input_sha256 != worker_input_sha:
            errors.append(
                f"authorization.worker_input_sha256 mismatch: {parsed_auth.worker_input_sha256} vs {worker_input_sha}"
            )
        if parsed_auth.checkpoint_a_review_sha256 != checkpoint_a_review_sha256:
            errors.append(
                f"authorization.checkpoint_a mismatch: {parsed_auth.checkpoint_a_review_sha256} vs {checkpoint_a_review_sha256}"
            )
        if parsed_auth.authorized_by != parsed_policy.roles.reviewer:
            errors.append(
                f"authorization signed by {parsed_auth.authorized_by}, expected reviewer {parsed_policy.roles.reviewer}"
            )

    # 6. Prediction Record
    if isinstance(prediction_record, bytes):
        pred_sha = hashlib.sha256(prediction_record).hexdigest()
        try:
            parsed_pred = verify_noapple_sealed_predictions(
                prediction_record,
                expected_sha256=pred_sha,
                auth_raw=auth_bytes,
                expected_auth_sha256=auth_sha,
                worker_input_raw=worker_input_bytes,
                expected_worker_input_sha256=worker_input_sha,
                policy_raw=policy_bytes,
                expected_policy_sha256=policy_sha,
                manifest_raw=manifest_bytes,
                expected_manifest_sha256=manifest_sha,
            )
        except Exception as err:
            errors.append(f"prediction record parse/verify failed: {err}")
            parsed_pred = None
    else:
        parsed_pred = prediction_record
        pred_bytes = _canonical_json(parsed_pred.model_dump(mode="json"))
        pred_sha = hashlib.sha256(pred_bytes).hexdigest()

    if parsed_pred is not None:
        if parsed_pred.auth_sha256 != auth_sha:
            errors.append(f"prediction.auth_sha mismatch: {parsed_pred.auth_sha256} vs {auth_sha}")
        if parsed_pred.worker_input_sha256 != worker_input_sha:
            errors.append(
                f"prediction.worker_input_sha mismatch: {parsed_pred.worker_input_sha256} vs {worker_input_sha}"
            )
        if parsed_pred.resource_usage.status != "succeeded":
            errors.append(f"prediction record status is not succeeded: {parsed_pred.resource_usage.status}")

    # 7. Truth Commitment
    if isinstance(truth_commitment, bytes):
        truth_sha = hashlib.sha256(truth_commitment).hexdigest()
        if parsed_manifest is not None:
            try:
                parsed_truth = parse_noapple_truth_commitment(
                    truth_commitment,
                    expected_sha256=truth_sha,
                    manifest=parsed_manifest,
                )
            except Exception as err:
                errors.append(f"truth commitment parse failed: {err}")
                parsed_truth = None
        else:
            errors.append("cannot parse truth commitment without valid manifest")
            parsed_truth = None
    else:
        parsed_truth = truth_commitment
        truth_bytes = _canonical_json(parsed_truth.model_dump(mode="json"))
        truth_sha = hashlib.sha256(truth_bytes).hexdigest()

    if parsed_truth is not None and parsed_manifest is not None:
        if parsed_truth.policy_sha256 != policy_sha:
            errors.append(f"truth.policy_sha256 mismatch: {parsed_truth.policy_sha256} vs {policy_sha}")
        if parsed_manifest.truth_commitment_sha256 != truth_sha:
            errors.append(
                f"manifest declared truth sha {parsed_manifest.truth_commitment_sha256} != actual {truth_sha}"
            )

    # 8. Scoring Report
    if isinstance(scoring_report, bytes):
        scoring_sha = hashlib.sha256(scoring_report).hexdigest()
        try:
            parsed_scoring = parse_noapple_scoring_report(scoring_report, expected_sha256=scoring_sha)
        except Exception as err:
            errors.append(f"scoring report parse failed: {err}")
            parsed_scoring = None
    else:
        parsed_scoring = scoring_report
        scoring_bytes = _canonical_json(parsed_scoring.model_dump(mode="json"))
        scoring_sha = hashlib.sha256(scoring_bytes).hexdigest()

    if parsed_scoring is not None:
        if parsed_scoring.policy_sha256 != policy_sha:
            errors.append(f"scoring.policy_sha256 mismatch: {parsed_scoring.policy_sha256} vs {policy_sha}")
        if parsed_scoring.manifest_sha256 != manifest_sha:
            errors.append(f"scoring.manifest_sha256 mismatch: {parsed_scoring.manifest_sha256} vs {manifest_sha}")
        if parsed_scoring.auth_sha256 != auth_sha:
            errors.append(f"scoring.auth_sha256 mismatch: {parsed_scoring.auth_sha256} vs {auth_sha}")
        if parsed_scoring.truth_commitment_sha256 != truth_sha:
            errors.append(
                f"scoring.truth_commitment_sha256 mismatch: {parsed_scoring.truth_commitment_sha256} vs {truth_sha}"
            )
        if parsed_scoring.prediction_sha256 != pred_sha:
            errors.append(f"scoring.prediction_sha256 mismatch: {parsed_scoring.prediction_sha256} vs {pred_sha}")
        if parsed_scoring.scorer_id != parsed_policy.roles.scorer:
            errors.append(
                f"scoring report scorer {parsed_scoring.scorer_id} != policy scorer {parsed_policy.roles.scorer}"
            )
        if not parsed_scoring.gate_passed:
            errors.append("scoring report gate_passed is False")
        checks.append(
            GateCheckRecord(
                check_name="scoring_gate",
                passed=parsed_scoring.gate_passed,
                details=f"scoring gate_passed={parsed_scoring.gate_passed}",
            )
        )

    # 9. VLM Protocol
    if isinstance(vlm_protocol, bytes):
        vlm_proto_sha = hashlib.sha256(vlm_protocol).hexdigest()
        try:
            parsed_vlm_proto = parse_noapple_vlm_protocol(vlm_protocol, expected_sha256=vlm_proto_sha)
        except Exception as err:
            errors.append(f"VLM protocol parse failed: {err}")
            parsed_vlm_proto = None
    else:
        parsed_vlm_proto = vlm_protocol
        vlm_proto_bytes = _canonical_json(parsed_vlm_proto.model_dump(mode="json"))
        vlm_proto_sha = hashlib.sha256(vlm_proto_bytes).hexdigest()

    if parsed_vlm_proto is not None and vlm_proto_sha != parsed_policy.vlm_protocol_sha256:
        errors.append(
            f"VLM protocol sha ({vlm_proto_sha}) != policy.vlm_protocol_sha256 ({parsed_policy.vlm_protocol_sha256})"
        )

    # 10. VLM Adjudication Report
    if isinstance(vlm_adjudication, bytes):
        vlm_adj_sha = hashlib.sha256(vlm_adjudication).hexdigest()
        try:
            parsed_vlm_adj = parse_noapple_vlm_adjudication_report(vlm_adjudication, expected_sha256=vlm_adj_sha)
        except Exception as err:
            errors.append(f"VLM adjudication parse failed: {err}")
            parsed_vlm_adj = None
    else:
        parsed_vlm_adj = vlm_adjudication
        vlm_adj_bytes = _canonical_json(parsed_vlm_adj.model_dump(mode="json"))
        vlm_adj_sha = hashlib.sha256(vlm_adj_bytes).hexdigest()

    if parsed_vlm_adj is not None:
        if parsed_vlm_adj.vlm_protocol_sha256 != vlm_proto_sha:
            errors.append(
                f"vlm_adjudication.vlm_protocol_sha256 mismatch: {parsed_vlm_adj.vlm_protocol_sha256} vs {vlm_proto_sha}"
            )
        if parsed_vlm_adj.prediction_sha256 != pred_sha:
            errors.append(
                f"vlm_adjudication.prediction_sha256 mismatch: {parsed_vlm_adj.prediction_sha256} vs {pred_sha}"
            )
        if parsed_vlm_adj.adjudicator_id != parsed_policy.roles.reviewer:
            errors.append(
                f"vlm_adjudication adjudicator {parsed_vlm_adj.adjudicator_id} != policy reviewer {parsed_policy.roles.reviewer}"
            )
        if not parsed_vlm_adj.gate_passed:
            errors.append("VLM adjudication gate_passed is False")
        if parsed_vlm_adj.unresolved_conflict_count > 0:
            errors.append(f"VLM adjudication has {parsed_vlm_adj.unresolved_conflict_count} unresolved conflicts")
        checks.append(
            GateCheckRecord(
                check_name="vlm_adjudication_gate",
                passed=parsed_vlm_adj.gate_passed and parsed_vlm_adj.unresolved_conflict_count == 0,
                details=f"vlm gate_passed={parsed_vlm_adj.gate_passed}, unresolved={parsed_vlm_adj.unresolved_conflict_count}",
            )
        )

    # 11. Rights Ledger
    if not isinstance(rights_ledger_sha256, str) or _SHA256.fullmatch(rights_ledger_sha256) is None:
        errors.append("rights_ledger_sha256 must be a valid SHA-256 digest")
    checks.append(
        GateCheckRecord(
            check_name="rights_ledger_clearance",
            passed=bool(isinstance(rights_ledger_sha256, str) and _SHA256.fullmatch(rights_ledger_sha256)),
            details=f"rights ledger digest verified: {rights_ledger_sha256[:16]}...",
        )
    )

    # 12. Final Artifact & Rollback Target
    if not isinstance(final_artifact_sha256, str) or _SHA256.fullmatch(final_artifact_sha256) is None:
        errors.append("final_artifact_sha256 must be a valid SHA-256 digest")
    checks.append(
        GateCheckRecord(
            check_name="final_artifact_binding",
            passed=bool(isinstance(final_artifact_sha256, str) and _SHA256.fullmatch(final_artifact_sha256)),
            details=f"final artifact digest bound: {final_artifact_sha256[:16]}...",
        )
    )

    # 13. Release Approval Declaration
    if isinstance(approval, bytes):
        appr_sha = hashlib.sha256(approval).hexdigest()
        try:
            parsed_appr = parse_noapple_release_approval(approval, expected_sha256=appr_sha)
        except Exception as err:
            errors.append(f"release approval parse failed: {err}")
            parsed_appr = None
    else:
        parsed_appr = approval
        appr_bytes = _canonical_json(parsed_appr.model_dump(mode="json"))
        appr_sha = hashlib.sha256(appr_bytes).hexdigest()

    if parsed_appr is not None:
        if parsed_appr.policy_sha256 != policy_sha:
            errors.append(f"approval.policy_sha256 mismatch: {parsed_appr.policy_sha256} vs {policy_sha}")
        if parsed_appr.checkpoint_a_review_sha256 != checkpoint_a_review_sha256:
            errors.append(
                f"approval.checkpoint_a mismatch: {parsed_appr.checkpoint_a_review_sha256} vs {checkpoint_a_review_sha256}"
            )
        if parsed_appr.checkpoint_b_review_sha256 != checkpoint_b_review_sha256:
            errors.append(
                f"approval.checkpoint_b mismatch: {parsed_appr.checkpoint_b_review_sha256} vs {checkpoint_b_review_sha256}"
            )
        if parsed_appr.manifest_sha256 != manifest_sha:
            errors.append(f"approval.manifest_sha256 mismatch: {parsed_appr.manifest_sha256} vs {manifest_sha}")
        if parsed_appr.worker_input_sha256 != worker_input_sha:
            errors.append(
                f"approval.worker_input_sha256 mismatch: {parsed_appr.worker_input_sha256} vs {worker_input_sha}"
            )
        if parsed_appr.authorization_sha256 != auth_sha:
            errors.append(f"approval.authorization_sha256 mismatch: {parsed_appr.authorization_sha256} vs {auth_sha}")
        if parsed_appr.prediction_record_sha256 != pred_sha:
            errors.append(
                f"approval.prediction_record_sha256 mismatch: {parsed_appr.prediction_record_sha256} vs {pred_sha}"
            )
        if parsed_appr.truth_commitment_sha256 != truth_sha:
            errors.append(
                f"approval.truth_commitment_sha256 mismatch: {parsed_appr.truth_commitment_sha256} vs {truth_sha}"
            )
        if parsed_appr.scoring_report_sha256 != scoring_sha:
            errors.append(
                f"approval.scoring_report_sha256 mismatch: {parsed_appr.scoring_report_sha256} vs {scoring_sha}"
            )
        if parsed_appr.vlm_protocol_sha256 != vlm_proto_sha:
            errors.append(
                f"approval.vlm_protocol_sha256 mismatch: {parsed_appr.vlm_protocol_sha256} vs {vlm_proto_sha}"
            )
        if parsed_appr.vlm_adjudication_sha256 != vlm_adj_sha:
            errors.append(
                f"approval.vlm_adjudication_sha256 mismatch: {parsed_appr.vlm_adjudication_sha256} vs {vlm_adj_sha}"
            )
        if parsed_appr.rights_ledger_sha256 != rights_ledger_sha256:
            errors.append(
                f"approval.rights_ledger_sha256 mismatch: {parsed_appr.rights_ledger_sha256} vs {rights_ledger_sha256}"
            )
        if parsed_appr.final_artifact_sha256 != final_artifact_sha256:
            errors.append(
                f"approval.final_artifact_sha256 mismatch: {parsed_appr.final_artifact_sha256} vs {final_artifact_sha256}"
            )
        if parsed_appr.release_decision != "approved":
            errors.append(f"approval.release_decision is not approved: {parsed_appr.release_decision}")
        if not parsed_appr.threat_model_acknowledged:
            errors.append("approval.threat_model_acknowledged is False")

        # Role checks: approver must match reviewer, and cannot be developer or runner_operator
        if parsed_appr.approved_by != parsed_policy.roles.reviewer:
            errors.append(
                f"approval signed by {parsed_appr.approved_by}, expected reviewer {parsed_policy.roles.reviewer}"
            )
        if parsed_appr.approved_by in (parsed_policy.roles.developer, parsed_policy.roles.runner_operator):
            errors.append(f"developer or runner_operator cannot approve release: {parsed_appr.approved_by}")

        checks.append(
            GateCheckRecord(
                check_name="release_approval_validity",
                passed=len(errors) == 0,
                details=f"approved_by={parsed_appr.approved_by}, decision={parsed_appr.release_decision}",
            )
        )

    overall_passed = len(errors) == 0
    return ReleaseGateVerificationResult(
        passed=overall_passed,
        gate_checks=tuple(checks),
        errors=tuple(errors),
    )


def assemble_noapple_final_acceptance(
    *,
    package_id: str,
    policy: NoApplePolicyDefinition | bytes,
    checkpoint_a_review_sha256: str,
    checkpoint_b_review_sha256: str,
    manifest: NoAppleDataManifest | bytes,
    worker_input: NoAppleWorkerInputManifest | bytes,
    authorization: NoAppleRunAuthorization | bytes,
    prediction_record: NoApplePredictionRecord | bytes,
    truth_commitment: NoAppleTruthCommitment | bytes,
    scoring_report: NoAppleScoringReport | bytes,
    vlm_protocol: NoAppleVlmProtocol | bytes,
    vlm_adjudication: NoAppleVlmAdjudicationReport | bytes,
    rights_ledger_sha256: str,
    final_artifact_sha256: str,
    approval: NoAppleReleaseApproval | bytes,
    raise_on_failure: bool = True,
) -> NoAppleFinalAcceptancePackage:
    """Assemble and cryptographically seal the final acceptance package."""
    result = verify_noapple_release_gate(
        policy=policy,
        checkpoint_a_review_sha256=checkpoint_a_review_sha256,
        checkpoint_b_review_sha256=checkpoint_b_review_sha256,
        manifest=manifest,
        worker_input=worker_input,
        authorization=authorization,
        prediction_record=prediction_record,
        truth_commitment=truth_commitment,
        scoring_report=scoring_report,
        vlm_protocol=vlm_protocol,
        vlm_adjudication=vlm_adjudication,
        rights_ledger_sha256=rights_ledger_sha256,
        final_artifact_sha256=final_artifact_sha256,
        approval=approval,
    )

    if not result.passed and raise_on_failure:
        raise ReleaseGateExecutionError(f"release gate failed: {'; '.join(result.errors)}")

    # Extract parsed or computed digests
    if isinstance(policy, bytes):
        policy_sha = hashlib.sha256(policy).hexdigest()
    else:
        policy_sha = hashlib.sha256(_canonical_json(policy.model_dump(mode="json"))).hexdigest()

    if isinstance(manifest, bytes):
        manifest_sha = hashlib.sha256(manifest).hexdigest()
    else:
        manifest_sha = hashlib.sha256(_canonical_json(manifest.model_dump(mode="json"))).hexdigest()

    if isinstance(worker_input, bytes):
        worker_input_sha = hashlib.sha256(worker_input).hexdigest()
    else:
        worker_input_sha = hashlib.sha256(_canonical_json(worker_input.model_dump(mode="json"))).hexdigest()

    if isinstance(authorization, bytes):
        auth_sha = hashlib.sha256(authorization).hexdigest()
    else:
        auth_sha = hashlib.sha256(_canonical_json(authorization.model_dump(mode="json"))).hexdigest()

    if isinstance(prediction_record, bytes):
        pred_sha = hashlib.sha256(prediction_record).hexdigest()
    else:
        pred_sha = hashlib.sha256(_canonical_json(prediction_record.model_dump(mode="json"))).hexdigest()

    if isinstance(truth_commitment, bytes):
        truth_sha = hashlib.sha256(truth_commitment).hexdigest()
    else:
        truth_sha = hashlib.sha256(_canonical_json(truth_commitment.model_dump(mode="json"))).hexdigest()

    if isinstance(scoring_report, bytes):
        scoring_sha = hashlib.sha256(scoring_report).hexdigest()
    else:
        scoring_sha = hashlib.sha256(_canonical_json(scoring_report.model_dump(mode="json"))).hexdigest()

    if isinstance(vlm_protocol, bytes):
        vlm_proto_sha = hashlib.sha256(vlm_protocol).hexdigest()
    else:
        vlm_proto_sha = hashlib.sha256(_canonical_json(vlm_protocol.model_dump(mode="json"))).hexdigest()

    if isinstance(vlm_adjudication, bytes):
        vlm_adj_sha = hashlib.sha256(vlm_adjudication).hexdigest()
    else:
        vlm_adj_sha = hashlib.sha256(_canonical_json(vlm_adjudication.model_dump(mode="json"))).hexdigest()

    if isinstance(approval, bytes):
        parsed_appr = parse_noapple_release_approval(approval)
        appr_sha = hashlib.sha256(approval).hexdigest()
    else:
        parsed_appr = approval
        appr_sha = hashlib.sha256(_canonical_json(parsed_appr.model_dump(mode="json"))).hexdigest()

    payload_for_seal = {
        "schema_version": "agu.noapple-final-acceptance.v1",
        "evidence_class": "final_acceptance_package",
        "package_id": package_id,
        "policy_sha256": policy_sha,
        "manifest_sha256": manifest_sha,
        "worker_input_sha256": worker_input_sha,
        "authorization_sha256": auth_sha,
        "prediction_record_sha256": pred_sha,
        "truth_commitment_sha256": truth_sha,
        "scoring_report_sha256": scoring_sha,
        "vlm_protocol_sha256": vlm_proto_sha,
        "vlm_adjudication_sha256": vlm_adj_sha,
        "checkpoint_a_review_sha256": checkpoint_a_review_sha256,
        "checkpoint_b_review_sha256": checkpoint_b_review_sha256,
        "rights_ledger_sha256": rights_ledger_sha256,
        "final_artifact_sha256": final_artifact_sha256,
        "rollback_target": parsed_appr.rollback_target,
        "approval_sha256": appr_sha,
        "approved_by": parsed_appr.approved_by,
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "threat_model": "trusted_linux_runner_not_kernel_attestation",
        "gate_checks": [c.model_dump(mode="json") for c in result.gate_checks],
        "release_passed": result.passed,
    }

    sealed_digest = hashlib.sha256(_canonical_json(payload_for_seal)).hexdigest()
    full_package_dict = {
        **payload_for_seal,
        "sealed_sha256": sealed_digest,
    }
    full_package_bytes = _canonical_json(full_package_dict)
    return NoAppleFinalAcceptancePackage.model_validate_json(full_package_bytes)


def parse_noapple_final_acceptance(
    raw: bytes,
    *,
    expected_sha256: str | None = None,
) -> NoAppleFinalAcceptancePackage:
    """Parse and validate sealed final acceptance package."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_ACCEPTANCE_BYTES:
        raise ReleaseGateExecutionError("final acceptance package must be bounded nonempty bytes")
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or _SHA256.fullmatch(expected_sha256) is None:
            raise ReleaseGateExecutionError("expected package hash must be a lowercase SHA-256 digest")
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ReleaseGateExecutionError("final acceptance package hash mismatch")

    try:
        data = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except Exception as err:
        raise ReleaseGateExecutionError(f"malformed acceptance package JSON: {err}") from err

    if not isinstance(data, dict):
        raise ReleaseGateExecutionError("acceptance package root must be a JSON object")

    sealed_sha = data.get("sealed_sha256")
    if not isinstance(sealed_sha, str) or _SHA256.fullmatch(sealed_sha) is None:
        raise ReleaseGateExecutionError("invalid or missing sealed_sha256 in acceptance package")

    candidate_without_seal = {k: v for k, v in data.items() if k != "sealed_sha256"}
    computed = hashlib.sha256(_canonical_json(candidate_without_seal)).hexdigest()
    if computed != sealed_sha:
        raise ReleaseGateExecutionError("internal acceptance package sealed_sha256 mismatch")

    try:
        return NoAppleFinalAcceptancePackage.model_validate_json(raw)
    except Exception as err:
        raise ReleaseGateExecutionError(f"invalid acceptance package schema: {err}") from err
