"""Independent VLM review protocol, raw audit sealing, and conflict adjudication for no-Apple route.

Enforces protocol freezing (model license, weights hash, prompt template without ground-truth labels,
clip sampling, and schema), immutable raw audit output sealing (including refusals and parse errors),
and independent human conflict adjudication. Model voting never overrides ground truth.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.analysis.evidence_manifest import (
    NoAppleDataManifest,
    NonnegativeInt,
    parse_noapple_data_manifest,
)
from app.analysis.evidence_policy import ActorId, Digest, parse_noapple_policy
from app.analysis.evidence_prediction import (
    AssetPrediction,
    verify_noapple_sealed_predictions,
)

MAX_VLM_PROTOCOL_BYTES = 131_072
MAX_VLM_AUDIT_BYTES = 10_485_760
MAX_VLM_ADJUDICATION_BYTES = 10_485_760


class VlmReviewExecutionError(ValueError):
    """Base error for evidence VLM review and conflict adjudication."""


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class ClipSamplingConfig(_Declaration):
    max_frames: Annotated[int, Field(ge=1, le=64)]
    target_fps: Annotated[float, Field(gt=0.0, le=120.0)]
    resolution_width: Annotated[int, Field(ge=64, le=4096)]
    resolution_height: Annotated[int, Field(ge=64, le=4096)]


class NoAppleVlmProtocol(_Declaration):
    schema_version: Literal["agu.noapple-vlm-protocol.v1"]
    evidence_class: Literal["vlm_protocol_definition_only"]
    model_name: str = Field(min_length=1, max_length=128)
    model_weights_sha256: Digest
    license_spdx: str = Field(min_length=1, max_length=64)
    prompt_template: str = Field(min_length=10, max_length=4096)
    clip_sampling: ClipSamplingConfig
    audited_productions: tuple[ActorId, ...] = Field(min_length=1, max_length=2048)
    coverage_rate_min: Annotated[float, Field(gt=0.0, le=1.0)]

    @model_validator(mode="after")
    def validate_prompt_and_prods(self) -> NoAppleVlmProtocol:
        forbidden_tokens = ("ground_truth", "gt_action", "expected_action", "correct_label", "label_answer")
        lower_prompt = self.prompt_template.lower()
        for token in forbidden_tokens:
            if token in lower_prompt:
                raise ValueError(f"prompt_template cannot contain ground truth token: {token}")
        if len(set(self.audited_productions)) != len(self.audited_productions):
            raise ValueError("duplicate audited production in VLM protocol")
        return self


def parse_noapple_vlm_protocol(
    raw: bytes,
    *,
    expected_sha256: str,
) -> NoAppleVlmProtocol:
    """Parse and validate canonical VLM review protocol."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_VLM_PROTOCOL_BYTES:
        raise VlmReviewExecutionError("VLM protocol must be bounded nonempty bytes")
    if not isinstance(expected_sha256, str) or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise VlmReviewExecutionError("VLM protocol hash mismatch")

    try:
        protocol = NoAppleVlmProtocol.model_validate_json(raw)
    except Exception as exc:
        raise VlmReviewExecutionError(f"invalid VLM protocol JSON: {exc}") from exc

    canonical = json.dumps(protocol.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if canonical.encode("utf-8") != raw:
        raise VlmReviewExecutionError("VLM protocol JSON must be canonical with no duplicate fields")

    return protocol


class VlmAuditItem(_Declaration):
    asset_id: ActorId
    event_id: ActorId
    start_ms: NonnegativeInt
    end_ms: NonnegativeInt
    raw_prompt: str = Field(min_length=1)
    raw_response: str
    parsed_response: dict[str, Any] | None = None
    vlm_status: Literal["success", "refused", "parse_error", "timeout", "oom"]
    observed_action: str | None = None
    confidence: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    rationale: str | None = None

    @model_validator(mode="after")
    def validate_interval(self) -> VlmAuditItem:
        if self.start_ms >= self.end_ms:
            raise ValueError("event start_ms must be strictly less than end_ms")
        return self


class NoAppleVlmAuditRecord(_Declaration):
    schema_version: Literal["agu.noapple-vlm-audit-record.v1"]
    evidence_class: Literal["vlm_audit_record_only"]
    run_id: ActorId
    vlm_protocol_sha256: Digest
    prediction_sha256: Digest
    audit_items: tuple[VlmAuditItem, ...] = Field(min_length=1, max_length=10000)
    sealed_at_iso: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")]
    sealed_sha256: Digest


def seal_noapple_vlm_audit_record(
    *,
    run_id: str,
    vlm_protocol_sha256: str,
    prediction_sha256: str,
    audit_items: list[VlmAuditItem] | tuple[VlmAuditItem, ...],
    manifest: NoAppleDataManifest,
    sealed_at_iso: str | None = None,
) -> tuple[NoAppleVlmAuditRecord, bytes, str]:
    """Seal raw VLM audit items into a canonical, tamper-resistant artifact.

    Validates that audited assets are legitimate heldout assets declared in the manifest.
    """
    heldout_asset_ids = {a.asset_id for a in manifest.assets if a.split == "heldout"}

    seen_event_keys: set[tuple[str, str]] = set()
    for item in audit_items:
        if item.asset_id not in heldout_asset_ids:
            raise VlmReviewExecutionError(f"VLM audit item asset '{item.asset_id}' is not an authorized heldout asset")
        key = (item.asset_id, item.event_id)
        if key in seen_event_keys:
            raise VlmReviewExecutionError(f"duplicate audit item for event {key}")
        seen_event_keys.add(key)

    timestamp = (
        sealed_at_iso
        if sealed_at_iso
        else datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    )

    sorted_items = tuple(sorted(audit_items, key=lambda it: (it.asset_id, it.start_ms, it.event_id)))

    unsealed_payload = {
        "schema_version": "agu.noapple-vlm-audit-record.v1",
        "evidence_class": "vlm_audit_record_only",
        "run_id": run_id,
        "vlm_protocol_sha256": vlm_protocol_sha256,
        "prediction_sha256": prediction_sha256,
        "audit_items": [it.model_dump(mode="json") for it in sorted_items],
        "sealed_at_iso": timestamp,
    }
    raw_unsealed = json.dumps(unsealed_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    sealed_sha256 = hashlib.sha256(raw_unsealed).hexdigest()

    record = NoAppleVlmAuditRecord(
        schema_version="agu.noapple-vlm-audit-record.v1",
        evidence_class="vlm_audit_record_only",
        run_id=run_id,
        vlm_protocol_sha256=vlm_protocol_sha256,
        prediction_sha256=prediction_sha256,
        audit_items=sorted_items,
        sealed_at_iso=timestamp,
        sealed_sha256=sealed_sha256,
    )

    raw = json.dumps(record.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    digest = hashlib.sha256(raw).hexdigest()
    return record, raw, digest


def parse_noapple_vlm_audit_record(
    raw: bytes,
    *,
    expected_sha256: str,
) -> NoAppleVlmAuditRecord:
    """Parse and validate canonical VLM audit record."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_VLM_AUDIT_BYTES:
        raise VlmReviewExecutionError("VLM audit record must be bounded nonempty bytes")
    if not isinstance(expected_sha256, str) or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise VlmReviewExecutionError("VLM audit record hash mismatch")

    try:
        record = NoAppleVlmAuditRecord.model_validate_json(raw)
    except Exception as exc:
        raise VlmReviewExecutionError(f"invalid VLM audit record JSON: {exc}") from exc

    canonical = json.dumps(record.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if canonical.encode("utf-8") != raw:
        raise VlmReviewExecutionError("VLM audit record JSON must be canonical with no duplicate fields")

    unsealed_dict = {
        "schema_version": record.schema_version,
        "evidence_class": record.evidence_class,
        "run_id": record.run_id,
        "vlm_protocol_sha256": record.vlm_protocol_sha256,
        "prediction_sha256": record.prediction_sha256,
        "audit_items": [it.model_dump(mode="json") for it in record.audit_items],
        "sealed_at_iso": record.sealed_at_iso,
    }
    raw_unsealed = json.dumps(unsealed_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    expected_sealed = hashlib.sha256(raw_unsealed).hexdigest()
    if record.sealed_sha256 != expected_sealed:
        raise VlmReviewExecutionError("internal sealed content hash mismatch")

    return record


class VlmConflictEntry(_Declaration):
    asset_id: ActorId
    event_id: ActorId
    predicted_action: str
    predicted_confidence: float
    vlm_status: Literal["success", "refused", "parse_error", "timeout", "oom"]
    vlm_observed_action: str | None
    conflict_reason: Literal["action_mismatch", "vlm_refusal", "parse_error", "resource_error"]
    human_adjudication: Literal["confirmed_model", "confirmed_vlm", "both_wrong", "abstained"] | None = None
    adjudication_notes: str | None = None

    @property
    def is_resolved(self) -> bool:
        return self.human_adjudication is not None


class NoAppleVlmAdjudicationReport(_Declaration):
    schema_version: Literal["agu.noapple-vlm-adjudication.v1"]
    evidence_class: Literal["vlm_adjudication_report_only"]
    run_id: ActorId
    adjudicator_id: ActorId
    vlm_protocol_sha256: Digest
    prediction_sha256: Digest
    vlm_audit_sha256: Digest
    total_audited: NonnegativeInt
    conflict_count: NonnegativeInt
    resolved_conflict_count: NonnegativeInt
    unresolved_conflict_count: NonnegativeInt
    conflicts: tuple[VlmConflictEntry, ...]
    gate_passed: bool
    adjudicated_at_iso: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")]
    report_sha256: Digest


def adjudicate_noapple_vlm_conflicts(
    *,
    vlm_audit_raw: bytes,
    expected_vlm_audit_sha256: str,
    prediction_raw: bytes,
    expected_prediction_sha256: str,
    auth_raw: bytes,
    expected_auth_sha256: str,
    worker_input_raw: bytes,
    expected_worker_input_sha256: str,
    manifest_raw: bytes,
    expected_manifest_sha256: str,
    policy_raw: bytes,
    expected_policy_sha256: str,
    vlm_protocol_raw: bytes,
    expected_vlm_protocol_sha256: str,
    adjudicator_id: str,
    human_adjudications: dict[
        tuple[str, str], tuple[Literal["confirmed_model", "confirmed_vlm", "both_wrong", "abstained"], str]
    ]
    | None = None,
    adjudicated_at_iso: str | None = None,
) -> tuple[NoAppleVlmAdjudicationReport, bytes, str]:
    """Execute conflict detection between model predictions and VLM audit items,

    applying human adjudication strictly by the reviewer role.
    Model voting never overrides truth; all conflicts must be human-adjudicated.
    """
    # 1. Verify prediction record before processing
    pred_record = verify_noapple_sealed_predictions(
        prediction_raw,
        expected_sha256=expected_prediction_sha256,
        auth_raw=auth_raw,
        expected_auth_sha256=expected_auth_sha256,
        worker_input_raw=worker_input_raw,
        expected_worker_input_sha256=expected_worker_input_sha256,
        policy_raw=policy_raw,
        expected_policy_sha256=expected_policy_sha256,
        manifest_raw=manifest_raw,
        expected_manifest_sha256=expected_manifest_sha256,
    )

    policy = parse_noapple_policy(policy_raw, expected_sha256=expected_policy_sha256)
    protocol = parse_noapple_vlm_protocol(
        vlm_protocol_raw,
        expected_sha256=expected_vlm_protocol_sha256,
    )
    if expected_vlm_protocol_sha256 != policy.vlm_protocol_sha256:
        raise VlmReviewExecutionError("VLM protocol hash does not match policy declared vlm_protocol_sha256")

    manifest = parse_noapple_data_manifest(
        manifest_raw,
        expected_sha256=expected_manifest_sha256,
        policy_raw=policy_raw,
        expected_policy_sha256=expected_policy_sha256,
    )
    if not set(manifest.required_productions).issubset(set(protocol.audited_productions)):
        raise VlmReviewExecutionError("VLM protocol audited productions do not cover manifest required productions")

    # 2. Verify adjudicator role
    if adjudicator_id != policy.roles.reviewer:
        raise VlmReviewExecutionError(
            f"adjudicator '{adjudicator_id}' does not match policy reviewer '{policy.roles.reviewer}'"
        )
    if adjudicator_id in (policy.roles.developer, policy.roles.runner_operator):
        raise VlmReviewExecutionError("adjudicator role cannot be developer or runner operator")

    # 3. Parse and verify VLM audit record
    audit_record = parse_noapple_vlm_audit_record(
        vlm_audit_raw,
        expected_sha256=expected_vlm_audit_sha256,
    )

    if audit_record.run_id != pred_record.run_id:
        raise VlmReviewExecutionError("VLM audit run_id does not match prediction run_id")
    if audit_record.vlm_protocol_sha256 != expected_vlm_protocol_sha256:
        raise VlmReviewExecutionError("VLM audit protocol hash mismatch")
    if audit_record.prediction_sha256 != expected_prediction_sha256:
        raise VlmReviewExecutionError("VLM audit prediction hash mismatch")

    # 4. Map model predictions: (asset_id, start_ms, end_ms) -> (action, confidence)
    pred_map: dict[str, AssetPrediction] = {p.asset_id: p for p in pred_record.predictions}

    adjudication_input = human_adjudications or {}

    conflicts: list[VlmConflictEntry] = []
    for item in audit_record.audit_items:
        p_asset = pred_map.get(item.asset_id)
        if p_asset is None:
            raise VlmReviewExecutionError(f"audit item references asset {item.asset_id} not in predictions")

        # Find overlapping prediction event
        best_event = None
        for ev in p_asset.events:
            ev_center = (ev.start_ms + ev.end_ms) // 2
            item_center = (item.start_ms + item.end_ms) // 2
            if abs(ev_center - item_center) <= 1000:
                best_event = ev
                break

        pred_action = best_event.event_type if best_event else "no_action"
        pred_conf = best_event.confidence if best_event else 0.0

        conflict_reason: Literal["action_mismatch", "vlm_refusal", "parse_error", "resource_error"] | None = None
        if item.vlm_status in ("timeout", "oom"):
            conflict_reason = "resource_error"
        elif item.vlm_status == "refused":
            conflict_reason = "vlm_refusal"
        elif item.vlm_status == "parse_error":
            conflict_reason = "parse_error"
        elif item.vlm_status == "success":
            vlm_action = (item.observed_action or "").strip().lower()
            if vlm_action != pred_action.strip().lower():
                conflict_reason = "action_mismatch"

        if conflict_reason is not None:
            key = (item.asset_id, item.event_id)
            human_decision = None
            human_notes = None
            if key in adjudication_input:
                human_decision, human_notes = adjudication_input[key]

            conflicts.append(
                VlmConflictEntry(
                    asset_id=item.asset_id,
                    event_id=item.event_id,
                    predicted_action=pred_action,
                    predicted_confidence=round(pred_conf, 4),
                    vlm_status=item.vlm_status,
                    vlm_observed_action=item.observed_action,
                    conflict_reason=conflict_reason,
                    human_adjudication=human_decision,
                    adjudication_notes=human_notes,
                )
            )

    total_audited = len(audit_record.audit_items)
    conflict_count = len(conflicts)
    resolved_count = sum(1 for c in conflicts if c.is_resolved)
    unresolved_count = conflict_count - resolved_count

    # Gate passes if and only if there are NO unresolved conflicts
    gate_passed = unresolved_count == 0

    timestamp = (
        adjudicated_at_iso
        if adjudicated_at_iso
        else datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    )

    unsealed_report = {
        "schema_version": "agu.noapple-vlm-adjudication.v1",
        "evidence_class": "vlm_adjudication_report_only",
        "run_id": pred_record.run_id,
        "adjudicator_id": adjudicator_id,
        "vlm_protocol_sha256": expected_vlm_protocol_sha256,
        "prediction_sha256": expected_prediction_sha256,
        "vlm_audit_sha256": expected_vlm_audit_sha256,
        "total_audited": total_audited,
        "conflict_count": conflict_count,
        "resolved_conflict_count": resolved_count,
        "unresolved_conflict_count": unresolved_count,
        "conflicts": [c.model_dump(mode="json") for c in conflicts],
        "gate_passed": gate_passed,
        "adjudicated_at_iso": timestamp,
    }
    raw_unsealed = json.dumps(unsealed_report, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    report_sha256 = hashlib.sha256(raw_unsealed).hexdigest()

    report = NoAppleVlmAdjudicationReport(
        schema_version="agu.noapple-vlm-adjudication.v1",
        evidence_class="vlm_adjudication_report_only",
        run_id=pred_record.run_id,
        adjudicator_id=adjudicator_id,
        vlm_protocol_sha256=expected_vlm_protocol_sha256,
        prediction_sha256=expected_prediction_sha256,
        vlm_audit_sha256=expected_vlm_audit_sha256,
        total_audited=total_audited,
        conflict_count=conflict_count,
        resolved_conflict_count=resolved_count,
        unresolved_conflict_count=unresolved_count,
        conflicts=tuple(conflicts),
        gate_passed=gate_passed,
        adjudicated_at_iso=timestamp,
        report_sha256=report_sha256,
    )

    raw_report = json.dumps(
        report.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    digest = hashlib.sha256(raw_report).hexdigest()
    return report, raw_report, digest


def parse_noapple_vlm_adjudication_report(
    raw: bytes,
    *,
    expected_sha256: str,
) -> NoAppleVlmAdjudicationReport:
    """Parse and validate canonical VLM adjudication report."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_VLM_ADJUDICATION_BYTES:
        raise VlmReviewExecutionError("VLM adjudication report must be bounded nonempty bytes")
    if not isinstance(expected_sha256, str) or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise VlmReviewExecutionError("VLM adjudication report hash mismatch")

    try:
        report = NoAppleVlmAdjudicationReport.model_validate_json(raw)
    except Exception as exc:
        raise VlmReviewExecutionError(f"invalid VLM adjudication report JSON schema: {exc}") from exc

    canonical = json.dumps(report.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if canonical.encode("utf-8") != raw:
        raise VlmReviewExecutionError("VLM adjudication report JSON must be canonical with no duplicate fields")

    unsealed_dict = {
        "schema_version": report.schema_version,
        "evidence_class": report.evidence_class,
        "run_id": report.run_id,
        "adjudicator_id": report.adjudicator_id,
        "vlm_protocol_sha256": report.vlm_protocol_sha256,
        "prediction_sha256": report.prediction_sha256,
        "vlm_audit_sha256": report.vlm_audit_sha256,
        "total_audited": report.total_audited,
        "conflict_count": report.conflict_count,
        "resolved_conflict_count": report.resolved_conflict_count,
        "unresolved_conflict_count": report.unresolved_conflict_count,
        "conflicts": [c.model_dump(mode="json") for c in report.conflicts],
        "gate_passed": report.gate_passed,
        "adjudicated_at_iso": report.adjudicated_at_iso,
    }
    raw_unsealed = json.dumps(unsealed_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    expected_report_sha = hashlib.sha256(raw_unsealed).hexdigest()
    if report.report_sha256 != expected_report_sha:
        raise VlmReviewExecutionError("internal sealed adjudication report hash mismatch")

    return report
