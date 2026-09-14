"""Independent scoring gate and verification for the no-Apple route.

Enforces that evaluation occurs only after predictions have been cryptographically
verified and sealed, unseals truth commitments strictly on the scorer side,
and evaluates per-production event precision/recall (>=0.85/0.85) and identity
recall (>=0.80) / FAR (<=0.05) with sample count gates. No cross-production
pooling may mask single-source failures.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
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

MAX_TRUTH_BYTES = 10_485_760
MAX_REPORT_BYTES = 10_485_760


class ScoringExecutionError(ValueError):
    """Base error for evidence scoring gate."""


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class TruthEvent(_Declaration):
    event_id: ActorId
    event_type: str = Field(min_length=1, max_length=64)
    start_ms: NonnegativeInt
    end_ms: NonnegativeInt
    player_id: ActorId | None = None

    @model_validator(mode="after")
    def validate_interval(self) -> TruthEvent:
        if self.start_ms >= self.end_ms:
            raise ValueError("truth event start_ms must be strictly less than end_ms")
        return self


class TruthIdentity(_Declaration):
    track_id: ActorId
    expected_person_id: ActorId | None = None


class TruthAsset(_Declaration):
    asset_id: ActorId
    media_kind: Literal["image", "video"]
    events: tuple[TruthEvent, ...] = ()
    identities: tuple[TruthIdentity, ...] = ()

    @model_validator(mode="after")
    def validate_asset(self) -> TruthAsset:
        if self.media_kind == "image" and len(self.events) > 0:
            raise ValueError("image asset cannot have action events")
        event_ids = [e.event_id for e in self.events]
        if len(set(event_ids)) != len(event_ids):
            raise ValueError("duplicate event_id within asset")
        track_ids = [i.track_id for i in self.identities]
        if len(set(track_ids)) != len(track_ids):
            raise ValueError("duplicate track_id within asset")
        return self


class NoAppleTruthCommitment(_Declaration):
    schema_version: Literal["agu.noapple-truth-commitment.v1"]
    evidence_class: Literal["truth_commitment_unsealed_only"]
    policy_sha256: Digest
    custodian_id: ActorId
    salt: str = Field(min_length=16, max_length=128)
    assets: tuple[TruthAsset, ...] = Field(min_length=1, max_length=2048)


def parse_noapple_truth_commitment(
    raw: bytes,
    *,
    expected_sha256: str,
    manifest: NoAppleDataManifest,
) -> NoAppleTruthCommitment:
    """Parse and validate canonical ground truth commitment against data manifest."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_TRUTH_BYTES:
        raise ScoringExecutionError("truth commitment must be bounded nonempty bytes")
    if not isinstance(expected_sha256, str) or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ScoringExecutionError("truth commitment hash mismatch")

    try:
        truth = NoAppleTruthCommitment.model_validate_json(raw)
    except Exception as exc:
        raise ScoringExecutionError(f"invalid truth commitment JSON: {exc}") from exc

    canonical = json.dumps(truth.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if canonical.encode("utf-8") != raw:
        raise ScoringExecutionError("truth commitment JSON must be canonical with no duplicate fields")

    if truth.policy_sha256 != manifest.policy_sha256:
        raise ScoringExecutionError("truth commitment policy hash mismatch")
    if truth.custodian_id != manifest.custodian_id:
        raise ScoringExecutionError("truth commitment custodian does not match manifest custodian")
    if expected_sha256 != manifest.truth_commitment_sha256:
        raise ScoringExecutionError("truth commitment hash does not match manifest declared commitment")

    # Verify that truth assets exactly match heldout assets in manifest
    heldout_assets = {a.asset_id: a for a in manifest.assets if a.split == "heldout"}
    truth_assets = {a.asset_id: a for a in truth.assets}

    if set(heldout_assets.keys()) != set(truth_assets.keys()):
        missing = set(heldout_assets.keys()) - set(truth_assets.keys())
        extras = set(truth_assets.keys()) - set(heldout_assets.keys())
        raise ScoringExecutionError(
            f"truth assets must exactly cover manifest heldout assets; missing: {missing}, extras: {extras}"
        )

    for asset_id, manifest_asset in heldout_assets.items():
        if truth_assets[asset_id].media_kind != manifest_asset.media_kind:
            raise ScoringExecutionError(f"truth asset media_kind mismatch for asset {asset_id}")

    # Verify identity support counts
    known_queries = sum(1 for a in truth.assets for i in a.identities if i.expected_person_id is not None)
    unknown_queries = sum(1 for a in truth.assets for i in a.identities if i.expected_person_id is None)

    if known_queries != manifest.identity_support.known_queries:
        raise ScoringExecutionError(
            f"truth known query count {known_queries} disagrees with manifest {manifest.identity_support.known_queries}"
        )
    if unknown_queries != manifest.identity_support.unknown_queries:
        raise ScoringExecutionError(
            f"truth unknown query count {unknown_queries} disagrees with manifest {manifest.identity_support.unknown_queries}"
        )

    per_person_counts: dict[str, int] = {}
    for a in truth.assets:
        for i in a.identities:
            if i.expected_person_id is not None:
                per_person_counts[i.expected_person_id] = per_person_counts.get(i.expected_person_id, 0) + 1

    declared_people = {p.person_id: p.known_queries for p in manifest.identity_support.per_person}
    if set(per_person_counts.keys()) != set(declared_people.keys()):
        raise ScoringExecutionError("truth people set does not match manifest identity support")
    for person_id, count in declared_people.items():
        if per_person_counts.get(person_id, 0) != count:
            raise ScoringExecutionError(
                f"truth queries for person {person_id} ({per_person_counts.get(person_id, 0)}) disagrees with manifest ({count})"
            )

    return truth


def compute_wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Compute Wilson score interval for binomial proportion with 95% confidence."""
    if n <= 0 or k < 0:
        return (0.0, 0.0)
    p_hat = k / n
    z = 1.959963984540054  # 95% two-sided normal quantile
    denom = 1.0 + (z * z) / n
    center = p_hat + (z * z) / (2.0 * n)
    spread = z * math.sqrt((p_hat * (1.0 - p_hat)) / n + (z * z) / (4.0 * n * n))
    lower = max(0.0, (center - spread) / denom)
    upper = min(1.0, (center + spread) / denom)
    return (round(lower, 6), round(upper, 6))


class EventScoringMetrics(_Declaration):
    true_positives: NonnegativeInt
    false_positives: NonnegativeInt
    false_negatives: NonnegativeInt
    precision: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    recall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    f1: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    precision_ci_95: tuple[float, float]
    recall_ci_95: tuple[float, float]
    has_empty_denominator: bool
    passed: bool


class PersonRecallMetric(_Declaration):
    person_id: ActorId
    query_count: NonnegativeInt
    correct_count: NonnegativeInt
    recall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    minimum_queries: NonnegativeInt
    covered: bool


class IdentityScoringMetrics(_Declaration):
    total_queries: NonnegativeInt
    known_queries: NonnegativeInt
    unknown_queries: NonnegativeInt
    correct_matches: NonnegativeInt
    false_accepts: NonnegativeInt
    true_rejects: NonnegativeInt
    missed_knowns: NonnegativeInt
    wrong_identities: NonnegativeInt
    known_recall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    false_accept_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    per_person: tuple[PersonRecallMetric, ...]
    has_empty_denominator: bool
    sample_gate_passed: bool
    threshold_passed: bool
    passed: bool


class ProductionScoringResult(_Declaration):
    production_id: ActorId
    asset_count: NonnegativeInt
    event_metrics: EventScoringMetrics
    passed: bool


class NoAppleScoringReport(_Declaration):
    schema_version: Literal["agu.noapple-scoring-report.v1"]
    evidence_class: Literal["independent_scoring_report_only"]
    run_id: ActorId
    scorer_id: ActorId
    policy_sha256: Digest
    manifest_sha256: Digest
    auth_sha256: Digest
    prediction_sha256: Digest
    truth_commitment_sha256: Digest
    production_results: tuple[ProductionScoringResult, ...]
    overall_event_metrics: EventScoringMetrics
    identity_metrics: IdentityScoringMetrics
    gate_passed: bool
    gate_details: dict[str, Any]
    scored_at_iso: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")]
    report_sha256: Digest


def _evaluate_event_group(
    truth_events: list[TruthEvent],
    pred_events: list[Any],
    *,
    precision_min: float,
    recall_min: float,
    tolerance_ms: int,
) -> EventScoringMetrics:
    """Evaluate event precision and recall with greedy confidence matching."""
    if len(truth_events) == 0 or len(pred_events) == 0:
        has_empty = True
        tp = 0
        fp = len(pred_events)
        fn = len(truth_events)
        precision = 0.0
        recall = 0.0
        f1 = 0.0
        ci_p = (0.0, 0.0)
        ci_r = (0.0, 0.0)
        passed = False
        return EventScoringMetrics(
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            precision=precision,
            recall=recall,
            f1=f1,
            precision_ci_95=ci_p,
            recall_ci_95=ci_r,
            has_empty_denominator=has_empty,
            passed=passed,
        )

    sorted_preds = sorted(pred_events, key=lambda p: p.confidence, reverse=True)
    used_pred_indices: set[int] = set()
    tp = 0

    for gt in truth_events:
        gt_center = (gt.start_ms + gt.end_ms) // 2
        best_index: int | None = None
        best_dist: int | None = None

        for idx, pred in enumerate(sorted_preds):
            if idx in used_pred_indices:
                continue
            if pred.event_type != gt.event_type:
                continue
            pred_center = (pred.start_ms + pred.end_ms) // 2
            dist = abs(pred_center - gt_center)
            if dist > tolerance_ms:
                continue
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_index = idx

        if best_index is not None:
            used_pred_indices.add(best_index)
            tp += 1

    fn = len(truth_events) - tp
    fp = len(sorted_preds) - tp

    prec_denom = tp + fp
    rec_denom = tp + fn

    precision = tp / prec_denom if prec_denom > 0 else 0.0
    recall = tp / rec_denom if rec_denom > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    ci_p = compute_wilson_ci_95(tp, prec_denom)
    ci_r = compute_wilson_ci_95(tp, rec_denom)

    passed = (precision >= precision_min) and (recall >= recall_min)

    return EventScoringMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        precision_ci_95=ci_p,
        recall_ci_95=ci_r,
        has_empty_denominator=False,
        passed=passed,
    )


def score_noapple_run(
    *,
    prediction_raw: bytes,
    expected_prediction_sha256: str,
    truth_raw: bytes,
    expected_truth_sha256: str,
    auth_raw: bytes,
    expected_auth_sha256: str,
    worker_input_raw: bytes,
    expected_worker_input_sha256: str,
    manifest_raw: bytes,
    expected_manifest_sha256: str,
    policy_raw: bytes,
    expected_policy_sha256: str,
    scorer_id: str,
    tolerance_ms: int = 1000,
    scored_at_iso: str | None = None,
) -> tuple[NoAppleScoringReport, bytes, str]:
    """Execute the independent scoring gate for a sealed prediction run.

    Phase 1: Cryptographically verifies the prediction record and all upstream
    bindings BEFORE touching ground truth.
    Phase 2: Validates the scorer's role and unseals truth commitment.
    Phase 3: Evaluates per-production event metrics and identity metrics.
    Phase 4: Seals and returns the final scoring report.
    """
    # Phase 1: Verify predictions and bindings before unsealing truth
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
    manifest = parse_noapple_data_manifest(
        manifest_raw,
        expected_sha256=expected_manifest_sha256,
        policy_raw=policy_raw,
        expected_policy_sha256=expected_policy_sha256,
    )

    # Phase 2: Role verification & Truth unsealing
    if scorer_id != policy.roles.scorer:
        raise ScoringExecutionError(f"scorer_id '{scorer_id}' does not match policy scorer '{policy.roles.scorer}'")
    if scorer_id in (policy.roles.developer, policy.roles.runner_operator):
        raise ScoringExecutionError("scorer role cannot be developer or runner operator")

    truth = parse_noapple_truth_commitment(
        truth_raw,
        expected_sha256=expected_truth_sha256,
        manifest=manifest,
    )

    # Phase 3: Evaluate events per production
    manifest_heldout = {a.asset_id: a for a in manifest.assets if a.split == "heldout"}
    pred_map: dict[str, AssetPrediction] = {p.asset_id: p for p in pred_record.predictions}
    truth_map: dict[str, TruthAsset] = {a.asset_id: a for a in truth.assets}

    # Group heldout assets by production_id
    prods_to_assets: dict[str, list[str]] = {}
    for asset_id, m_asset in manifest_heldout.items():
        prods_to_assets.setdefault(m_asset.production_id, []).append(asset_id)

    # Verify all required productions are present
    required_prods = set(manifest.required_productions)
    actual_prods = set(prods_to_assets.keys())
    if required_prods != actual_prods:
        raise ScoringExecutionError(
            f"heldout productions {actual_prods} do not match required productions {required_prods}"
        )

    prod_results: list[ProductionScoringResult] = []
    all_truth_events: list[TruthEvent] = []
    all_pred_events: list[Any] = []

    for prod_id in sorted(manifest.required_productions):
        prod_asset_ids = prods_to_assets[prod_id]
        prod_truth_events: list[TruthEvent] = []
        prod_pred_events: list[Any] = []

        for aid in prod_asset_ids:
            t_asset = truth_map[aid]
            p_asset = pred_map[aid]
            prod_truth_events.extend(t_asset.events)
            prod_pred_events.extend(p_asset.events)

        all_truth_events.extend(prod_truth_events)
        all_pred_events.extend(prod_pred_events)

        prod_event_metrics = _evaluate_event_group(
            prod_truth_events,
            prod_pred_events,
            precision_min=policy.event_precision_min,
            recall_min=policy.event_recall_min,
            tolerance_ms=tolerance_ms,
        )

        prod_results.append(
            ProductionScoringResult(
                production_id=prod_id,
                asset_count=len(prod_asset_ids),
                event_metrics=prod_event_metrics,
                passed=prod_event_metrics.passed,
            )
        )

    # Overall event metrics (for diagnostic reporting; cannot override per-production gate)
    overall_event_metrics = _evaluate_event_group(
        all_truth_events,
        all_pred_events,
        precision_min=policy.event_precision_min,
        recall_min=policy.event_recall_min,
        tolerance_ms=tolerance_ms,
    )

    # Phase 3b: Evaluate Identity Metrics
    # Map predictions by (asset_id, track_id)
    pred_identities: dict[tuple[str, str], str | None] = {}
    for p in pred_record.predictions:
        for ident in p.identities:
            pred_identities[(p.asset_id, ident.track_id)] = ident.matched_person_id

    correct_matches = 0
    false_accepts = 0
    true_rejects = 0
    missed_knowns = 0
    wrong_identities = 0

    per_person_counts: dict[str, int] = {p.person_id: 0 for p in manifest.identity_support.per_person}
    per_person_correct: dict[str, int] = {p.person_id: 0 for p in manifest.identity_support.per_person}

    for t_asset in truth.assets:
        for t_ident in t_asset.identities:
            pred_person = pred_identities.get((t_asset.asset_id, t_ident.track_id))
            if t_ident.expected_person_id is not None:
                # Known query
                per_person_counts[t_ident.expected_person_id] = per_person_counts.get(t_ident.expected_person_id, 0) + 1
                if pred_person == t_ident.expected_person_id:
                    correct_matches += 1
                    per_person_correct[t_ident.expected_person_id] = (
                        per_person_correct.get(t_ident.expected_person_id, 0) + 1
                    )
                elif pred_person is None:
                    missed_knowns += 1
                else:
                    wrong_identities += 1
            else:
                # Unknown query
                if pred_person is not None:
                    false_accepts += 1
                else:
                    true_rejects += 1

    known_count = correct_matches + missed_knowns + wrong_identities
    unknown_count = false_accepts + true_rejects
    total_queries = known_count + unknown_count

    id_has_empty = known_count == 0 or unknown_count == 0
    known_recall = correct_matches / known_count if known_count > 0 else 0.0
    false_accept_rate = false_accepts / unknown_count if unknown_count > 0 else 1.0

    person_metrics: list[PersonRecallMetric] = []
    min_per_person = policy.known_queries_per_person_min
    for person_id in sorted(per_person_counts.keys()):
        q_count = per_person_counts[person_id]
        c_count = per_person_correct.get(person_id, 0)
        p_rec = c_count / q_count if q_count > 0 else 0.0
        covered = q_count >= min_per_person
        person_metrics.append(
            PersonRecallMetric(
                person_id=person_id,
                query_count=q_count,
                correct_count=c_count,
                recall=round(p_rec, 6),
                minimum_queries=min_per_person,
                covered=covered,
            )
        )

    min_known_total = policy.minimum_known_queries(len(person_metrics))
    sample_gate_passed = (
        known_count >= min_known_total
        and unknown_count >= policy.unknown_queries_min
        and all(pm.covered for pm in person_metrics)
    )

    id_threshold_passed = (
        (known_recall >= policy.identity_known_recall_min)
        and (false_accept_rate <= policy.identity_unknown_far_max)
        and not id_has_empty
    )

    identity_passed = sample_gate_passed and id_threshold_passed

    identity_metrics = IdentityScoringMetrics(
        total_queries=total_queries,
        known_queries=known_count,
        unknown_queries=unknown_count,
        correct_matches=correct_matches,
        false_accepts=false_accepts,
        true_rejects=true_rejects,
        missed_knowns=missed_knowns,
        wrong_identities=wrong_identities,
        known_recall=round(known_recall, 6),
        false_accept_rate=round(false_accept_rate, 6),
        per_person=tuple(person_metrics),
        has_empty_denominator=id_has_empty,
        sample_gate_passed=sample_gate_passed,
        threshold_passed=id_threshold_passed,
        passed=identity_passed,
    )

    # Phase 4: Gate aggregation and Report Sealing
    production_gate_passed = all(pr.passed for pr in prod_results)
    gate_passed = production_gate_passed and identity_passed

    gate_details = {
        "all_productions_passed": production_gate_passed,
        "failed_productions": [pr.production_id for pr in prod_results if not pr.passed],
        "identity_passed": identity_passed,
        "sample_gate_passed": sample_gate_passed,
        "identity_threshold_passed": id_threshold_passed,
        "overall_event_passed": overall_event_metrics.passed,
    }

    timestamp = (
        scored_at_iso
        if scored_at_iso
        else datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    )

    unsealed_dict = {
        "schema_version": "agu.noapple-scoring-report.v1",
        "evidence_class": "independent_scoring_report_only",
        "run_id": pred_record.run_id,
        "scorer_id": scorer_id,
        "policy_sha256": expected_policy_sha256,
        "manifest_sha256": expected_manifest_sha256,
        "auth_sha256": expected_auth_sha256,
        "prediction_sha256": expected_prediction_sha256,
        "truth_commitment_sha256": expected_truth_sha256,
        "production_results": [pr.model_dump(mode="json") for pr in prod_results],
        "overall_event_metrics": overall_event_metrics.model_dump(mode="json"),
        "identity_metrics": identity_metrics.model_dump(mode="json"),
        "gate_passed": gate_passed,
        "gate_details": gate_details,
        "scored_at_iso": timestamp,
    }
    raw_unsealed = json.dumps(unsealed_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    report_sha256 = hashlib.sha256(raw_unsealed).hexdigest()

    report = NoAppleScoringReport(
        schema_version="agu.noapple-scoring-report.v1",
        evidence_class="independent_scoring_report_only",
        run_id=pred_record.run_id,
        scorer_id=scorer_id,
        policy_sha256=expected_policy_sha256,
        manifest_sha256=expected_manifest_sha256,
        auth_sha256=expected_auth_sha256,
        prediction_sha256=expected_prediction_sha256,
        truth_commitment_sha256=expected_truth_sha256,
        production_results=tuple(prod_results),
        overall_event_metrics=overall_event_metrics,
        identity_metrics=identity_metrics,
        gate_passed=gate_passed,
        gate_details=gate_details,
        scored_at_iso=timestamp,
        report_sha256=report_sha256,
    )

    raw_report = json.dumps(
        report.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    digest = hashlib.sha256(raw_report).hexdigest()
    return report, raw_report, digest


def parse_noapple_scoring_report(
    raw: bytes,
    *,
    expected_sha256: str,
) -> NoAppleScoringReport:
    """Parse and validate an independent sealed scoring report."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_REPORT_BYTES:
        raise ScoringExecutionError("scoring report must be bounded nonempty bytes")
    if not isinstance(expected_sha256, str) or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ScoringExecutionError("scoring report hash mismatch")

    try:
        report = NoAppleScoringReport.model_validate_json(raw)
    except Exception as exc:
        raise ScoringExecutionError(f"invalid scoring report JSON schema: {exc}") from exc

    canonical = json.dumps(report.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if canonical.encode("utf-8") != raw:
        raise ScoringExecutionError("scoring report JSON must be canonical with no duplicate fields")

    unsealed_dict = {
        "schema_version": report.schema_version,
        "evidence_class": report.evidence_class,
        "run_id": report.run_id,
        "scorer_id": report.scorer_id,
        "policy_sha256": report.policy_sha256,
        "manifest_sha256": report.manifest_sha256,
        "auth_sha256": report.auth_sha256,
        "prediction_sha256": report.prediction_sha256,
        "truth_commitment_sha256": report.truth_commitment_sha256,
        "production_results": [pr.model_dump(mode="json") for pr in report.production_results],
        "overall_event_metrics": report.overall_event_metrics.model_dump(mode="json"),
        "identity_metrics": report.identity_metrics.model_dump(mode="json"),
        "gate_passed": report.gate_passed,
        "gate_details": report.gate_details,
        "scored_at_iso": report.scored_at_iso,
    }
    raw_unsealed = json.dumps(unsealed_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    expected_report_sha = hashlib.sha256(raw_unsealed).hexdigest()
    if report.report_sha256 != expected_report_sha:
        raise ScoringExecutionError("internal sealed report hash mismatch")

    return report
