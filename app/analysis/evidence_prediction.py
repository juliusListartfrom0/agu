"""Unlabelled prediction execution and cryptographic sealing for the no-Apple route.

Enforces that model inference consumes only blinded worker inputs under a valid,
single-use authorization, exactly covers all query assets, and seals results into
immutable artifacts with anti-overwrite protection before truth access.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.analysis.evidence_authorization import (
    NoAppleRunAuthorization,
    RunAuthorizationLedger,
    parse_noapple_run_authorization,
)
from app.analysis.evidence_manifest import (
    NoAppleWorkerInputManifest,
    NoAppleWorkerQueryAsset,
    parse_noapple_worker_input,
)
from app.analysis.evidence_policy import ActorId, Digest

MAX_PREDICTION_BYTES = 10_485_760


class PredictionExecutionError(ValueError):
    """Base error for prediction run and sealing."""


class PredictionOverwriteError(PredictionExecutionError):
    """Raised when attempting to overwrite an already existing prediction file."""


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class DetectedEvent(_Declaration):
    event_type: str = Field(min_length=1, max_length=64)
    start_ms: Annotated[int, Field(ge=0)]
    end_ms: Annotated[int, Field(ge=0)]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]

    @model_validator(mode="after")
    def validate_interval(self) -> DetectedEvent:
        if self.start_ms >= self.end_ms:
            raise ValueError("event start_ms must be strictly less than end_ms")
        return self


class DetectedIdentity(_Declaration):
    track_id: str = Field(min_length=1, max_length=64)
    matched_person_id: str | None = Field(default=None, max_length=64)
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]


class AssetPrediction(_Declaration):
    asset_id: ActorId
    media_kind: Literal["image", "video"]
    events: tuple[DetectedEvent, ...] = ()
    identities: tuple[DetectedIdentity, ...] = ()


class PredictionResourceUsage(_Declaration):
    duration_seconds: Annotated[float, Field(ge=0.0)]
    exit_code: int
    peak_memory_mb: Annotated[float, Field(ge=0.0)]
    status: Literal["succeeded", "failed", "cancelled", "timeout"]


class NoApplePredictionRecord(_Declaration):
    schema_version: Literal["agu.noapple-prediction-record.v1"]
    evidence_class: Literal["unlabelled_prediction_sealed_only"]
    run_id: ActorId
    auth_sha256: Digest
    worker_input_sha256: Digest
    predictions: tuple[AssetPrediction, ...]
    resource_usage: PredictionResourceUsage
    sealed_at_iso: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")]
    sealed_sha256: Digest


def seal_noapple_predictions(
    *,
    predictions: list[AssetPrediction] | tuple[AssetPrediction, ...],
    auth: NoAppleRunAuthorization,
    auth_sha256: str,
    worker_input: NoAppleWorkerInputManifest,
    worker_input_sha256: str,
    resource_usage: PredictionResourceUsage | dict[str, Any],
    sealed_at_iso: str | None = None,
) -> tuple[NoApplePredictionRecord, bytes, str]:
    """Seal unlabelled model predictions into a canonical immutable artifact.

    Verifies 100% exact coverage of worker_input query assets, sorts assets by ID,
    computes sealed_sha256 over the content, and returns the typed record and bytes.
    """
    if auth.worker_input_sha256 != worker_input_sha256:
        raise PredictionExecutionError("authorization worker input hash does not match input manifest hash")

    query_asset_ids = {asset.asset_id: asset.media_kind for asset in worker_input.query_assets}
    pred_asset_ids = {}
    for pred in predictions:
        if pred.asset_id in pred_asset_ids:
            raise PredictionExecutionError(f"duplicate prediction for asset: {pred.asset_id}")
        pred_asset_ids[pred.asset_id] = pred.media_kind

    if query_asset_ids != pred_asset_ids:
        missing = set(query_asset_ids) - set(pred_asset_ids)
        extras = set(pred_asset_ids) - set(query_asset_ids)
        raise PredictionExecutionError(
            f"predictions must exactly cover query assets; missing: {missing}, unexpected extras: {extras}"
        )

    usage = (
        resource_usage
        if isinstance(resource_usage, PredictionResourceUsage)
        else PredictionResourceUsage.model_validate(resource_usage)
    )

    timestamp = (
        sealed_at_iso
        if sealed_at_iso
        else datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    )

    sorted_preds = tuple(sorted(predictions, key=lambda a: a.asset_id))

    unsealed_payload = {
        "schema_version": "agu.noapple-prediction-record.v1",
        "evidence_class": "unlabelled_prediction_sealed_only",
        "run_id": auth.run_id,
        "auth_sha256": auth_sha256,
        "worker_input_sha256": worker_input_sha256,
        "predictions": [p.model_dump(mode="json") for p in sorted_preds],
        "resource_usage": usage.model_dump(mode="json"),
        "sealed_at_iso": timestamp,
    }
    raw_unsealed = json.dumps(unsealed_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    sealed_sha256 = hashlib.sha256(raw_unsealed).hexdigest()

    record = NoApplePredictionRecord(
        schema_version="agu.noapple-prediction-record.v1",
        evidence_class="unlabelled_prediction_sealed_only",
        run_id=auth.run_id,
        auth_sha256=auth_sha256,
        worker_input_sha256=worker_input_sha256,
        predictions=sorted_preds,
        resource_usage=usage,
        sealed_at_iso=timestamp,
        sealed_sha256=sealed_sha256,
    )
    raw = json.dumps(record.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    digest = hashlib.sha256(raw).hexdigest()
    return record, raw, digest


def verify_noapple_sealed_predictions(
    raw: bytes,
    *,
    expected_sha256: str,
    auth_raw: bytes,
    expected_auth_sha256: str,
    worker_input_raw: bytes,
    expected_worker_input_sha256: str,
    policy_raw: bytes,
    expected_policy_sha256: str,
    manifest_raw: bytes,
    expected_manifest_sha256: str,
) -> NoApplePredictionRecord:
    """Verify sealed predictions before evaluation.

    Re-verifies all upstream cryptographic bindings: authorization, worker input,
    data manifest, and evaluation policy.
    """
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_PREDICTION_BYTES:
        raise PredictionExecutionError("prediction record must be bounded nonempty bytes")
    if not isinstance(expected_sha256, str) or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise PredictionExecutionError("prediction record hash mismatch")

    auth = parse_noapple_run_authorization(
        auth_raw,
        expected_sha256=expected_auth_sha256,
        policy_raw=policy_raw,
        expected_policy_sha256=expected_policy_sha256,
        manifest_raw=manifest_raw,
        expected_manifest_sha256=expected_manifest_sha256,
        worker_input_raw=worker_input_raw,
        expected_worker_input_sha256=expected_worker_input_sha256,
    )

    worker_input = parse_noapple_worker_input(
        worker_input_raw,
        expected_sha256=expected_worker_input_sha256,
        expected_manifest_sha256=expected_manifest_sha256,
    )

    try:
        record = NoApplePredictionRecord.model_validate_json(raw)
    except Exception as exc:
        raise PredictionExecutionError(f"invalid prediction record JSON schema: {exc}") from exc

    canonical = json.dumps(record.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if canonical.encode("utf-8") != raw:
        raise PredictionExecutionError("prediction record JSON must be canonical with no duplicate fields")

    if record.run_id != auth.run_id:
        raise PredictionExecutionError("prediction run_id does not match authorization")
    if record.auth_sha256 != expected_auth_sha256:
        raise PredictionExecutionError("prediction auth hash mismatch")
    if record.worker_input_sha256 != expected_worker_input_sha256:
        raise PredictionExecutionError("prediction worker input hash mismatch")

    unsealed_dict = {
        "schema_version": record.schema_version,
        "evidence_class": record.evidence_class,
        "run_id": record.run_id,
        "auth_sha256": record.auth_sha256,
        "worker_input_sha256": record.worker_input_sha256,
        "predictions": [p.model_dump(mode="json") for p in record.predictions],
        "resource_usage": record.resource_usage.model_dump(mode="json"),
        "sealed_at_iso": record.sealed_at_iso,
    }
    raw_unsealed = json.dumps(unsealed_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    expected_sealed = hashlib.sha256(raw_unsealed).hexdigest()
    if record.sealed_sha256 != expected_sealed:
        raise PredictionExecutionError("internal sealed content hash mismatch")

    query_ids = {a.asset_id: a.media_kind for a in worker_input.query_assets}
    pred_ids = {p.asset_id: p.media_kind for p in record.predictions}
    if query_ids != pred_ids:
        raise PredictionExecutionError("predictions do not match query assets in worker input")

    return record


def run_noapple_prediction_task(
    *,
    auth: NoAppleRunAuthorization,
    auth_raw: bytes,
    auth_sha256: str,
    worker_input: NoAppleWorkerInputManifest,
    worker_input_raw: bytes,
    worker_input_sha256: str,
    ledger: RunAuthorizationLedger,
    predict_fn: Callable[[NoAppleWorkerQueryAsset], dict[str, Any]],
    output_path: Path | str,
    operator_id: str,
    current_time_iso: str | None = None,
) -> tuple[NoApplePredictionRecord, bytes, str]:
    """Execute a single-use unlabelled prediction task, enforce budget, and seal results to disk.

    Guarantees:
    - Atomically consumes the authorization in the ledger (preventing reuse/replay);
    - Enforces timeout budgets and handles execution failures cleanly;
    - Disallows overwriting existing destination files (O_CREAT | O_EXCL);
    - Emits sealed predictions.
    """
    dest = Path(output_path).resolve()
    if dest.exists():
        raise PredictionOverwriteError(f"output destination {dest} already exists; overwriting is strictly forbidden")

    ledger.consume(auth, operator_id=operator_id, current_time_iso=current_time_iso)

    start_time = time.monotonic()
    timeout = auth.resource_budget.timeout_seconds
    predictions: list[AssetPrediction] = []
    status: Literal["succeeded", "failed", "cancelled", "timeout"] = "succeeded"
    exit_code = 0

    try:
        for asset in worker_input.query_assets:
            elapsed = time.monotonic() - start_time
            if elapsed > timeout:
                status = "timeout"
                exit_code = 124
                raise PredictionExecutionError(f"prediction task exceeded timeout budget of {timeout} seconds")

            result = predict_fn(asset)
            elapsed = time.monotonic() - start_time
            if elapsed > timeout:
                status = "timeout"
                exit_code = 124
                raise PredictionExecutionError(f"prediction task exceeded timeout budget of {timeout} seconds")

            events = [
                DetectedEvent.model_validate(e) if not isinstance(e, DetectedEvent) else e
                for e in result.get("events", [])
            ]
            identities = [
                DetectedIdentity.model_validate(i) if not isinstance(i, DetectedIdentity) else i
                for i in result.get("identities", [])
            ]
            predictions.append(
                AssetPrediction(
                    asset_id=asset.asset_id,
                    media_kind=asset.media_kind,
                    events=tuple(events),
                    identities=tuple(identities),
                )
            )
    except Exception as exc:
        if status != "timeout":
            status = "failed"
            exit_code = 1
        elapsed = time.monotonic() - start_time
        usage = PredictionResourceUsage(
            duration_seconds=elapsed,
            exit_code=exit_code,
            peak_memory_mb=0.0,
            status=status,
        )
        record, raw, digest = (
            seal_noapple_predictions(
                predictions=predictions if len(predictions) == len(worker_input.query_assets) else [],
                auth=auth,
                auth_sha256=auth_sha256,
                worker_input=worker_input,
                worker_input_sha256=worker_input_sha256,
                resource_usage=usage,
            )
            if len(predictions) == len(worker_input.query_assets)
            else (
                # When assets are incomplete, we cannot seal valid query coverage; re-raise
                None,
                b"",
                "",
            )
        )
        if record is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            return record, raw, digest
        raise PredictionExecutionError(f"prediction run failed: {exc}") from exc

    elapsed = time.monotonic() - start_time
    usage = PredictionResourceUsage(
        duration_seconds=elapsed,
        exit_code=exit_code,
        peak_memory_mb=0.0,
        status=status,
    )
    record, raw, digest = seal_noapple_predictions(
        predictions=predictions,
        auth=auth,
        auth_sha256=auth_sha256,
        worker_input=worker_input,
        worker_input_sha256=worker_input_sha256,
        resource_usage=usage,
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)

    return record, raw, digest
