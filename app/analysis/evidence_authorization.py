"""Frozen single-use run authorization and anti-replay ledger for no-Apple route.

Enforces cryptographic all-factor binding, reviewer/operator role separation,
and single-use execution guarantees before blind prediction can be initiated.
"""

from __future__ import annotations

import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.analysis.evidence_manifest import (
    parse_noapple_data_manifest,
    parse_noapple_worker_input,
)
from app.analysis.evidence_policy import ActorId, Digest, parse_noapple_policy

MAX_AUTHORIZATION_BYTES = 32_768


class RunAuthorizationError(ValueError):
    """Base error for run authorization verification and ledger handling."""


class RunAuthorizationReplayError(RunAuthorizationError):
    """Raised when attempting to reuse or replay an already-consumed authorization."""


class RunAuthorizationExpiredError(RunAuthorizationError):
    """Raised when an authorization has expired."""


class RunAuthorizationRevokedError(RunAuthorizationError):
    """Raised when an authorization has been explicitly revoked."""


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class ResourceBudget(_Declaration):
    timeout_seconds: Annotated[int, Field(ge=1, le=86_400)]
    memory_mb: Annotated[int, Field(ge=128, le=65_536)]
    pids_limit: Annotated[int, Field(ge=16, le=4096)]
    cpus: Annotated[int, Field(ge=1, le=64)]


class NoAppleRunAuthorization(_Declaration):
    schema_version: Literal["agu.noapple-run-authorization.v1"]
    evidence_class: Literal["run_authorization_only"]
    run_id: ActorId
    policy_sha256: Digest
    manifest_sha256: Digest
    worker_input_sha256: Digest
    code_commit_sha: Annotated[str, Field(min_length=40, max_length=40, pattern=r"^[0-9a-f]{40}$")]
    dependency_lock_sha256: Digest
    runner_image_id: Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
    model_weights_sha256: Digest
    checkpoint_a_review_sha256: Digest
    resource_budget: ResourceBudget
    authorized_by: ActorId
    operator_id: ActorId
    created_at_iso: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")]
    expires_at_iso: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")]

    @model_validator(mode="after")
    def validate_dates(self) -> NoAppleRunAuthorization:
        try:
            created = datetime.datetime.fromisoformat(self.created_at_iso.replace("Z", "+00:00"))
            expires = datetime.datetime.fromisoformat(self.expires_at_iso.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"invalid ISO timestamp: {exc}") from exc
        if expires <= created:
            raise ValueError("expires_at_iso must be strictly after created_at_iso")
        return self


def create_noapple_run_authorization(
    *,
    run_id: str,
    policy_sha256: str,
    manifest_sha256: str,
    worker_input_sha256: str,
    code_commit_sha: str,
    dependency_lock_sha256: str,
    runner_image_id: str,
    model_weights_sha256: str,
    checkpoint_a_review_sha256: str,
    resource_budget: dict[str, int] | ResourceBudget,
    authorized_by: str,
    operator_id: str,
    created_at_iso: str,
    expires_at_iso: str,
) -> tuple[NoAppleRunAuthorization, bytes, str]:
    """Construct a canonical NoAppleRunAuthorization payload and compute its SHA-256."""
    budget = (
        resource_budget
        if isinstance(resource_budget, ResourceBudget)
        else ResourceBudget.model_validate(resource_budget)
    )
    auth = NoAppleRunAuthorization(
        schema_version="agu.noapple-run-authorization.v1",
        evidence_class="run_authorization_only",
        run_id=run_id,
        policy_sha256=policy_sha256,
        manifest_sha256=manifest_sha256,
        worker_input_sha256=worker_input_sha256,
        code_commit_sha=code_commit_sha,
        dependency_lock_sha256=dependency_lock_sha256,
        runner_image_id=runner_image_id,
        model_weights_sha256=model_weights_sha256,
        checkpoint_a_review_sha256=checkpoint_a_review_sha256,
        resource_budget=budget,
        authorized_by=authorized_by,
        operator_id=operator_id,
        created_at_iso=created_at_iso,
        expires_at_iso=expires_at_iso,
    )
    raw = json.dumps(auth.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    digest = hashlib.sha256(raw).hexdigest()
    return auth, raw, digest


def parse_noapple_run_authorization(
    raw: bytes,
    *,
    expected_sha256: str,
    policy_raw: bytes,
    expected_policy_sha256: str,
    manifest_raw: bytes,
    expected_manifest_sha256: str,
    worker_input_raw: bytes,
    expected_worker_input_sha256: str,
) -> NoAppleRunAuthorization:
    """Parse and cross-verify a run authorization against frozen policy, manifest, and worker input.

    Ensures all hashes match exactly, verifies canonical JSON formatting, and enforces
    that authorized_by matches the policy reviewer while operator_id matches runner_operator.
    """
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_AUTHORIZATION_BYTES:
        raise RunAuthorizationError("authorization must be bounded nonempty bytes")
    if not isinstance(expected_sha256, str) or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise RunAuthorizationError("authorization hash mismatch")

    policy = parse_noapple_policy(policy_raw, expected_sha256=expected_policy_sha256)
    parse_noapple_data_manifest(
        manifest_raw,
        expected_sha256=expected_manifest_sha256,
        policy_raw=policy_raw,
        expected_policy_sha256=expected_policy_sha256,
    )
    parse_noapple_worker_input(
        worker_input_raw,
        expected_sha256=expected_worker_input_sha256,
        expected_manifest_sha256=expected_manifest_sha256,
    )

    try:
        auth = NoAppleRunAuthorization.model_validate_json(raw)
    except Exception as exc:
        raise RunAuthorizationError(f"authorization validation error: {exc}") from exc

    canonical = json.dumps(auth.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if canonical.encode("utf-8") != raw:
        raise RunAuthorizationError("authorization JSON must be canonical with no duplicate fields")

    if auth.policy_sha256 != expected_policy_sha256:
        raise RunAuthorizationError("authorization policy hash mismatch")
    if auth.manifest_sha256 != expected_manifest_sha256:
        raise RunAuthorizationError("authorization manifest hash mismatch")
    if auth.worker_input_sha256 != expected_worker_input_sha256:
        raise RunAuthorizationError("authorization worker input hash mismatch")

    if auth.authorized_by != policy.roles.reviewer:
        raise RunAuthorizationError("authorized_by does not match reviewer declared in policy")
    if auth.operator_id != policy.roles.runner_operator:
        raise RunAuthorizationError("operator_id does not match runner_operator declared in policy")

    return auth


class RunAuthorizationLedger:
    """Atomic file-based ledger to ensure single-use consumption and replay defense."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.root_dir / ".ledger.lock"

    def _lock_and_execute(self, callback: Any) -> Any:
        with open(self._lock_path, "w") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                return callback()
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def is_revoked(self, run_id: str) -> bool:
        revocation_path = self.root_dir / f"{run_id}.revoked.json"
        return revocation_path.is_file()

    def is_consumed(self, run_id: str) -> bool:
        record_path = self.root_dir / f"{run_id}.consumed.json"
        return record_path.is_file()

    def revoke(self, run_id: str, *, reason: str, revoked_by: str) -> None:
        def _action() -> None:
            if not run_id or not isinstance(run_id, str):
                raise RunAuthorizationError("invalid run_id for revocation")
            revocation_path = self.root_dir / f"{run_id}.revoked.json"
            if revocation_path.is_file():
                return
            record = {
                "run_id": run_id,
                "status": "revoked",
                "reason": reason,
                "revoked_by": revoked_by,
                "revoked_at_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            tmp_path = self.root_dir / f"{run_id}.revoked.tmp.{os.getpid()}"
            tmp_path.write_text(json.dumps(record, sort_keys=True, indent=2), encoding="utf-8")
            tmp_path.rename(revocation_path)

        self._lock_and_execute(_action)

    def consume(
        self,
        auth: NoAppleRunAuthorization,
        *,
        operator_id: str,
        current_time_iso: str | None = None,
    ) -> dict[str, Any]:
        """Atomically consume a run authorization, checking expiration, revocation, and replay."""

        def _action() -> dict[str, Any]:
            if auth.operator_id != operator_id:
                raise RunAuthorizationError(
                    f"operator mismatch: authorization specifies {auth.operator_id}, caller is {operator_id}"
                )

            # Check expiration
            now = (
                datetime.datetime.fromisoformat(current_time_iso.replace("Z", "+00:00"))
                if current_time_iso
                else datetime.datetime.now(datetime.timezone.utc)
            )
            expires = datetime.datetime.fromisoformat(auth.expires_at_iso.replace("Z", "+00:00"))
            if now >= expires:
                raise RunAuthorizationExpiredError(
                    f"run authorization expired at {auth.expires_at_iso}, current time is {now.isoformat()}"
                )

            # Check revocation
            if self.is_revoked(auth.run_id):
                raise RunAuthorizationRevokedError(f"run authorization {auth.run_id} has been revoked")

            # Check replay
            if self.is_consumed(auth.run_id):
                raise RunAuthorizationReplayError(f"run authorization {auth.run_id} has already been consumed")

            record = {
                "run_id": auth.run_id,
                "status": "consumed",
                "operator_id": operator_id,
                "consumed_at_iso": now.isoformat(),
                "policy_sha256": auth.policy_sha256,
                "manifest_sha256": auth.manifest_sha256,
                "worker_input_sha256": auth.worker_input_sha256,
                "code_commit_sha": auth.code_commit_sha,
                "runner_image_id": auth.runner_image_id,
                "model_weights_sha256": auth.model_weights_sha256,
            }
            record_path = self.root_dir / f"{auth.run_id}.consumed.json"
            tmp_path = self.root_dir / f"{auth.run_id}.consumed.tmp.{os.getpid()}"
            tmp_path.write_text(json.dumps(record, sort_keys=True, indent=2), encoding="utf-8")
            tmp_path.rename(record_path)
            return record

        return self._lock_and_execute(_action)
