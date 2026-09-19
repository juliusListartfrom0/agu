"""Non-authorizing definitions for the no-Apple evaluation route.

Parsing proves schema validity and byte integrity only. It does not authenticate
people, reopen referenced evidence, verify a sandbox, or approve a model run.
This module deliberately does not depend on or relax TASK-0258 authorization.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_POLICY_BYTES = 32_768
_SHA256 = re.compile(r"[0-9a-f]{64}")
Digest = Annotated[str, Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]+$")]
ActorId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_-]*$")]


class _ClosedDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class EvaluationRoles(_ClosedDefinition):
    """Declared roles; real identity/independence still requires external review."""

    developer: ActorId
    data_custodian: ActorId
    runner_operator: ActorId
    scorer: ActorId
    reviewer: ActorId

    @model_validator(mode="after")
    def separate_unblinded_roles(self) -> EvaluationRoles:
        independent = (self.data_custodian, self.scorer, self.reviewer)
        if self.developer == self.runner_operator or self.developer in independent:
            raise ValueError("developer must be separate from execution and independent roles")
        if self.runner_operator in independent:
            raise ValueError("runner operator must be separate from truth, scoring, and review")
        return self


class NoApplePolicyDefinition(_ClosedDefinition):
    """Required future gates, not a receipt that any gate has passed."""

    schema_version: Literal["agu.noapple-evidence-policy.v1"]
    policy_id: Literal["noapple-v1"]
    evidence_class: Literal["policy_definition_only"]
    threat_model: Literal["trusted_linux_runner_not_kernel_attestation"]
    roles: EvaluationRoles
    independence_record_sha256: Digest
    data_protocol_sha256: Digest
    vlm_protocol_sha256: Digest
    event_precision_min: float = Field(ge=0.85, le=1, allow_inf_nan=False)
    event_recall_min: float = Field(ge=0.85, le=1, allow_inf_nan=False)
    identity_known_recall_min: float = Field(ge=0.80, le=1, allow_inf_nan=False)
    identity_unknown_far_max: float = Field(ge=0, le=0.05, allow_inf_nan=False)
    known_queries_min: int = Field(ge=20)
    unknown_queries_min: int = Field(ge=20)
    known_queries_per_person_min: int = Field(ge=2)
    source_scope: Literal["every_required_production"]
    truth_access: Literal["scorer_only_after_predictions_sealed"]
    vlm_review: Literal["independent_required"]

    def minimum_known_queries(self, registered_people: int) -> int:
        if type(registered_people) is not int or registered_people < 1:
            raise ValueError("registered_people must be a positive integer")
        return max(self.known_queries_min, self.known_queries_per_person_min * registered_people)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate policy JSON field")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("non-finite policy JSON number")


def parse_noapple_policy(raw: bytes, *, expected_sha256: str) -> NoApplePolicyDefinition:
    """Validate bounded canonical UTF-8 bytes against a caller-frozen hash.

    The expected digest must be obtained out of band by a future trusted caller;
    computing it from untrusted input is not authentication. No file is opened,
    process launched, evidence approved, or production state changed here.
    """

    if not isinstance(expected_sha256, str) or _SHA256.fullmatch(expected_sha256) is None:
        raise ValueError("expected policy hash must be a lowercase SHA-256 digest")
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_POLICY_BYTES:
        raise ValueError("policy input must be bounded nonempty bytes")
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("policy hash mismatch")
    try:
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid policy JSON") from exc
    if raw != canonical.encode("utf-8"):
        raise ValueError("policy JSON must be canonical")
    return NoApplePolicyDefinition.model_validate(payload)
