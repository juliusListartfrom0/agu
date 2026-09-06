"""Custodian-side no-Apple data declarations, never worker inputs or approvals.

This validates declared identities, splits, support counts and hash bindings.
It does not inspect media, resolve rights, authenticate custodians, or discover
undeclared near duplicates. Those require independent evidence before admission.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.analysis.evidence_policy import ActorId, Digest, parse_noapple_policy

MAX_MANIFEST_BYTES = 1_048_576
NonnegativeInt = Annotated[int, Field(ge=0)]


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class DataAsset(_Declaration):
    asset_id: ActorId
    split: Literal["train", "dev", "enrollment", "heldout"]
    media_kind: Literal["image", "video"]
    source_id: ActorId
    production_id: ActorId
    session_id: ActorId
    near_duplicate_group: ActorId
    original_source_sha256: Digest
    content_sha256: Digest
    rights_record_sha256: Digest
    start_ms: NonnegativeInt | None
    end_ms: NonnegativeInt | None

    @model_validator(mode="after")
    def validate_interval(self) -> DataAsset:
        if self.media_kind == "image":
            if self.start_ms is not None or self.end_ms is not None:
                raise ValueError("image interval must be null")
        elif self.start_ms is None or self.end_ms is None or self.start_ms >= self.end_ms:
            raise ValueError("video requires a positive half-open interval")
        return self


class PersonSupport(_Declaration):
    person_id: ActorId
    known_queries: NonnegativeInt


class IdentitySupport(_Declaration):
    known_queries: NonnegativeInt
    unknown_queries: NonnegativeInt
    per_person: tuple[PersonSupport, ...] = Field(min_length=1, max_length=2048)


class NoAppleDataManifest(_Declaration):
    schema_version: Literal["agu.noapple-data-manifest.v1"]
    evidence_class: Literal["data_manifest_declaration_only"]
    policy_sha256: Digest
    custodian_id: ActorId
    truth_commitment_sha256: Digest
    dedup_review_sha256: Digest
    rights_ledger_sha256: Digest
    required_productions: tuple[ActorId, ...] = Field(min_length=1, max_length=2048)
    assets: tuple[DataAsset, ...] = Field(min_length=2, max_length=2048)
    identity_support: IdentitySupport

    @model_validator(mode="after")
    def validate_splits(self) -> NoAppleDataManifest:
        split_fields = ("source_id", "production_id", "session_id", "original_source_sha256", "near_duplicate_group")
        ownership: dict[tuple[str, str], str] = {}
        seen_ids: set[str] = set()
        seen_content: set[str] = set()
        intervals: dict[str, list[tuple[int, int]]] = {}
        for asset in self.assets:
            if asset.asset_id in seen_ids or asset.content_sha256 in seen_content:
                raise ValueError("duplicate asset ID or content hash")
            seen_ids.add(asset.asset_id)
            seen_content.add(asset.content_sha256)
            for field in split_fields:
                key = (field, getattr(asset, field))
                if key in ownership and ownership[key] != asset.split:
                    raise ValueError("source/production/session/duplicate group crosses splits")
                ownership[key] = asset.split
            if asset.start_ms is not None and asset.end_ms is not None:
                intervals.setdefault(asset.original_source_sha256, []).append((asset.start_ms, asset.end_ms))
        for spans in intervals.values():
            ordered = sorted(spans)
            if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
                raise ValueError("overlapping source intervals")
        if not {"enrollment", "heldout"} <= {asset.split for asset in self.assets}:
            raise ValueError("independent enrollment and heldout assets are required")
        required = set(self.required_productions)
        if len(required) != len(self.required_productions):
            raise ValueError("duplicate required production")
        held = {asset.production_id for asset in self.assets if asset.split == "heldout"}
        if held != required:
            raise ValueError("heldout production coverage must exactly match the frozen list")
        people = self.identity_support.per_person
        if len({person.person_id for person in people}) != len(people):
            raise ValueError("duplicate person support row")
        if sum(person.known_queries for person in people) != self.identity_support.known_queries:
            raise ValueError("known support total disagrees with per-person declarations")
        return self


def parse_noapple_data_manifest(
    raw: bytes, *, expected_sha256: str, policy_raw: bytes, expected_policy_sha256: str
) -> NoAppleDataManifest:
    """Check a byte-bound declaration against a separately frozen policy.

    Both expected digests must come from a trusted caller. The returned object
    must not be used as an admission receipt or sent to the prediction worker:
    it contains custodian-side support and split metadata.
    """

    policy = parse_noapple_policy(policy_raw, expected_sha256=expected_policy_sha256)
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_MANIFEST_BYTES:
        raise ValueError("manifest must be bounded nonempty bytes")
    if not isinstance(expected_sha256, str) or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("manifest hash mismatch")
    manifest = NoAppleDataManifest.model_validate_json(raw)
    canonical = json.dumps(manifest.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if canonical.encode("utf-8") != raw:
        raise ValueError("manifest JSON must be canonical with no duplicate fields")
    if manifest.policy_sha256 != expected_policy_sha256:
        raise ValueError("manifest policy hash mismatch")
    if manifest.custodian_id != policy.roles.data_custodian:
        raise ValueError("custodian does not match frozen policy")
    support = manifest.identity_support
    if support.known_queries < policy.minimum_known_queries(len(support.per_person)):
        raise ValueError("insufficient declared known query support")
    if support.unknown_queries < policy.unknown_queries_min:
        raise ValueError("insufficient declared unknown query support")
    if any(person.known_queries < policy.known_queries_per_person_min for person in support.per_person):
        raise ValueError("insufficient declared per-person query support")
    return manifest
