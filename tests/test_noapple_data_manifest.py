"""Synthetic declarations test admission structure, not real data eligibility."""

import hashlib
import json

import pytest

from app.analysis.evidence_manifest import (
    MAX_MANIFEST_BYTES,
    MAX_WORKER_INPUT_BYTES,
    NoAppleWorkerEnrollmentAsset,
    NoAppleWorkerInputManifest,
    NoAppleWorkerQueryAsset,
    parse_noapple_data_manifest,
    parse_noapple_worker_input,
    project_noapple_worker_input,
)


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


def encoded(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return raw, hashlib.sha256(raw).hexdigest()


def asset(name, split, kind="video"):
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
    return {
        "schema_version": "agu.noapple-data-manifest.v1",
        "evidence_class": "data_manifest_declaration_only",
        "policy_sha256": encoded(policy_payload)[1],
        "custodian_id": "custodian-1",
        "truth_commitment_sha256": "e" * 64,
        "dedup_review_sha256": "f" * 64,
        "rights_ledger_sha256": "a" * 64,
        "required_productions": ["production-held"],
        "assets": [asset("enrolled", "enrollment", "image"), asset("dev", "dev"), asset("held", "heldout")],
        "identity_support": {
            "known_queries": 20,
            "unknown_queries": 20,
            "per_person": [
                {"person_id": "person-a", "known_queries": 10},
                {"person_id": "person-b", "known_queries": 10},
            ],
        },
    }


def parse_manifest(payload, policy):
    raw, digest = encoded(payload)
    policy_raw, policy_digest = encoded(policy)
    return parse_noapple_data_manifest(
        raw, expected_sha256=digest, policy_raw=policy_raw, expected_policy_sha256=policy_digest
    )


def test_valid_manifest_is_only_a_declaration(manifest_payload, policy_payload):
    result = parse_manifest(manifest_payload, policy_payload)
    assert result.evidence_class == "data_manifest_declaration_only"
    assert len(result.assets) == 3
    with pytest.raises(ValueError):
        result.assets[0].split = "heldout"


@pytest.mark.parametrize(
    "field",
    [
        "source_id",
        "production_id",
        "session_id",
        "original_source_sha256",
        "near_duplicate_group",
        "content_sha256",
    ],
)
def test_cross_split_leakage_is_rejected(manifest_payload, policy_payload, field):
    manifest_payload["assets"][2][field] = manifest_payload["assets"][0][field]
    with pytest.raises(ValueError):
        parse_manifest(manifest_payload, policy_payload)


@pytest.mark.parametrize("field", ["truth_commitment_sha256", "dedup_review_sha256", "rights_ledger_sha256"])
def test_missing_external_evidence_reference_is_rejected(manifest_payload, policy_payload, field):
    del manifest_payload[field]
    with pytest.raises(ValueError):
        parse_manifest(manifest_payload, policy_payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("policy_sha256", "0" * 64),
        ("custodian_id", "developer-1"),
        ("required_productions", []),
        ("required_productions", ["production-other"]),
        ("required_productions", ["production-held", "production-held"]),
        ("production_capability", True),
        ("evidence_class", "approved"),
    ],
)
def test_binding_and_source_coverage_are_required(manifest_payload, policy_payload, field, value):
    manifest_payload[field] = value
    with pytest.raises(ValueError):
        parse_manifest(manifest_payload, policy_payload)


@pytest.mark.parametrize("field", ["known_queries", "unknown_queries"])
def test_declared_support_cannot_dip_below_policy(manifest_payload, policy_payload, field):
    manifest_payload["identity_support"][field] = 19
    with pytest.raises(ValueError):
        parse_manifest(manifest_payload, policy_payload)


@pytest.mark.parametrize("start", [0, 500, 999])
def test_overlapping_clips_do_not_inflate_coverage(manifest_payload, policy_payload, start):
    manifest_payload["assets"].append(
        {
            **manifest_payload["assets"][2],
            "asset_id": "held-2",
            "content_sha256": "9" * 64,
            "start_ms": start,
            "end_ms": 1500,
        }
    )
    with pytest.raises(ValueError, match="overlapping"):
        parse_manifest(manifest_payload, policy_payload)


def test_adjacent_half_open_clips_can_share_one_split(manifest_payload, policy_payload):
    manifest_payload["assets"].append(
        {
            **manifest_payload["assets"][2],
            "asset_id": "held-2",
            "content_sha256": "9" * 64,
            "start_ms": 1000,
            "end_ms": 1500,
        }
    )
    assert len(parse_manifest(manifest_payload, policy_payload).assets) == 4


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("asset_id", "enrolled"),
        ("rights_record_sha256", "bad"),
        ("expected_person", "person-a"),
        ("source_path", "/private/truth.json"),
        ("start_ms", -1),
        ("start_ms", True),
        ("start_ms", None),
        ("end_ms", 0),
        ("end_ms", "1000"),
        ("split", "validation"),
    ],
)
def test_assets_reject_invalid_or_answer_bearing_metadata(manifest_payload, policy_payload, field, value):
    manifest_payload["assets"][2][field] = value
    with pytest.raises(ValueError):
        parse_manifest(manifest_payload, policy_payload)


def test_image_is_not_a_video_interval(manifest_payload, policy_payload):
    manifest_payload["assets"][0]["start_ms"] = 0
    with pytest.raises(ValueError):
        parse_manifest(manifest_payload, policy_payload)


@pytest.mark.parametrize("missing_split", ["enrollment", "heldout"])
def test_required_data_roles_are_present(manifest_payload, policy_payload, missing_split):
    manifest_payload["assets"] = [row for row in manifest_payload["assets"] if row["split"] != missing_split]
    with pytest.raises(ValueError):
        parse_manifest(manifest_payload, policy_payload)


def test_per_person_floor_is_enforced_even_with_enough_total_queries(manifest_payload, policy_payload):
    people = manifest_payload["identity_support"]["per_person"]
    people[0]["known_queries"], people[1]["known_queries"] = 1, 19
    with pytest.raises(ValueError, match="per-person"):
        parse_manifest(manifest_payload, policy_payload)


def test_duplicate_people_cannot_pad_support(manifest_payload, policy_payload):
    manifest_payload["identity_support"]["per_person"][1]["person_id"] = "person-a"
    with pytest.raises(ValueError, match="duplicate person"):
        parse_manifest(manifest_payload, policy_payload)


def test_policy_with_stricter_support_is_respected(manifest_payload, policy_payload):
    policy_payload["known_queries_min"] = 25
    manifest_payload["policy_sha256"] = encoded(policy_payload)[1]
    with pytest.raises(ValueError, match="insufficient"):
        parse_manifest(manifest_payload, policy_payload)


@pytest.mark.parametrize("raw", [b"", b"\xff", b"null", b"[]", b" " * (MAX_MANIFEST_BYTES + 1)])
def test_manifest_bytes_are_bounded_and_typed(policy_payload, raw):
    policy_raw, digest = encoded(policy_payload)
    with pytest.raises(ValueError):
        parse_noapple_data_manifest(
            raw, expected_sha256=hashlib.sha256(raw).hexdigest(), policy_raw=policy_raw, expected_policy_sha256=digest
        )


def test_even_equal_duplicate_json_fields_are_rejected(manifest_payload, policy_payload):
    raw, _ = encoded(manifest_payload)
    raw = raw.replace(b'"custodian_id":"custodian-1"', b'"custodian_id":"custodian-1","custodian_id":"custodian-1"')
    policy_raw, digest = encoded(policy_payload)
    with pytest.raises(ValueError, match="canonical"):
        parse_noapple_data_manifest(
            raw, expected_sha256=hashlib.sha256(raw).hexdigest(), policy_raw=policy_raw, expected_policy_sha256=digest
        )


def test_bytes_cannot_drift_after_manifest_freeze(manifest_payload, policy_payload):
    raw, _ = encoded(manifest_payload)
    policy_raw, digest = encoded(policy_payload)
    with pytest.raises(ValueError, match="hash"):
        parse_noapple_data_manifest(raw, expected_sha256="0" * 64, policy_raw=policy_raw, expected_policy_sha256=digest)


def test_project_worker_input_strips_sensitive_data(manifest_payload, policy_payload):
    manifest = parse_manifest(manifest_payload, policy_payload)
    _, manifest_digest = encoded(manifest_payload)
    worker_input, raw, digest = project_noapple_worker_input(manifest, expected_manifest_sha256=manifest_digest)

    assert isinstance(worker_input, NoAppleWorkerInputManifest)
    assert isinstance(worker_input.enrollment_assets[0], NoAppleWorkerEnrollmentAsset)
    assert isinstance(worker_input.query_assets[0], NoAppleWorkerQueryAsset)
    assert worker_input.schema_version == "agu.noapple-worker-input.v1"
    assert worker_input.evidence_class == "worker_blind_input_only"
    assert worker_input.manifest_sha256 == manifest_digest
    assert digest == hashlib.sha256(raw).hexdigest()

    # Verify asset filtering: only enrollment and heldout assets are preserved
    enrollment_ids = [a.asset_id for a in worker_input.enrollment_assets]
    query_ids = [a.asset_id for a in worker_input.query_assets]
    assert enrollment_ids == ["enrolled"]
    assert query_ids == ["held"]
    assert "dev" not in enrollment_ids
    assert "dev" not in query_ids

    # Verify sensitive data stripping
    dump = worker_input.model_dump(mode="json")
    assert "identity_support" not in dump
    assert "truth_commitment_sha256" not in dump
    assert "rights_ledger_sha256" not in dump
    assert "dedup_review_sha256" not in dump
    assert "custodian_id" not in dump
    assert "policy_sha256" not in dump

    for asset_dict in dump["enrollment_assets"] + dump["query_assets"]:
        for forbidden in (
            "split",
            "source_id",
            "production_id",
            "session_id",
            "near_duplicate_group",
            "original_source_sha256",
            "rights_record_sha256",
        ):
            assert forbidden not in asset_dict


def test_worker_input_canonical_roundtrip(manifest_payload, policy_payload):
    manifest = parse_manifest(manifest_payload, policy_payload)
    _, manifest_digest = encoded(manifest_payload)
    worker_input, raw, digest = project_noapple_worker_input(manifest, expected_manifest_sha256=manifest_digest)

    parsed = parse_noapple_worker_input(raw, expected_sha256=digest, expected_manifest_sha256=manifest_digest)
    assert parsed == worker_input

    # Digest mismatch
    with pytest.raises(ValueError, match="worker input hash mismatch"):
        parse_noapple_worker_input(raw, expected_sha256="0" * 64, expected_manifest_sha256=manifest_digest)

    # Manifest digest mismatch
    with pytest.raises(ValueError, match="worker input manifest hash mismatch"):
        parse_noapple_worker_input(raw, expected_sha256=digest, expected_manifest_sha256="0" * 64)

    # Non-canonical whitespace
    dirty_raw = raw.replace(b'":', b'": ')
    dirty_digest = hashlib.sha256(dirty_raw).hexdigest()
    with pytest.raises(ValueError, match="canonical"):
        parse_noapple_worker_input(dirty_raw, expected_sha256=dirty_digest, expected_manifest_sha256=manifest_digest)


def test_worker_input_extra_fields_rejected(manifest_payload, policy_payload):
    manifest = parse_manifest(manifest_payload, policy_payload)
    _, manifest_digest = encoded(manifest_payload)
    worker_input, _, _ = project_noapple_worker_input(manifest, expected_manifest_sha256=manifest_digest)
    dump = worker_input.model_dump(mode="json")
    dump["unauthorized_label"] = "cheat"
    raw = json.dumps(dump, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with pytest.raises(ValueError):
        parse_noapple_worker_input(
            raw, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_manifest_sha256=manifest_digest
        )


def test_worker_input_duplicate_assets_rejected(manifest_payload, policy_payload):
    manifest = parse_manifest(manifest_payload, policy_payload)
    _, manifest_digest = encoded(manifest_payload)
    worker_input, _, _ = project_noapple_worker_input(manifest, expected_manifest_sha256=manifest_digest)
    dump = worker_input.model_dump(mode="json")

    # Duplicate asset ID across enrollment and query
    dump["query_assets"][0]["asset_id"] = dump["enrollment_assets"][0]["asset_id"]
    raw = json.dumps(dump, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with pytest.raises(ValueError, match="duplicate asset ID"):
        parse_noapple_worker_input(
            raw, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_manifest_sha256=manifest_digest
        )


def test_worker_input_duplicate_content_hash_rejected(manifest_payload, policy_payload):
    manifest = parse_manifest(manifest_payload, policy_payload)
    _, manifest_digest = encoded(manifest_payload)
    worker_input, _, _ = project_noapple_worker_input(manifest, expected_manifest_sha256=manifest_digest)
    dump = worker_input.model_dump(mode="json")

    # Duplicate content hash across enrollment and query
    dump["query_assets"][0]["content_sha256"] = dump["enrollment_assets"][0]["content_sha256"]
    raw = json.dumps(dump, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with pytest.raises(ValueError, match="duplicate content hash"):
        parse_noapple_worker_input(
            raw, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_manifest_sha256=manifest_digest
        )


def test_worker_input_requires_expected_manifest_digest(manifest_payload, policy_payload):
    manifest = parse_manifest(manifest_payload, policy_payload)
    with pytest.raises(ValueError, match="expected manifest sha256 required"):
        project_noapple_worker_input(manifest, expected_manifest_sha256="")


@pytest.mark.parametrize("raw", [b"", b"\xff", b"null", b"[]", b" " * (MAX_WORKER_INPUT_BYTES + 1)])
def test_worker_input_bytes_are_bounded_and_typed(raw):
    with pytest.raises(ValueError):
        parse_noapple_worker_input(
            raw, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_manifest_sha256="a" * 64
        )


def test_worker_input_enrollment_video_rejected(manifest_payload, policy_payload):
    manifest_payload["assets"][0]["media_kind"] = "video"
    manifest_payload["assets"][0]["start_ms"] = 0
    manifest_payload["assets"][0]["end_ms"] = 1000
    manifest = parse_manifest(manifest_payload, policy_payload)
    _, manifest_digest = encoded(manifest_payload)
    with pytest.raises(ValueError, match="enrollment asset must be an image"):
        project_noapple_worker_input(manifest, expected_manifest_sha256=manifest_digest)
