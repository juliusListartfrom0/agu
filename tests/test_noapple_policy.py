"""Policy definitions constrain future evaluation; they never authorize a run."""

import hashlib
import json

import pytest

from app.analysis.evidence_policy import MAX_POLICY_BYTES, parse_noapple_policy
from app.analysis.task0258_v2_artifacts import verify_candidate_gate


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


def parse_payload(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return parse_noapple_policy(raw, expected_sha256=hashlib.sha256(raw).hexdigest())


def test_policy_is_a_definition_not_permission(policy_payload):
    policy = parse_payload(policy_payload)
    assert policy.policy_id == "noapple-v1"
    assert policy.evidence_class == "policy_definition_only"
    assert policy.minimum_known_queries(17) == 34
    assert policy.minimum_known_queries(4) == 20
    with pytest.raises(ValueError):
        policy.event_recall_min = 0.1


@pytest.mark.parametrize(
    "field",
    [
        "roles",
        "independence_record_sha256",
        "data_protocol_sha256",
        "vlm_protocol_sha256",
        "event_precision_min",
        "event_recall_min",
        "truth_access",
        "vlm_review",
    ],
)
def test_missing_policy_requirements_are_rejected(policy_payload, field):
    del policy_payload[field]
    with pytest.raises(ValueError):
        parse_payload(policy_payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("policy_id", "task0258-v2"),
        ("schema_version", "agu.candidate-gate.v2"),
        ("event_precision_min", 0.84),
        ("event_recall_min", 0.84),
        ("identity_known_recall_min", 0.79),
        ("identity_unknown_far_max", 0.051),
        ("known_queries_min", 19),
        ("unknown_queries_min", 19),
        ("known_queries_per_person_min", 1),
        ("source_scope", "pooled"),
        ("vlm_review", "optional"),
        ("truth_access", "worker_can_read"),
        ("production_capability", True),
        ("data_protocol_sha256", "not-a-hash"),
        ("event_precision_min", "0.95"),
        ("known_queries_min", True),
        ("event_precision_min", float("nan")),
    ],
)
def test_policy_cannot_weaken_gates_or_claim_authority(policy_payload, field, value):
    policy_payload[field] = value
    with pytest.raises(ValueError):
        parse_payload(policy_payload)


def test_expected_hash_is_required_and_must_match(policy_payload):
    raw = json.dumps(policy_payload).encode()
    with pytest.raises(ValueError, match="hash"):
        parse_noapple_policy(raw, expected_sha256="0" * 64)


@pytest.mark.parametrize("role", ["data_custodian", "runner_operator", "scorer", "reviewer"])
def test_developer_cannot_declare_an_independent_role(policy_payload, role):
    policy_payload["roles"][role] = policy_payload["roles"]["developer"]
    with pytest.raises(ValueError):
        parse_payload(policy_payload)


@pytest.mark.parametrize("role", ["data_custodian", "scorer", "reviewer"])
def test_runner_cannot_hold_truth_or_review_its_own_execution(policy_payload, role):
    policy_payload["roles"][role] = policy_payload["roles"]["runner_operator"]
    with pytest.raises(ValueError):
        parse_payload(policy_payload)


def test_independent_custodian_may_score_and_review(policy_payload):
    policy_payload["roles"]["scorer"] = policy_payload["roles"]["data_custodian"]
    policy_payload["roles"]["reviewer"] = policy_payload["roles"]["data_custodian"]
    policy = parse_payload(policy_payload)
    with pytest.raises(ValueError):
        policy.roles.developer = "custodian-1"


def test_legacy_candidate_gate_rejects_noapple_definition(policy_payload):
    policy = parse_payload(policy_payload)
    with pytest.raises(ValueError):
        verify_candidate_gate(policy.model_dump())


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "17", None])
def test_roster_size_is_a_positive_integer(policy_payload, value):
    with pytest.raises(ValueError):
        parse_payload(policy_payload).minimum_known_queries(value)


@pytest.mark.parametrize("value", ["", None, "A" * 64, "a" * 63, "a" * 64 + "\n"])
def test_expected_digest_has_strict_shape(value):
    with pytest.raises(ValueError, match="hash"):
        parse_noapple_policy(b"{}", expected_sha256=value)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b" " * (MAX_POLICY_BYTES + 1),
        b"\xff",
        b"[]",
        b"null",
        b"{",
        b'{"x":1,"x":2}',
        b'{"roles":{"scorer":"a","scorer":"b"}}',
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b'{"x":1e999}',
        b"[" * 1500 + b"0" + b"]" * 1500,
    ],
)
def test_malformed_or_unbounded_bytes_are_rejected(raw):
    with pytest.raises(ValueError):
        parse_noapple_policy(raw, expected_sha256=hashlib.sha256(raw).hexdigest())


def test_noncanonical_policy_is_rejected_even_when_its_hash_matches(policy_payload):
    raw = json.dumps(policy_payload, indent=2).encode()
    with pytest.raises(ValueError, match="canonical"):
        parse_noapple_policy(raw, expected_sha256=hashlib.sha256(raw).hexdigest())


@pytest.mark.parametrize("field", ["developer", "scorer"])
@pytest.mark.parametrize("value", ["", " Developer-1", "developer-1\n", "Developer-1", 1])
def test_actor_ids_are_canonical_opaque_identifiers(policy_payload, field, value):
    policy_payload["roles"][field] = value
    with pytest.raises(ValueError):
        parse_payload(policy_payload)


def test_unknown_nested_fields_do_not_become_role_evidence(policy_payload):
    policy_payload["roles"]["independence_verified"] = True
    with pytest.raises(ValueError):
        parse_payload(policy_payload)


def test_stricter_quality_gates_are_supported(policy_payload):
    policy_payload.update(
        event_precision_min=0.95, event_recall_min=0.90, identity_unknown_far_max=0.01, known_queries_per_person_min=4
    )
    policy = parse_payload(policy_payload)
    assert policy.event_precision_min == 0.95
    assert policy.minimum_known_queries(17) == 68
