"""Unit tests for T4 frozen protocol, single-use run authorization, and anti-replay ledger."""

import hashlib
import json
from pathlib import Path

import pytest

from app.analysis.evidence_authorization import (
    MAX_AUTHORIZATION_BYTES,
    NoAppleRunAuthorization,
    ResourceBudget,
    RunAuthorizationError,
    RunAuthorizationExpiredError,
    RunAuthorizationLedger,
    RunAuthorizationReplayError,
    RunAuthorizationRevokedError,
    create_noapple_run_authorization,
    parse_noapple_run_authorization,
)
from app.analysis.evidence_manifest import parse_noapple_data_manifest, project_noapple_worker_input


def canonical_encode(payload: dict) -> tuple[bytes, str]:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return raw, hashlib.sha256(raw).hexdigest()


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


def make_asset(name: str, split: str, kind: str = "video") -> dict:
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
    _, policy_digest = canonical_encode(policy_payload)
    return {
        "schema_version": "agu.noapple-data-manifest.v1",
        "evidence_class": "data_manifest_declaration_only",
        "policy_sha256": policy_digest,
        "custodian_id": "custodian-1",
        "truth_commitment_sha256": "e" * 64,
        "dedup_review_sha256": "f" * 64,
        "rights_ledger_sha256": "a" * 64,
        "required_productions": ["production-held"],
        "assets": [
            make_asset("enrolled", "enrollment", "image"),
            make_asset("dev", "dev"),
            make_asset("held", "heldout"),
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


@pytest.fixture
def full_evidence_context(policy_payload, manifest_payload):
    policy_raw, policy_digest = canonical_encode(policy_payload)
    manifest_raw, manifest_digest = canonical_encode(manifest_payload)
    manifest_obj = parse_noapple_data_manifest(
        manifest_raw,
        expected_sha256=manifest_digest,
        policy_raw=policy_raw,
        expected_policy_sha256=policy_digest,
    )
    worker_input_obj, worker_input_raw, worker_input_digest = project_noapple_worker_input(
        manifest_obj,
        expected_manifest_sha256=manifest_digest,
    )
    return {
        "policy_raw": policy_raw,
        "policy_digest": policy_digest,
        "manifest_raw": manifest_raw,
        "manifest_digest": manifest_digest,
        "worker_input_raw": worker_input_raw,
        "worker_input_digest": worker_input_digest,
    }


@pytest.fixture
def valid_auth_args(full_evidence_context):
    return {
        "run_id": "eval-run-001",
        "policy_sha256": full_evidence_context["policy_digest"],
        "manifest_sha256": full_evidence_context["manifest_digest"],
        "worker_input_sha256": full_evidence_context["worker_input_digest"],
        "code_commit_sha": "a" * 40,
        "dependency_lock_sha256": "b" * 64,
        "runner_image_id": "sha256:" + "c" * 64,
        "model_weights_sha256": "d" * 64,
        "checkpoint_a_review_sha256": "e" * 64,
        "resource_budget": {
            "timeout_seconds": 3600,
            "memory_mb": 4096,
            "pids_limit": 128,
            "cpus": 2,
        },
        "authorized_by": "reviewer-1",
        "operator_id": "operator-1",
        "created_at_iso": "2026-09-14T00:00:00Z",
        "expires_at_iso": "2026-09-15T00:00:00Z",
    }


def test_create_and_parse_valid_run_authorization(valid_auth_args, full_evidence_context):
    auth_obj, raw, digest = create_noapple_run_authorization(**valid_auth_args)
    assert isinstance(auth_obj, NoAppleRunAuthorization)
    assert auth_obj.schema_version == "agu.noapple-run-authorization.v1"
    assert auth_obj.evidence_class == "run_authorization_only"
    assert auth_obj.run_id == "eval-run-001"
    assert isinstance(auth_obj.resource_budget, ResourceBudget)
    assert auth_obj.resource_budget.timeout_seconds == 3600

    parsed = parse_noapple_run_authorization(
        raw,
        expected_sha256=digest,
        policy_raw=full_evidence_context["policy_raw"],
        expected_policy_sha256=full_evidence_context["policy_digest"],
        manifest_raw=full_evidence_context["manifest_raw"],
        expected_manifest_sha256=full_evidence_context["manifest_digest"],
        worker_input_raw=full_evidence_context["worker_input_raw"],
        expected_worker_input_sha256=full_evidence_context["worker_input_digest"],
    )
    assert parsed == auth_obj


def test_authorization_hash_mismatch_rejected(valid_auth_args, full_evidence_context):
    _, raw, _ = create_noapple_run_authorization(**valid_auth_args)
    with pytest.raises(RunAuthorizationError, match="authorization hash mismatch"):
        parse_noapple_run_authorization(
            raw,
            expected_sha256="0" * 64,
            policy_raw=full_evidence_context["policy_raw"],
            expected_policy_sha256=full_evidence_context["policy_digest"],
            manifest_raw=full_evidence_context["manifest_raw"],
            expected_manifest_sha256=full_evidence_context["manifest_digest"],
            worker_input_raw=full_evidence_context["worker_input_raw"],
            expected_worker_input_sha256=full_evidence_context["worker_input_digest"],
        )


@pytest.mark.parametrize("mismatched_field", ["policy_sha256", "manifest_sha256", "worker_input_sha256"])
def test_cross_factor_hash_drift_rejected(valid_auth_args, full_evidence_context, mismatched_field):
    valid_auth_args[mismatched_field] = "f" * 64
    _, raw, digest = create_noapple_run_authorization(**valid_auth_args)
    with pytest.raises(RunAuthorizationError, match="hash mismatch"):
        parse_noapple_run_authorization(
            raw,
            expected_sha256=digest,
            policy_raw=full_evidence_context["policy_raw"],
            expected_policy_sha256=full_evidence_context["policy_digest"],
            manifest_raw=full_evidence_context["manifest_raw"],
            expected_manifest_sha256=full_evidence_context["manifest_digest"],
            worker_input_raw=full_evidence_context["worker_input_raw"],
            expected_worker_input_sha256=full_evidence_context["worker_input_digest"],
        )


def test_role_separation_enforced(valid_auth_args, full_evidence_context):
    # Reviewer mismatch (developer attempting to authorize)
    valid_auth_args["authorized_by"] = "developer-1"
    _, raw, digest = create_noapple_run_authorization(**valid_auth_args)
    with pytest.raises(RunAuthorizationError, match="authorized_by does not match reviewer"):
        parse_noapple_run_authorization(
            raw,
            expected_sha256=digest,
            policy_raw=full_evidence_context["policy_raw"],
            expected_policy_sha256=full_evidence_context["policy_digest"],
            manifest_raw=full_evidence_context["manifest_raw"],
            expected_manifest_sha256=full_evidence_context["manifest_digest"],
            worker_input_raw=full_evidence_context["worker_input_raw"],
            expected_worker_input_sha256=full_evidence_context["worker_input_digest"],
        )

    # Operator mismatch (scorer attempting to operate)
    valid_auth_args["authorized_by"] = "reviewer-1"
    valid_auth_args["operator_id"] = "scorer-1"
    _, raw, digest = create_noapple_run_authorization(**valid_auth_args)
    with pytest.raises(RunAuthorizationError, match="operator_id does not match runner_operator"):
        parse_noapple_run_authorization(
            raw,
            expected_sha256=digest,
            policy_raw=full_evidence_context["policy_raw"],
            expected_policy_sha256=full_evidence_context["policy_digest"],
            manifest_raw=full_evidence_context["manifest_raw"],
            expected_manifest_sha256=full_evidence_context["manifest_digest"],
            worker_input_raw=full_evidence_context["worker_input_raw"],
            expected_worker_input_sha256=full_evidence_context["worker_input_digest"],
        )


def test_dates_validation(valid_auth_args):
    # expires <= created
    valid_auth_args["expires_at_iso"] = "2026-09-13T23:59:59Z"
    with pytest.raises(ValueError, match="strictly after"):
        create_noapple_run_authorization(**valid_auth_args)

    # invalid timestamp format
    valid_auth_args["expires_at_iso"] = "not-a-date"
    with pytest.raises(ValueError):
        create_noapple_run_authorization(**valid_auth_args)


@pytest.mark.parametrize(
    "invalid_budget",
    [
        {"timeout_seconds": 0, "memory_mb": 4096, "pids_limit": 128, "cpus": 2},
        {"timeout_seconds": 100_000, "memory_mb": 4096, "pids_limit": 128, "cpus": 2},
        {"timeout_seconds": 3600, "memory_mb": 64, "pids_limit": 128, "cpus": 2},
        {"timeout_seconds": 3600, "memory_mb": 4096, "pids_limit": 8, "cpus": 2},
        {"timeout_seconds": 3600, "memory_mb": 4096, "pids_limit": 128, "cpus": 0},
    ],
)
def test_resource_budget_bounds_enforced(valid_auth_args, invalid_budget):
    valid_auth_args["resource_budget"] = invalid_budget
    with pytest.raises(ValueError):
        create_noapple_run_authorization(**valid_auth_args)


def test_non_canonical_and_extra_fields_rejected(valid_auth_args, full_evidence_context):
    auth_obj, raw, digest = create_noapple_run_authorization(**valid_auth_args)

    # Injected extra field
    dump = auth_obj.model_dump(mode="json")
    dump["unauthorized_override"] = True
    bad_raw, bad_digest = canonical_encode(dump)
    with pytest.raises(RunAuthorizationError):
        parse_noapple_run_authorization(
            bad_raw,
            expected_sha256=bad_digest,
            policy_raw=full_evidence_context["policy_raw"],
            expected_policy_sha256=full_evidence_context["policy_digest"],
            manifest_raw=full_evidence_context["manifest_raw"],
            expected_manifest_sha256=full_evidence_context["manifest_digest"],
            worker_input_raw=full_evidence_context["worker_input_raw"],
            expected_worker_input_sha256=full_evidence_context["worker_input_digest"],
        )

    # Non-canonical whitespace
    dirty_raw = raw.replace(b'":', b'": ')
    dirty_digest = hashlib.sha256(dirty_raw).hexdigest()
    with pytest.raises(RunAuthorizationError, match="canonical"):
        parse_noapple_run_authorization(
            dirty_raw,
            expected_sha256=dirty_digest,
            policy_raw=full_evidence_context["policy_raw"],
            expected_policy_sha256=full_evidence_context["policy_digest"],
            manifest_raw=full_evidence_context["manifest_raw"],
            expected_manifest_sha256=full_evidence_context["manifest_digest"],
            worker_input_raw=full_evidence_context["worker_input_raw"],
            expected_worker_input_sha256=full_evidence_context["worker_input_digest"],
        )


@pytest.mark.parametrize("raw", [b"", b"\xff", b"null", b"[]", b" " * (MAX_AUTHORIZATION_BYTES + 1)])
def test_authorization_bytes_are_bounded_and_typed(raw, full_evidence_context):
    with pytest.raises(RunAuthorizationError):
        parse_noapple_run_authorization(
            raw,
            expected_sha256=hashlib.sha256(raw).hexdigest(),
            policy_raw=full_evidence_context["policy_raw"],
            expected_policy_sha256=full_evidence_context["policy_digest"],
            manifest_raw=full_evidence_context["manifest_raw"],
            expected_manifest_sha256=full_evidence_context["manifest_digest"],
            worker_input_raw=full_evidence_context["worker_input_raw"],
            expected_worker_input_sha256=full_evidence_context["worker_input_digest"],
        )


# --- Ledger Tests ---


def test_ledger_single_consumption_and_replay_rejection(valid_auth_args, tmp_path: Path):
    auth_obj, _, _ = create_noapple_run_authorization(**valid_auth_args)
    ledger = RunAuthorizationLedger(tmp_path / "ledger")

    # Initial state
    assert not ledger.is_consumed("eval-run-001")
    assert not ledger.is_revoked("eval-run-001")

    # First consumption succeeds
    record = ledger.consume(
        auth_obj,
        operator_id="operator-1",
        current_time_iso="2026-09-14T01:00:00Z",
    )
    assert record["status"] == "consumed"
    assert record["run_id"] == "eval-run-001"
    assert record["operator_id"] == "operator-1"
    assert ledger.is_consumed("eval-run-001")

    # Replay attempt fails
    with pytest.raises(RunAuthorizationReplayError, match="already been consumed"):
        ledger.consume(
            auth_obj,
            operator_id="operator-1",
            current_time_iso="2026-09-14T02:00:00Z",
        )


def test_ledger_operator_mismatch_rejected(valid_auth_args, tmp_path: Path):
    auth_obj, _, _ = create_noapple_run_authorization(**valid_auth_args)
    ledger = RunAuthorizationLedger(tmp_path / "ledger")

    with pytest.raises(RunAuthorizationError, match="operator mismatch"):
        ledger.consume(
            auth_obj,
            operator_id="rogue-operator",
            current_time_iso="2026-09-14T01:00:00Z",
        )


def test_ledger_expiration_rejection(valid_auth_args, tmp_path: Path):
    auth_obj, _, _ = create_noapple_run_authorization(**valid_auth_args)
    ledger = RunAuthorizationLedger(tmp_path / "ledger")

    with pytest.raises(RunAuthorizationExpiredError, match="expired"):
        ledger.consume(
            auth_obj,
            operator_id="operator-1",
            current_time_iso="2026-09-16T00:00:00Z",
        )


def test_ledger_revocation(valid_auth_args, tmp_path: Path):
    auth_obj, _, _ = create_noapple_run_authorization(**valid_auth_args)
    ledger = RunAuthorizationLedger(tmp_path / "ledger")

    # Explicitly revoke authorization
    ledger.revoke("eval-run-001", reason="pre-execution parameter check failed", revoked_by="reviewer-1")
    assert ledger.is_revoked("eval-run-001")

    # Consumption must fail with revoked error
    with pytest.raises(RunAuthorizationRevokedError, match="revoked"):
        ledger.consume(
            auth_obj,
            operator_id="operator-1",
            current_time_iso="2026-09-14T01:00:00Z",
        )


def test_ledger_concurrent_consumption_race_condition(valid_auth_args, tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    auth_obj, _, _ = create_noapple_run_authorization(**valid_auth_args)
    ledger = RunAuthorizationLedger(tmp_path / "ledger")

    results: list[str] = []
    errors: list[Exception] = []

    def _attempt():
        try:
            res = ledger.consume(auth_obj, operator_id="operator-1", current_time_iso="2026-09-14T01:00:00Z")
            results.append(res["status"])
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_attempt) for _ in range(8)]
        for f in futures:
            f.result()

    # Exactly 1 thread must succeed, and the remaining 7 must encounter RunAuthorizationReplayError
    assert len(results) == 1
    assert results[0] == "consumed"
    assert len(errors) == 7
    assert all(isinstance(err, RunAuthorizationReplayError) for err in errors)
