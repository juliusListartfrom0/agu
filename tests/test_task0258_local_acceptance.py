from __future__ import annotations

from types import SimpleNamespace

from scripts import task0258_local_acceptance as acceptance


def _probe() -> dict[str, object]:
    return {
        "status": "blocked_external_authorization",
        "compile_ok": True,
        "signature_kind": "adhoc",
        "endpoint_security_entitlement_present": False,
        "external_user_approval_observed": False,
        "kernel_read_isolation_attestation_observed": False,
    }


def _simulation() -> dict[str, object]:
    return {
        "simulation": {
            "evidence_class": "review_only_synthetic",
            "production_capability": False,
            "endpoint_security_diagnostic": {
                "event_count": 2,
                "evidence_class": "diagnostic_only",
                "finalization_verified": True,
                "production_capability": False,
            },
        },
        "platform_boundary": {
            "production_capability": False,
            "p5_ready": False,
        },
    }


def test_local_acceptance_report_is_non_authorizing(monkeypatch) -> None:
    monkeypatch.setattr(acceptance, "build_capability_report", _probe)
    monkeypatch.setattr(acceptance, "build_local_simulation_report", _simulation)
    monkeypatch.setattr(acceptance, "_focused_test_paths", lambda root: ("tests/test_task0258_fake.py",))
    monkeypatch.setattr(
        acceptance.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="1 passed", stderr=""),
    )

    report = acceptance.build_local_acceptance_report()

    assert report["local_acceptance_passed"] is True
    assert report["production_capability"] is False
    assert report["p5_ready"] is False
    assert report["authorization_issued"] is False
    assert report["authoritative_status"] == {
        "p2": "blocked_external_authorization",
        "p3": "review_only_only",
        "p4": "synthetic_only",
        "p5": "not_ready",
    }
    assert report["real_validation_preflight"] == {
        "evidence_class": "preflight_only",
        "production_capability": False,
        "p3": {
            "ready": False,
            "blockers": [
                "trusted_team_signature",
                "endpoint_security_entitlement",
                "external_user_approval",
                "kernel_read_isolation_attestation",
                "os_enforced_review_sandbox",
                "exact_sha_v2_rerun_authorization",
            ],
        },
        "p4": {
            "ready": False,
            "blockers": [
                "trusted_team_signature",
                "endpoint_security_entitlement",
                "external_user_approval",
                "kernel_read_isolation_attestation",
                "os_enforced_review_sandbox",
                "exact_sha_v2_rerun_authorization",
                "authorized_module_a_run",
            ],
        },
    }


def test_local_acceptance_report_fails_when_any_check_fails(monkeypatch) -> None:
    monkeypatch.setattr(acceptance, "build_capability_report", _probe)
    monkeypatch.setattr(acceptance, "build_local_simulation_report", _simulation)
    monkeypatch.setattr(acceptance, "_focused_test_paths", lambda root: ("tests/test_task0258_fake.py",))
    monkeypatch.setattr(
        acceptance.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="failure", stderr=""),
    )

    report = acceptance.build_local_acceptance_report()

    assert report["local_acceptance_passed"] is False
    assert report["checks"][0]["status"] == "failed"
    assert report["production_capability"] is False


def test_skip_tests_cannot_claim_acceptance(monkeypatch) -> None:
    monkeypatch.setattr(acceptance, "build_capability_report", _probe)
    monkeypatch.setattr(acceptance, "build_local_simulation_report", _simulation)

    report = acceptance.build_local_acceptance_report(run_tests=False)

    assert report["tests_executed"] is False
    assert report["local_acceptance_passed"] is False
    assert report["command_set_sha256"] is None


def test_local_acceptance_rejects_promoted_simulation(monkeypatch) -> None:
    monkeypatch.setattr(acceptance, "build_capability_report", _probe)
    promoted = _simulation()
    promoted["simulation"]["production_capability"] = True
    monkeypatch.setattr(acceptance, "build_local_simulation_report", lambda: promoted)

    try:
        acceptance.build_local_acceptance_report(run_tests=False)
    except ValueError as exc:
        assert "non-authorizing boundary" in str(exc)
    else:
        raise AssertionError("promoted simulation must fail closed")


def test_real_validation_preflight_keeps_p3_p4_blocked_without_run_receipts() -> None:
    ready_probe = {
        "status": "requires_external_user_approval",
        "compile_ok": True,
        "signature_kind": "signed",
        "endpoint_security_entitlement_present": True,
        "external_user_approval_observed": True,
        "kernel_read_isolation_attestation_observed": True,
    }

    preflight = acceptance._real_validation_preflight(ready_probe)

    assert preflight["p3"] == {
        "ready": False,
        "blockers": ["os_enforced_review_sandbox", "exact_sha_v2_rerun_authorization"],
    }
    assert preflight["p4"] == {
        "ready": False,
        "blockers": [
            "os_enforced_review_sandbox",
            "exact_sha_v2_rerun_authorization",
            "authorized_module_a_run",
        ],
    }
    assert preflight["production_capability"] is False
