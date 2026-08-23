#!/usr/bin/env python3
"""Run the repository-local TASK-0258 acceptance matrix.

This command combines the capability probe, review-only synthetic simulation,
P3 graph replay, and P4 admission-guard test into one bounded local report. It
is deliberately non-authorizing: the report always carries
``production_capability=false`` and ``p5_ready=false`` and never creates a
production receipt, model result, or platform attestation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from scripts.task0258_endpoint_security_capability import build_capability_report
from scripts.task0258_local_simulation import build_local_simulation_report

SCHEMA_VERSION = "agu.task0258-local-acceptance-report.v1"
MAX_CAPTURE_BYTES = 12_000
PYTEST_TIMEOUT_SECONDS = 300
P3_K_EXPRESSION = (
    "static_input_loader_replays_complete_parent_graph_as_review_only or "
    "review_rerun_authorization_requires_per_use_static_replay or "
    "review_no_write_preflight or "
    "run_admission_loader_can_bind_to_replayed_static_input_contract or "
    "terminal_loader_can_bind_to_replayed_static_input_contract"
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _bounded_tail(value: str | None) -> str:
    text = value or ""
    if len(text) <= MAX_CAPTURE_BYTES:
        return text
    return "…" + text[-MAX_CAPTURE_BYTES:]


def _command_sha256(commands: Sequence[Sequence[str]]) -> str:
    canonical = json.dumps(
        [list(command) for command in commands],
        ensure_ascii=False,
        sort_keys=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _focused_test_paths(root: Path) -> tuple[str, ...]:
    paths = sorted(root.glob("tests/test_task0258*.py"))
    if not paths:
        raise FileNotFoundError("no TASK-0258 focused tests found")
    return tuple(str(path.relative_to(root)) for path in paths)


def _run_pytest_check(name: str, arguments: Sequence[str], *, root: Path) -> dict[str, Any]:
    command = [sys.executable, "-m", "pytest", "-q", *arguments]
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=PYTEST_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "name": name,
            "command": command,
            "status": "timeout",
            "returncode": None,
            "stdout_tail": _bounded_tail(exc.stdout if isinstance(exc.stdout, str) else ""),
            "stderr_tail": _bounded_tail(exc.stderr if isinstance(exc.stderr, str) else ""),
        }
    return {
        "name": name,
        "command": command,
        "status": "passed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "stdout_tail": _bounded_tail(completed.stdout),
        "stderr_tail": _bounded_tail(completed.stderr),
    }


def _probe_boundary(probe: dict[str, Any]) -> dict[str, Any]:
    """Copy only diagnostic probe fields into the non-authorizing report."""

    return {
        "status": probe.get("status"),
        "compile_ok": bool(probe.get("compile_ok", False)),
        "signature_kind": probe.get("signature_kind"),
        "endpoint_security_entitlement_present": bool(
            probe.get("endpoint_security_entitlement_present", False)
        ),
        "external_user_approval_observed": bool(probe.get("external_user_approval_observed", False)),
        "kernel_read_isolation_attestation_observed": bool(
            probe.get("kernel_read_isolation_attestation_observed", False)
        ),
        "evidence_class": "diagnostic_only",
        "production_capability": False,
        "p5_ready": False,
    }


def _simulation_boundary(simulation: dict[str, Any]) -> dict[str, Any]:
    raw = simulation.get("simulation") or {}
    endpoint = raw.get("endpoint_security_diagnostic") or {}
    platform = simulation.get("platform_boundary") or {}
    if (
        raw.get("evidence_class") != "review_only_synthetic"
        or raw.get("production_capability") is not False
        or platform.get("production_capability") is not False
        or platform.get("p5_ready") is not False
        or endpoint.get("evidence_class") != "diagnostic_only"
        or endpoint.get("production_capability") is not False
    ):
        raise ValueError("local simulation crossed its non-authorizing boundary")
    return {
        "evidence_class": raw.get("evidence_class"),
        "event_count": endpoint.get("event_count"),
        "finalization_verified": bool(endpoint.get("finalization_verified", False)),
        "production_capability": False,
        "p5_ready": False,
    }


def _real_validation_preflight(probe: dict[str, Any]) -> dict[str, Any]:
    """Describe P3/P4 blockers without issuing either production authority."""

    platform_blockers: list[str] = []
    if not probe.get("compile_ok", False):
        platform_blockers.append("endpoint_security_build")
    if probe.get("signature_kind") != "signed":
        platform_blockers.append("trusted_team_signature")
    if not probe.get("endpoint_security_entitlement_present", False):
        platform_blockers.append("endpoint_security_entitlement")
    if not probe.get("external_user_approval_observed", False):
        platform_blockers.append("external_user_approval")
    if not probe.get("kernel_read_isolation_attestation_observed", False):
        platform_blockers.append("kernel_read_isolation_attestation")

    p3_blockers = [
        *platform_blockers,
        "os_enforced_review_sandbox",
        "exact_sha_v2_rerun_authorization",
    ]
    p4_blockers = [*p3_blockers, "authorized_module_a_run"]
    return {
        "evidence_class": "preflight_only",
        "production_capability": False,
        "p3": {"ready": not p3_blockers, "blockers": p3_blockers},
        "p4": {"ready": not p4_blockers, "blockers": p4_blockers},
    }


def build_local_acceptance_report(*, run_tests: bool = True) -> dict[str, Any]:
    """Build a bounded local acceptance report without issuing authority."""

    root = _repo_root()
    probe = build_capability_report()
    simulation = build_local_simulation_report()
    commands: list[list[str]] = []
    checks: list[dict[str, Any]] = []
    if run_tests:
        focused = list(_focused_test_paths(root))
        commands.append([sys.executable, "-m", "pytest", "-q", *focused])
        checks.append(_run_pytest_check("task0258_focused", focused, root=root))
        p3 = [
            "tests/test_task0258_v2_capabilities.py",
            "-k",
            P3_K_EXPRESSION,
        ]
        commands.append([sys.executable, "-m", "pytest", "-q", *p3])
        checks.append(_run_pytest_check("p3_review_only", p3, root=root))
        p4 = ["tests/test_task0258_v2_pipeline_cli.py::test_run_v2_pipeline_end_to_end"]
        commands.append([sys.executable, "-m", "pytest", "-q", *p4])
        checks.append(_run_pytest_check("p4_admission_guard", p4, root=root))

    tests_passed = bool(checks) and all(check["status"] == "passed" for check in checks)
    simulation_summary = _simulation_boundary(simulation)
    report = {
        "schema_version": SCHEMA_VERSION,
        "evidence_class": "local_acceptance_only",
        "local_acceptance_passed": tests_passed and simulation_summary["finalization_verified"],
        "tests_executed": bool(checks),
        "checks": checks,
        "command_set_sha256": _command_sha256(commands) if commands else None,
        "capability_probe": _probe_boundary(probe),
        "simulation": simulation_summary,
        "authoritative_status": {
            "p2": "blocked_external_authorization",
            "p3": "review_only_only",
            "p4": "synthetic_only",
            "p5": "not_ready",
        },
        "real_validation_preflight": _real_validation_preflight(probe),
        "production_capability": False,
        "p5_ready": False,
        "authorization_issued": False,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit the complete bounded JSON report")
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="run only the diagnostic probe and simulation; this cannot pass local acceptance",
    )
    args = parser.parse_args()
    report = build_local_acceptance_report(run_tests=not args.skip_tests)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    else:
        print(
            "local_acceptance="
            f"{'passed' if report['local_acceptance_passed'] else 'not_passed'} "
            f"p2={report['authoritative_status']['p2']} "
            f"p3={report['authoritative_status']['p3']} "
            f"p4={report['authoritative_status']['p4']} p5=not_ready"
        )
    return 0 if report["local_acceptance_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
