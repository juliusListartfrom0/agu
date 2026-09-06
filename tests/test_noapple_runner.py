"""Synthetic resource probes cannot issue evidence admission or run authority."""

import sys

import pytest

from app.config import Settings
from scripts.probe_noapple_runner import (
    CASES,
    ProbeError,
    build_create_command,
    cleanup_owned,
    probe,
    run_command,
    validate_inspection,
    validate_outcome,
    validate_target,
)


def test_probe_is_disabled_by_default(monkeypatch):
    for key in ("PODMAN_EXECUTABLE", "IMAGE_ID", "REPORT_PATH"):
        monkeypatch.delenv("BASKETBALL_EVAL_PROBE_" + key, raising=False)
    settings = Settings(_env_file=None)
    report = probe(settings)
    assert report["status"] == "failed"
    assert report["production_capability"] is False
    assert report["p2n_ready"] is False
    assert report["cases"] == []


def test_cleanup_refuses_another_owners_container(monkeypatch):
    import json
    import subprocess

    import scripts.probe_noapple_runner as module

    calls = []

    def execute(args, **kwargs):
        calls.append(args)
        if args[1:3] == ["container", "exists"]:
            return subprocess.CompletedProcess(args, 0, "")
        return subprocess.CompletedProcess(
            args,
            0,
            json.dumps(
                [
                    {
                        "Id": "b" * 64,
                        "Name": "agu-resource-" + "a" * 32 + "-baseline",
                        "Config": {"Labels": {"io.agu.resource-probe": "different-owner"}},
                    }
                ]
            ),
        )

    monkeypatch.setattr(module, "run_command", execute)
    with pytest.raises(ProbeError, match="ownership"):
        cleanup_owned("/synthetic/podman", "a" * 32, "baseline")
    assert not any("rm" in command for command in calls)


@pytest.fixture
def inspection():
    return {
        "Id": "b" * 64,
        "Name": "agu-resource-" + "a" * 32 + "-baseline",
        "Image": "c" * 64,
        "Config": {"User": "65534:65534", "Timeout": 4, "Labels": {"io.agu.resource-probe": "a" * 32}},
        "Mounts": [],
        "HostConfig": {
            "NetworkMode": "none",
            "ReadonlyRootfs": True,
            "Privileged": False,
            "Memory": 134217728,
            "MemorySwap": 134217728,
            "PidsLimit": 32,
            "CpuQuota": 100000,
            "CpuPeriod": 100000,
            "Binds": [],
            "SecurityOpt": ["no-new-privileges"],
            "Tmpfs": {"/tmp": "rw,nosuid,nodev,noexec,size=8m,rprivate,tmpcopyup"},
        },
        "State": {"Running": False, "Pid": 0, "ExitCode": 0, "OOMKilled": False, "Error": ""},
    }


def test_expected_runtime_inspection_is_accepted(inspection):
    validate_inspection(inspection, "b" * 64, "a" * 32, "baseline", "sha256:" + "c" * 64)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("NetworkMode", "host"),
        ("ReadonlyRootfs", False),
        ("Privileged", True),
        ("Memory", 0),
        ("MemorySwap", -1),
        ("PidsLimit", 0),
        ("CpuQuota", -1),
        ("CpuPeriod", 200000),
        ("Binds", ["/host:/host"]),
        ("SecurityOpt", []),
        ("Tmpfs", {"/tmp": "rw,size=80m"}),
    ],
)
def test_weakened_runtime_controls_are_rejected(inspection, key, value):
    inspection["HostConfig"][key] = value
    with pytest.raises(ProbeError):
        validate_inspection(inspection, "b" * 64, "a" * 32, "baseline", "sha256:" + "c" * 64)


@pytest.mark.parametrize("field", ["Id", "Name", "Image", "Config", "Mounts", "HostConfig"])
def test_incomplete_runtime_inspection_is_rejected(inspection, field):
    del inspection[field]
    with pytest.raises(ProbeError):
        validate_inspection(inspection, "b" * 64, "a" * 32, "baseline", "sha256:" + "c" * 64)


def test_worker_output_cannot_fake_an_oom(inspection):
    inspection["State"]["ExitCode"] = 137
    with pytest.raises(ProbeError):
        validate_outcome("memory", inspection["State"], 137, "OOM_KILLED", 1)
    inspection["State"]["OOMKilled"] = True
    validate_outcome("memory", inspection["State"], 137, "", 1)


def test_conmon_timeout_minus_one_maps_to_cli_255(inspection):
    inspection["State"]["ExitCode"] = -1
    validate_outcome("timeout", inspection["State"], 255, "TIMEOUT_ARMED", 4.5)
    with pytest.raises(ProbeError):
        validate_outcome("memory", inspection["State"], 255, "", 4.5)
    with pytest.raises(ProbeError):
        validate_outcome("timeout", inspection["State"], 255, "TIMEOUT_ARMED", 0.2)


@pytest.mark.parametrize("code", [0, 125, 126, 127])
def test_timeout_probe_cannot_pass_for_setup_or_payload_failure(inspection, code):
    inspection["State"]["ExitCode"] = code
    with pytest.raises(ProbeError):
        validate_outcome("timeout", inspection["State"], code, "TIMEOUT_ARMED", 4)


def test_running_or_residual_pid_never_passes(inspection):
    inspection["State"]["Pid"] = 987
    with pytest.raises(ProbeError):
        validate_outcome("baseline", inspection["State"], 0, "BASELINE_PASS", 1)


@pytest.mark.parametrize("image", ["", "alpine:latest", "sha256:abc", "-v=/host", "sha256:" + "A" * 64])
def test_mutable_or_invalid_image_is_rejected(image):
    with pytest.raises(ProbeError):
        validate_target(sys.executable, image)


def test_target_requires_explicit_absolute_executable():
    with pytest.raises(ProbeError):
        validate_target("podman", "sha256:" + "a" * 64)


@pytest.mark.parametrize("case", CASES)
def test_all_synthetic_cases_use_bounded_offline_nonprivileged_containers(case):
    args = build_create_command("sha256:" + "a" * 64, "a" * 32, case)
    assert args[0] == "create"
    for flag in (
        "--pull=never",
        "--network=none",
        "--read-only",
        "--read-only-tmpfs=false",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=128m",
        "--memory-swap=128m",
        "--pids-limit=32",
        "--cpus=1",
        "--timeout=4",
        "--unsetenv-all",
        "--http-proxy=false",
        "--image-volume=ignore",
    ):
        assert flag in args
    assert not any(arg.startswith(("--volume", "--mount", "--privileged", "--preserve-fd")) for arg in args)


def test_unknown_case_does_not_create_an_arbitrary_command():
    with pytest.raises(ProbeError):
        build_create_command("sha256:" + "a" * 64, "a" * 32, "arbitrary")


def test_conflicting_tmpfs_size_is_rejected(inspection):
    inspection["HostConfig"]["Tmpfs"]["/tmp"] += ",size=80m"
    with pytest.raises(ProbeError):
        validate_inspection(inspection, "b" * 64, "a" * 32, "baseline", "sha256:" + "c" * 64)


def test_missing_timeout_configuration_is_rejected(inspection):
    del inspection["Config"]["Timeout"]
    with pytest.raises(ProbeError):
        validate_inspection(inspection, "b" * 64, "a" * 32, "baseline", "sha256:" + "c" * 64)


def test_boolean_exit_code_is_not_an_integer_result(inspection):
    inspection["State"]["ExitCode"] = False
    with pytest.raises(ProbeError):
        validate_outcome("baseline", inspection["State"], 0, "BASELINE_PASS", 1)


def test_backend_failure_never_falls_back_or_creates_containers(monkeypatch):
    import subprocess

    import scripts.probe_noapple_runner as module

    calls = []

    def unavailable(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 125, "synthetic unavailable")

    monkeypatch.setattr(module, "run_command", unavailable)
    result = probe(
        Settings(_env_file=None, eval_probe_podman_executable=sys.executable, eval_probe_image_id="sha256:" + "a" * 64)
    )
    assert result["status"] == "failed"
    assert result["production_capability"] is False
    assert result["cases"] == []
    assert len(calls) == 1


@pytest.mark.parametrize("nonce", ["", "../", "a" * 31, "A" * 32])
def test_cleanup_rejects_invalid_ownership_before_io(monkeypatch, nonce):
    import scripts.probe_noapple_runner as module

    def unexpected(*args, **kwargs):
        pytest.fail("invalid ownership must not touch the engine")

    monkeypatch.setattr(module, "run_command", unexpected)
    with pytest.raises(ProbeError):
        cleanup_owned(sys.executable, nonce, "baseline")


def test_command_capture_has_a_hard_output_bound():
    with pytest.raises(ProbeError, match="output limit"):
        run_command([sys.executable, "-c", "print('x'*100000)"])


def test_command_timeout_is_a_failure():
    with pytest.raises(ProbeError, match="timeout"):
        run_command([sys.executable, "-c", "import time; time.sleep(2)"], timeout=0.05)


def test_command_failure_is_not_suppressed():
    result = run_command([sys.executable, "-c", "print('synthetic'); raise SystemExit(7)"])
    assert result.returncode == 7
    assert result.stdout.strip() == "synthetic"
