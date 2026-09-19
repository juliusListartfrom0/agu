"""Synthetic resource probes cannot issue evidence admission or run authority."""

import json
import subprocess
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


@pytest.fixture
def uncertain_backend(monkeypatch):
    import scripts.probe_noapple_runner as module

    state = {"version": "6.1.1", "commands": []}

    def execute(args, **kwargs):
        state["commands"].append(args[1:])
        if args[1] == "info":
            data = {
                "host": {"os": "linux", "cgroupVersion": "v2", "security": {"rootless": True, "seccompEnabled": True}}
            }
        elif args[1] == "version":
            data = {side: {"Version": state["version"]} for side in ("Client", "Server")}
        elif args[1] == "create":
            # The remote operation may still commit after the local client has gone.
            raise ProbeError("command timeout")
        elif args[1:3] == ["container", "exists"]:
            return subprocess.CompletedProcess(args, 1, "")
        else:
            pytest.fail(f"unexpected command: {args}")
        return subprocess.CompletedProcess(args, 0, json.dumps(data))

    monkeypatch.setattr(module, "run_command", execute)
    return state


def test_uncertain_creation_never_certifies_cleanup_from_a_single_absence(uncertain_backend):
    result = probe(
        Settings(_env_file=None, eval_probe_podman_executable=sys.executable, eval_probe_image_id="sha256:" + "a" * 64)
    )
    assert result["status"] == "failed"
    case = result["cases"][0]
    assert case["cleanup_verified"] is False
    assert case["operator_reconciliation_required"] is True
    assert case["container_name"].endswith(result["probe_id"] + "-baseline")


@pytest.mark.parametrize("version", [None, "", True, 6, [], {}, "not-a-version", "6.1.1\n"])
def test_malformed_equal_versions_fail_before_container_creation(uncertain_backend, version):
    uncertain_backend["version"] = version
    result = probe(
        Settings(_env_file=None, eval_probe_podman_executable=sys.executable, eval_probe_image_id="sha256:" + "a" * 64)
    )
    assert result["status"] == "failed"
    assert result["cases"] == []
    assert not any(command[0] == "create" for command in uncertain_backend["commands"])


@pytest.mark.parametrize("first_signal", ["start", "cleanup", "cleanup_entry"])
def test_sigterm_unwinds_probe_and_repeated_signals_do_not_interrupt_cleanup(inspection, first_signal):
    code = r"""
import contextlib, inspect, json, os, signal, subprocess, sys, types
import scripts.probe_noapple_runner as m
from app.config import Settings
data = json.loads(sys.argv[1])
first_signal = sys.argv[2]
removed = False
m.uuid.uuid4 = lambda: types.SimpleNamespace(hex="a"*32)
old_term, old_int = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
lines, start_line = inspect.getsourcelines(m.probe)
target = start_line + next(i for i, line in enumerate(lines)
                          if "previous_mask = signal.pthread_sigmask" in line or "with defer_cancellation():" in line)
def trace(frame, event, arg):
    if event == "line" and frame.f_code is m.probe.__code__ and frame.f_lineno == target:
        sys.settrace(None)
        os.kill(os.getpid(), signal.SIGTERM)
    return trace
def execute(args, **kwargs):
    global removed
    if args[1] == "info":
        out = json.dumps({"host":{"os":"linux","cgroupVersion":"v2","security":{"rootless":True,"seccompEnabled":True}}})
    elif args[1] == "version":
        out = json.dumps({side:{"Version":"6.1.1"} for side in ("Client","Server")})
    elif args[1] == "create":
        out = "b"*64
    elif args[1:3] == ["container", "inspect"]:
        out = json.dumps([data])
    elif args[1] == "start":
        if first_signal == "start":
            os.kill(os.getpid(), signal.SIGTERM)
            if hasattr(m, "check_cancellation"):
                m.check_cancellation()
            raise AssertionError("termination was ignored before cleanup")
        out = "BASELINE_PASS"
    elif args[1:3] == ["container", "exists"]:
        if not removed:
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGINT)
        return subprocess.CompletedProcess(args, int(removed), "")
    elif args[1] == "rm":
        removed = True
        out = "b"*64
    else:
        raise AssertionError(args)
    return subprocess.CompletedProcess(args, 0, out)
m.run_command = execute
with getattr(m, "cancellation_scope", contextlib.nullcontext)():
    if first_signal == "cleanup_entry":
        sys.settrace(trace)
    result = m.probe(Settings(_env_file=None, eval_probe_podman_executable=sys.executable,
                             eval_probe_image_id="sha256:"+"c"*64))
sys.settrace(None)
assert removed
assert result["status"] == "failed"
assert result["cases"][0]["cleanup_verified"] is True
assert signal.getsignal(signal.SIGTERM) == old_term
assert signal.getsignal(signal.SIGINT) == old_int
print("CONTROLLED_CANCELLATION_PASS")
"""
    result = subprocess.run(
        [sys.executable, "-c", code, json.dumps(inspection), first_signal], capture_output=True, text=True, timeout=5
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "CONTROLLED_CANCELLATION_PASS"


def test_recovery_reaps_are_bounded_without_an_implicit_context_wait(monkeypatch):
    import scripts.probe_noapple_runner as module

    class UnreapableProcess:
        def __init__(self):
            read_fd, write_fd = module.os.pipe()
            module.os.close(write_fd)
            self.stdout = module.os.fdopen(read_fd, "rb")
            self.pid = 123456789
            self.wait_timeouts = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.wait()

        def wait(self, timeout=None):
            self.wait_timeouts.append(timeout)
            if timeout is not None:
                raise subprocess.TimeoutExpired("synthetic", timeout)
            return -9

    process = UnreapableProcess()
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(module.os, "killpg", lambda *args: None)
    with pytest.raises(ProbeError, match="command termination unconfirmed for PID 123456789"):
        run_command(["synthetic"], timeout=0.01)
    assert process.wait_timeouts
    assert all(value is not None and 0 < value <= 2 for value in process.wait_timeouts)
    assert process.stdout.closed


@pytest.mark.parametrize("cleanup_failure", ["engine", "cancel", "malformed"])
def test_primary_uncertainty_survives_cleanup_failures(monkeypatch, uncertain_backend, cleanup_failure):
    import os
    import signal

    import scripts.probe_noapple_runner as module

    original = module.run_command

    def execute(args, **kwargs):
        if args[1] == "create":
            raise ProbeError("command termination unconfirmed for PID 123456789")
        if args[1:3] == ["container", "exists"]:
            if cleanup_failure == "cancel":
                os.kill(os.getpid(), signal.SIGTERM)
                return subprocess.CompletedProcess(args, 1, "")
            return subprocess.CompletedProcess(args, 125 if cleanup_failure == "engine" else 0, "")
        if args[1:3] == ["container", "inspect"]:
            return subprocess.CompletedProcess(
                args, 0, json.dumps([{"Id": "b" * 64, "Name": args[-1], "Config": None}])
            )
        return original(args, **kwargs)

    monkeypatch.setattr(module, "run_command", execute)
    with module.cancellation_scope():
        result = probe(
            Settings(
                _env_file=None, eval_probe_podman_executable=sys.executable, eval_probe_image_id="sha256:" + "a" * 64
            )
        )
    assert result["status"] == "failed"
    assert "termination unconfirmed for PID 123456789" in json.dumps(result)
    assert result["cases"][0]["operator_reconciliation_required"] is True
    assert result["cases"][0]["cleanup_verified"] is False
    expected = {"engine": "cleanup engine unavailable", "cancel": "cancelled by signal", "malformed": "ownership"}
    assert expected[cleanup_failure] in json.dumps(result)


def test_signal_in_spawn_handoff_reaps_child():
    code = r"""
import inspect, os, signal, subprocess, sys
import scripts.probe_noapple_runner as m
children = []
original = subprocess.Popen
def spawn(*args, **kwargs):
    p = original(*args, **kwargs)
    children.append(p)
    return p
m.subprocess.Popen = spawn
lines, start = inspect.getsourcelines(m.run_command)
target = start + next(i for i, line in enumerate(lines) if "assert process.stdout is not None" in line)
def trace(frame, event, arg):
    if event == "line" and frame.f_code is m.run_command.__code__ and frame.f_lineno == target:
        sys.settrace(None)
        os.kill(os.getpid(), signal.SIGINT)
    return trace
try:
    with m.cancellation_scope():
        sys.settrace(trace)
        try:
            m.run_command([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.2)
        except m.ProbeError:
            pass
        else:
            raise AssertionError("signal must fail the command")
        finally:
            sys.settrace(None)
    assert len(children) == 1
    assert children[0].poll() is not None, "spawn handoff leaked child"
    assert children[0].stdout.closed
finally:
    sys.settrace(None)
    for p in children:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=2)
        p.stdout.close()
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
