"""Synthetic path checks do not grant production or full-isolation admission."""

import copy
import json
import subprocess
import sys

import pytest

from app.config import Settings
from scripts.probe_noapple_isolation import guest_root, validate_bind, validate_machine
from scripts.probe_noapple_runner import ProbeError

NONCE = "a" * 32
IMAGE = "sha256:" + "c" * 64
CID = "b" * 64


@pytest.fixture
def machine():
    return {"Name": "synthetic", "State": "running", "Rootful": False, "Resources": {"USBs": []}}


def test_running_unshared_machine_is_accepted(machine):
    validate_machine(machine, {"Mounts": []}, "synthetic")


@pytest.mark.parametrize(
    "field,value", [("Name", "different"), ("State", "stopped"), ("Rootful", True), ("Rootful", 0), ("Resources", None)]
)
def test_wrong_machine_or_runtime_fails_closed(machine, field, value):
    machine[field] = value
    with pytest.raises(ProbeError):
        validate_machine(machine, {"Mounts": []}, "synthetic")


@pytest.mark.parametrize("mounts", [None, {}, ["/Users"], [{"Source": "/host"}]])
def test_any_shared_or_missing_mount_configuration_is_rejected(machine, mounts):
    with pytest.raises(ProbeError):
        validate_machine(machine, {"Mounts": mounts}, "synthetic")


def test_usb_passthrough_is_rejected(machine):
    machine["Resources"]["USBs"] = [{"Bus": "1"}]
    with pytest.raises(ProbeError):
        validate_machine(machine, {"Mounts": []}, "synthetic")


@pytest.mark.parametrize("nonce", ["", "../", "a" * 31, "A" * 32, "a" * 32 + "/.."])
def test_guest_path_requires_controller_nonce(nonce):
    with pytest.raises(ProbeError):
        guest_root(nonce)


@pytest.fixture
def bound():
    return {
        "Id": CID,
        "Name": f"agu-resource-{NONCE}-baseline",
        "Image": "c" * 64,
        "Config": {"User": "65534:65534", "Timeout": 4, "Labels": {"io.agu.resource-probe": NONCE}},
        "Mounts": [
            {
                "Type": "bind",
                "Source": guest_root(NONCE) + "/input",
                "Destination": "/input",
                "RW": False,
                "Propagation": "rprivate",
                "Options": ["nosuid", "nodev", "noexec", "rbind"],
                "Mode": "Z",
            }
        ],
        "HostConfig": {
            "NetworkMode": "none",
            "ReadonlyRootfs": True,
            "Privileged": False,
            "Memory": 134217728,
            "MemorySwap": 134217728,
            "PidsLimit": 32,
            "CpuQuota": 100000,
            "CpuPeriod": 100000,
            "Binds": [guest_root(NONCE) + "/input:/input:ro,nosuid,nodev,noexec,Z,rprivate,rbind"],
            "SecurityOpt": ["no-new-privileges"],
            "Tmpfs": {"/tmp": "rw,nosuid,nodev,noexec,size=8m"},
        },
    }


def test_single_exact_readonly_input_is_accepted_without_mutating_evidence(bound):
    before = copy.deepcopy(bound)
    validate_bind(bound, CID, NONCE, IMAGE)
    assert bound == before


def test_consumed_relabel_option_only_accepted_after_start(bound):
    bound["Mounts"][0]["Mode"] = ""
    bound["HostConfig"]["Binds"][0] = bound["HostConfig"]["Binds"][0].replace(",Z,", ",")
    with pytest.raises(ProbeError):
        validate_bind(bound, CID, NONCE, IMAGE)
    validate_bind(bound, CID, NONCE, IMAGE, after_start=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("RW", True),
        ("RW", 0),
        ("Source", "/host"),
        ("Destination", "/"),
        ("Type", "volume"),
        ("Propagation", "shared"),
        ("Options", ["exec"]),
    ],
)
def test_weak_or_wrong_input_mount_is_rejected(bound, field, value):
    bound["Mounts"][0][field] = value
    with pytest.raises(ProbeError):
        validate_bind(bound, CID, NONCE, IMAGE)


def test_additional_mounts_are_rejected(bound):
    bound["Mounts"].append(copy.deepcopy(bound["Mounts"][0]))
    with pytest.raises(ProbeError):
        validate_bind(bound, CID, NONCE, IMAGE)


def test_other_runtime_controls_remain_enforced(bound):
    bound["HostConfig"]["NetworkMode"] = "host"
    with pytest.raises(ProbeError):
        validate_bind(bound, CID, NONCE, IMAGE)


def test_bind_metadata_cannot_hide_an_additional_volume(bound):
    bound["HostConfig"]["Binds"] = ["/host:/host:rw"]
    with pytest.raises(ProbeError):
        validate_bind(bound, CID, NONCE, IMAGE)


@pytest.mark.parametrize("suffix", [",rw", ",shared", ",z", ",exec", ",ro"])
def test_conflicting_or_duplicated_bind_options_are_rejected(bound, suffix):
    bound["HostConfig"]["Binds"][0] += suffix
    with pytest.raises(ProbeError):
        validate_bind(bound, CID, NONCE, IMAGE)


def test_missing_actual_bind_or_private_selinux_label_is_rejected(bound):
    for field, value in [("Binds", None), ("Binds", [])]:
        altered = copy.deepcopy(bound)
        altered["HostConfig"][field] = value
        with pytest.raises(ProbeError):
            validate_bind(altered, CID, NONCE, IMAGE)
    bound["Mounts"][0]["Mode"] = "z"
    with pytest.raises(ProbeError):
        validate_bind(bound, CID, NONCE, IMAGE)


def test_unconfigured_probe_cannot_start_commands(monkeypatch):
    import scripts.probe_noapple_isolation as module

    def unexpected(*args, **kwargs):
        pytest.fail("unconfigured diagnostic must not call an engine")

    monkeypatch.setattr(module, "run_command", unexpected)
    result = module.probe(Settings(_env_file=None, eval_probe_podman_executable=""))
    assert result["status"] == "failed"
    assert result["p2n_ready"] is False and result["production_capability"] is False


@pytest.mark.parametrize(
    "event",
    [
        "prepare",
        "create",
        "cleanup",
        "success",
        "partial_output",
        "bad_exit",
        "vm_drift",
        "cancel_start",
        "cancel_cleanup",
    ],
)
def test_uncertain_creation_preserves_guest_inputs_and_reports_reconciliation(monkeypatch, tmp_path, bound, event):
    import os
    import signal

    import scripts.probe_noapple_isolation as module

    settings = Settings(
        _env_file=None,
        eval_probe_podman_executable=sys.executable,
        eval_probe_image_id=IMAGE,
        eval_probe_machine_name="synthetic",
        eval_probe_scratch_root=str(tmp_path),
    )
    calls = []
    monkeypatch.setattr(module.uuid, "uuid4", lambda: type("Nonce", (), {"hex": NONCE})())
    snapshots = []

    def check_vm(*args):
        snapshots.append(1)
        return {"vm_config_sha256": "changed" if event == "vm_drift" and len(snapshots) > 1 else "stable"}

    monkeypatch.setattr(module, "check_vm", check_vm)
    monkeypatch.setattr(module, "verify_host", lambda *args: None)
    monkeypatch.setattr(module, "verify_guest", lambda *args: None)
    monkeypatch.setattr(
        module,
        "inspect_container",
        lambda *args: {**bound, "State": {"Running": False, "Pid": 0, "ExitCode": 0, "OOMKilled": False, "Error": ""}},
    )

    def prepare(*args):
        calls.append("prepare")
        if event == "prepare":
            raise ProbeError("unacknowledged guest setup")

    def cleanup_container(*args):
        calls.append("container_cleanup")
        if event == "cleanup":
            raise ProbeError("container removal unconfirmed")
        if event == "cancel_cleanup":
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGINT)

    def execute(args, **kwargs):
        if args[1] == "create":
            if event == "create":
                raise ProbeError("unacknowledged create")
            return subprocess.CompletedProcess(args, 0, CID)
        assert args[1] == "start"
        if event == "cancel_start":
            os.kill(os.getpid(), signal.SIGTERM)
            module.check_cancellation()
        output = "BASELINE_PASS\n" if event == "partial_output" else "BASELINE_PASS\nISOLATION_PASS\n"
        return subprocess.CompletedProcess(args, 125 if event == "bad_exit" else 0, output)

    monkeypatch.setattr(module, "prepare_guest", prepare)
    monkeypatch.setattr(module, "cleanup_owned", cleanup_container)
    monkeypatch.setattr(module, "cleanup_guest", lambda *args: calls.append("guest_cleanup"))
    monkeypatch.setattr(module, "run_command", execute)
    with module.cancellation_scope():
        report = module.probe(settings)
    assert report["production_capability"] is False and report["p2n_ready"] is False
    assert report["status"] == ("passed" if event == "success" else "failed")
    retained = event in {"prepare", "create", "cleanup"}
    assert ("guest_cleanup" in calls) is not retained
    assert report["operator_reconciliation_required"] is retained
    if event.startswith("cancel"):
        assert "cancelled by signal" in str(report["errors"])
    assert not list(tmp_path.iterdir()), "host synthetic files must be cleaned"


def test_actual_host_fd_is_closed_and_guest_denial_has_a_host_positive_control(monkeypatch, tmp_path):
    import scripts.probe_noapple_isolation as module

    canary = tmp_path / "canary"
    canary.write_text("synthetic")
    monkeypatch.setattr(module, "ssh", lambda *args: "HOST_CANARY_DENIED")
    module.verify_host(sys.executable, "synthetic", canary)


def test_guest_denial_cannot_pass_without_a_positive_host_file(monkeypatch, tmp_path):
    import scripts.probe_noapple_isolation as module

    monkeypatch.setattr(module, "ssh", lambda *args: "HOST_CANARY_DENIED")
    with pytest.raises((ProbeError, OSError)):
        module.verify_host(sys.executable, "synthetic", tmp_path / "missing")


@pytest.mark.parametrize("output", ["", "PREPARED extra", "unrelated"])
def test_guest_setup_requires_exact_positive_marker(monkeypatch, output):
    import scripts.probe_noapple_isolation as module

    monkeypatch.setattr(module, "ssh", lambda *args: output)
    with pytest.raises(ProbeError):
        module.prepare_guest("synthetic", "synthetic", NONCE)


def test_guest_hashes_cannot_be_faked_by_worker_marker(monkeypatch):
    import scripts.probe_noapple_isolation as module

    monkeypatch.setattr(module, "ssh", lambda *args: "ISOLATION_PASS")
    with pytest.raises(ProbeError):
        module.verify_guest("synthetic", "synthetic", NONCE)


def test_cleanup_requires_verified_marker_before_any_destructive_command(monkeypatch):
    import scripts.probe_noapple_isolation as module

    scripts = []
    monkeypatch.setattr(module, "ssh", lambda *args: scripts.append(args[-1]) or "WRONG")
    with pytest.raises(ProbeError):
        module.cleanup_guest("synthetic", "synthetic", NONCE)
    assert len(scripts) == 1
    script = scripts[0]
    assert "rm -r" not in script
    assert script.index('"$d/owner"') < script.index("rm --")
    assert "stat -c" in script and "id -u" in script


@pytest.mark.parametrize(
    "inventory",
    [
        None,
        {},
        {"filesystems": []},
        {"filesystems": ["MALFORMED"]},
        {"filesystems": [{"target": "/", "fstype": "virtiofs trailing-data"}]},
        {"filesystems": [{"target": "/", "fstype": "9p\tinvalid"}]},
        {"filesystems": [{"target": "/", "fstype": "virtiofs"}]},
        {"filesystems": [{"target": "/", "fstype": "nfs"}]},
        {"filesystems": [{"target": "/proc", "fstype": "proc"}]},
    ],
)
def test_malformed_or_shared_inventory_is_rejected(inventory):
    import scripts.probe_noapple_isolation as module

    with pytest.raises(ProbeError):
        module.validate_inventory(inventory)


def test_valid_structured_guest_inventory():
    import scripts.probe_noapple_isolation as module

    module.validate_inventory(
        {"filesystems": [{"target": "/", "fstype": "composefs"}, {"target": "/proc", "fstype": "proc"}]}
    )


def test_host_cleanup_retains_unexpected_files(tmp_path):
    import scripts.probe_noapple_isolation as module

    report = {}
    with pytest.raises(OSError):
        with module.host_fixture(tmp_path, NONCE, report) as canary:
            unexpected = canary.parent / "unexpected"
            unexpected.write_text("do not delete")
    assert unexpected.read_text() == "do not delete"
    assert not canary.exists()
    assert report["host_cleanup_verified"] is False


def test_invalid_report_destination_prevents_vm_work(monkeypatch, tmp_path, capsys):
    import scripts.probe_noapple_isolation as module

    report_path = tmp_path / "existing"
    report_path.write_text("preserve")
    monkeypatch.setattr(sys, "argv", ["probe"])
    monkeypatch.setattr(module, "Settings", lambda: Settings(_env_file=None, eval_probe_report_path=str(report_path)))
    monkeypatch.setattr(module, "probe", lambda *args: pytest.fail("must reserve output before VM operations"))
    assert module.main() == 1
    assert "failed" in capsys.readouterr().out
    assert report_path.read_text() == "preserve"


def test_report_write_failure_still_prints_reconciliation_metadata(monkeypatch, tmp_path, capsys):
    import scripts.probe_noapple_isolation as module

    path = tmp_path / "new-report"
    monkeypatch.setattr(sys, "argv", ["probe"])
    monkeypatch.setattr(module, "Settings", lambda: Settings(_env_file=None, eval_probe_report_path=str(path)))
    monkeypatch.setattr(
        module,
        "probe",
        lambda *args: {"status": "failed", "probe_id": NONCE, "operator_reconciliation_required": True, "errors": []},
    )
    original = module.os.fdopen

    class FailingWriter:
        def __init__(self, fd):
            self.stream = original(fd, "w")

        def __enter__(self):
            return self

        def write(self, raw):
            raise OSError("synthetic full disk")

        def __exit__(self, *args):
            self.stream.close()

    monkeypatch.setattr(module.os, "fdopen", lambda fd, *args, **kwargs: FailingWriter(fd))
    assert module.main() == 1
    output = capsys.readouterr().out
    assert NONCE in output and "synthetic full disk" in output


@pytest.mark.parametrize("problem", ["close", "signal"])
def test_final_report_not_published_until_writer_closes(monkeypatch, tmp_path, capsys, problem):
    import signal

    import scripts.probe_noapple_isolation as module

    path = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["probe"])
    monkeypatch.setattr(module, "Settings", lambda: Settings(_env_file=None, eval_probe_report_path=str(path)))
    monkeypatch.setattr(
        module,
        "probe",
        lambda *args: {
            "status": "passed",
            "probe_id": NONCE,
            "production_capability": False,
            "p2n_ready": False,
            "errors": [],
        },
    )
    original = module.os.fdopen

    class Writer:
        def __init__(self, fd):
            self.stream = original(fd, "w")

        def __enter__(self):
            return self

        def fileno(self):
            return self.stream.fileno()

        def flush(self):
            self.stream.flush()

        def write(self, raw):
            if problem == "signal":
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            self.stream.write(raw)

        def __exit__(self, *args):
            self.stream.close()
            if problem == "close":
                raise OSError("synthetic close failed")

    monkeypatch.setattr(module.os, "fdopen", lambda fd, *args, **kwargs: Writer(fd))
    status = module.main()
    output = capsys.readouterr().out
    assert NONCE in output
    if problem == "close":
        assert status == 1
        assert path.read_text() == "", "a close failure cannot publish passed"
    else:
        assert status == 0
        assert NONCE in path.read_text()


@pytest.mark.parametrize("probe_status", ["passed", "failed"])
@pytest.mark.parametrize("failure_at", ["write", "flush"])
def test_stdout_failure_uses_stderr_without_losing_metadata(monkeypatch, capsys, failure_at, probe_status):
    import io

    import scripts.probe_noapple_isolation as module

    monkeypatch.setattr(sys, "argv", ["probe"])
    monkeypatch.setattr(module, "Settings", lambda: Settings(_env_file=None, eval_probe_report_path=""))
    report = {
        "status": probe_status,
        "probe_id": NONCE,
        "operator_reconciliation_required": probe_status == "failed",
        "errors": [],
    }
    monkeypatch.setattr(module, "probe", lambda *args: report)

    class BrokenOutput(io.StringIO):
        def write(self, raw):
            if failure_at == "write":
                raise BrokenPipeError("synthetic stdout closed")
            return super().write(raw)

        def flush(self):
            if failure_at == "flush":
                raise BrokenPipeError("synthetic stdout flush failed")
            return super().flush()

    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "stdout", BrokenOutput())
        assert module.main() == 1
    assert capsys.readouterr().err.endswith(json.dumps(report, sort_keys=True, indent=2) + "\n")


@pytest.mark.parametrize("probe_status", ["passed", "failed"])
@pytest.mark.parametrize("state", ["absent", "closed"])
def test_absent_or_closed_stdout_preserves_reconciliation_on_stderr(monkeypatch, capsys, state, probe_status):
    import io

    import scripts.probe_noapple_isolation as module

    monkeypatch.setattr(sys, "argv", ["probe"])
    monkeypatch.setattr(module, "Settings", lambda: Settings(_env_file=None, eval_probe_report_path=""))
    report = {
        "status": probe_status,
        "probe_id": NONCE,
        "guest_root": guest_root(NONCE),
        "container_name": f"agu-resource-{NONCE}-baseline",
        "operator_reconciliation_required": probe_status == "failed",
        "errors": [],
    }
    monkeypatch.setattr(module, "probe", lambda *args: report)
    closed = io.StringIO()
    closed.close()
    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "stdout", None if state == "absent" else closed)
        assert module.main() == 1
    output = capsys.readouterr().err
    assert output.endswith(json.dumps(report, sort_keys=True, indent=2) + "\n")


@pytest.mark.parametrize("stdout_state", ["absent", "closed"])
@pytest.mark.parametrize("stderr_state", ["absent", "closed", "write", "flush"])
def test_dual_stream_failure_returns_failure(monkeypatch, stdout_state, stderr_state):
    import io

    import scripts.probe_noapple_isolation as module

    report = {"status": "passed", "probe_id": NONCE, "errors": []}
    monkeypatch.setattr(sys, "argv", ["probe"])
    monkeypatch.setattr(module, "Settings", lambda: Settings(_env_file=None, eval_probe_report_path=""))
    monkeypatch.setattr(module, "probe", lambda *args: report)

    class BrokenStderr(io.StringIO):
        def write(self, raw):
            if stderr_state == "write":
                raise BrokenPipeError("synthetic stderr write failed")
            return super().write(raw)

        def flush(self):
            if stderr_state == "flush":
                raise OSError("synthetic stderr flush failed")
            return super().flush()

    closed = io.StringIO()
    closed.close()
    stderr = None if stderr_state == "absent" else closed if stderr_state == "closed" else BrokenStderr()
    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "stdout", None if stdout_state == "absent" else closed)
        scoped.setattr(sys, "stderr", stderr)
        assert module.emit_report(report) is False
        assert module.main() == 1
