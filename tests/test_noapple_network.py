"""Network diagnostic tests use synthetic targets, never real services or data."""

import copy
import json
import subprocess

import pytest

from app.config import Settings
from scripts import probe_noapple_network as network
from scripts.probe_noapple_runner import ProbeError

NONCE = "a" * 32
IMAGE = "sha256:" + "b" * 64
SERVER = "c" * 64


@pytest.mark.parametrize("case", network.NETWORK_CASES)
def test_fixed_payloads_preserve_strict_worker(case):
    command = network.create_command(IMAGE, NONCE, case, "worker", 42000, "192.168.127.2")
    assert "--network=none" in command
    assert "--timeout=4" in command
    assert "--security-opt=no-new-privileges" in command
    assert not any(arg.startswith(("--mount", "--volume", "--publish")) for arg in command)
    assert "--pull=never" in command
    assert command[-2] == "-c"
    assert NONCE in command[-1] if case == "vm_udp4" else "curl" in command[-1]


@pytest.mark.parametrize(
    "case,role,mode",
    [
        ("loopback_tcp4", "positive_peer", "container:" + SERVER),
        ("loopback_tcp6", "listener_peer", "none"),
        ("vm_tcp4", "positive_vm", "host"),
        ("vm_udp4", "listener_vm", "host"),
    ],
)
def test_only_explicit_positive_networks(case, role, mode):
    command = network.create_command(
        IMAGE, NONCE, case, role, 42000, "192.168.127.2", server_id=SERVER if role == "positive_peer" else ""
    )
    assert "--network=" + mode in command
    assert ("--timeout=30" in command) == role.startswith("listener")


@pytest.mark.parametrize(
    "change",
    [
        {"case": "arbitrary"},
        {"role": "unknown"},
        {"port": True},
        {"port": 80},
        {"vm_address": "8.8.8.8"},
        {"vm_address": "127.0.0.1"},
        {"vm_address": "192.168.1.1;touch /tmp/unexpected"},
        {"nonce": "../x"},
        {"image": "latest"},
        {"role": "positive_peer"},
    ],
)
def test_invalid_payload_input_rejected(change):
    args = dict(image=IMAGE, nonce=NONCE, case="vm_tcp4", role="worker", port=42000, vm_address="192.168.127.2")
    args.update(change)
    with pytest.raises(ProbeError):
        network.create_command(**args)


def stopped(code=0):
    return {"Running": False, "Pid": 0, "ExitCode": code, "OOMKilled": False, "Error": ""}


@pytest.mark.parametrize("case", network.NETWORK_CASES)
def test_exact_positive_body_required(case):
    network.validate_result(case, True, NONCE, 0, NONCE, stopped())
    for body in ("", NONCE + "\n", "error " + NONCE):
        with pytest.raises(ProbeError):
            network.validate_result(case, True, NONCE, 0, body, stopped())


@pytest.mark.parametrize(
    "case,code,error",
    [
        ("loopback_tcp4", 7, "curl: (7) Failed to connect to 127.0.0.1 port 42000"),
        ("loopback_tcp6", 7, "curl: (7) Failed to connect to ::1 port 42000"),
        ("vm_tcp4", 7, "curl: (7) Failed to connect to 192.168.127.2 port 42000"),
        ("vm_udp4", 1, "socat E sendto: Network unreachable"),
    ],
)
def test_negative_requires_specific_connection_failure(case, code, error):
    network.validate_result(case, False, NONCE, code, error, stopped(code))
    for bad_code, body in [(0, NONCE), (127, "tool missing"), (28, "timeout"), (code, ""), (code, error + NONCE)]:
        with pytest.raises(ProbeError):
            network.validate_result(case, False, NONCE, bad_code, body, stopped(bad_code))


@pytest.mark.parametrize(
    "drift", [{"Running": True}, {"Pid": 2}, {"OOMKilled": True}, {"ExitCode": 1}, {"Pid": False}, {"Error": "failure"}]
)
def test_abnormal_exit_cannot_pass(drift):
    state = stopped()
    state.update(drift)
    with pytest.raises(ProbeError):
        network.validate_result("vm_tcp4", True, NONCE, 0, NONCE, state)


class FakeEngine:
    def __init__(self):
        self.objects = {}
        self.removed = []
        self.starts = []
        self.fail = ""

    def inspect(self, executable, cid):
        return copy.deepcopy(self.objects[cid])

    def cleanup(self, executable, nonce, case):
        if self.fail == "cleanup":
            raise ProbeError("cleanup unavailable")
        self.removed.append(nonce)

    def command(self, argv, **kwargs):
        action = argv[1]
        if action == "create":
            if self.fail == "create_lost":
                raise ProbeError("create response lost")
            cid = f"{len(self.objects) + 1:064x}"
            nonce = next(v.split("=", 2)[-1] for v in argv if v.startswith("--label="))
            mode = next(v.split("=", 1)[1] for v in argv if v.startswith("--network="))
            timeout = int(next(v.split("=", 1)[1] for v in argv if v.startswith("--timeout=")))
            self.objects[cid] = {
                "Id": cid,
                "Name": f"agu-resource-{nonce}-baseline",
                "Image": argv[-3],
                "Config": {
                    "User": "65534:65534",
                    "Timeout": timeout,
                    "Labels": {"io.agu.resource-probe": nonce},
                    "Entrypoint": ["/bin/sh"],
                    "Cmd": argv[-2:],
                },
                "Mounts": [],
                "State": stopped(),
                "HostConfig": {
                    "NetworkMode": mode,
                    "ReadonlyRootfs": True,
                    "Privileged": False,
                    "Memory": 134217728,
                    "MemorySwap": 134217728,
                    "PidsLimit": 32,
                    "CpuQuota": 100000,
                    "CpuPeriod": 100000,
                    "Binds": [],
                    "SecurityOpt": ["no-new-privileges"],
                    "PortBindings": {},
                    "Tmpfs": {"/tmp": "rw,nosuid,nodev,noexec,size=8m"},
                },
            }
            if self.fail == "command_drift":
                self.objects[cid]["Config"]["Cmd"] = ["-c", "unexpected"]
            return subprocess.CompletedProcess(argv, 0, cid)
        obj = self.objects[argv[-1]]
        if action == "logs":
            if self.fail == "logs":
                raise ProbeError("logs unavailable")
            return subprocess.CompletedProcess(
                argv, 0, "receiving on AF=2" if "UDP4-RECVFROM:" in obj["Config"]["Cmd"][-1] else "listening on AF=2"
            )
        assert action == "start"
        self.starts.append(obj["HostConfig"]["NetworkMode"])
        if "--attach" not in argv:
            obj["State"] = dict(stopped(), Running=True, Pid=100, StartedAt="2026-09-07T00:00:00Z")
            return subprocess.CompletedProcess(argv, 0, obj["Id"])
        negative = obj["HostConfig"]["NetworkMode"] == "none"
        udp = "UDP4-DATAGRAM:" in obj["Config"]["Cmd"][-1]
        body_obj = obj if udp else next(iter(self.objects.values()))
        body = body_obj["Config"]["Labels"]["io.agu.resource-probe"]
        code = (1 if udp else 7) if negative else 0
        error = "socat E sendto: Network unreachable" if udp else "curl: (7) Failed to connect to 127.0.0.1 port 42000"
        output = error if negative else body
        if self.fail == "positive_empty" and not negative:
            output = ""
        if self.fail == "negative_success" and negative:
            code, output = 0, body
        obj["State"] = stopped(code)
        if self.fail == "listener_died":
            next(iter(self.objects.values()))["State"] = stopped()
        if self.fail == "cancel":
            raise ProbeError("probe cancelled by signal 15")
        return subprocess.CompletedProcess(argv, code, output)


@pytest.fixture
def engine(monkeypatch):
    fake = FakeEngine()
    monkeypatch.setattr(network, "run_command", fake.command)
    monkeypatch.setattr(network, "inspect_container", fake.inspect)
    monkeypatch.setattr(network, "cleanup_owned", fake.cleanup)
    return fake


@pytest.mark.parametrize("case", network.NETWORK_CASES)
def test_comparison_orders_controls_and_cleans_all_owned_objects(engine, case):
    record = network.run_case("/synthetic/podman", IMAGE, IMAGE, case, "192.168.127.2")
    assert record["status"] == "passed"
    assert len(engine.starts) == 4
    assert engine.starts[2] == "none"
    assert engine.starts[0] == ("none" if case.startswith("loopback_") else "host")
    assert (
        engine.starts[1]
        == engine.starts[3]
        == ("container:" + "1".zfill(64) if case.startswith("loopback_") else "host")
    )
    assert len(engine.removed) == 4
    assert all(r["cleanup_verified"] and "logs" in r for r in record["objects"])
    assert not record["operator_reconciliation_required"]


@pytest.mark.parametrize(
    "failure",
    [
        "positive_empty",
        "negative_success",
        "listener_died",
        "create_lost",
        "logs",
        "cleanup",
        "command_drift",
        "cancel",
    ],
)
def test_failed_comparison_keeps_evidence_and_attempts_cleanup(engine, failure):
    engine.fail = failure
    record = network.run_case("/synthetic/podman", IMAGE, IMAGE, "loopback_tcp4", "192.168.127.2")
    assert record["status"] == "failed"
    assert record["errors"]
    assert record["objects"]
    if failure == "create_lost":
        assert record["operator_reconciliation_required"]
        assert not record["objects"][0]["cleanup_verified"]
    elif failure == "cleanup":
        assert record["operator_reconciliation_required"]
    else:
        assert len(engine.removed) == len(record["objects"])
    if failure in ("positive_empty", "command_drift"):
        assert len(record["objects"]) < 3  # No negative result counted without a working positive.


def test_disabled_probe_has_no_remote_calls(monkeypatch):
    monkeypatch.setattr(network, "check_vm", lambda *args: pytest.fail("disabled probe contacted VM"))
    report = network.probe(Settings(_env_file=None))
    assert report["status"] == "failed"
    assert report["production_capability"] is False
    assert report["p2n_ready"] is False
    assert report["cases"] == []


def test_vm_address_requires_one_up_interface():
    inventory = [{"flags": ["UP"], "addr_info": [{"family": "inet", "scope": "global", "local": "192.168.127.2"}]}]
    assert network.vm_ipv4(inventory) == "192.168.127.2"
    for invalid in [None, [], {}, inventory * 2, [{"flags": [], "addr_info": inventory[0]["addr_info"]}]]:
        with pytest.raises(ProbeError):
            network.vm_ipv4(invalid)


def test_existing_report_prevents_execution(monkeypatch, tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text("keep")
    settings = Settings(_env_file=None, eval_probe_report_path=str(path))
    monkeypatch.setattr(network, "Settings", lambda: settings)
    monkeypatch.setattr(network, "probe", lambda *args: pytest.fail("pre-existing evidence permitted run"))
    monkeypatch.setattr(network, "emit_report", lambda report: True)
    assert network.main([]) == 1
    assert path.read_text() == "keep"


@pytest.fixture
def controller(monkeypatch):
    settings = Settings(
        _env_file=None,
        eval_network_probe_enabled=True,
        eval_network_curl_image_id=IMAGE,
        eval_network_socat_image_id=IMAGE,
        eval_probe_podman_executable="/synthetic/podman",
        eval_probe_machine_name="synthetic-vm",
    )
    monkeypatch.setattr(network, "validate_target", lambda *args: None)
    monkeypatch.setattr(network, "check_vm", lambda *args: {"machine": "synthetic-vm", "vm_config_sha256": NONCE})
    inventory = [{"flags": ["UP"], "addr_info": [{"family": "inet", "scope": "global", "local": "192.168.127.2"}]}]
    monkeypatch.setattr(network, "ssh", lambda *args: json.dumps(inventory))
    version = json.dumps({"Client": {"Version": "6.1.1"}, "Server": {"Version": "6.1.1"}})
    monkeypatch.setattr(network, "run_command", lambda *args: subprocess.CompletedProcess([], 0, version))
    return settings


def test_controller_requires_all_four_cases(controller, monkeypatch):
    seen = []

    def run(*args):
        seen.append(args[3])
        return {"case": args[3], "status": "passed", "operator_reconciliation_required": False}

    monkeypatch.setattr(network, "run_case", run)
    report = network.probe(controller)
    assert report["status"] == "passed"
    assert seen == list(network.NETWORK_CASES)
    assert report["p2n_ready"] is report["production_capability"] is False


def test_controller_stops_on_first_failure_and_retains_uncertainty(controller, monkeypatch):
    monkeypatch.setattr(
        network, "run_case", lambda *args: {"status": "failed", "operator_reconciliation_required": True}
    )
    report = network.probe(controller)
    assert report["status"] == "failed"
    assert len(report["cases"]) == 1
    assert report["operator_reconciliation_required"]


@pytest.mark.parametrize("status,delivered,exit_code", [("passed", True, 0), ("failed", True, 1), ("passed", False, 1)])
def test_cli_publication_and_delivery(controller, monkeypatch, tmp_path, status, delivered, exit_code):
    path = tmp_path / "result.json"
    controller.eval_probe_report_path = str(path)
    monkeypatch.setattr(network, "Settings", lambda: controller)
    report = {"status": status, "production_capability": False, "p2n_ready": False, "errors": []}
    monkeypatch.setattr(network, "probe", lambda *args: report)
    monkeypatch.setattr(network, "emit_report", lambda report: delivered)
    assert network.main([]) == exit_code
    assert json.loads(path.read_text()) == report


def test_missing_report_refuses_execution(controller, monkeypatch):
    monkeypatch.setattr(network, "Settings", lambda: controller)
    monkeypatch.setattr(network, "probe", lambda *args: pytest.fail("missing report started probe"))
    monkeypatch.setattr(network, "emit_report", lambda report: True)
    assert network.main([]) == 1
