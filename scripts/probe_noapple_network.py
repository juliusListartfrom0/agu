"""Bounded synthetic network comparisons; never a formal runner authorization."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import secrets
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from app.config import Settings
from scripts.noapple_network_profiles import validate_network_profile
from scripts.probe_noapple_isolation import check_vm, emit_report, publish_report, ssh
from scripts.probe_noapple_runner import (
    ProbeError,
    build_create_command,
    cancellation_scope,
    check_cancellation,
    cleanup_owned,
    defer_cancellation,
    inspect_container,
    run_command,
    validate_target,
)

NETWORK_CASES = ("loopback_tcp4", "loopback_tcp6", "vm_tcp4", "vm_udp4")
FAILURES = (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError)


def private_ipv4(value: str) -> str:
    try:
        address = ipaddress.IPv4Address(value)
    except (ValueError, TypeError) as exc:
        raise ProbeError("one canonical RFC1918 VM address required") from exc
    if str(address) != value or not any(
        address in ipaddress.IPv4Network(block) for block in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    ):
        raise ProbeError("one canonical RFC1918 VM address required")
    return str(address)


def create_command(
    image: str, nonce: str, case: str, role: str, port: int, vm_address: str, *, server_id: str = ""
) -> list[str]:
    """Fixed payloads only; the controller authenticates vm_address/server_id before use."""
    if (
        case not in NETWORK_CASES
        or type(port) is not int
        or not 40000 <= port < 55000
        or not isinstance(image, str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", image)
    ):
        raise ProbeError("invalid fixed network diagnostic")
    private_ipv4(vm_address)
    peer = case.startswith("loopback_")
    positive_role, listener_role = ("positive_peer", "listener_peer") if peer else ("positive_vm", "listener_vm")
    if role not in ("worker", positive_role, listener_role):
        raise ProbeError("role does not belong to this case")
    if role == "positive_peer":
        if not isinstance(server_id, str) or not re.fullmatch(r"[0-9a-f]{64}", server_id):
            raise ProbeError("exact owned listener ID required")
    elif server_id != "":
        raise ProbeError("unexpected peer server")
    mode = "none" if role in ("worker", "listener_peer") else "host"
    if role == "positive_peer":
        mode = "container:" + server_id
    command = build_create_command(image, nonce, "baseline")
    command[command.index("--network=none")] = "--network=" + mode
    address = "127.0.0.1" if case == "loopback_tcp4" else "[::1]" if case == "loopback_tcp6" else vm_address
    if role == listener_role:
        command[command.index("--timeout=4")] = "--timeout=30"
        if case == "vm_udp4":
            payload = f"exec socat -d -d -T 2 UDP4-RECVFROM:{port},bind={address},fork EXEC:/bin/cat"
        else:
            family = "TCP6" if case == "loopback_tcp6" else "TCP4"
            extra = ",ipv6only=1" if family == "TCP6" else ""
            payload = (
                "printf 'HTTP/1.1 200 OK\\r\\nContent-Length: 32\\r\\nConnection: close\\r\\n\\r\\n%s' "
                f"{nonce} > /tmp/response && exec socat -d -d -U "
                f"{family}-LISTEN:{port},bind={address},reuseaddr,fork,max-children=2{extra} OPEN:/tmp/response,rdonly"
            )
    elif case == "vm_udp4":
        payload = f"printf %s {nonce} | socat -t 1 -T 1 - UDP4-DATAGRAM:{address}:{port}"
    else:
        payload = (
            "exec curl -sS --noproxy '*' --connect-timeout 1 --max-time 2 --proto '=http' --http1.1 "
            f"http://{address}:{port}/"
        )
    command[-1] = payload
    return command


def validate_result(case: str, positive: bool, nonce: str, code: int, output: str, state: dict[str, Any]) -> None:
    stopped = (
        state.get("Running") is False
        and type(state.get("Pid")) is int
        and state["Pid"] == 0
        and type(state.get("ExitCode")) is int
        and state["ExitCode"] == code
        and state.get("OOMKilled") is False
        and state.get("Error") == ""
    )
    if positive:
        matches = code == 0 and output == nonce
    elif case == "vm_udp4":
        matches = code == 1 and "Network unreachable" in output and "sendto" in output and nonce not in output
    else:
        matches = code == 7 and "curl: (7) Failed to connect to " in output and nonce not in output
    if case not in NETWORK_CASES or not stopped or not matches:
        raise ProbeError("network result did not establish the required comparison")


def inspect_object(executable: str, obj: dict[str, Any]) -> dict[str, Any]:
    data = inspect_container(executable, obj["cid"])
    obj.setdefault("inspections", []).append(data)
    validate_network_profile(data, obj["cid"], obj["nonce"], obj["image"], role=obj["role"], server_id=obj["server_id"])
    if data["Config"].get("Entrypoint") != ["/bin/sh"] or data["Config"].get("Cmd") != obj["command"][-2:]:
        raise ProbeError("actual command differs from fixed synthetic payload")
    return data


def live_listener(executable: str, obj: dict[str, Any]) -> None:
    state = inspect_object(executable, obj)["State"]
    started = state.get("StartedAt")
    if not (
        state.get("Running") is True
        and type(state.get("Pid")) is int
        and state["Pid"] > 0
        and state.get("OOMKilled") is False
        and state.get("Error") == ""
        and isinstance(started, str)
        and started
        and started == obj.setdefault("started_at", started)
    ):
        raise ProbeError("owned listener is not continuously live")


def read_logs(executable: str, obj: dict[str, Any]) -> str:
    logs = run_command([executable, "logs", obj["cid"]])
    obj["logs"] = logs.stdout
    if logs.returncode:
        raise ProbeError("container logs unavailable")
    return logs.stdout


def run_case(executable: str, curl_image: str, socat_image: str, case: str, vm_address: str) -> dict[str, Any]:
    record: dict[str, Any] = {"case": case, "status": "failed", "objects": [], "errors": []}

    def error(exc: Exception, phase: str) -> None:
        record["errors"].append({"phase": phase, "error": f"{type(exc).__name__}: {exc}"[:500]})

    port = 40000 + secrets.randbelow(15000)
    record.update(port=port, vm_address=vm_address)

    def create(role: str, image: str, server_id: str = "") -> dict[str, Any]:
        check_cancellation()
        nonce = uuid.uuid4().hex
        command = create_command(image, nonce, case, role, port, vm_address, server_id=server_id)
        obj: dict[str, Any] = dict(
            role=role,
            image=image,
            nonce=nonce,
            server_id=server_id,
            command=command,
            name=f"agu-resource-{nonce}-baseline",
            acknowledged=False,
            cleanup_verified=False,
        )
        record["objects"].append(obj)  # Remember ownership before remote creation.
        result = run_command([executable, *command])
        obj["creation"] = {"returncode": result.returncode, "output": result.stdout}
        cid = result.stdout.strip()
        if result.returncode or not re.fullmatch(r"[0-9a-f]{64}", cid):
            raise ProbeError("container creation acknowledgment missing")
        obj.update(cid=cid, acknowledged=True)
        inspect_object(executable, obj)
        return obj

    try:
        peer = case.startswith("loopback_")
        listener = create("listener_peer" if peer else "listener_vm", socat_image)
        started = run_command([executable, "start", listener["cid"]])
        listener["start"] = {"returncode": started.returncode, "output": started.stdout}
        if started.returncode:
            raise ProbeError("listener start failed")
        # A running process alone does not prove that bind succeeded.
        marker = "receiving on AF=2" if case == "vm_udp4" else "listening on"
        for attempt in range(10):
            live_listener(executable, listener)
            if marker in read_logs(executable, listener):
                break
            time.sleep(0.1)
        else:
            raise ProbeError("listener readiness not established")
        for stage, positive in (("positive_before", True), ("negative", False), ("positive_after", True)):
            check_cancellation()
            live_listener(executable, listener)
            role = ("positive_peer" if peer else "positive_vm") if positive else "worker"
            client = create(
                role,
                socat_image if case == "vm_udp4" else curl_image,
                listener["cid"] if role == "positive_peer" else "",
            )
            client["stage"] = stage
            start = time.monotonic()
            result = run_command([executable, "start", "--attach", client["cid"]])
            client.update(returncode=result.returncode, output=result.stdout, duration_seconds=time.monotonic() - start)
            after = inspect_object(executable, client)
            live_listener(executable, listener)
            expected = client["nonce"] if case == "vm_udp4" else listener["nonce"]
            validate_result(case, positive, expected, result.returncode, result.stdout, after["State"])
            client["status"] = "passed"
    except FAILURES as exc:
        error(exc, "execution")
    finally:
        with defer_cancellation():
            for obj in reversed(record["objects"]):
                if obj["acknowledged"]:
                    try:
                        inspect_object(executable, obj)
                        read_logs(executable, obj)
                    except FAILURES as exc:
                        error(exc, "final_evidence:" + obj["name"])
                try:
                    cleanup_owned(executable, obj["nonce"], "baseline")
                    # Absence after a lost create reply cannot certify no delayed creation.
                    obj["cleanup_verified"] = obj["acknowledged"]
                except FAILURES as exc:
                    error(exc, "cleanup:" + obj["name"])
        try:
            check_cancellation()
        except ProbeError as exc:
            error(exc, "cancellation")
    record["operator_reconciliation_required"] = any(not obj["cleanup_verified"] for obj in record["objects"])
    if not record["errors"] and len(record["objects"]) == 4 and not record["operator_reconciliation_required"]:
        record["status"] = "passed"
    return record


def vm_ipv4(inventory: Any) -> str:
    try:
        addresses = [
            entry["local"]
            for interface in inventory
            if "UP" in interface["flags"]
            for entry in interface["addr_info"]
            if entry["family"] == "inet" and entry["scope"] == "global"
        ]
        if len(addresses) != 1:
            raise ProbeError("exactly one up/global VM IPv4 address required")
        return private_ipv4(addresses[0])
    except (KeyError, TypeError) as exc:
        raise ProbeError("invalid VM address inventory") from exc


def probe(settings: Settings) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": "agu.noapple-network-probe.v1",
        "status": "failed",
        "evidence_class": "synthetic_network_diagnostic",
        "production_capability": False,
        "p2n_ready": False,
        "coverage": list(NETWORK_CASES),
        "cases": [],
        "errors": [],
        "probe_id": uuid.uuid4().hex,
        "operator_reconciliation_required": False,
    }
    try:
        check_cancellation()
        if not settings.eval_network_probe_enabled:
            raise ProbeError("network probe disabled; explicit opt-in required")
        executable, machine = settings.eval_probe_podman_executable, settings.eval_probe_machine_name
        curl_image, socat_image = settings.eval_network_curl_image_id, settings.eval_network_socat_image_id
        validate_target(executable, curl_image)
        validate_target(executable, socat_image)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", machine):
            raise ProbeError("explicit machine name required")
        report["source_sha256"] = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in (
                "probe_noapple_network.py",
                "noapple_network_profiles.py",
                "probe_noapple_runner.py",
                "probe_noapple_isolation.py",
            )
        }
        report.update(curl_image_id=curl_image, socat_image_id=socat_image)
        vm_evidence = check_vm(executable, machine)
        report["vm"] = vm_evidence
        version = run_command([executable, "version", "--format=json"])
        versions = json.loads(version.stdout)
        client, server = versions["Client"]["Version"], versions["Server"]["Version"]
        if (
            version.returncode
            or client != server
            or not isinstance(server, str)
            or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?", server)
        ):
            raise ProbeError("matching client/server engine versions required")
        report["engine_version"] = server
        inventory = json.loads(ssh(executable, machine, "ip -j -4 addr show scope global"))
        address = vm_ipv4(inventory)
        report.update(vm_address=address, address_inventory=inventory)
        for case in NETWORK_CASES:
            check_cancellation()
            result = run_case(executable, curl_image, socat_image, case, address)
            report["cases"].append(result)
            if result["status"] != "passed":
                raise ProbeError("network comparison failed: " + case)
        if (
            check_vm(executable, machine) != vm_evidence
            or vm_ipv4(json.loads(ssh(executable, machine, "ip -j -4 addr show scope global"))) != address
        ):
            raise ProbeError("VM evidence changed during network diagnostic")
        check_cancellation()
        report["status"] = "passed"
    except FAILURES as exc:
        report["errors"].append({"phase": "controller", "error": f"{type(exc).__name__}: {exc}"[:500]})
    report["operator_reconciliation_required"] = any(row["operator_reconciliation_required"] for row in report["cases"])
    return report


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    settings = Settings()
    report: dict[str, Any] = {"status": "failed", "production_capability": False, "p2n_ready": False, "errors": []}
    with cancellation_scope():
        try:
            if not settings.eval_probe_report_path:
                raise ProbeError("network diagnostic requires a new report path")
            path = Path(settings.eval_probe_report_path)
            if not path.is_absolute() or path.parent.resolve() != path.parent:
                raise ProbeError("absolute report path under trusted canonical parent required")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            try:
                identity = os.fstat(fd)
            finally:
                os.close(fd)
            report = probe(settings)
            with defer_cancellation():
                publish_report(path, identity, report)
        except (OSError, ProbeError) as exc:
            report["status"] = "failed"
            report["errors"].append({"phase": "report_destination", "error": f"{type(exc).__name__}: {exc}"[:1000]})
        delivered = emit_report(report)
    return 0 if report["status"] == "passed" and delivered else 1


if __name__ == "__main__":
    raise SystemExit(main())
