"""Bounded synthetic OCI resource probes; never a production authorization."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import selectors
import signal
import subprocess
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any, Iterator

from app.config import Settings

MAX_OUTPUT = 65536
RECOVERY_TIMEOUT = 2.0
CASES = {
    "baseline": "test $(id -u) = 65534 && test $(cat /sys/fs/cgroup/memory.max) = 134217728 && "
    "test $(cat /sys/fs/cgroup/pids.max) = 32 && test $(ls /sys/class/net) = lo && "
    "grep -Eq '^CapEff:[[:space:]]+0000000000000000$' /proc/self/status && "
    "grep -Eq '^NoNewPrivs:[[:space:]]+1$' /proc/self/status && "
    "grep -Eq '^Seccomp:[[:space:]]+2$' /proc/self/status && echo BASELINE_PASS",
    "memory": 'exec awk \'BEGIN { for(i=0;i<200000;i++) a[i]=sprintf("%02048d",i); print "MEMORY_UNEXPECTED" }\'',
    "pids": "i=0; while [ $i -lt 80 ]; do sleep 30 & i=$((i+1)); done; wait",
    "disk": "dd if=/dev/zero of=/tmp/fill bs=1048576 count=12 >/dev/null 2>&1; rc=$?; "
    "n=$(wc -c </tmp/fill); test $rc -ne 0 && test $n -eq 8388608 && echo DISK_LIMIT_PASS",
    "timeout": "echo TIMEOUT_ARMED; sleep 30 & wait",
}


class ProbeError(ValueError):
    """A missing prerequisite or unverifiable result must fail closed."""


@dataclass
class Cancellation:
    number: int | None = None
    delivered: bool = False
    deferred: int = 0


_cancellation: ContextVar[Cancellation | None] = ContextVar("probe_cancellation", default=None)


def check_cancellation() -> None:
    """Raise only at an explicit safe point, never asynchronously between ownership guards."""
    state = _cancellation.get()
    if state is not None and state.number is not None and not state.delivered and not state.deferred:
        state.delivered = True
        raise ProbeError(f"probe cancelled by signal {state.number}")


@contextmanager
def defer_cancellation() -> Iterator[None]:
    state = _cancellation.get()
    if state is not None:
        state.deferred += 1
    try:
        yield
    finally:
        if state is not None:
            state.deferred -= 1


@contextmanager
def cancellation_scope() -> Iterator[None]:
    """CLI-only cooperative cancellation; signals record intent without throwing."""
    signals = (signal.SIGTERM, signal.SIGINT)
    previous = {number: signal.getsignal(number) for number in signals}
    state = Cancellation()
    token = _cancellation.set(state)

    def cancel(number: int, frame: FrameType | None) -> None:
        if state.number is None:
            state.number = number

    try:
        for number in signals:
            signal.signal(number, cancel)
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        _cancellation.reset(token)


def validate_target(executable: str, image: str) -> None:
    if not Path(executable).is_absolute() or not Path(executable).is_file() or not os.access(executable, os.X_OK):
        raise ProbeError("explicit absolute executable required")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ProbeError("immutable local image ID required; tags and pulls are forbidden")


def build_create_command(image: str, nonce: str, case: str) -> list[str]:
    if case not in CASES or not re.fullmatch(r"[0-9a-f]{32}", nonce):
        raise ProbeError("invalid synthetic case or ownership nonce")
    return [
        "create",
        f"--name=agu-resource-{nonce}-{case}",
        f"--label=io.agu.resource-probe={nonce}",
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
        "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=8m",
        "--shm-size=1m",
        "--unsetenv-all",
        "--http-proxy=false",
        "--image-volume=ignore",
        "--entrypoint=/bin/sh",
        "--no-healthcheck",
        image,
        "-c",
        CASES[case],
    ]


def run_command(command: list[str], *, timeout: float = 20) -> subprocess.CompletedProcess[str]:
    """Drain a bounded pipe without buffering unlimited output or inheriting FDs."""
    check_cancellation()
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        close_fds=True,
        start_new_session=True,
    )
    assert process.stdout is not None
    output = bytearray()
    deadline = time.monotonic() + timeout
    try:
        check_cancellation()
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while selector.get_map():
                check_cancellation()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ProbeError("command timeout")
                for key, _ in selector.select(min(remaining, 0.1)):
                    chunk = os.read(key.fd, min(4096, MAX_OUTPUT + 1 - len(output)))
                    if not chunk:
                        selector.unregister(key.fd)
                    output.extend(chunk)
                    if len(output) > MAX_OUTPUT:
                        raise ProbeError("command output limit exceeded")
        code = process.wait(timeout=max(0.01, deadline - time.monotonic()))
    except BaseException as original:
        # This process group was created by this call, never inferred from external metadata.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=RECOVERY_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            raise ProbeError(f"command termination unconfirmed for PID {process.pid}") from exc
        if isinstance(original, subprocess.TimeoutExpired):
            raise ProbeError("command timeout") from original
        raise
    finally:
        process.stdout.close()
    check_cancellation()
    return subprocess.CompletedProcess(command, code, output.decode("utf-8", errors="replace"))


def validate_inspection(data: dict[str, Any], cid: str, nonce: str, case: str, image: str) -> None:
    """Check actual container settings in the trusted controller, before start."""
    try:
        expected = {
            "NetworkMode": "none",
            "ReadonlyRootfs": True,
            "Privileged": False,
            "Memory": 134217728,
            "MemorySwap": 134217728,
            "PidsLimit": 32,
            "CpuQuota": 100000,
            "CpuPeriod": 100000,
        }
        host = data["HostConfig"]
        safe = (
            data["Id"] == cid
            and data["Name"] == f"agu-resource-{nonce}-{case}"
            and data["Image"].removeprefix("sha256:") == image.removeprefix("sha256:")
            and data["Config"]["User"] == "65534:65534"
            and data["Config"]["Timeout"] == 4
            and data["Config"]["Labels"]["io.agu.resource-probe"] == nonce
            and data["Mounts"] == []
            and host["Binds"] in (None, [])
            and not host.get("CapAdd")
            and host["SecurityOpt"] == ["no-new-privileges"]
            and set(host["Tmpfs"]) == {"/tmp"}
            and {"rw", "nosuid", "nodev", "noexec", "size=8m"}.issubset(host["Tmpfs"]["/tmp"].split(","))
            and set(host["Tmpfs"]["/tmp"].split(",")).issubset(
                {"rw", "nosuid", "nodev", "noexec", "size=8m", "rprivate", "tmpcopyup"}
            )
            and all(host[key] == value and type(host[key]) is type(value) for key, value in expected.items())
        )
    except (KeyError, TypeError, AttributeError):
        safe = False
    if not safe:
        raise ProbeError("container identity, image, ownership or runtime controls mismatch")


def validate_outcome(case: str, state: dict[str, Any], code: int, output: str, duration: float) -> None:
    # conmon's timeout branch leaves exit_status=-1; the CLI exposes its low byte (255).
    conmon_timeout = case == "timeout" and state.get("ExitCode") == -1 and code == 255
    stopped = (
        state.get("Running") is False
        and type(state.get("Pid")) is int
        and type(state.get("ExitCode")) is int
        and state["Pid"] == 0
        and (state.get("ExitCode") == code or conmon_timeout)
        and not state.get("Error")
        and type(state.get("OOMKilled")) is bool
    )
    outcome = False
    if case == "baseline":
        outcome = code == 0 and output.strip() == "BASELINE_PASS" and state.get("OOMKilled") is False
    elif case == "memory":
        outcome = code == 137 and state.get("OOMKilled") is True
    elif case == "pids":
        outcome = code not in (0, 125, 126, 127) and "can't fork" in output and state.get("OOMKilled") is False
    elif case == "disk":
        outcome = code == 0 and output.strip() == "DISK_LIMIT_PASS" and state.get("OOMKilled") is False
    elif case == "timeout":
        outcome = (
            (code == 137 or conmon_timeout)
            and output.strip() == "TIMEOUT_ARMED"
            and 3.5 <= duration < 15
            and state.get("OOMKilled") is False
        )
    if not stopped or not outcome:
        raise ProbeError(f"{case} did not demonstrate its expected resource boundary")


def inspect_container(executable: str, target: str) -> dict[str, Any]:
    result = run_command([executable, "container", "inspect", target])
    if result.returncode:
        raise ProbeError("container inspection unavailable")
    try:
        data = json.loads(result.stdout)
        if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
            raise ValueError
        return data[0]
    except ValueError as exc:
        raise ProbeError("invalid container inspection") from exc


def cleanup_owned(executable: str, nonce: str, case: str) -> None:
    """Never remove by an unverified name, wildcard or externally supplied PID."""
    if not re.fullmatch(r"[0-9a-f]{32}", nonce) or case not in CASES:
        raise ProbeError("invalid cleanup ownership")
    name = f"agu-resource-{nonce}-{case}"
    exists = run_command([executable, "container", "exists", name])
    if exists.returncode == 1:
        return
    if exists.returncode != 0:
        raise ProbeError("cleanup engine unavailable")
    data = inspect_container(executable, name)
    cid = data.get("Id", "")
    config = data.get("Config")
    labels = config.get("Labels") if isinstance(config, dict) else None
    if (
        not isinstance(cid, str)
        or not re.fullmatch(r"[0-9a-f]{64}", cid)
        or data.get("Name") != name
        or not isinstance(labels, dict)
        or labels.get("io.agu.resource-probe") != nonce
    ):
        raise ProbeError("cleanup ownership mismatch; retained for operator inspection")
    removed = run_command([executable, "rm", "--force", cid])
    gone = run_command([executable, "container", "exists", cid])
    if removed.returncode != 0 or gone.returncode != 1:
        raise ProbeError("container removal could not be verified")


def probe(settings: Settings) -> dict[str, Any]:
    executable, image = settings.eval_probe_podman_executable, settings.eval_probe_image_id
    report: dict[str, Any] = {
        "schema_version": "agu.noapple-resource-probe.v1",
        "evidence_class": "synthetic_resource_diagnostic",
        "status": "failed",
        "production_capability": False,
        "p2n_ready": False,
        "coverage": "container_resource_limits_only",
        "cases": [],
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "image_id": image,
        "errors": [],
    }

    def record_error(exc: Exception, phase: str, case: str | None = None) -> None:
        message = f"{type(exc).__name__}: {exc}"[:500]
        report["errors"].append({"phase": phase, "case": case, "error": message})
        report.setdefault("error", message)

    failures = (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError)
    try:
        check_cancellation()
        validate_target(executable, image)
        info = run_command([executable, "info", "--format=json"])
        if info.returncode:
            raise ProbeError("runner unavailable; no subprocess fallback")
        host = json.loads(info.stdout)["host"]
        if (
            host["os"] != "linux"
            or host["cgroupVersion"] != "v2"
            or host["security"]["rootless"] is not True
            or host["security"]["seccompEnabled"] is not True
        ):
            raise ProbeError("rootless Linux cgroup v2 and seccomp required")
        version = run_command([executable, "version", "--format=json"])
        if version.returncode:
            raise ProbeError("engine version unavailable")
        versions = json.loads(version.stdout)
        for side in ("Client", "Server"):
            value = versions[side]["Version"]
            if not isinstance(value, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?", value):
                raise ProbeError("invalid engine version evidence")
        if versions["Client"]["Version"] != versions["Server"]["Version"]:
            raise ProbeError("client/server engine version mismatch")
        report["engine_version"] = versions["Server"]["Version"]
        nonce = uuid.uuid4().hex
        report["probe_id"] = nonce
        for case in CASES:
            check_cancellation()
            record: dict[str, Any] = {
                "case": case,
                "status": "failed",
                "cleanup_verified": False,
                "container_name": f"agu-resource-{nonce}-{case}",
                "operator_reconciliation_required": True,
            }
            report["cases"].append(record)
            creation_acknowledged = False
            try:
                created = run_command([executable, *build_create_command(image, nonce, case)])
                cid = created.stdout.strip()
                if created.returncode or not re.fullmatch(r"[0-9a-f]{64}", cid):
                    raise ProbeError("container creation failed")
                creation_acknowledged = True
                before = inspect_container(executable, cid)
                validate_inspection(before, cid, nonce, case, image)
                started = time.monotonic()
                result = run_command([executable, "start", "--attach", cid])
                duration = time.monotonic() - started
                after = inspect_container(executable, cid)
                validate_inspection(after, cid, nonce, case, image)
                record.update(
                    duration_seconds=round(duration, 3),
                    returncode=result.returncode,
                    state={k: after["State"].get(k) for k in ("Running", "Pid", "ExitCode", "OOMKilled", "Error")},
                    output=result.stdout[:2000],
                )
                validate_outcome(case, after["State"], result.returncode, result.stdout, duration)
                record["status"] = "passed"
            except failures as exc:
                record_error(exc, "execution", case)
            finally:
                # The signal handler only records intent, including before this guard is entered.
                with defer_cancellation():
                    try:
                        cleanup_owned(executable, nonce, case)
                        # An absent name is only a snapshot while a lost create request may still commit.
                        record["cleanup_verified"] = creation_acknowledged
                        record["operator_reconciliation_required"] = not creation_acknowledged
                    except failures as exc:
                        record_error(exc, "cleanup", case)
                try:
                    check_cancellation()
                except ProbeError as exc:
                    record_error(exc, "cancellation", case)
            if report["errors"]:
                return report
        check_cancellation()
        report["status"] = "passed"
    except failures as exc:
        record_error(exc, "preflight_or_controller")
    return report


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    settings = Settings()
    with cancellation_scope():
        report = probe(settings)
    raw = json.dumps(report, sort_keys=True, indent=2) + "\n"
    if settings.eval_probe_report_path:
        # Exclusive creation prevents replacing prior diagnostic evidence.
        fd = os.open(settings.eval_probe_report_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            output.write(raw)
    print(raw, end="")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
