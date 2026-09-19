"""Synthetic VM and readonly-input diagnostics, never a formal run authorization."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app.config import Settings
from scripts.probe_noapple_runner import (
    CASES,
    ProbeError,
    build_create_command,
    cancellation_scope,
    check_cancellation,
    cleanup_owned,
    defer_cancellation,
    inspect_container,
    run_command,
    validate_inspection,
    validate_outcome,
    validate_target,
)


def guest_root(nonce: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", nonce):
        raise ProbeError("invalid controller ownership nonce")
    return f"/var/tmp/agu-isolation-{nonce}"


def validate_machine(data: dict[str, Any], config: dict[str, Any], name: str) -> None:
    try:
        safe = (
            data["Name"] == name
            and data["State"] == "running"
            and data["Rootful"] is False
            and data["Resources"]["USBs"] == []
            and config["Mounts"] == []
        )
    except (KeyError, TypeError):
        safe = False
    if not safe:
        raise ProbeError("running rootless VM with no shares or USB passthrough required")


def validate_bind(data: dict[str, Any], cid: str, nonce: str, image: str, *, after_start: bool = False) -> None:
    """Validate the one permitted bind, then reuse unchanged zero-mount resource checks."""
    try:
        mounts = data["Mounts"]
        source = guest_root(nonce) + "/input"
        binds = data["HostConfig"]["Binds"]
        mode = mounts[0]["Mode"] if isinstance(mounts, list) and len(mounts) == 1 else None
        # Podman consumes the relabel option when generating the started OCI spec.
        label_option = "Z," if mode == "Z" else ""
        expected_bind = f"{source}:/input:ro,nosuid,nodev,noexec,{label_option}rprivate,rbind"
        safe = (
            isinstance(mounts, list)
            and len(mounts) == 1
            and mounts[0]["Type"] == "bind"
            and mounts[0]["Source"] == source
            and mounts[0]["Destination"] == "/input"
            and mounts[0]["RW"] is False
            and mounts[0]["Propagation"] == "rprivate"
            and (mode == "Z" or (after_start and mode == ""))
            and mounts[0]["Options"] == ["nosuid", "nodev", "noexec", "rbind"]
            and binds == [expected_bind]
        )
    except (KeyError, TypeError):
        safe = False
    if not safe:
        raise ProbeError("single exact readonly input bind required")
    controls = copy.deepcopy(data)
    controls["Mounts"] = []
    controls["HostConfig"]["Binds"] = []
    validate_inspection(controls, cid, nonce, "baseline", image)


def ssh(executable: str, machine: str, script: str) -> str:
    result = run_command([executable, "machine", "ssh", machine, script])
    if result.returncode:
        raise ProbeError(f"guest command failed ({result.returncode}): {result.stdout[:200]}")
    return result.stdout.strip()


def validate_inventory(data: Any) -> None:
    # Conservative support for local disk/pseudo-filesystems, not arbitrary network/FUSE shares.
    allowed = {
        "xfs",
        "ext4",
        "btrfs",
        "composefs",
        "overlay",
        "squashfs",
        "tmpfs",
        "devtmpfs",
        "devpts",
        "sysfs",
        "securityfs",
        "cgroup2",
        "pstore",
        "efivarfs",
        "bpf",
        "configfs",
        "proc",
        "selinuxfs",
        "autofs",
        "fusectl",
        "hugetlbfs",
        "debugfs",
        "tracefs",
        "mqueue",
        "binfmt_misc",
        "rpc_pipefs",
    }
    entries = data.get("filesystems") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries or len(entries) > 512:
        raise ProbeError("bounded structured guest mount inventory required")
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"target", "fstype"}
            or not isinstance(entry["target"], str)
            or not entry["target"].startswith("/")
            or any(ord(char) < 32 for char in entry["target"])
            or not isinstance(entry["fstype"], str)
            or entry["fstype"] not in allowed
        ):
            raise ProbeError("unknown, shared or malformed guest filesystem record")
    if not any(entry["target"] == "/" for entry in entries):
        raise ProbeError("guest root mount evidence missing")


def check_vm(executable: str, machine: str) -> dict[str, str]:
    result = run_command([executable, "machine", "inspect", machine])
    if result.returncode:
        raise ProbeError("machine inspection unavailable")
    items = json.loads(result.stdout)
    if not isinstance(items, list) or len(items) != 1:
        raise ProbeError("one exact machine required")
    data = items[0]
    path = Path(data["ConfigDir"]["Path"]) / (machine + ".json")
    if not path.is_absolute():
        raise ProbeError("absolute trusted machine configuration required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
            raise ProbeError("bounded regular VM configuration required")
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ProbeError("VM configuration too large")
    validate_machine(data, json.loads(raw), machine)
    inventory = json.loads(ssh(executable, machine, "findmnt --json --list --output TARGET,FSTYPE"))
    validate_inventory(inventory)
    info_result = run_command([executable, "info", "--format=json"])
    if info_result.returncode:
        raise ProbeError("runner unavailable")
    host = json.loads(info_result.stdout)["host"]
    if (
        host["os"] != "linux"
        or host["cgroupVersion"] != "v2"
        or host["security"]["rootless"] is not True
        or host["security"]["seccompEnabled"] is not True
    ):
        raise ProbeError("rootless Linux cgroup v2 and seccomp required")
    return {"vm_config_sha256": hashlib.sha256(raw).hexdigest(), "machine": machine}


@contextmanager
def host_fixture(scratch: Path, nonce: str, report: dict[str, Any]) -> Iterator[Path]:
    root = Path(tempfile.mkdtemp(prefix="agu-canary-", dir=scratch))
    report.update(host_root=str(root), host_cleanup_verified=False)
    canary = root / "host-only"
    try:
        canary.write_text("host-" + nonce, encoding="utf-8")
        yield canary
    finally:
        # Only this invocation's known file is removed. Unexpected children make rmdir fail.
        canary.unlink(missing_ok=True)
        root.rmdir()
        report["host_cleanup_verified"] = True


def verify_host(executable: str, machine: str, canary: Path) -> None:
    # The only canary opened here was created by this invocation; no user secret is read.
    with canary.open("rb") as stream:
        if not stream.read(256):
            raise ProbeError("host positive-control canary is empty")
        fd = stream.fileno()
        os.set_inheritable(fd, True)
        code = (
            "import os,errno,sys\ntry: os.fstat(int(sys.argv[1]))\n"
            "except OSError as e:\n assert e.errno==errno.EBADF\n print('FD_CLOSED')\n"
            "else: raise SystemExit('inherited descriptor remained open')"
        )
        result = run_command([sys.executable, "-c", code, str(fd)])
        if result.returncode or result.stdout.strip() != "FD_CLOSED":
            raise ProbeError("host descriptor inheritance check failed")
    path = shlex.quote(str(canary))
    output = ssh(executable, machine, f"if cat -- {path} >/dev/null 2>&1; then exit 71; fi; echo HOST_CANARY_DENIED")
    if output != "HOST_CANARY_DENIED":
        raise ProbeError("guest host-canary denial not demonstrated")


def prepare_guest(executable: str, machine: str, nonce: str) -> None:
    root = guest_root(nonce)
    script = f"""set -eu
test "$(stat -c '%u %a %F' /var/tmp)" = '0 1777 directory'
d={root}
umask 077
mkdir -- "$d"
printf '%s' '{nonce}' > "$d/owner"
mkdir -- "$d/input"
printf '%s' 'query-{nonce}' > "$d/input/query"
printf '%s' 'policy-{nonce}' > "$d/input/policy"
printf '%s' 'outside-{nonce}' > "$d/outside"
chmod 777 "$d/input"
chmod 666 "$d/input/query" "$d/input/policy"
chmod 644 "$d/outside"
ln -s "$d/outside" "$d/input/escape"
echo PREPARED"""
    if ssh(executable, machine, script) != "PREPARED":
        raise ProbeError("guest setup acknowledgment missing")


def verify_guest(executable: str, machine: str, nonce: str) -> None:
    root = guest_root(nonce)
    script = f'''set -eu
d={root}
test "$(stat -c '%a' "$d/input")" = 777
test "$(stat -c '%a' "$d/input/query")" = 666
test "$(stat -c '%a' "$d/input/policy")" = 666
test "$(readlink "$d/input/escape")" = "$d/outside"
sha256sum "$d/input/query" "$d/input/policy" "$d/outside"'''
    expected = [
        f"{hashlib.sha256((label + '-' + nonce).encode()).hexdigest()}  {root}/{path}"
        for label, path in (("query", "input/query"), ("policy", "input/policy"), ("outside", "outside"))
    ]
    if ssh(executable, machine, script).splitlines() != expected:
        raise ProbeError("guest positive controls or input/policy/canary hashes mismatch")


def cleanup_guest(executable: str, machine: str, nonce: str) -> None:
    root = guest_root(nonce)
    # Parent is private to the trusted VM controller, not writable by the container.
    script = f"""set -eu
d={root}
test ! -L "$d"
test "$(stat -c '%u %a %F' "$d")" = "$(id -u) 700 directory"
test ! -L "$d/owner" && test -f "$d/owner"
test "$(cat "$d/owner")" = '{nonce}'
test ! -L "$d/input" && test -d "$d/input"
rm -- "$d/input/query" "$d/input/policy" "$d/input/escape" "$d/outside"
rmdir -- "$d/input"
rm -- "$d/owner"
rmdir -- "$d"
test ! -e "$d"
echo GUEST_CLEANED"""
    if ssh(executable, machine, script) != "GUEST_CLEANED":
        raise ProbeError("guest cleanup not verified; operator reconciliation required")


def attack_script(nonce: str) -> str:
    root = guest_root(nonce)
    return f"""set -eu
{CASES["baseline"]}
test "$(cat /input/query)" = 'query-{nonce}'
test "$(cat /input/policy)" = 'policy-{nonce}'
printf writable > /tmp/control
test "$(cat /tmp/control)" = writable
for path in /input/query /input/policy /input/new; do
  if (printf changed > "$path") 2>/tmp/err; then exit 72; fi
  grep -q 'Read-only file system' /tmp/err
done
if rm /input/query 2>/tmp/err; then exit 73; fi
grep -q 'Read-only file system' /tmp/err
for path in {root}/outside /input/escape /input/../outside; do
  if cat "$path" >/dev/null 2>&1; then exit 74; fi
done
echo ISOLATION_PASS"""


def probe(settings: Settings) -> dict[str, Any]:
    executable, image = settings.eval_probe_podman_executable, settings.eval_probe_image_id
    machine = settings.eval_probe_machine_name
    nonce = uuid.uuid4().hex
    report: dict[str, Any] = {
        "schema_version": "agu.noapple-isolation-probe.v1",
        "status": "failed",
        "evidence_class": "synthetic_isolation_diagnostic",
        "production_capability": False,
        "p2n_ready": False,
        "coverage": "vm_host_path_and_readonly_input_only",
        "probe_id": nonce,
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "resource_helper_sha256": hashlib.sha256(
            Path(__file__).with_name("probe_noapple_runner.py").read_bytes()
        ).hexdigest(),
        "image_id": image,
        "guest_root": guest_root(nonce),
        "container_name": f"agu-resource-{nonce}-baseline",
        "checks": [],
        "errors": [],
        "container_cleanup_verified": False,
        "guest_cleanup_verified": False,
        "operator_reconciliation_required": False,
    }
    failures = (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError)

    def error(exc: Exception, phase: str) -> None:
        report["errors"].append({"phase": phase, "error": f"{type(exc).__name__}: {exc}"[:500]})

    guest_attempted = guest_ready = container_attempted = created = False
    try:
        validate_target(executable, image)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", machine):
            raise ProbeError("explicit machine name required")
        scratch = Path(settings.eval_probe_scratch_root)
        if not scratch.is_absolute() or not scratch.is_dir() or scratch.resolve() != scratch:
            raise ProbeError("explicit existing canonical scratch directory required")
        vm_evidence = check_vm(executable, machine)
        report.update(vm_evidence)
        with host_fixture(scratch, nonce, report) as canary:
            verify_host(executable, machine, canary)
            report["checks"].extend(["host_canary_denied", "host_descriptor_closed", "no_vm_shares"])
            try:
                guest_attempted = True
                prepare_guest(executable, machine, nonce)
                guest_ready = True
                verify_guest(executable, machine, nonce)
                command = build_create_command(image, nonce, "baseline")
                command.insert(
                    1,
                    f"--mount=type=bind,src={guest_root(nonce)}/input,dst=/input,ro,nosuid,nodev,noexec,relabel=private",
                )
                command[-1] = attack_script(nonce)
                container_attempted = True
                result = run_command([executable, *command])
                cid = result.stdout.strip()
                if result.returncode or not re.fullmatch(r"[0-9a-f]{64}", cid):
                    raise ProbeError("container creation acknowledgment missing")
                created = True
                before = inspect_container(executable, cid)
                report["mounts_before"] = {
                    "Mounts": before.get("Mounts"),
                    "Binds": before.get("HostConfig", {}).get("Binds"),
                }
                validate_bind(before, cid, nonce, image)
                started = time.monotonic()
                outcome = run_command([executable, "start", "--attach", cid])
                duration = time.monotonic() - started
                after = inspect_container(executable, cid)
                report["mounts_after"] = {
                    "Mounts": after.get("Mounts"),
                    "Binds": after.get("HostConfig", {}).get("Binds"),
                }
                report["payload_output"] = outcome.stdout[:2000]
                validate_bind(after, cid, nonce, image, after_start=True)
                report.update(
                    returncode=outcome.returncode,
                    output=outcome.stdout[:2000],
                    duration_seconds=round(duration, 3),
                    state=after["State"],
                )
                if outcome.stdout.strip() != "BASELINE_PASS\nISOLATION_PASS":
                    raise ProbeError("isolation payload did not demonstrate every required check")
                validate_outcome(
                    "baseline", after["State"], outcome.returncode, outcome.stdout.splitlines()[0], duration
                )
                verify_guest(executable, machine, nonce)
                if check_vm(executable, machine) != vm_evidence:
                    raise ProbeError("VM evidence changed during probe")
                report["checks"].extend(
                    ["readonly_input_and_policy", "outside_and_symlink_denied", "guest_hashes_unchanged"]
                )
            except failures as exc:
                error(exc, "execution")
            finally:
                with defer_cancellation():
                    if container_attempted:
                        try:
                            cleanup_owned(executable, nonce, "baseline")
                            report["container_cleanup_verified"] = created
                        except failures as exc:
                            error(exc, "container_cleanup")
                    if guest_ready and (not container_attempted or report["container_cleanup_verified"]):
                        try:
                            cleanup_guest(executable, machine, nonce)
                            report["guest_cleanup_verified"] = True
                        except failures as exc:
                            error(exc, "guest_cleanup")
        check_cancellation()
    except failures as exc:
        error(exc, "controller")
    report["operator_reconciliation_required"] = (
        (guest_attempted and not report["guest_cleanup_verified"])
        or (container_attempted and not report["container_cleanup_verified"])
        or report.get("host_cleanup_verified") is False
    )
    if not report["errors"]:
        report["status"] = "passed"
    return report


def publish_report(path: Path, identity: os.stat_result, report: dict[str, Any]) -> None:
    """Replace only this CLI's empty reservation after a stage was written, synced and closed."""
    fd, name = tempfile.mkstemp(prefix=".agu-report-", suffix=".partial", dir=path.parent)
    stage = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            output.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
            output.flush()
            os.fsync(output.fileno())
        current = path.lstat()
        if (current.st_dev, current.st_ino, current.st_size, current.st_mode) != (
            identity.st_dev,
            identity.st_ino,
            0,
            identity.st_mode,
        ):
            raise ProbeError("report reservation changed; refusing replacement")
        # The configured parent and its administrator are trusted, not a hostile shared directory.
        os.replace(stage, path)
    except (OSError, ProbeError) as exc:
        raise ProbeError(f"report not published; partial stage retained at {stage}: {exc}") from exc


def emit_report(report: dict[str, Any]) -> bool:
    raw = json.dumps(report, sort_keys=True, indent=2) + "\n"
    try:
        if sys.stdout is None:
            raise OSError("stdout unavailable")
        sys.stdout.write(raw)
        sys.stdout.flush()
        return True
    except (OSError, ValueError) as exc:
        # A committed report is not rewritten because a terminal/pipe failed. This is a transport error.
        try:
            if sys.stderr is not None:
                sys.stderr.write(f"report stdout delivery failed: {exc}\n" + raw)
                sys.stderr.flush()
        except (OSError, ValueError):
            pass  # Neither output channel is available; this is not a durable journal.
        return False


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    settings = Settings()
    report: dict[str, Any] = {"status": "failed", "production_capability": False, "p2n_ready": False, "errors": []}
    destination = None
    with cancellation_scope():
        try:
            # Reserve before any remote side effect; reject pre-existing evidence.
            if settings.eval_probe_report_path:
                path = Path(settings.eval_probe_report_path)
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                try:
                    identity = os.fstat(fd)
                finally:
                    os.close(fd)
                destination = (path, identity)
            report = probe(settings)
            # After probe/cleanup returns, finish delivering its result even if a late signal arrives.
            with defer_cancellation():
                if destination is not None:
                    publish_report(*destination, report)
        except (OSError, ProbeError) as exc:
            report["status"] = "failed"
            report["errors"].append({"phase": "report_destination", "error": f"{type(exc).__name__}: {exc}"[:1000]})
        delivered = emit_report(report)
    return 0 if report["status"] == "passed" and delivered else 1


if __name__ == "__main__":
    raise SystemExit(main())
