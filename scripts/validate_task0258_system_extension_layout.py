#!/usr/bin/env python3
"""Validate the local layout of a future TASK-0258 System Extension bundle.

This command checks bundle topology only.  It never verifies a signature,
Endpoint Security entitlement, user approval, or kernel read-isolation, and
its report is permanently marked ``layout_only``/``production_capability``
false.
"""

from __future__ import annotations

import argparse
import json
import os
import plistlib
import stat
from pathlib import Path
from typing import Any

from scripts.task0258_endpoint_security_capability import _checked_artifact_path

SCHEMA_VERSION = "agu.task0258-system-extension-layout-report.v1"


def _require_directory(path: Path, label: str) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"{label} is missing") from exc
    if stat.S_ISLNK(metadata.st_mode):
        raise ValueError(f"{label} is a symlink")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"{label} is not a directory")


def _require_regular_file(path: Path, label: str) -> os.stat_result:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"{label} is missing") from exc
    if stat.S_ISLNK(metadata.st_mode):
        raise ValueError(f"{label} is a symlink")
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{label} is not a regular file")
    return metadata


def inspect_system_extension_layout(bundle_path: Path) -> dict[str, str]:
    """Return the minimal validated layout of a System Extension bundle."""
    bundle = _checked_artifact_path(bundle_path)
    _require_directory(bundle, "System Extension bundle")
    if bundle.suffix != ".systemextension":
        raise ValueError("System Extension bundle must end with .systemextension")

    contents = bundle / "Contents"
    _require_directory(contents, "Contents directory")
    info_path = contents / "Info.plist"
    _require_regular_file(info_path, "Info.plist")
    try:
        info = plistlib.loads(info_path.read_bytes())
    except (OSError, plistlib.InvalidFileException, ValueError, TypeError) as exc:
        raise ValueError("Info.plist is not a valid property list") from exc
    if not isinstance(info, dict):
        raise ValueError("Info.plist must contain a dictionary")

    package_type = info.get("CFBundlePackageType")
    if package_type != "SYSX":
        raise ValueError("CFBundlePackageType must be SYSX")
    bundle_identifier = info.get("CFBundleIdentifier")
    if not isinstance(bundle_identifier, str) or not bundle_identifier.strip():
        raise ValueError("CFBundleIdentifier must be a non-empty string")
    executable_name = info.get("CFBundleExecutable")
    if (
        not isinstance(executable_name, str)
        or not executable_name
        or "\x00" in executable_name
        or Path(executable_name).name != executable_name
        or executable_name in {".", ".."}
    ):
        raise ValueError("CFBundleExecutable must be a safe basename")

    macos_directory = contents / "MacOS"
    _require_directory(macos_directory, "Contents/MacOS directory")
    executable_path = macos_directory / executable_name
    metadata = _require_regular_file(executable_path, "bundle executable")
    if not metadata.st_mode & 0o111:
        raise ValueError("bundle executable is not executable")

    return {
        "bundle_identifier": bundle_identifier,
        "executable_relative_path": f"Contents/MacOS/{executable_name}",
    }


def _base_report(bundle_path: Path) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_name": bundle_path.name,
        "status": "invalid_layout",
        "layout_valid": False,
        "evidence_class": "layout_only",
        "signature_checked": False,
        "user_approval_observed": False,
        "kernel_read_isolation_attestation_observed": False,
        "production_capability": False,
    }


def build_layout_report(bundle_path: Path) -> dict[str, Any]:
    """Build a bounded, non-authorizing layout report."""
    report = _base_report(bundle_path)
    try:
        report.update(inspect_system_extension_layout(bundle_path))
    except (FileNotFoundError, OSError, ValueError) as exc:
        report["error"] = str(exc)
        return report
    report["status"] = "valid_layout"
    report["layout_valid"] = True
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system-extension", required=True, type=Path)
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a concise status line")
    args = parser.parse_args()
    report = build_layout_report(args.system_extension)
    if args.json:
        print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    else:
        print(report["status"])
    return 0 if report["layout_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
