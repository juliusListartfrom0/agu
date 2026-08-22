from __future__ import annotations

import plistlib
import sys
from pathlib import Path

from scripts import validate_task0258_system_extension_layout as layout


def _valid_system_extension(tmp_path: Path) -> Path:
    bundle = tmp_path / "AGUEndpointSecurity.systemextension"
    contents = bundle / "Contents"
    executable = contents / "MacOS" / "AGUEndpointSecurity"
    executable.parent.mkdir(parents=True)
    (contents / "Info.plist").write_bytes(
        plistlib.dumps(
            {
                "CFBundleIdentifier": "com.example.agu.endpoint-security",
                "CFBundleExecutable": "AGUEndpointSecurity",
                "CFBundlePackageType": "SYSX",
            }
        )
    )
    executable.write_bytes(b"synthetic executable")
    executable.chmod(0o755)
    return bundle


def test_valid_system_extension_layout_is_reported_without_authority(tmp_path: Path) -> None:
    report = layout.build_layout_report(_valid_system_extension(tmp_path))

    assert report["status"] == "valid_layout"
    assert report["layout_valid"] is True
    assert report["bundle_identifier"] == "com.example.agu.endpoint-security"
    assert report["executable_relative_path"] == "Contents/MacOS/AGUEndpointSecurity"
    assert report["evidence_class"] == "layout_only"
    assert report["signature_checked"] is False
    assert report["user_approval_observed"] is False
    assert report["kernel_read_isolation_attestation_observed"] is False
    assert report["production_capability"] is False


def test_layout_rejects_wrong_bundle_package_type(tmp_path: Path) -> None:
    bundle = _valid_system_extension(tmp_path)
    info_path = bundle / "Contents" / "Info.plist"
    info_path.write_bytes(
        plistlib.dumps(
            {
                "CFBundleIdentifier": "com.example.agu.endpoint-security",
                "CFBundleExecutable": "AGUEndpointSecurity",
                "CFBundlePackageType": "APPL",
            }
        )
    )

    report = layout.build_layout_report(bundle)

    assert report["status"] == "invalid_layout"
    assert report["layout_valid"] is False
    assert "SYSX" in report["error"]


def test_layout_rejects_symlinked_contents(tmp_path: Path) -> None:
    bundle = _valid_system_extension(tmp_path)
    contents = bundle / "Contents"
    real_contents = tmp_path / "real-contents"
    real_contents.mkdir()
    (contents / "Info.plist").unlink()
    contents.rename(tmp_path / "moved-contents")
    contents.symlink_to(real_contents, target_is_directory=True)

    report = layout.build_layout_report(bundle)

    assert report["status"] == "invalid_layout"
    assert "symlink" in report["error"]


def test_layout_rejects_missing_executable(tmp_path: Path) -> None:
    bundle = _valid_system_extension(tmp_path)
    (bundle / "Contents" / "MacOS" / "AGUEndpointSecurity").unlink()

    report = layout.build_layout_report(bundle)

    assert report["status"] == "invalid_layout"
    assert "executable" in report["error"]


def test_layout_cli_returns_nonzero_for_invalid_bundle(monkeypatch, capsys, tmp_path: Path) -> None:
    bundle = tmp_path / "not-a-system-extension"
    bundle.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        ["validate", "--system-extension", str(bundle), "--json"],
    )

    assert layout.main() == 1
    assert '"status":"invalid_layout"' in capsys.readouterr().out


def test_layout_cli_reports_valid_bundle_as_non_authorizing(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    bundle = _valid_system_extension(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["validate", "--system-extension", str(bundle), "--json"],
    )

    assert layout.main() == 0
    output = capsys.readouterr().out
    assert '"evidence_class":"layout_only"' in output
    assert '"production_capability":false' in output
    assert '"status":"valid_layout"' in output
