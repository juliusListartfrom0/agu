from __future__ import annotations

import plistlib
import sys
from pathlib import Path

from scripts import validate_task0258_system_extension_layout as layout


def _valid_system_extension(tmp_path: Path) -> Path:
    bundle = tmp_path / "AGUEndpointSecurity.systemextension"
    _write_valid_system_extension(bundle)
    return bundle


def _write_valid_system_extension(bundle: Path) -> None:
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


def _valid_host_application(tmp_path: Path) -> tuple[Path, Path]:
    host = tmp_path / "AGUHost.app"
    host_contents = host / "Contents"
    host_executable = host_contents / "MacOS" / "AGUHost"
    host_executable.parent.mkdir(parents=True)
    (host_contents / "Info.plist").write_bytes(
        plistlib.dumps(
            {
                "CFBundleIdentifier": "com.example.agu.host",
                "CFBundleExecutable": "AGUHost",
                "CFBundlePackageType": "APPL",
            }
        )
    )
    host_executable.write_bytes(b"synthetic host executable")
    host_executable.chmod(0o755)
    extension = host_contents / "Library" / "SystemExtensions" / "AGUEndpointSecurity.systemextension"
    _write_valid_system_extension(extension)
    return host, extension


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


def test_layout_cli_reports_valid_bundle_as_non_authorizing(monkeypatch, capsys, tmp_path: Path) -> None:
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


def test_host_application_layout_binds_nested_system_extension(tmp_path: Path) -> None:
    host, bundle = _valid_host_application(tmp_path)

    report = layout.build_layout_report(bundle, host_application=host)

    assert report["status"] == "valid_layout"
    assert report["host_application_layout_valid"] is True
    assert report["host_bundle_identifier"] == "com.example.agu.host"
    assert report["host_executable_relative_path"] == "Contents/MacOS/AGUHost"
    assert report["host_system_extension_relative_path"] == (
        "Contents/Library/SystemExtensions/AGUEndpointSecurity.systemextension"
    )
    assert report["production_capability"] is False


def test_host_application_layout_rejects_extension_outside_system_extensions_directory(
    tmp_path: Path,
) -> None:
    host, _ = _valid_host_application(tmp_path)
    outside = _valid_system_extension(tmp_path)

    report = layout.build_layout_report(outside, host_application=host)

    assert report["status"] == "invalid_layout"
    assert "Contents/Library/SystemExtensions" in report["error"]


def test_host_application_layout_rejects_wrong_host_package_type(tmp_path: Path) -> None:
    host, bundle = _valid_host_application(tmp_path)
    info_path = host / "Contents" / "Info.plist"
    info_path.write_bytes(
        plistlib.dumps(
            {
                "CFBundleIdentifier": "com.example.agu.host",
                "CFBundleExecutable": "AGUHost",
                "CFBundlePackageType": "SYSX",
            }
        )
    )

    report = layout.build_layout_report(bundle, host_application=host)

    assert report["status"] == "invalid_layout"
    assert "APPL" in report["error"]


def test_host_application_layout_rejects_symlinked_library_directory(tmp_path: Path) -> None:
    host, _ = _valid_host_application(tmp_path)
    library = host / "Contents" / "Library"
    real_library = tmp_path / "real-library"
    real_library.mkdir()
    library.rename(tmp_path / "moved-library")
    library.symlink_to(real_library, target_is_directory=True)
    real_extension = real_library / "SystemExtensions" / "AGUEndpointSecurity.systemextension"
    _write_valid_system_extension(real_extension)

    report = layout.build_layout_report(real_extension, host_application=host)

    assert report["status"] == "invalid_layout"
    assert "symlink" in report["error"]


def test_layout_cli_accepts_host_application_binding(monkeypatch, capsys, tmp_path: Path) -> None:
    host, bundle = _valid_host_application(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate",
            "--system-extension",
            str(bundle),
            "--host-application",
            str(host),
            "--json",
        ],
    )

    assert layout.main() == 0
    output = capsys.readouterr().out
    assert '"host_application_checked":true' in output
    assert '"host_application_layout_valid":true' in output
