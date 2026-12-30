"""Keep the service CI aligned with the canonical local environment."""

import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_service_ci_installs_locked_dependencies_before_canonical_checks():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"]["service"]["steps"]
    setup = next(step for step in steps if step.get("uses", "").startswith("actions/setup-python@"))
    assert setup["with"].get("python-version-file") == ".python-version"
    commands = [
        shlex.split(line)
        for step in steps
        for line in step.get("run", "").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    sync = next(i for i, command in enumerate(commands) if command[:2] == ["uv", "sync"])
    assert {"--locked", "--all-extras"} <= set(commands[sync])
    assert commands[sync + 1] == [
        "uv",
        "sync",
        "--locked",
        "--all-extras",
        "--reinstall-package",
        "opencv-contrib-python-headless",
    ]
    checks = commands[sync + 2 :]
    assert checks
    assert all(command[0] == ".venv/bin/python" for command in checks)
    assert [".venv/bin/python", "-m", "pip", "check"] in checks
    assert [".venv/bin/python", "-m", "pytest", "--public-checkout", "-rs"] in checks
    assert [".venv/bin/python", "scripts/verify_harness.py"] in checks
    assert [".venv/bin/python", "scripts/smoke_open_source.py"] in checks
