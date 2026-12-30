# ruff: noqa: E402 -- resolve the checkout before importing app when run as a script.
"""Build a deterministic, source-only AGU plugin archive. No registration or upload."""

import argparse
import asyncio
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from app.workflow import PLUGIN_VERSION
from app.workflow.server import local_server
from app.workflow.store import Store
from scripts.build_workflow_plugin import HANDOFF_SKILL, LOCAL_SKILLS, NAME
from scripts.check_public_tree import check_source

BASE = f"{NAME}-{PLUGIN_VERSION}"
# Never walk the checkout, a local marketplace, the user's home or the media directory.
FILES = [
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "docs/workflow-tools.md",
    "app/__init__.py",
    "app/config.py",
    "app/version.py",
    "app/analysis/__init__.py",
    "app/analysis/identity_graph.py",
    "app/analysis/scoreboard_ocr.py",
    "app/analysis/schemas.py",
    "app/analysis/scoreboard_causal.py",
    "scripts/__init__.py",
    "scripts/run_workflow.py",
    "scripts/build_workflow_plugin.py",
    "scripts/verify_workflow_copy.py",
    *(f".agents/skills/{s}/SKILL.md" for s in (*LOCAL_SKILLS, HANDOFF_SKILL)),
]
MODULES = {
    "app/workflow": (
        "__init__ audit candidates checkpoints cli demo evidence export facts handoff intervals media "
        "ocr_worker patches replay review runtime server store tools transport"
    ),
    "app/analysis/game_state": "__init__ candidates event_graph possession shot",
    "app/analysis/perception": (
        "__init__ adapters ball_tracking factory pose rfdetr_adapter transformers_rfdetr_adapter "
        "ultralytics_adapter ultralytics_pose_adapter"
    ),
}


def schemas():
    with tempfile.TemporaryDirectory() as tmp:
        server = local_server(Store(Path(tmp), Path(tmp)))
        tools = asyncio.run(server.list_tools())
    if len(tools) != 28:
        raise ValueError("review local tool inventory before releasing")
    return {t.name: t.inputSchema for t in tools}


def validate_public_inputs(files):
    """Catch local configuration pasted into otherwise allowed source or generated metadata."""
    for name, content in files.items():
        check_source(name, content)
        if any(
            marker in content for marker in (str(ROOT).encode(), b"/Users/", b"/Volumes/", b"/home/", b"file://")
        ) or re.search(rb"(?i)[a-z]:[\\/]users[\\/]", content):
            raise ValueError(f"local path in release input: {name}")
        if re.search(rb"(?im)^\s*(?:export\s+)?BASKETBALL_(?:MEDIA_ROOT|WORKFLOW_ROOT|HANDOFF_\w+)\s*=\s*\S", content):
            raise ValueError(f"operator configuration in release input: {name}")
    for line in files["requirements.txt"].splitlines():
        if line.strip() and not re.match(rb"^(?:[a-zA-Z0-9_.-]+==[0-9]|\s+--hash=sha256:)", line):
            raise ValueError("expected only pinned packages and hashes")


def payload():
    files = [*FILES, *(f"{path}/{name}.py" for path, names in MODULES.items() for name in names.split())]
    result = {}
    for path in [*files, "docs/workflow-install.md"]:
        source = ROOT / path
        if not source.is_file() or source.resolve() != source:
            raise ValueError(f"missing or linked release input: {path}")
        result[path if path in files else "README.md"] = source.read_bytes().replace(b"\r\n", b"\n")
    result["docs/input-schemas.json"] = json.dumps(schemas(), indent=2, sort_keys=True).encode() + b"\n"
    export = ["uv", "export", "--locked", "--extra", "codex", "--no-emit-project", "--no-dev"]
    result["requirements.txt"] = subprocess.check_output([*export, "--no-header", "--no-annotate"], cwd=ROOT).replace(
        b"\r\n", b"\n"
    )
    # The inventory describes the locked cross-platform extras, not the developer's environment.
    sbom = json.loads(subprocess.check_output([*export, "--format", "cyclonedx1.5"], cwd=ROOT))
    sbom.pop("serialNumber", None)
    sbom["metadata"].pop("timestamp", None)
    sbom["metadata"]["component"].update(type="application", version=PLUGIN_VERSION)
    result["sbom.cdx.json"] = json.dumps(sbom, sort_keys=True, indent=2).encode() + b"\n"
    validate_public_inputs(result)
    result["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(result.items())
    ).encode()
    return result


def build(destination: Path):
    files = payload()
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / f"{BASE}.zip"
    if archive.with_suffix(".zip.sha256").exists():
        raise FileExistsError("choose a new release directory")
    with ZipFile(archive, "x") as output:
        for name, data in sorted(files.items()):
            entry = ZipInfo(f"{BASE}/{name}")
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            output.writestr(entry, data, compress_type=ZIP_DEFLATED)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with archive.with_suffix(".zip.sha256").open("x", encoding="ascii", newline="\n") as manifest:
        manifest.write(f"{digest}  {archive.name}\n")
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    print(build(parser.parse_args().destination))
