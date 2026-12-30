# ruff: noqa: E402 -- resolve the checkout before importing app when run as a script.
"""Generate a host-local Codex marketplace, without copying credentials or private media."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from app.workflow import PLUGIN_VERSION, local_roots

NAME = "agu-basketball"
LOCAL_SKILLS = ("agu-video-review", "agu-stat-audit")
HANDOFF_SKILL = "agu-cloudbase-handoff"


def dump(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)


def build(destination: Path, media: Path, state: Path, with_handoff: bool = False):
    media, state = local_roots(media, state)
    if destination.exists() or destination.resolve().is_relative_to(media):
        raise ValueError("specify a new destination outside the media root")
    destination.mkdir(mode=0o700, parents=True)
    package = destination / "plugins" / NAME
    launch = {
        "command": sys.executable,
        "args": ["-B", str(ROOT / "scripts/run_workflow.py"), "local"],
        "env": {"BASKETBALL_MEDIA_ROOT": str(media), "BASKETBALL_WORKFLOW_ROOT": str(state.resolve())},
    }
    servers = {"agu-local": launch}
    if with_handoff:
        servers["agu-handoff"] = {
            **launch,
            "args": [*launch["args"][:-1], "handoff"],
            "env": {"BASKETBALL_WORKFLOW_ROOT": str(state.resolve())},
            "env_vars": ["BASKETBALL_HANDOFF_TOKEN", "BASKETBALL_HANDOFF_ENVIRONMENT", "BASKETBALL_HANDOFF_URL"],
        }
    identity = {
        "name": NAME,
        "version": PLUGIN_VERSION,
        "description": "Review basketball evidence in Codex, resume from private checkpoints and reconcile scores in AGU.",
    }
    dump(package / "plugin.json", identity)
    dump(package / ".codex-plugin/plugin.json", {**identity, "skills": "./skills/", "mcpServers": "./mcp.json"})
    dump(package / "mcp.json", {"mcpServers": servers})
    for skill in LOCAL_SKILLS + ((HANDOFF_SKILL,) if with_handoff else ()):
        dest = package / "skills" / skill
        dest.mkdir(parents=True)
        shutil.copyfile(ROOT / ".agents/skills" / skill / "SKILL.md", dest / "SKILL.md")
    dump(
        destination / ".agents/plugins/marketplace.json",
        {
            "name": "agu-local",
            "plugins": [
                {
                    "name": NAME,
                    "source": {"source": "local", "path": "./plugins/" + NAME},
                    "policy": {"installation": "AVAILABLE", "authentication": "ON_INSTALL"},
                    "category": "Productivity",
                }
            ],
        },
    )
    dump(destination / ".agu-managed.json", {"plugin": NAME, "version": PLUGIN_VERSION})
    return package


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("destination", "media", "state"):
        p.add_argument(option, type=Path)
    p.add_argument("--with-handoff", action="store_true")
    print(build(**vars(p.parse_args())))
