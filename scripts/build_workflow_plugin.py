"""Generate a host-local Codex marketplace, without copying credentials or private media."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "agu-basketball"


def dump(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2)


def build(destination: Path, media: Path, state: Path, with_handoff: bool = False):
    media = media.resolve(strict=True)
    if not media.is_dir() or destination.exists():
        raise ValueError("specify an existing media directory and a new destination")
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
        "version": "0.2.0",
        "description": "Review basketball evidence in Codex, resume from private checkpoints and reconcile scores in AGU.",
    }
    dump(package / "plugin.json", identity)
    dump(package / ".codex-plugin/plugin.json", {**identity, "skills": "./skills/", "mcpServers": "./mcp.json"})
    dump(package / "mcp.json", {"mcpServers": servers})
    for skill in ["agu-video-review", "agu-stat-audit", "agu-cloudbase-handoff"]:
        shutil.copytree(ROOT / ".agents/skills" / skill, package / "skills" / skill)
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
    return package


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("destination", "media", "state"):
        p.add_argument(option, type=Path)
    p.add_argument("--with-handoff", action="store_true")
    print(build(**vars(p.parse_args())))
