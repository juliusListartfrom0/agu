"""Local workflow setup. Keep optional media imports out of diagnostics."""

import argparse
import importlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from . import PLUGIN_VERSION, local_roots


def diagnose():
    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append("use Python 3.12")
    if sqlite3.sqlite_version_info < (3, 35):
        errors.append("SQLite >=3.35 required")
    for name in ("av", "PIL.Image", "mcp.server.fastmcp", "pydantic_settings"):
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError):
            errors.append(f"cannot load {name}")
            continue
        if name == "av":
            for codec in ("libx264", "ffv1"):
                try:
                    module.codec.Codec(codec, "w")
                except ValueError:
                    errors.append(f"PyAV missing {codec} encoder")
    if errors:
        raise ValueError(", ".join(errors) + ". Install the locked codex extra or bundle requirements first.")
    return {"plugin": PLUGIN_VERSION, "python": sys.version.split()[0], "codex_cli": bool(shutil.which("codex"))}


def codex(*args, capture=False):
    command = shutil.which("codex")
    if not command:
        raise ValueError("Codex CLI not found. Use install --prepare-only or run local via stdio.")
    return subprocess.run(
        [command, "plugin", *args], check=True, capture_output=capture, text=True, encoding="utf-8", timeout=60
    ).stdout


def registered_market():
    """Only manage a dedicated AGU marketplace created by this installer."""
    listing = codex("marketplace", "list", capture=True)
    message = "Unrecognized agu-local marketplace. Check codex plugin marketplace list. Registration unchanged."
    rows = [line.split(None, 1) for line in listing.splitlines() if line.strip()]
    roots = [row[1] for row in rows if len(row) == 2 and row[0] == "agu-local"]
    if not roots:
        if "agu-local" in listing:
            raise ValueError(message)
        return None
    if len(roots) != 1 or not Path(roots[0]).is_absolute():
        raise ValueError(message)
    root = Path(roots[0]).resolve()
    try:
        marker = json.loads((root / ".agu-managed.json").read_text(encoding="utf-8"))
        catalog = json.loads((root / ".agents/plugins/marketplace.json").read_text(encoding="utf-8"))
        (plugin,) = catalog["plugins"]
        if (
            marker["plugin"] != "agu-basketball"
            or catalog["name"] != "agu-local"
            or plugin["name"] != marker["plugin"]
            or plugin["source"] != {"source": "local", "path": "./plugins/agu-basketball"}
        ):
            raise ValueError(message)
    except (OSError, ValueError, TypeError, KeyError):
        raise ValueError(message) from None
    return root


def uninstall():
    if registered_market() is None:
        print("No agu-local marketplace registered.")
        return
    codex("remove", "agu-basketball@agu-local")
    codex("marketplace", "remove", "agu-local")
    print("Removed Codex registration. Kept media, local manifests and review data.")


def same_market(current: Path, expected: Path):
    def inventory(root):
        return {p.relative_to(root) for p in root.rglob("*") if p.is_file() and p.name != ".DS_Store"}

    files = inventory(expected)
    if inventory(current) != files:
        return False
    for relative in files:
        local, sample = current / relative, expected / relative
        if local.resolve() != local or local.stat().st_size != sample.stat().st_size:
            return False
        if local.read_bytes() != sample.read_bytes():
            return False
    return True


def install(args):
    from app.config import Settings
    from scripts.build_workflow_plugin import ROOT, build

    cfg = Settings(_env_file=None)
    if not (ROOT / ".agents/skills/agu-video-review/SKILL.md").is_file():
        raise ValueError("install from the AGU source checkout or portable ZIP with its skills")
    media, state = local_roots(
        args.media if args.media is not None else cfg.media_root,
        args.state if args.state is not None else cfg.workflow_root,
    )
    current = None if args.prepare_only else registered_market()
    if current:
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "marketplace"
            build(sample, media, state, args.with_handoff)
            if not same_market(current, sample):
                raise ValueError("AGU settings or version changed. Back up the ledger and uninstall before switching.")
    else:
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f"plugin-{PLUGIN_VERSION}-", dir=state))
        market = stage / "marketplace"
        package = build(market, media, state, args.with_handoff)
        if args.prepare_only:
            print(f"Private local plugin: {package}")
            return
        codex("marketplace", "add", str(market))
    # An interrupted install may have registered only the marketplace.
    codex("add", "agu-basketball@agu-local")
    print("Open a new Codex session to load AGU.")


def main():
    parser = argparse.ArgumentParser(prog="agu-workflow")
    parser.add_argument("--version", action="version", version=PLUGIN_VERSION)
    commands = parser.add_subparsers(dest="command")
    for name in ("local", "handoff", "doctor", "uninstall"):
        commands.add_parser(name)
    setup = commands.add_parser("install", help="register a private marketplace in the current Codex profile")
    setup.add_argument("--media", help="directory of authorized footage")
    setup.add_argument("--state", help="separate persistent directory for private review data")
    setup.add_argument("--prepare-only", action="store_true", help="generate local files without changing Codex")
    setup.add_argument("--with-handoff", action="store_true", help="include the optional operator skill and server")
    example = commands.add_parser("demo", help="create a synthetic test ledger and HTML report")
    example.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "uninstall":
            uninstall()
            return
        info = diagnose()
        if args.command == "doctor":
            print(json.dumps(info))
        elif args.command == "install":
            install(args)
        elif args.command == "demo":
            from .demo import demo

            print(json.dumps(demo(args.destination), ensure_ascii=False))
        else:
            from .server import serve

            serve(args.command or "local")
    except subprocess.TimeoutExpired:
        parser.error("Codex CLI timed out. Check registration and rerun the same command.")
    except subprocess.CalledProcessError as exc:
        parser.error(f"Codex CLI exited with {exc.returncode}. Check codex plugin marketplace list before retrying.")
    except FileNotFoundError:
        parser.error("File or directory not found. Check the media folder and the extracted AGU files.")
    except FileExistsError:
        parser.error("Destination already exists. Use a new directory for the demo.")
    except (OSError, ValueError, ImportError, sqlite3.Error) as exc:
        if type(exc) is ValueError:
            parser.error(str(exc))
        parser.error(
            "Check input paths, permissions, configuration and locked dependencies. Demo requires a new directory."
        )


if __name__ == "__main__":
    main()
