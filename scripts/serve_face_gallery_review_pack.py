#!/usr/bin/env python3
"""Serve a review pack locally or explicitly over a trusted LAN.

The server is read-only and binds to localhost by default. ``--allow-lan`` is
required before binding to a non-loopback address because the pack contains
face evidence and has no authentication layer.
"""

from __future__ import annotations

import argparse
import functools
import ipaddress
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class _SafeReviewPackHandler(SimpleHTTPRequestHandler):
    """Serve only files whose resolved path stays inside the review pack."""

    def __init__(self, *args, directory: str | None = None, **kwargs):
        self._allowed_root = Path(directory or ".").expanduser().resolve()
        super().__init__(*args, directory=str(self._allowed_root), **kwargs)

    def translate_path(self, path: str) -> str:
        candidate = Path(super().translate_path(path))
        resolved = candidate.resolve(strict=False)
        try:
            resolved.relative_to(self._allowed_root)
        except ValueError:
            return str(self._allowed_root / "__agu_forbidden_path__")
        return str(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument(
        "--allow-lan",
        action="store_true",
        help="Explicitly allow non-loopback binding; use only on a trusted private network.",
    )
    return parser.parse_args()


def serve_review_pack(
    pack_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
    allow_lan: bool = False,
) -> None:
    root = Path(pack_dir).expanduser()
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"review pack directory must be a regular directory: {root}")
    if not (root / "index.html").is_file():
        raise ValueError(f"review pack index is missing: {root / 'index.html'}")
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if not _is_loopback(host) and not allow_lan:
        raise ValueError("non-loopback serving requires explicit --allow-lan")

    handler = functools.partial(_SafeReviewPackHandler, directory=str(root.resolve()))
    server = ThreadingHTTPServer((host, port), handler)
    print(f"AGU review pack: http://{host}:{port}/index.html", flush=True)
    if not _is_loopback(host):
        print("WARNING: LAN serving is unauthenticated; use a trusted private network.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main() -> int:
    args = parse_args()
    try:
        serve_review_pack(
            args.pack_dir,
            host=args.host,
            port=args.port,
            allow_lan=args.allow_lan,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
