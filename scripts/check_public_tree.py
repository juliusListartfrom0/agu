"""Check the tracked source tree before building public artifacts. History needs a separate review."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_ONLY = frozenset(
    ".mp4 .mov .mkv .avi .webm .m4v .png .jpg .jpeg .gif .heic .webp .wav .mp3 .m4a .ipynb "
    ".pt .pth .onnx .safetensors .sqlite .sqlite3 .db .zip .tar .gz".split()
)
EMBEDDED = re.compile(
    rb"""(?i)data:(?:image|video|audio)/[^,\s"']{1,128};base64,|["'](?:image|video|audio)/[\w.+-]+["']\s*:\s*(?:\[\s*)?["'][A-Za-z0-9+/]{4,}"""
)
HOST_PATH = re.compile(rb"(?i)/(?:Users|Volumes|home)/[\w.-]+/|[a-z]:[\\/]users[\\/][\w.-]+[\\/]")


def check_source(name: str, data: bytes) -> None:
    path = Path(name)
    if path.suffix.lower() in LOCAL_ONLY or path.name in {".env", "highlight_test_players.json"}:
        raise ValueError("local asset or configuration")
    if b"\0" in data or EMBEDDED.search(data) or data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ValueError("binary, embedded media or large-file pointer")
    if HOST_PATH.search(data):
        raise ValueError("local host path")


def main() -> None:
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")[:-1]
    if not files:
        raise SystemExit("No tracked files to check")
    for index, name in enumerate(files, 1):
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            raise SystemExit("Tracked input must be a regular file")
        try:
            check_source(name, path.read_bytes())
        except ValueError as exc:
            # Do not print file names or matching content into a public CI log.
            raise SystemExit(f"Public tree check failed at tracked file #{index}: {exc}") from None
    print(f"Public tree check passed for {len(files)} tracked files.")


if __name__ == "__main__":
    main()
