"""Stable launcher for a local Codex plugin even when another project is open."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.workflow.server import main

    main()
