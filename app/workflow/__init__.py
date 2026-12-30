"""AGU's local review protocol, versioned independently of the analysis engine."""

import os
from pathlib import Path

PLUGIN_VERSION = "0.3.0"


def local_roots(media: str | Path, state: str | Path) -> tuple[Path, Path]:
    """Keep private reports and clips out of every local media listing."""
    if not str(media).strip() or not str(state).strip():
        raise ValueError("set BASKETBALL_MEDIA_ROOT and BASKETBALL_WORKFLOW_ROOT to separate directories")
    media = Path(media).expanduser().resolve(strict=True)
    state = Path(state).expanduser().resolve()
    if not media.is_dir() or not os.access(media, os.R_OK | os.X_OK):
        raise ValueError("media must be a readable directory")
    if state.is_relative_to(media) or media.is_relative_to(state):
        raise ValueError("use separate, non-nested media and state directories")
    if state.exists() and (not state.is_dir() or not os.access(state, os.W_OK | os.X_OK)):
        raise ValueError("state must be a writable directory")
    return media, state
