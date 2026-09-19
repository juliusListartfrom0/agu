"""Auditable official basketball event ledger and box-score aggregation."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .engine import TechnicalStatisticsEngine
    from .frame_provider import InMemoryEventFrameProvider, VideoEventFrameProvider
    from .ledger import EventLedger, EventLedgerError
    from .vlm_auditor import RuleBasedEventReviewer, build_box_score_reviewer

__all__ = [
    "EventLedger",
    "EventLedgerError",
    "TechnicalStatisticsEngine",
    "RuleBasedEventReviewer",
    "build_box_score_reviewer",
    "VideoEventFrameProvider",
    "InMemoryEventFrameProvider",
]

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "EventLedger": (".ledger", "EventLedger"),
    "EventLedgerError": (".ledger", "EventLedgerError"),
    "TechnicalStatisticsEngine": (".engine", "TechnicalStatisticsEngine"),
    "RuleBasedEventReviewer": (".vlm_auditor", "RuleBasedEventReviewer"),
    "build_box_score_reviewer": (".vlm_auditor", "build_box_score_reviewer"),
    "VideoEventFrameProvider": (".frame_provider", "VideoEventFrameProvider"),
    "InMemoryEventFrameProvider": (".frame_provider", "InMemoryEventFrameProvider"),
}

_SUBMODULES: set[str] = {
    "benchmark_dataset",
    "engine",
    "frame_provider",
    "ledger",
    "vlm_auditor",
}


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MAP:
        module_name, attr_name = _EXPORT_MAP[name]
        module = importlib.import_module(module_name, package=__name__)
        attr = getattr(module, attr_name)
        globals()[name] = attr
        return attr
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", package=__name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__) | _SUBMODULES)
