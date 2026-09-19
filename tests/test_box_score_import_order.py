"""Regression tests for import ordering and public API compatibility of app.analysis.box_score."""

from __future__ import annotations

import subprocess
import sys
import textwrap


def _run_python_snippet(snippet: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(snippet)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_import_official_inference_then_box_score() -> None:
    """Verifies that importing official_inference first does not crash on box_score circular import."""
    proc = _run_python_snippet(
        """
        import app.analysis.official_inference
        import app.analysis.box_score
        from app.analysis.box_score import (
            EventLedger,
            EventLedgerError,
            TechnicalStatisticsEngine,
            RuleBasedEventReviewer,
            build_box_score_reviewer,
            VideoEventFrameProvider,
            InMemoryEventFrameProvider,
        )

        assert EventLedger is not None
        assert issubclass(EventLedgerError, Exception)
        assert TechnicalStatisticsEngine is not None
        assert RuleBasedEventReviewer is not None
        assert callable(build_box_score_reviewer)
        assert VideoEventFrameProvider is not None
        assert InMemoryEventFrameProvider is not None
        """
    )
    assert proc.returncode == 0, f"Import failed with stderr:\n{proc.stderr}"


def test_import_box_score_then_official_inference() -> None:
    """Verifies that importing box_score first also works seamlessly."""
    proc = _run_python_snippet(
        """
        import app.analysis.box_score
        import app.analysis.official_inference
        from app.analysis.box_score import (
            EventLedger,
            EventLedgerError,
            TechnicalStatisticsEngine,
            RuleBasedEventReviewer,
            build_box_score_reviewer,
            VideoEventFrameProvider,
            InMemoryEventFrameProvider,
        )

        assert EventLedger is not None
        assert issubclass(EventLedgerError, Exception)
        assert TechnicalStatisticsEngine is not None
        assert RuleBasedEventReviewer is not None
        assert callable(build_box_score_reviewer)
        assert VideoEventFrameProvider is not None
        assert InMemoryEventFrameProvider is not None
        """
    )
    assert proc.returncode == 0, f"Import failed with stderr:\n{proc.stderr}"


def test_action_owner_review_sheets_module_import() -> None:
    """Verifies that scripts.export_action_owner_review_sheets can be imported without circular import."""
    proc = _run_python_snippet(
        """
        from scripts.export_action_owner_review_sheets import _select_temporal_observations
        assert callable(_select_temporal_observations)
        """
    )
    assert proc.returncode == 0, f"Import failed with stderr:\n{proc.stderr}"


def test_box_score_public_exports_compatibility() -> None:
    """Verifies from app.analysis.box_score import all public symbols works and __all__ is accurate."""
    from app.analysis import box_score
    from app.analysis.box_score import (
        EventLedger,
        EventLedgerError,
        InMemoryEventFrameProvider,
        RuleBasedEventReviewer,
        TechnicalStatisticsEngine,
        VideoEventFrameProvider,
        build_box_score_reviewer,
    )

    expected_symbols = {
        "EventLedger",
        "EventLedgerError",
        "TechnicalStatisticsEngine",
        "RuleBasedEventReviewer",
        "build_box_score_reviewer",
        "VideoEventFrameProvider",
        "InMemoryEventFrameProvider",
    }

    assert expected_symbols.issubset(set(box_score.__all__))
    assert EventLedger is not None
    assert issubclass(EventLedgerError, Exception)
    assert TechnicalStatisticsEngine is not None
    assert RuleBasedEventReviewer is not None
    assert callable(build_box_score_reviewer)
    assert VideoEventFrameProvider is not None
    assert InMemoryEventFrameProvider is not None
