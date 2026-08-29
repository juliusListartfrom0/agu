from __future__ import annotations

from pathlib import Path

import pytest

from scripts.serve_face_gallery_review_pack import serve_review_pack


def test_review_pack_server_rejects_lan_without_explicit_opt_in(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("ok", encoding="utf-8")

    with pytest.raises(ValueError, match="allow-lan"):
        serve_review_pack(tmp_path, host="0.0.0.0", port=8766)


def test_review_pack_server_rejects_missing_index(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="index is missing"):
        serve_review_pack(tmp_path, host="127.0.0.1", port=8766)
