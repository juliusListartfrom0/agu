"""Isolated optional OCR. Do not import PyAV or the MCP server in this process."""

from __future__ import annotations

import json
import struct
import sys


def _read(reader, image, cv2):
    small = max(image.shape[:2]) <= 400
    results = []
    for scale in (1, 2, 3) if small else (1,):
        attempt = image if scale == 1 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        result = reader.read(attempt)
        if result is not None:
            results.append(result)
        if len(results) > 1:
            break
    pairs = {(r.left_score, r.right_score) for r in results}
    if len(pairs) != 1:
        return dict(display=None, confidence=None, reason="conflict" if pairs else "unreadable")
    return dict(
        display=list(pairs.pop()),
        confidence=min(r.confidence for r in results),
        reason="multi_scale" if len(results) > 1 else "single_scale",
    )


def main():
    try:
        import cv2
        import numpy as np

        from app.analysis.scoreboard_ocr import build_scoreboard_ocr_reader

        reader = build_scoreboard_ocr_reader("rapidocr")
    except ImportError:
        print(json.dumps(dict(status="ocr_extra_unavailable", reads=[])))
        return
    rows = []
    while header := sys.stdin.buffer.read(8):
        w, h = struct.unpack(">II", header)
        if not 1 <= w <= 1280 or not 1 <= h <= 720 or len(rows) >= 12:
            raise ValueError("invalid OCR input")
        rgb = np.frombuffer(sys.stdin.buffer.read(w * h * 3), dtype=np.uint8).reshape(h, w, 3)
        rows.append(_read(reader, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2))
    print(json.dumps(dict(status="complete", reads=rows), allow_nan=False))


if __name__ == "__main__":
    main()
