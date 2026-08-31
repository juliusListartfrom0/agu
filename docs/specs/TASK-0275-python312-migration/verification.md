# TASK-0275 Python 3.12 migration verification

Date: 2026-08-31

## Environment

- `.python-version`: `3.12.12`
- `.venv/bin/python`: Python `3.12.12`
- `uv.lock`: 176 resolved packages; `uv sync --locked --all-extras` completed
- Previous Python 3.11 environment was retained as the same-disk rollback directory
  `.venv-py311-backup-20260831`; no model, dataset, video, output, or `.env` was deleted.

## Dependency and package checks

Passed:

- `uv lock --check`
- `uv sync --locked --all-extras --check`
- `.venv/bin/python -m pip check`
- `.venv/bin/pip-audit --progress-spinner off` — no known vulnerabilities; the local
  `agu-basketball` package is not published on PyPI and was reported as skipped.
- Imports for FastAPI, Uvicorn, OpenCV, NumPy, Torch, torchvision, SciPy, scikit-learn,
  pandas, scikit-image, Ultralytics, RF-DETR, RapidOCR, MLX VLM/Whisper, and AGU modules.
- MPS availability: `True`.
- Local YuNet/SFace adapter, R(2+1)D checkpoint, and YOLO checkpoint load smoke.
- `agu --version` and `agu plugins doctor` — all built-in plugins available, no discovery errors.
- `python -m build` — sdist and wheel built successfully.

The service smoke initially revealed that Ultralytics auto-installed `lap`. `lap>=0.5.12`
is now declared in the `service` and `tracking-ultralytics` extras and sealed in `uv.lock`;
the final service smoke emitted no auto-update log.

## Automated verification

Passed:

- Focused migration/regression tests: `106 passed` before environment rebuild.
- Full suite under Python 3.12.12: `2317 passed, 5 skipped, 15 warnings`.
- `scripts/verify_harness.py`.
- `scripts/verify_harness.py --run-tests`.
- `python -m compileall -q app scripts tests`.
- CI lint gate: `python -m ruff check --select E9,F63,F7,F82 app scripts tests`.
- `git diff --check`.

The 15 pytest warnings are non-failing Starlette/httpx deprecation and synthetic
single-label scikit-learn metric warnings. A repository-wide non-gating Ruff audit still
contains older style findings outside this migration; the CI lint gate and all tests pass.

## FastAPI runtime hook

Passed on loopback port 8765:

- `GET /health`: HTTP 200, `{"status":"ok"}`.
- `GET /ready`: HTTP 200, `{"status":"ready"}`.
- `POST /api/v1/analysis/run` with `examples/lebron_shoots.mp4`, VLM off, no video output,
  non-segmented, `max_frames=60`: accepted as `pending`, then completed.
- Final task shape: `status=completed`, `progress=100`, `error=null`, schema `1.0`,
  `record_count=44`, all three pipeline stages completed, plugin discovery errors `0`.

## Scope note

The v3 inference preprocessing contract was not changed. Historical experiment receipts
that describe Python 3.11 or a prior macOS build remain historical evidence and were not
rewritten to claim they ran under Python 3.12.

The post-development Wiki hook was executed. Wiki lint still reports two pre-existing tag
taxonomy errors and eight warnings in unrelated active/raw pages; no unrelated wiki content
was rewritten as part of this migration.
