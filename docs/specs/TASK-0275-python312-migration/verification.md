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

## 2026-09-06 automation follow-up

The service CI still installed only `service,dev` into the runner's global Python,
while the harness requires `.venv/bin/python`. A clean runner therefore lacked
the canonical environment and the full optional/test dependency set. Corrected
the service job to read `.python-version`, use pinned uv 0.10.12, install with
`uv sync --locked --all-extras`, and execute every verification command with
`.venv/bin/python`. The framework compatibility matrix remains unchanged.
The setup action is pinned to the commit documented in the
[official uv GitHub Actions guide](https://docs.astral.sh/uv/guides/integration/github/).

Added `tests/test_ci_environment.py` to guard the interpreter source, locked extras
installation order, and canonical verification commands. The regression failed
before the workflow correction and passed afterward; the focused CI/harness run
reported `4 passed`. The new test also passes the full configured Ruff rules.

Follow-up verification passed:

- Python 3.12.12; locked sync check: 176 resolved / 138 installed packages,
  no changes required; `pip check`: no broken requirements.
- `pip_audit`: no known vulnerabilities; unpublished local package not auditable.
- `.venv/bin/python scripts/verify_harness.py --run-tests`: passed (this wrapper
  suppresses successful pytest output, so no new exact test count is claimed).
- Open-source smoke, CLI/plugins/public benchmark, CI Ruff gate, and selected
  three-file mypy gate: passed.
- FastAPI `/health` and `/ready`: HTTP 200. The VLM-off, 60-frame example task
  completed at 100%, `error=null`, 44 records, schema 1.0, three completed pipeline
  stages, and zero plugin discovery errors. The temporary service was stopped.

Context source: the pre-development Wiki hook read `agu-current-state` and the
existing migration log. This is local environment/automation validation, not a
new recognition-accuracy, production-data, or independent-evidence acceptance.
No Apple Developer authorization or signing is required by this migration.
Remote GitHub Actions has not been dispatched, and a clean Ubuntu installation
has not been executed here; remote runner success remains unverified.
