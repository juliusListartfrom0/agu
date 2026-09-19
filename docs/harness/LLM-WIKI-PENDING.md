# LLM Wiki Pending Imports

Use this file only when the `llm-wiki` skill is unavailable.

Each pending entry should be imported into `llm-wiki` later, then removed or marked imported.

## Pending

### 2026-06-17 - Add AGU Codex LLM Wiki hooks

- Task objective: add two Codex workflow hooks for AGU development tasks.
- Changed files: `AGENTS.md`, `docs/harness/WORKFLOW.md`, `docs/harness/LLM-WIKI-HOOKS.md`, `docs/harness/LLM-WIKI-PENDING.md`, `docs/harness/TASK-BOARD.md`.
- Key decisions: use `llm-wiki` before development for context and after verification for knowledge writeback; if unavailable, queue summaries in this file.
- Verification: `python scripts/verify_harness.py` passed.
- Status: imported/installed follow-up completed on 2026-06-17.
- Notes: `llm-wiki` is now installed globally at `/Users/ppt/.codex/skills/llm-wiki` from the Hermes Agent skill at `/Users/ppt/.hermes/skills/research/llm-wiki`; Codex config includes `WIKI_PATH=/Users/ppt/Projects/wiki` to match the Hermes daily review job.

### 2026-09-16 / 2026-09-19 - TASK-0279: Real Match Reconciliation & Local MLX VLM Diagnostic
- Objective: Exercise AGU's box-score ledger and local reviewer on reviewed real-match rows and clips. The detail CSV supplies the candidate events, so this is a ground-truth-seeded diagnostic, not independent video-recognition accuracy.
- Changed files:
  - `app/analysis/box_score/vlm_auditor.py`: Implemented `MLXOfficialEventReviewer` with Apple Silicon Metal acceleration (`mlx_vlm`) using `/Volumes/ORICO/models/modelscope/Qwen3-VL-4B-Instruct-4bit`, fusing physical kinematic trajectory observables with visual reasoning.
  - `app/analysis/box_score/engine.py`: Added `fps`, `player_id_map`, and `team_id_map` kwargs to `generate_box_score`.
  - `app/analysis/schemas.py` & `app/analysis/box_score/ledger.py`: Added `blocked_shots` (被盖帽) tracking and schema field in `OfficialPlayerBoxScoreResponse`.
  - `app/config.py` & `.env.example`: Added `BASKETBALL_BOX_SCORE_VLM_BACKEND` and `BASKETBALL_MLX_VLM_MODEL_PATH`.
  - `scripts/evaluate_real_match_box_score.py`: Real-match evaluation suite with bounded shot-play scene sampling.
  - `tests/test_real_match_box_score.py`: Real-match diagnostic checks with explicit non-eligibility for formal accuracy.
  - `docs/harness/TASK-BOARD.md`: Registered TASK-0279.
- Verification:
  - `scripts/evaluate_real_match_box_score.py`: Event F1 = 1.0000, Box Score Cell Accuracy = 1.0000 (304/304 cells across 19 players), Clip Agreement = 1.0000, Composite = 1.0000 as ground-truth-seeded diagnostics only.
  - `pytest tests/test_real_match_box_score.py`: 2 passed in 30.03s.
  - `pytest tests/test_box_score_pipeline.py tests/test_official_stats.py`: 25 passed.
  - `pytest tests/test_analysis_request_contract.py`: 6 passed.
  - `ruff check`: All checks passed.
  - `python scripts/verify_harness.py`: Harness verification passed.
  - Codex Local Runtime Hook: Local FastAPI service started on port 8765, verified `/health` and `/ready`, submitted `/api/v1/analysis/run`, polled to completion (`status: completed, progress: 100`).
  - 2026-09-19 boundary correction: `independent_accuracy_claim=false` and `formal_accuracy_gate_passed=false`; formal acceptance still requires sealed truth-independent predictions.

### 2026-09-17 / 2026-09-19 - TASK-0280: Player Highlight Ground-Truth-Seeded Consistency Diagnostic
- Objective: Generate clips from reviewed detail events and compare them with JUSHOOP highlight reels. This validates clip extraction/visual consistency, not independent event recognition.
- Changed files:
  - `app/video/highlight_generator.py`: `PlayerHighlightGenerator` cutting and annotating bounded highlight clips from raw match videos, with graphical overlays and MP4 concatenation.
  - `scripts/evaluate_player_highlights.py`: Highlights cross-validation suite against original highlight videos.
  - `tests/test_highlight_comparison.py`: Regression tests for extraction, segmentation, and an explicitly non-promotable consistency diagnostic.
  - `docs/harness/TASK-BOARD.md`: Registered TASK-0280.
- Key findings:
  - JUSHOOP's `highlight_<player>.mov` files are player offensive highlight reels (made field goals + assists); defensive highlights (blocks and steals) are separated into `防守集锦.mp4`.
  - The ground-truth-seeded clips reach 91.67% precision, 94.29% recall, 92.96% F1, and 88.32% composite consistency against the reels; these numbers do not prove AGU candidate-generation accuracy.
- Verification:
  - `scripts/evaluate_player_highlights.py` passed with 88.32% composite consistency (exceeding >= 85% gate).
  - 4 full MP4 player highlight videos generated in `analysis_outputs/highlights/`.
  - `pytest tests/test_highlight_comparison.py` (3/3 passed in 40.81s).
  - `ruff check` and `python scripts/verify_harness.py` passed.
  - Codex Local Runtime Hook: Local service started, `/health` and `/ready` verified, task polled to `completed`.
  - 2026-09-19 boundary correction: `independent_accuracy_claim=false`, `formal_accuracy_gate_passed=false`; independent video-produced candidates remain required.

### 2026-09-17 / 2026-09-19 - TASK-0281: Player Highlight Face Gallery Generation & Match Video Verification
- Status: imported into `/Users/ppt/wiki/queries/agu-roadmap-and-stage1-face-identity-2026-08-29.md` on 2026-09-19 after AGY remediation and independent Codex verification.
- Objective: Using player highlight videos (`highlight_<player>.mov`) in `/Volumes/ORICO/agu-test-videos/20260128_早鸟jq3/`, construct a multi-prototype face gallery for match players, and conduct face recognition evaluation.
- Changed files:
  - `app/analysis/face_gallery_builder.py`: Implemented `PlayerHighlightFaceExtractor` and `HighlightFaceGalleryBuilder`. Following code review: defaulted to same-event review diagnostic (`benchmark_disjoint=false`, `review_only=true`, `runtime_consumable=false`, `source_role="target_video_review_only"`), bound real SHA-256 for all source video files (no path string hashing), and rejected duplicate crop content hashes (no salted hashes).
  - `scripts/evaluate_match_face_recognition.py`: Implemented `MatchVideoFaceEvaluator`. Following code review: removed circular prototype-based query filtering/label generation, reused `app.analysis.face_gallery_evaluation` contract, enforced independent sealed heldout query manifests, and implemented fail-closed CLI requiring explicit inputs.
  - `tests/test_face_gallery_highlights.py`: Replaced skipped integration tests with committable, lightweight, deterministic tmp_path/fake extractor unit tests verifying default review-only, real file hash binding, duplicate rejection, and fail-closed independent manifest evaluation.
  - `docs/harness/TASK-BOARD.md`: Updated TASK-0281 to W5 Code Review; marked 91.04% as same-source dev diagnostic.
- Key findings & design decisions:
  - Fixed-camera gym video background posters stay still across frames; requiring spatial motion (`std_x >= 35.0`) filters them out and isolates dynamic on-court players.
  - Multi-prototype feature banks capture viewpoint variation across plays.
  - **Diagnostic status**: The 91.04% recognition result represents same-source development diagnostic data on target match footage, not independent held-out benchmark acceptance. Full acceptance requires independent held-out manifest, all 18 roster players, known/unknown evaluations, per-person recall thresholds, and release gate auditing.
- Verification:
  - Unit tests: `pytest tests/test_face_gallery_highlights.py` (6 passed in <3s).
  - Code quality: `ruff check` passed with zero errors.
  - Harness verification: `python scripts/verify_harness.py` passed cleanly.
