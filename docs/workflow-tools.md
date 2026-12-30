# AGU local MCP · 0.3.0

All 28 tools run through the local stdio server. Each row shows the JSON arguments for one call and the main fields in its structured result. Use the server's `tools/list` or the ZIP's `docs/input-schemas.json` for optional fields, nested types and constraints. Replace uppercase strings with values returned by previous calls. A revision number in these examples is illustrative. Read the current revision before writing.

| Tool | Example arguments | Result and meaning |
| --- | --- | --- |
| `list_media` | `{"folder":"."}` | `paths` relative to the authorized root |
| `create_game` | `{"game":"demo","rules":"assisted-v1"}` | Game, fixed rules and revision. Choose a fresh ID for different rules. |
| `index_video` | `{"game":"demo","path":"first.mkv","period":1,"ordinal":1}` | Background job. Pass an exclusion reason for duplicate sources. |
| `index_status` | `{"job":"JOB"}` | Poll until complete, cancelled or failed. Successful indexing returns digest, frame count and a boolean excluded flag. |
| `claim_window` | `{"game":"demo"}` | `window` with claim, source and frame range or null if busy or exhausted |
| `release_window` | `{"claim":"CLAIM"}` | `released` without coverage credit |
| `locate_frame` | `{"game":"demo","source":"SOURCE","source_seconds":0.3}` | Original frame, PTS and second |
| `evidence_preview` | `{"game":"demo","source":"SOURCE","start":0,"stop":10}` | Sampled JPEG path and frame provenance |
| `evidence_clip` | `{"claim":"CLAIM"}` | Silent clip and `sha256` for submission |
| `evidence_detail` | `{"game":"demo","source":"SOURCE","start":0,"stop":10,"mode":"audio"}` | Job for audio or video. Poll index_status. |
| `scoreboard_candidates` | `{"game":"demo","source":"SOURCE","frames":[2,4]}` | OCR status and reads. Unavailable reads remain unknown. |
| `identity_candidates` | `{"game":"demo","hints":[{"team":"home","source":"SOURCE","actor":"a","first":0,"stop":10,"jersey":"7"}]}` | Candidates and simultaneous conflicts, no binding |
| `save_checkpoint` | `{"claim":"CLAIM","request_id":"draft1","previous":0,"draft":{"reviewer":"review1","next_frame":0,"note":"check clock"}}` | Checkpoint sequence for an unscored draft |
| `resume_review` | `{"game":"demo","request_id":"draft1"}` | Draft and current lease state |
| `submit_window` | `{"claim":"CLAIM","review":{"origin":"codex","reviewer":"review1","disposition":"uncertain","facts":[],"evidence":"SHA"}}` | Revision. Supply expected_checkpoint if a draft exists. |
| `review_receipt` | `{"game":"demo","claim":"CLAIM"}` | Committed, leased or unknown/expired status. Read after timeout. |
| `submit_patch` | `{"claim":"RECHECK","patch":{"reviewer":"review1","origin":"codex","evidence":"SHA","prior_submission":2,"versions":{},"new_frames":[3]}}` | New revision for a recheck. Include versions of every live fact. |
| `revise_event` | `{"game":"demo","expected_version":2,"reviewer":"review1","fact":{"id":"shot1","frame":3,"kind":"shot","state":"pending","reason":"rim obscured"}}` | Revision for an existing fact in its original window |
| `bind_actor` | `{"game":"demo","expected_revision":3,"team":"home","actor":"a","player_id":null,"reason":"ambiguous"}` | Revision. Null removes a binding. |
| `review_summary` | `{"game":"demo"}` | Revision, coverage, blockers, scores and next task |
| `next_review` | `{"game":"demo","kind":"coverage","limit":5}` | Task page and continuation cursor |
| `note_review_task` | `{"game":"demo","expected_revision":3,"task":"TASK","status":"waiting","reason":"need angle"}` | Annotation for this revision. Issues remain open. |
| `review_delta` | `{"game":"demo","view":"history","since":1}` | Bounded page of revisions after the specified version |
| `review_page` | `{"game":"demo","offset":0}` | Window items and next offset |
| `score_gap_review` | `{"game":"demo","final_score":[8,6]}` | Intervals with score differences. No points assigned. |
| `box_score` | `{"game":"demo"}` | Observed counts, minutes evidence and issues. Player IDs are revision-local labels. |
| `review_health` | `{"game":"demo"}` | Local job progress and recent tool timings |
| `export_review` | `{"game":"demo"}` | Private report path, revision, checksums and recount differences |

Use half-open original frame intervals [start, stop). A source is identified by its content digest. A game fixes the rules, period and ordering of each source. A fact keeps its ID across corrections. Its frame, kind, team, anonymous actor, state, outcome and value have distinct meanings. Leave unknown fields unset. Confirmed bindings associate a team and actor with a player. Supply [home, away] only when independently read. Sparse samples, missing sound, candidate identities and score differences cannot certify coverage or events. Preserve receipts when retrying. Exports have `independent_acceptance_passed=false`.

先查 `review_summary`，再用 `next_review` 定位未决事项。所有帧区间含起点、不含终点。更正保留事件 ID 和旧版本。身份未确认时保留匿名标记，未观察到的结果留空。比分顺序为主队、客队。断线先查回执。窗口按区间相交返回。后台作业返回 failed 时请停止轮询并检查原片和目录。导出仅供私下复核。
