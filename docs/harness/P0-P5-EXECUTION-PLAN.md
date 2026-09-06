# AGU P0–P5 Execution Plan

> 2026-09-06 navigation update: the user authorized a no-Apple replan.
> Future delivery planning is in [P2N–P5N / noapple-v1](P0-P5-NOAPPLE-PLAN-20260906.md).
> The historical phase requirements and unchecked gates below are preserved;
> the new plan is not an Endpoint Security attestation or a completion receipt.

This plan tracks the user-authorized sequence for TASK-0258 and the broader
AGU readiness gates. Each phase is isolated on a short-lived `codex/agu-pN`
branch, verified before commit, pushed to `origin`, merged into `main`, and
then verified and pushed again. A phase does not authorize the next phase's
model execution or readiness transition.

## Current operating decision (2026-08-22)

- Continue repository-local implementation, review-only synthetic scenarios,
  capability probing, pytest, and Harness verification while Apple Developer
  Program access is unavailable.
- Treat the no-sudo ad-hoc Endpoint Security probe and all synthetic contexts as
  diagnostics only. They must not mint a kernel read-isolation attestation,
  user-approval evidence, a v2 rerun authorization, or a product result.
- P1 is closed at the exact target `46c35e6` by the sealed independent
  `Critical=0 / Required=0` receipt in the TASK-0258 temporal-canary spec.
  Keep P2 open because it still requires a real Endpoint Security entitlement,
  external approval, and authenticated kernel observation. Keep P3/P4/P5 and
  readiness incomplete until those gates are satisfied.
- The exact external handoff procedure is recorded in
  [`TASK-0258-EXTERNAL-UNBLOCK-CHECKLIST.md`](TASK-0258-EXTERNAL-UNBLOCK-CHECKLIST.md).

## Phase gates

### P0 — Working-tree and state convergence

- [x] Preserve the existing TASK-0258 v2 implementation as the baseline.
- [x] Fix scoped Ruff/import issues and maintenance-script absolute paths.
- [x] Synchronize task board, TASK-0258 artifacts, and wiki state.
- [x] Verify focused tests, Harness, Ruff, format, and diff checks.

### P1 — Independent implementation review

- [x] Review the exact current implementation from a different fresh context.
- [x] Verify implementation-scope baseline/delta, review inputs, resource policy,
      and `Critical=0 / Required=0`.
- [x] Seal the amended implementation-review receipt in
      `docs/specs/TASK-0258-temporal-canary/fresh-context-review-receipt-2026-08-22.md`.
- [x] Fresh-review target was `codex/agu-p1-remediation-2@46c35e6` against
      `c5157f2`, with 46 changed files and diff SHA
      `3a962603f008ec2214c9cb8c324c48f1c3471b6bcacd8e957199920c0c62f488`;
      the exact independent sealed `Critical=0 / Required=0` receipt is recorded.
- [x] Remediate the repository-local receipt, replay, path, bootstrap, worker,
      and review-only loader findings; current focused suite is 280 passed and
      full suite is 2,148 passed, 5 skipped, 15 warnings. The review-only JSON
      loaders now reopen bounded temporary files through descriptor-relative
      no-follow reads and reject symlinked temporary parents. Run-history marker
      append now validates the authorization SHA before constructing any lock
      path, and all v2 lock acquisition creates/opens a regular lock file
      without following a lock-path symlink. Candidate receipt-bundle sealing
      now reopens the candidate under the output-root lock, holds a distinct
      bundle-parent lock, uses the fixed authorization-bound stage basename,
      and reopens the published bundle. Result and postverification-failure
      directory sealing now uses authorization-bound fixed stages and reopens
      exact member coverage after rename; terminal publication now checks the
      candidate-present, mutually-exclusive topology under the root lock before
      creating any stage. Candidate publication now validates the candidate gate
      itself, binds its exact rerun authorization SHA to a fixed stage name, and
      checks candidate/terminal occupancy under the root lock before creating
      any stage. The pipeline preflight now cross-binds candidate-gate
      authorization/admission/history receipts to the actual admission and
      completion bytes, requires the bundle and result to share the same tuple
      and candidate-member receipts, and rejects mismatches before registry or
      output writes. The pipeline entry now refuses production execution
      unless an external admission issuer is present; temporary end-to-end
      tests must opt into an explicit synthetic-only context. Run-history marker append now also binds the new marker's
      authorization, run identity, root/nonce, and predecessor receipt to the
      durable ledger head under the registry lock. Registry replay now opens
      the directory once and reads members relative to an `O_NOFOLLOW` FD,
      rejecting non-JSON residue and symlinked members. The review-only candidate
      bundle loader now requires an absolute `candidate_v2` directory and
      replays its exact ten member receipts, rejecting candidate drift. The
      review-only admission loader now replays claim/admission/completion
      receipt edges and physical CAS; the terminal loader replays exactly one
      result/failure topology and binds it to history, admission, bundle, and
      candidate-member receipts. The canonical JSON loader restores fixed
      provider iteration order only after canonical-byte validation. Candidate
      bundle replay also validates `candidate_gate.json` and terminal replay
      binds its trust-spine provider slots. The
      local read-isolation policy↔attestation binder now checks the exact
      policy/provider/worker tuple, deny-before-allow matching, unique longest
      policy rows, fixed inherited-FD rows, and returned file identity; it
      validates provider output only and cannot mint kernel evidence, and the
      verification-attempt validator invokes it before accepting a worker
      attempt. The review-only capabilities module now also reopens both
      canonical policy and attestation files through the bounded no-follow
      loader and returns an opaque cross-bound review object; this remains
      diagnostic-only and cannot issue production authorization. The
      verification-attempt loader now reopens a complete canonical attempt
      artifact and invokes its nested read-isolation gate before returning an
      opaque review-only object. A review-only trust-spine binder now binds
      that attempt to the loaded admission/history/authorization and output
      root physical CAS. A review-only no-write preflight now reopens the
      output-root and registry identities, rejects reserved output/stage
      residue and bundle-path aliases, and returns only a diagnostic write
      plan; it cannot issue production authorization. The
      review-only implementation-approval loader now reopens the sealed
      amendment approval through the bounded canonical/no-follow JSON boundary,
      replays the parent approval and its three exact spec files, the amendment
      file, the Critical/Required 0/0 fresh review, and the implementation-scope
      baseline/root CAS, then returns only an opaque diagnostic artifact; it
      does not issue rerun authorization. The review-only amended-
      implementation-review loader now binds the implementation-review and
      fresh-review receipts, current closed review inputs/outputs, scope delta,
      governance observation, and Critical/Required 0/0 without issuing
      authority. The review-only rerun-authorization loader now binds that
      review object, exact approval receipts, static-input contract, fixed
      operation list, output-root/candidate-bundle absence, and registry
      identity; it also remains diagnostic-only. The
      review-only static-input loader now replays the complete parent plan and
      TASK-0257 receipt graph, including all ordered JPEG/source-video/checkpoint
      receipts, computes the caller-frozen projection, and returns an opaque
      `production_capability=false` wrapper. Its review-only replay entry point
      reopens the plan and replays the full parent graph again on every use; it
      does not authorize a run. The authorization replay now has a separate
      review-only entry point that requires this per-use static replay before
      binding the exact three-hash contract. Matching run-admission and terminal
      review loaders now apply the same replay before accepting their
      static-input-bound receipt bytes.
      The verified bootstrap launcher now performs a standard-library-only
      pre-import validation, builds the fixed three-row runtime path, and only
      then imports the sealed core; a local integration test exercises the real
      `-P -S /dev/fd/203` and FD `202/203` path. This remains local evidence,
      not an OS-enforced sandbox or kernel attestation.
      repeatable
      repository-local simulation command now passes the synthetic discovery
      and review state machine, parses a C-shaped Endpoint Security event stream
      with clean finalization, and explicitly returns `p5_ready=false`.
      The simulation canonicalizes macOS temporary paths before binding the
      no-follow synthetic context, so the system `/var` alias cannot create a
      false local failure while user-controlled symlinked ancestors remain
      rejected.
      The read-only `inspect_endpoint_security_transcript.py` handoff command
      validates a real transcript's finalization and reports only
      `valid_diagnostic_transcript`; it cannot create P2/P5 evidence.
      The pipeline now reopens the published candidate bundle under its distinct
      bundle lock through a bounded regular-file/no-follow descriptor before
      binding its file receipt into the result.
      The diagnostic `fs_usage` transcript parser now applies the v2 read-event
      row and UTF-8 byte caps before retaining parsed events, and its harness
      bounds diagnostic pipe capture; this is a local
      resource bound only and cannot mint kernel read-isolation evidence.
      The worker subprocess runner now rejects non-list argv, embedded NULs,
      and non-positive/non-integer timeouts before spawning; environment
      isolation and process-group cleanup remain local evidence only. The
      fs_usage audit entry point reuses the same launch validator, sanitized
      environment, and new-process-group boundary, and kills/reaps the worker
      group on timeout before parsing diagnostics.
      The fs_usage audit harness now drains diagnostic pipes while retaining
      at most the shared byte cap, propagates malformed-input and background
      iterator failures to the main caller, rejects unfinished drain threads,
      and fails closed on overflow; this remains a diagnostic resource bound,
      not kernel evidence.
      The fs_usage audit entry point now also starts the diagnostic observer in
      its own process group and terminates/reaps both observer and worker on
      observer-start, drain-cleanup, and worker-timeout failures; this remains
      local cleanup evidence only.
      Its CLI now reads the policy through the bounded no-follow file reader
      and writes any future provider output with no-clobber atomic JSON; a
      symlinked policy or output cannot cross that diagnostic boundary.
      The Endpoint Security capability probe now rejects entitlement claims
      from adhoc/unknown signatures and canonicalizes the selected artifact
      before strict codesign inspection. Its C client uses strict PID parsing,
      no-follow/exclusive output creation, bounded fork/pidversion lineage,
      path-truncation rejection, JSON escaping, strict decimal PID/timeout
      parsing, target EXIT handling, bounded default client lifetime, exact
      notify-result serialization, and fail-closed `seq_num`/`global_seq_num`
      gap detection; successful transcript finalization also flushes and
      `fsync`s the descriptor before close; the Python side now has a strict,
      bounded JSONL diagnostic parser that requires a clean finalization row,
      verifies event-row/byte counts, rejects duplicate fields, malformed
      result projections, invalid paths, retained-row sequence regressions, and
      rows over the C-aligned 512-byte single-row cap; it remains
      diagnostic-only and cannot mint an attestation. SDK
      compilation remains local evidence only.
      Diff-scoped Ruff over the TASK-0258 Python change set passes; a full
      repository Ruff audit still reports 52 pre-existing findings outside
      this scope and is not silently broadened into this phase.
- [x] Close the follow-up publication-boundary findings locally: public
      candidate-bundle replay is descriptor-only; bundle-parent identity is
      checked before and after publication/replay; candidate/result/failure
      topology validation is descriptor-relative; and generation staging keeps
      a stable stage FD for nested member writes, identity checks, publication,
      and cleanup. The latest CLI and bootstrap remediation additionally keeps
      candidate/result receipt reads under one stable output-root transaction,
      binds terminal locking to the stable output-parent FD, requires direct
      FD203 bootstrap execution, validates physical runtime import roots before
      and after dispatch, and fails closed on unprovable stage-FD cleanup.
      Current evidence is 318 focused TASK-0258 tests and 2,186 full-suite
      tests, with Harness/Ruff/local-service/simulation/probe checks passing.
      This remains local review-only evidence.
- [x] Remediate the persistent lock-leaf identity boundary: `FlockHandle`
      records the opened leaf device/inode, revalidates it through the stable
      parent descriptor, and rejects missing, replaced, or non-regular leaves.
      Descriptor-relative acquisition refuses implicit `O_CREAT` recreation;
      publication and registry initialization provision persistent locks
      explicitly. The unlink/recreate regression and full TASK-0258 suite pass.
      Current evidence is 318 focused TASK-0258 tests and 2,186 full-suite
      tests, with Harness/Ruff/simulation/probe checks passing. This remains
      local review-only evidence; P1 is now closed by the later sealed receipt,
      while P2 remains open.
- [x] Harden the post-review candidate replay boundary: all ten candidate
      members are path-specific schema-validated, canonical JSON/JSONL checked,
      and bound to attempt resource-log receipts/counters; verification
      embedding/attempt validators verify internal artifact hashes; review
      locks use stable parent-directory FDs; candidate-published marker
      receipts are compared with the bundle; and candidate gate history is
      checked against the pre-publication history prefix. The follow-up target
      `5549408` additionally binds candidate-gate verification/producer-chain
      receipts to candidate bytes, binds held locks to their parent-directory
      identities, proves bootstrap execution is tied to FD203, and requires
      complete allowed-read/event coverage. The follow-up `313582b` binds
      registry writes to the exact held directory FD and rejects caller-selected
      output locks; `d8569a8` rejects non-Apple-anchored self-signed artifacts
      in the capability probe. Focused TASK-0258 tests are 297 passed and the
      full suite is 2,165 passed, 5 skipped, 15 warnings. This
      is local evidence only and is not yet an independent sealed review
      receipt.
- [x] Close P1 with the exact-SHA independent sealed `Critical=0 / Required=0`
      receipt. The OS-enforced review-sandbox/Endpoint Security/admission gaps
      remain tracked under P2 and are not satisfied by this receipt.

### P2 — Platform isolation gate

- [x] Run the no-sudo Endpoint Security capability probe: SDK/build available,
      but the temporary client is only ad-hoc signed and lacks the required
      entitlement; the probe correctly remains fail-closed. The client also
      passes strict `clang -Wall -Wextra -Werror` syntax compilation and has a
      bounded timeout/target-exit shutdown path and fail-closed notification
      sequence/result capture and durable transcript finalization. Once a signed
      executable or `.systemextension` exists, pass it explicitly with
      `scripts/task0258_endpoint_security_capability.py --signed-artifact
      <path> --json`; the default probe intentionally continues to inspect its
      temporary compile.
- [x] Record the local-only P2 handoff on `codex/agu-p2-platform-gate`:
      `docs/specs/TASK-0258-temporal-canary/p2-local-validation-2026-08-22.md`.
      It confirms the diagnostic/synthetic boundary and records the exact
      external authorization blocker; it is not a P2 completion receipt.
- [x] Refresh the repository-local P2 receipt on 2026-08-23:
      `docs/specs/TASK-0258-temporal-canary/p2-local-verification-2026-08-23.md`.
      The latest focused TASK-0258 suite is `338 passed` and the latest full
      suite is `2263 passed, 5 skipped, 15 warnings`; the unified local
      acceptance report also passes. The capability probe and simulation remain
      fail-closed with no entitlement, approval, or kernel attestation. The
      signed-artifact probe also rejects symlinked parent paths, and the
      read-only host check reports `systemextensionsctl list` → `0 extension(s)`.
      This is still local evidence, not the platform gate.
- [x] Add the bounded local acceptance aggregator
      `scripts/task0258_local_acceptance.py` and its contract tests. It runs
      the diagnostic probe, review-only synthetic simulation, P3 graph replay,
      and P4 admission guard under one command-set hash. Its report is fixed to
      `evidence_class=local_acceptance_only`, `production_capability=false`,
      `p5_ready=false`, and `authorization_issued=false`; it cannot issue P2,
      P3, P4, or P5 authority. See
      `docs/specs/TASK-0258-temporal-canary/local-acceptance-2026-08-23.md`.
- [x] Add the non-authorizing P3/P4 real-validation preflight to the local
      acceptance report. It keeps P3 blocked on platform evidence (including
      the OS-enforced review sandbox) plus exact-SHA rerun authorization, and
      keeps P4 additionally blocked on an authorized Module-A run, even if a
      future capability probe is ready.
- [x] Add the local System Extension handoff preflight:
      `scripts/validate_task0258_system_extension_layout.py` checks only the
      future `.systemextension` bundle layout and, when given
      `--host-application`, its `.app/Contents/Library/SystemExtensions/`
      nesting. It emits `evidence_class=layout_only`/
      `production_capability=false`. It is useful for catching packaging
      errors before external signing, but it does not verify a signature,
      entitlement, user approval, or kernel evidence and cannot close P2.
- [x] Verify the repository-local FD/Worker and diagnostic read-isolation
      controls; the bounded selection passed `77` tests. This covers the
      fixed `202/203` descriptor map, no-follow/canonical reopen, local
      process cleanup, parser bounds, and policy binding.
- [ ] Complete the OS-enforced FD review sandbox and authenticated macOS
      Endpoint Security/syscall read-isolation observation. The local
      bootstrap and cleanup proof is not an OS/kernel attestation.
- [ ] Prove model-visible reads are logged and receipt-bound by an external
      authenticated kernel provider. The Python `fs_usage` parser and
      caller-supplied verified-row builder fail closed and cannot mint this
      evidence.

### P3 — Explicit v2 run authorization

- [x] Exercise local review-only replay of the exact authorization graph; it
      returns `production_capability=false` and does not consume a run.
- [x] Record the P3 local review-only validation on
      `codex/agu-p3-review-only-audit`:
      `docs/specs/TASK-0258-temporal-canary/p3-review-only-validation-2026-08-22.md`.
      The focused graph checks pass, but this is not an exact-SHA production
      authorization and does not permit P4.
- [x] Exercise the guarded v2 orchestration with the explicit
      `synthetic_test_only` context in a temporary directory; malformed and
      unauthorized paths remain zero-write, and the synthetic path completes
      only diagnostic candidate/bundle/result assertions.
- [ ] Issue a separate exact-SHA v2 rerun authorization.
- [ ] Keep Module B, runtime, promotion, readiness, and blind inference false.

### P4 — One guarded Module-A v2 run

- [x] Verify the P4 admission guard on
      `codex/agu-p4-admission-guard-audit`:
      `docs/specs/TASK-0258-temporal-canary/p4-admission-guard-validation-2026-08-22.md`.
      Unauthorized production invocation fails before filesystem writes; this
      is a guard audit, not a P4 run or result.
- [x] Run the local synthetic-only end-to-end orchestration test; it creates no
      retained production artifact and does not consume production authority.
- [ ] Execute exactly one authorized producer/verification pipeline.
- [ ] Publish either `verified_result_v2` or a canonical `terminal_failure_v2`.
- [ ] Verify post-publication receipts and preserve the v1 boundary.

### P5 — Product evidence readiness

- [x] Record the dated readiness audit at
      `docs/specs/TASK-0258-temporal-canary/p5-readiness-audit-2026-08-22.md`.
      This is an open-gate audit only; it does not complete P5.
- [ ] Close a rights-cleared, production-distinct continuous source.
- [ ] Complete independent label-hidden causal evidence.
- [ ] Reach per-source held-production precision and recall of at least 0.85.
- [ ] Close the independent-VLM evidence path before any runtime promotion.

## Branch and verification contract

Every phase must record its branch, commit, remote push, merge commit, and
post-merge `main` verification in `docs/harness/TASK-BOARD.md`. The canonical
Python runtime is `.venv/bin/python`. No generated media, datasets, model
weights, secrets, or unverified result artifacts may be committed.
