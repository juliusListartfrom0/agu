# TASK-0258 local acceptance aggregation — 2026-08-23

This receipt records the repository-local acceptance aggregation requested
after the decision to skip Apple Developer Program work. It is a local
verification receipt only, not a P2/P3/P4/P5 authorization or production
completion receipt.

## Command

```text
./.venv/bin/python scripts/task0258_local_acceptance.py --json
```

The command combines four bounded checks:

1. the Endpoint Security capability probe;
2. the review-only synthetic local simulation;
3. the exact local P3 static authorization-graph replay selection; and
4. the P4 admission-guard test with the synthetic-only path.

The report schema is
`agu.task0258-local-acceptance-report.v1`. The command-set SHA-256 for this
run is:

```text
7110fc188083d3c173b36ada18c180f427ccfcd25b83ad61a09a5f244981ee21
```

## Observed result

- `local_acceptance_passed=true`;
- TASK-0258 focused tests: `338 passed`;
- P3 review-only replay: `7 passed, 43 deselected`;
- P4 admission guard: `1 passed`;
- canonical full suite: `2263 passed, 5 skipped, 15 warnings`;
- Harness verification: passed;
- capability probe: `compile_ok=true`, `signature_kind=adhoc`, no Endpoint
  Security entitlement, no user approval, no kernel read-isolation attestation,
  `status=blocked_external_authorization`;
- simulation: `evidence_class=review_only_synthetic`,
  `finalization_verified=true`, `production_capability=false`,
  `p5_ready=false`.

The new `real_validation_preflight` section is also non-authorizing. With the
current probe it reports these blockers:

```text
P3: trusted_team_signature, endpoint_security_entitlement,
    external_user_approval, kernel_read_isolation_attestation,
    os_enforced_review_sandbox,
    exact_sha_v2_rerun_authorization
P4: all P3 blockers plus authorized_module_a_run
```

This makes the next real-validation prerequisites explicit without treating a
local probe, a synthetic receipt, or the local orchestration test as
production authority.

## Authority boundary

The report is intentionally `evidence_class=local_acceptance_only` and fixes
`production_capability=false`, `p5_ready=false`, and
`authorization_issued=false`. Its authoritative status projection remains:

```text
P2 = blocked_external_authorization
P3 = review_only_only
P4 = synthetic_only
P5 = not_ready
```

Therefore this work completes the remaining local P2 controls and the local
P3/P4 replay/guard verification, but it does not claim a real signed System
Extension, Endpoint Security observation, exact-SHA production rerun
authorization, authorized Module-A run, or P5 product evidence.
