# Changelog

AGU follows Semantic Versioning while public contracts stabilize. During 0.x,
breaking changes may occur only in minor releases and must include migration
notes. Patch releases remain backward compatible.

## Codex plugin 0.3.0 (unreleased)

- Keep account IDs out of the local MCP score view. The verifier accepts both legacy and revision-local score references. Local reports still contain private review notes.
- Reuse matching installations, protect unrelated marketplaces and require separate media and state roots. Back up and relocate any nested state directory before switching.
- Failed background jobs have a terminal status. Window filtering includes overlapping ranges. Keep duplicate anchors and invalid linked events for review without giving extra credit. Recompute reports after upgrade.

- Added a portable source ZIP, hash-pinned lightweight dependencies, local setup, diagnostics, synthetic demo and uninstall commands.
- The two review skills and 28 local tools are the default. Use `--with-handoff` for operator integrations. The analysis package keeps its own version.
- Migrating from 0.2.0 requires re-registering the marketplace. Keep both original roots and back up the ledger first. See [the guide](docs/workflow-install.md).

## 0.1.0 - 2026-07-13

- Added installable `agu-basketball` package metadata and `agu` CLI.
- Added typed pipeline foundation and versioned output manifest.
- Added plugin discovery, capability metadata, and diagnostics.
- Added public contract benchmark, license/SBOM governance, CI, and community
  release artifacts.
- Preserved the existing FastAPI, CLI, v3 preprocessing, scoreboard, and player
  identity behavior.
