# Owner activation — exact minimal change (Phase 3)

Investigated existing workflows; none can be reused compatibly:
- `vincent-reviewed-research.yml` exists only on the divergent native/Gemini
  base, is not on `main` or this branch, and runs frozen-archive tests, not
  cross-system tests. Adding it here would itself require workflow scope.
- `vincent-unified-experiment-queue.yml` contracts run only for
  `research/continuous-evolution-20261219`/`main` paths, and its cycle job
  is the existing scheduler (main-only) — reusing it would create a
  competing scheduler, which is prohibited.
- `vincent-autonomous-controller.yml` is the existing controller/scheduler;
  same prohibition.

The Muse GitHub App token cannot create workflow files
(`403 Resource not accessible by integration`, verified twice in Phase 1).
No bypass was attempted and no security control was weakened.

## Minimal owner-authorized change (one file)

Copy the prepared workflow into place on branch
`research/muse-cross-system-integration`:

- Source: `configs/workflows/muse-cross-system-integration.yml`
- Destination: `.github/workflows/muse-cross-system-integration.yml`
- No other file changes. The workflow is read-only
  (`permissions: contents: read`), free-CPU only, installs pinned
  `torch==2.5.1+cpu` (same pin as Codex branch CI), runs all cross-system
  tests including actual vendored-module tests, the measured screen, and
  the diagnostic self-test. It does not deploy, submit Databricks jobs,
  merge, or promote.

After that single-file commit, the push trigger runs CI on this branch and
the run link can be recorded in HANDOFF.md.
