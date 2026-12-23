# Isolated Databricks consumer bridge

This package is the main-branch integration boundary for one pinned Databricks result. It imports the existing deterministic report renderer and chain planner, plus the existing Claude routine trigger. It deliberately does not import training notebooks, checkpoint libraries, GPU dependencies or autonomous frontier modules.

Run `python3 -m research.controller.consumer.consumer_bridge consume --batch <n> --run-id <id> --publication-sha <sha>` to validate and write the report/state. Use `reserve` only when the workflow's two explicit Claude gates are true. The reservation is durably committed before `dispatch`.

GitHub workflow reruns are not a safe retry mechanism. The reservation stores both `GITHUB_RUN_ID` and `GITHUB_RUN_ATTEMPT`; a later attempt cannot dispatch an ambiguous reservation. Reconcile it manually from provider evidence. The bridge never auto-retries an ambiguous event.
