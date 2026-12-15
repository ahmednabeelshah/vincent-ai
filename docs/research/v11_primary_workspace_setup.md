## Live primary volume verification — 2026-12-15

Owner screenshot confirms Vincent-02-Executor READ VOLUME and WRITE VOLUME; live exact root HEAD and list both HTTP 200. CI 49486624913 passed for source 06a25dcf86618773c87e92bf535a2c64d8164c8d. Deployed worker version bc2f0327-cf1b-4088-bd66-3b60fa2ad8d4, deployment 4aa23cad-3ff0-4618-b141-5b4c39dbf19d; all 21 bindings and handlers/runtime preserved. Workflow vincent-primary-volume-write-20261215-01 returned PUT 204, GET 200, write_verified=true, readback_verified=true for fixed private diagnostic file `_vincent_primary_write_probe_20261215_v1.txt` (no overwrite or deletion). No compute submitted. Compute mount, actual capacity, primary free-only admission and workload-specific input portability remain unverified; primary GPU execution not yet enabled. Screenshot also shows All account users ALL PRIVILEGES; review inherited or direct grants before storing private checkpoints. No change to permissions performed.

# Primary Databricks workspace — V11 setup

## Verified 2026-12-15
- Existing VINCENT_02 connection to https://dbc-9c4a24bf-9a4b.cloud.databricks.com authenticates and reads Jobs inventory: zero sampled runs, no additional pages at observation. Do not treat this as global capacity/price proof.
- Existing Files-scope HEAD for /Volumes/workspace/default/vincent_checkpoints/neural_fusion returned 404. That establishes only that the specific acquisition directory is not visible, not that the catalog or volume is absent.
- The deployed GPU worker 10d60b22-5924-49fb-9a92-b31b450bc50a has VINCENT_02_HOST, encrypted VINCENT_02_CLIENT_ID and VINCENT_02_CLIENT_SECRET already bound. No token rotation or new secret is required on present evidence.
- workspace-inventory.mjs explicitly reports additional.execution_enabled=false; no primary-scoped submission or checkpoint portability contract is currently implemented. Do not simply change the reporting flag.
- The primary account's free-only enrollment, GPU admission, and durable storage entitlement are not verified. Respect provider fair usage and do not use another workspace to evade quotas.

## One-time owner setup
1. Open the primary workspace and confirm its plan/edition is Free Edition (or other independently verified zero-cost eligible arrangement). Do not upgrade or enable payment.
2. In Catalog Explorer choose workspace > default; create a permanent version-independent managed volume named vincent_checkpoints, if it does not already exist. Grant only the existing primary Vincent service principal USE CATALOG and USE SCHEMA as necessary, plus READ VOLUME and WRITE VOLUME on workspace.default.vincent_checkpoints. Do not share credentials or grant workspace-admin access. If the catalog/schema names differ, record their actual names instead.
3. Owner reports volume creation completed. Verify exact root with the primary credentials; do not infer write privileges or quota. No manual model download required at this step.

## Executor work after setup
Implement a separately scoped primary controller using only VINCENT_02 credentials and primary-only native admission, exact immutable V11 source 587ba6929b5c365e86066d0330fbd4c9059c173c, its successful CI 49469153835, a separate workspace-specific journal and idempotency scope, verified job/run-as permissions and bounds. Verify storage root and actual write/read capacity, private authorized checkpoint transfer with manifest checks, and V11 v2 corpus/rights and independent benchmark pins (or explicitly reviewed v1 teacher experiment). Pin reviewed plan and stage through notebooks/54_vincent_checkpoints_execution.py. No new paid resources or public checkpoint publication. Preserve V10 active evaluation and secondary controls. No V11 submission has occurred.
