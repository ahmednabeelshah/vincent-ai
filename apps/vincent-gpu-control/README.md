# Vincent GPU Control — native Databricks App

One private app on the **secondary** workspace only. It uses Databricks-managed OAuth M2M credentials and a job resource. No PAT, private key, cloud-hosted proxy, GPU submission on startup, or arbitrary API access.

## Provisioning (owner, no compute)
Create custom app `vincent-gpu-control` in Databricks Apps, or use authenticated Databricks CLI `databricks apps create vincent-gpu-control --no-compute --no-wait`. No compute starts for that CLI command. Verify free-edition eligibility before starting. Do not switch the currently running evaluation Git folder. Use a new dedicated Git folder or deploy from the private repository branch `dev/vincent-databricks-app`, source path `apps/vincent-gpu-control`. For Git deployment, the app service principal needs repository Git access. Do not expose or share credentials.

Add one **saved, reviewed GPU job** resource named `gpu-job`, initially CAN VIEW. The existing one-time submit run may not be a reusable saved job; do not rerun a training job by mistake. Edit `app.yaml` owner email to your actual Databricks login; deploy only this app folder, after checking account entitlement. App access must remain owner-only. No broad CAN MANAGE. The app reads recent job runs and terminal notebook output; all report strings and metrics are filtered. Databricks App Free Edition currently stops automatically after 24h; do not attempt to circumvent usage limits.

## Enabling a reviewed GPU test
Default launch policy is empty and CAN VIEW. First retire other GPU launch paths or integrate an authoritative shared lease; verify workspace-wide inventory visibility, free compute, pinned notebook/commit, fresh readiness and checkpoint evidence, explicit scope, one GPU, one concurrent run, no queue or schedule, zero retries, bounded task/job timeout, fixed parameters and authorization expiry. Do not change or attest these facts without independent evidence. Only grant CAN MANAGE RUN on the reviewed saved job after these checks. The job must be pinned to a commit, not a mutable branch. The app cannot create/edit jobs, cancel runs, override parameters, choose arbitrary models or submit ad-hoc notebooks.

Administrator provides a protected VINCENT_GPU_POLICY JSON in app configuration, with exact fields:
schema vincent-native-app-v1; job_id; settings_sha256 (from app status and independent review); not_before and expires (Unix seconds, max 24h); nonce (64 lowercase hex random unique); reviewed, free_compute_verified, exclusive_launch_path, workspace_inventory_verified (all true ONLY when verified).
One approved nonce is one idempotent run, even across app restarts. The app checks live settings twice and paginated visible active runs. A scoped active list cannot prove global visibility; the exclusive launch path attestation is mandatory. The actual notebook enforces its own readiness and checkpoint authorization. Do not install a policy while the existing RTX run is active. Launch from the owner dashboard or authenticated same-origin POST /api/launch with X-Vincent-Action: launch-reviewed-job and JSON {"confirm":true}. External MCP-to-App authorization is a separate integration; not enabled by this package. No unattended schedules added.

Official docs:
https://docs.databricks.com/aws/en/dev-tools/databricks-apps/lakeflow
https://docs.databricks.com/aws/en/dev-tools/databricks-apps/deploy
https://docs.databricks.com/aws/en/getting-started/free-edition-limitations

## Verification
CPU tests: python -m unittest discover -s . -p 'test_*.py' from this app directory. No real Databricks calls in tests. No live app or GPU launch performed by this code change.

## Native authentication repair
Accept only the verified secondary workspace host aliases; pass app-injected credentials explicitly to the SDK. Owner dashboard returns fixed stage/code diagnostics, never raw SDK exceptions or credentials. Launch policy stays empty until reviewed evidence is available. MCP connection and live authorization are still pending.

## Native MCP interface
Owner-authenticated stateless JSON HTTP at `/mcp` and `/api/mcp`; uses the same fixed job and launch policy as the dashboard. Supports initialization, tool discovery, status, bounded report retrieval and reviewed launch. No public anonymous access, cross-origin browser access, arbitrary job IDs, parameters, or new credentials. Native Databricks OAuth must authenticate the owner and supply the existing forwarded identity; test with a real client before use. Existing General MCP is unchanged. GPU workload remains locked; no execution evidence or free-compute attestations fabricated. Deployment and client connection are owner-only operations.
