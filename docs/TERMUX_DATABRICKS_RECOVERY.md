# Vincent manual Databricks recovery from Termux (2026-12-15)

## Default shortcut (owner verified 2026-12-15)

Use native Termux without manually entering Debian. The owner successfully retrieved task output using `dbx primary jobs get-run-output 948070472202284`. Install once using the repository's `scripts/install_termux_dbx.sh` in native Termux, after reviewing it. Existing Debian, Linux Databricks binary and saved OAuth profiles are prerequisites. The installer itself has not been run on the owner's device; it packages the working shortcut.

```sh
dbx primary jobs get-run 132190288221986
dbx primary jobs get-run-output 948070472202284
dbx secondary jobs get-run 37698294224796
# For a reviewed, explicitly authorized new job only:
# dbx secondary jobs submit --no-wait --json @/path/visible/in/debian/job.json
```

The shortcut returns to native Termux on completion. For job JSON files use paths accessible inside Debian; inline JSON works directly. Do not add a conflicting --profile flag. For existing Bash submission wrappers that depend on Debian Python and the CLI, use the documented Debian route until a separately tested wrapper invocation is available. A provider SUCCESS is not proof of scientific acceptance; obtain the task output. OAuth file storage is plaintext because the Android/Debian keyring is unavailable: keep private, never commit tokens/cache files, and reauthenticate only if necessary. The shortcut does not circumvent provider quotas, admission or tool authorization. No job is started by installation.

## Verified owner-operated authentication

The owner used the Databricks CLI inside Debian under Termux, with the existing OAuth profile `vincent-secondary`. Do not start by requesting a PAT, guessing environment variable names, or issuing new secrets. Earlier PAT/cURL attempts returned HTTP 403; the working route is the existing CLI OAuth profile. The OS keyring was unreachable in Debian; the CLI explicitly recommended file-based token storage.

From Termux (if not already in Debian):

```sh
proot-distro login debian --bind "$PREFIX/bin/databricks:/usr/local/bin/databricks"
```

Inside Debian:

```sh
export DATABRICKS_AUTH_STORAGE=plaintext
databricks auth login --host https://dbc-4f65fcb3-c7e8.cloud.databricks.com --profile vincent-secondary
databricks jobs get 188634513501559 --profile vincent-secondary
```

The login is interactive and owner-operated. Reuse the cached OAuth session when valid; only log in again if needed. Set the storage variable in each new shell. Plaintext storage is a security tradeoff specific to the unavailable keyring: keep the credential cache private, do not print, copy to GitHub, or transmit it to an agent. Never include actual credentials in handoffs.

## Exact V10 CPU recovery

- Workspace: secondary, `https://dbc-4f65fcb3-c7e8.cloud.databricks.com`.
- Existing job: **188634513501559**, name `Vincent-Native-CPU-V10Evaluation-e2fb991`.
- Repository: `https://github.com/ahmednabeelshah/vincent-ai`; immutable source commit `e2fb99124df80d7e1f564031101f382a9de1d867`; notebook `notebooks/56_vincent_v10_cpu_resume` (Git source).
- Serverless CPU, environment version 6, no hardware accelerator, job/task timeout 1800 s, internal budget 1500 s, zero retries, max concurrent runs 1, queue disabled. Evaluation-only default; no optimizer steps.
- Original V10 training completed 1024 steps. Candidate manifest `482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566`, 839101659 bytes. Existing GPU evaluation journal has 267 records; CPU recovery uses a separate append-only journal `evaluation-cpu-v1` and requires exact intact-output parity before mixed-device quality conclusions.
- CPU notebook CI 49490321931 passed; executor CI 49490685465 and 49490685498 passed. Cloudflare general executor deployed version `e94f48af-eddc-44fa-b219-39088d0d20fe` (deployment `c76aa9f3-2c4c-4686-a191-6d0871aa0a43`), all 66 bindings retained. MCP launch refused ALREADY_CONSUMED because CPU request ID collided with V10 eval2 ID. Do not clear the old journal or blindly resubmit. The owner manually submitted the existing CPU job with the CLI. Reconcile manual runs with managed inventory before future automation; the later dependency edit also changes the exact job settings, so do not expect the original MCP contract to match.

### Actual owner command history (evidence, not instructions to repeat)

Initial successful submission:

```sh
databricks jobs run-now 188634513501559 --profile vincent-secondary --idempotency-token vincent-v10-cpu-manual-20261215-01 --no-wait
```

Owner supplied run **1124085943953766**, task **80162005853251**, terminal FAILED after 10 seconds of execution and 8 seconds of setup. Actual task output: `ModuleNotFoundError: No module named 'torch'`. CPU allocation succeeded; this was not a GPU quota failure. No training or evaluation progress demonstrated.

The owner then executed the following dependency update and submitted a new run (this records the exact submitted values; package resolution and compatibility have NOT yet been verified):

```sh
databricks api post /api/2.2/jobs/update --profile vincent-secondary --json '{
  "job_id":188634513501559,
  "new_settings":{"environments":[{"environment_key":"default","spec":{
    "environment_version":"6",
    "dependencies":["--extra-index-url https://download.pytorch.org/whl/cpu","torch==2.15.0+cpu","safetensors","filelock==3.29.0"]
  }}]}
}'
databricks jobs run-now 188634513501559 --profile vincent-secondary --idempotency-token vincent-v10-cpu-dependency-fix-01 --no-wait
```

New run **74001960338856** was returned by the CLI. Submission only; installation, actual evaluation and quality are unverified. The dependency list above is historical evidence, not a validated dependency lock; verify resolution and security before reuse. Prior unified GitHub CI had a different audited filelock pin (4.6.1); do not conflate the two.

## Resume here first — read-only, no duplicate launch

```sh
export DATABRICKS_AUTH_STORAGE=plaintext
databricks jobs get-run 74001960338856 --profile vincent-secondary
```

For a failed or completed task, use the task-level `run_id` from the returned `tasks` array, not the parent ID:

```sh
databricks jobs get-run-output <TASK_RUN_ID> --profile vincent-secondary
```

The owner has already authenticated and submitted the job. Do not repeat login unnecessarily, create another job, or rerun the same command. Inspect exact terminal task output and committed journal progress first. Preserve original checkpoints, original seven quality predicates, 27 peers, 29 datasets, existing provider quota and Free Edition constraints, and shared execution coordination. No paid fallback or concurrent duplicate compute. Manual CLI access is an owner-operated recovery route, not permission for agents to bypass provider restrictions or coordination. Do not claim evaluation success on submission or a cooperative pause. If a dependency or execution failure occurs, use the concrete task error to make a scoped fix, test it, reconcile prior terminal state and obtain a new stable logical attempt identity. Keep GitHub and both handoffs current.

## Other pending work

Secondary GPU recovery run 297750433572787 ended TIMEDOUT, zero execution, provider A10G limit 0 (not evidence of consumed user usage). Primary V11 chunk preparation workflow `vincent-primary-v11-chunk-preparation-20261215-02` failed at the first shard with Cloudflare subrequest limit; no V11 GPU run was issued. Do not restart those while addressing this V10 run.

Source: owner-pasted CLI commands and outputs in the December 15, 2026 conversation; previous executor CI and deployment receipts. No secrets, new compute, permission changes, or production merge were performed in documenting this runbook.
