#!/usr/bin/env bash
# Run inside the Debian Termux shell that owns the saved Vincent OAuth profile.
set -euo pipefail

usage() {
    printf '%s\n' "Usage: bash scripts/submit_v10_diagnostics.sh --plan|--submit PROFILE [LAYER] [COMMIT]"
}

if [[ $# -lt 2 || $# -gt 4 ]]; then usage >&2; exit 2; fi
action=$1
profile=$2
layer=0
if [[ $# -ge 3 ]]; then layer=$3; fi
if [[ $# -eq 4 ]]; then revision=$4; else revision=$(git rev-parse HEAD); fi
case "$action" in --plan|--submit) ;; *) usage >&2; exit 2 ;; esac
case "$profile" in cache|data|restore|layers|peers|decode|gradients|snapshot) ;; *) usage >&2; exit 2 ;; esac
if [[ ! "$revision" =~ ^[0-9a-f]{40}$ || ! "$layer" =~ ^([0-9]|1[0-5])$ ]]; then
    usage >&2
    exit 2
fi

request=$(python3 - "$profile" "$layer" "$revision" <<'PY'
import hashlib
import json
import sys

profile, layer, revision = sys.argv[1:]
identity = hashlib.sha256(f"{revision}:{profile}:{layer}".encode()).hexdigest()
print(json.dumps({
    "run_name": f"Vincent V10 CPU diagnostic {profile} layer {layer} {revision[:8]}",
    "idempotency_token": "vincent-v10-diag-" + identity[:44],
    "git_source": {
        "git_url": "https://github.com/ahmednabeelshah/vincent-ai",
        "git_provider": "gitHub",
        "git_commit": revision,
    },
    "timeout_seconds": 1080,
    "performance_target": "STANDARD",
    "queue": {"enabled": False},
    "environments": [{
        "environment_key": "audit-cpu",
        "spec": {
            "environment_version": "6",
            "dependencies": [
                "--extra-index-url https://download.pytorch.org/whl/cpu",
                "torch==2.15.0+cpu", "safetensors==0.7.0", "filelock==4.6.1", "packaging==26.0",
            ],
        },
    }],
    "tasks": [{
        "task_key": "v10_cpu_diagnostics",
        "environment_key": "audit-cpu",
        "timeout_seconds": 1050,
        "max_retries": 0,
        "notebook_task": {
            "notebook_path": "notebooks/57_vincent_v10_diagnostics",
            "source": "GIT",
            "base_parameters": {"profile": profile, "layer": layer},
        },
    }],
}, indent=2))
PY
)

if [[ "$action" == --plan ]]; then
    printf '%s\n' "$request"
    exit 0
fi

# Confirm the original owner-operated CPU recovery is terminal and this is the same workspace.
# The saved profile must already have an authorized Vincent Free Edition connection.
unset DATABRICKS_TOKEN DATABRICKS_CLIENT_ID DATABRICKS_CLIENT_SECRET DATABRICKS_AUTH_TYPE
export DATABRICKS_AUTH_STORAGE=plaintext
export DATABRICKS_HOST=https://dbc-4f65fcb3-c7e8.cloud.databricks.com
databricks jobs get-run 74001960338856 --profile vincent-secondary --output json |
python3 -c '
import json, sys
run = json.load(sys.stdin)
if (str(run.get("run_id")) != "74001960338856"
        or str(run.get("job_id")) != "188634513501559"
        or run.get("state", {}).get("life_cycle_state") not in {"TERMINATED", "SKIPPED", "INTERNAL_ERROR"}):
    sys.exit("The existing Vincent CPU recovery run must be reconciled and terminal before submission.")
'
databricks jobs submit --profile vincent-secondary --json "$request" --no-wait
