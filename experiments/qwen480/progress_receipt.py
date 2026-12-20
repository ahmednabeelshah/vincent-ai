"""Atomic telemetry-only snapshots, never model weights or resume state."""
import json
import os
import math

def atomic_json(path, body):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(body, f, indent=1, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def bounded_deadline_args(args, timeout_seconds, stage):
    """Preserve hard outer timeout; reserve up to 60 seconds for final receipt.
    Cooperative checks cannot interrupt an active long layer. Snapshots survive that case.
    """
    out = list(args)
    if stage != "full":
        return out
    if type(timeout_seconds) is not int or timeout_seconds < 60:
        raise ValueError("invalid outer timeout")
    limit = (timeout_seconds - min(60, timeout_seconds // 5)) / 60
    if "--deadline-minutes" in out:
        i = out.index("--deadline-minutes") + 1
        old = float(out[i])
        if not math.isfinite(old) or old < 0:
            raise ValueError("invalid cooperative deadline")
        out[i] = str(min(old, limit) if old else limit)
    else:
        out.extend(["--deadline-minutes", str(limit)])
    return out

def timeout_receipt(path, run_id, sha):
    result = {"status":"INCOMPLETE", "complete":False,
              "abort_reason":"OUTER_PROCESS_TIMEOUT", "exit_code":124,
              "last_observed":None, "github_run_id":run_id, "github_sha":sha}
    try:
        with open(path) as f:
            part = json.load(f)
        if (part.get("status") == "IN_PROGRESS" and part.get("scope") == "last_completed_boundary"
            and part.get("github_run_id") == run_id and part.get("github_sha") == sha):
            result["last_observed"] = part
    except (OSError, ValueError, AttributeError):
        pass
    return result
