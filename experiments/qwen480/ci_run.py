#!/usr/bin/env python3
"""CI driver: validates a committed request file, runs its steps, writes + posts compact receipts."""
import ast
import hashlib
import json
import re
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NL = chr(10)
FENCE = chr(96) * 3
STAGES = {"retrieval", "router", "expert", "layer", "full", "throughput"}
FLAGS = {"--workers": 1, "--cache-gb": 1, "--disk-cache-gb": 1, "--disk-cache-admission": 1, "--shared-ram-cache-mib": 1, "--window": 1, "--verify-double": 0, "--probe-expert": 1, "--fetch-big": 0,
         "--hash-shard": 1, "--layers": 1, "--experts-per-layer": 1, "--tokens": 1, "--prompt": 1, "--chat": 0,
         "--new-tokens": 1, "--compare": 0, "--checkpoint": 0, "--deadline-minutes": 1, "--max-response-bytes": 1, "--max-range-attempts": 1, "--keep-layer-rows": 0,
         "--stream-list": 1, "--groups": 1, "--attn": 1}


def validate(req):
    assert req["stage"] in STAGES, "bad stage"
    args = req.get("args", [])
    out, i = [], 0
    while i < len(args):
        f = args[i]
        assert f in FLAGS, f"flag not allowed: {f}"
        n = FLAGS[f]
        vals = [str(v) for v in args[i + 1:i + 1 + n]]
        assert len(vals) == n and all(chr(10) not in v and not v.startswith("--") for v in vals), f"bad value for {f}"
        out += [f] + vals
        i += 1 + n
    assert 1 <= int(req.get("timeout_minutes", 60)) <= 345
    return out


def compact(rec):
    r = json.loads(json.dumps(rec))
    if r.get("shards"):
        blob = json.dumps(r["shards"], sort_keys=True).encode()
        r["shards"] = {"count": len(r["shards"]), "sha256_of_rows": hashlib.sha256(blob).hexdigest(),
                       "sum_file_size": sum(x["file_size"] for x in r["shards"]), "first": r["shards"][0]}
    if r.get("rows") and len(r["rows"]) > 24:
        r["rows_truncated_to"] = 24
        r["rows_total"] = len(r["rows"])
        r["rows"] = r["rows"][:24]
    if r.get("layer_rows"):
        r["layer_rows"] = r["layer_rows"][:4] + [{"omitted": len(r["layer_rows"]) - 4}]
    return r


def sh(cmd, **kw):
    return subprocess.run(cmd, text=True, capture_output=True, **kw)


def post(issue, body):
    path = os.path.join(HERE, "work_comment.md")
    open(path, "w").write(body[:60000])
    r = sh(["gh", "issue", "comment", str(issue), "--body-file", path])
    print("gh comment rc", r.returncode, r.stderr[-300:])


def parse_timeout_layer_rows(log_text):
    """Parse only literal per-layer comparison rows from the sanitized stage log."""
    rows = []
    pattern = re.compile(r"\s+layer\s+(\d+)\s+(\{.*\})\s*$")
    for line in log_text.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        try:
            row = ast.literal_eval(match.group(2))
        except (ValueError, SyntaxError):
            continue
        if isinstance(row, dict) and row.get("layer") == int(match.group(1)):
            rows.append(row)
    return rows


def make_timeout_receipt(step, parent, log_text, run_id, sha, wall_seconds, timeout_seconds):
    args = step.get("args", [])
    checkpoint_requested = "--checkpoint" in args
    def flag_value(flag):
        try:
            return args[args.index(flag) + 1]
        except (ValueError, IndexError):
            return None
    rows = parse_timeout_layer_rows(log_text)
    return {
        "receipt_type": "partial_timeout_receipt",
        "status": "INCOMPLETE_TIMEOUT",
        "request_id": step["id"],
        "stage": step["stage"],
        "parent_request_id": parent.get("id") if isinstance(parent, dict) else parent,
        "workflow_run_id": run_id,
        "code_commit": sha,
        "wall_seconds": round(wall_seconds),
        "timeout_seconds": timeout_seconds,
        "abort_reason": "STEP_TIMEOUT",
        "completed_layer_comparisons": len(rows),
        "last_completed_layer": max((row["layer"] for row in rows), default=None),
        "layer_rows": rows,
        "response_body_bytes": None,
        "max_response_body_bytes": int(flag_value("--max-response-bytes")) if flag_value("--max-response-bytes") else None,
        "max_range_attempts": int(flag_value("--max-range-attempts")) if flag_value("--max-range-attempts") else None,
        "model": parent.get("model") if isinstance(parent, dict) else None,
        "model_revision": parent.get("revision") if isinstance(parent, dict) else None,
        "prompt_sha256": parent.get("prompt_sha256") if isinstance(parent, dict) else None,
        "owner_authorization": parent.get("owner_authorization") if isinstance(parent, dict) else None,
        "log_sha256": hashlib.sha256(log_text.encode("utf-8")).hexdigest(),
        "receipt_generated_by_run_stage": False,
        "checkpoint_requested": checkpoint_requested,
        "checkpoint_written": False if not checkpoint_requested else None,
        "checkpoint_artifact_uploaded": None,
        "notes": [
            "Partial evidence synthesized by ci_run after the stage subprocess timeout.",
            "No response-body/cache counters are inferred when the stage process did not emit its normal receipt.",
            "Layer rows are parsed with ast.literal_eval; arbitrary log text is never evaluated."
        ]
    }


def run_step(step, parent):
    extra = validate(step)
    rid = step["id"]
    out = os.path.join(HERE, "receipts", f"{rid}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    work = os.path.join(HERE, "work_q480")
    script = "stage_throughput.py" if step["stage"] == "throughput" else "run_stage.py"
    cmd = [sys.executable, os.path.join(HERE, script), "--stage", step["stage"], "--out", out, "--work", work] + extra
    log_path = os.path.join(HERE, f"{rid}.log")
    timeout_seconds = int(step.get("timeout_minutes", 60)) * 60
    t0 = time.time()
    with open(log_path, "w") as lf:
        try:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_seconds).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    log_text = open(log_path).read()
    tail = log_text[-2500:]
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    sha = os.environ.get("GITHUB_SHA", "")
    if rc == 124 and not os.path.exists(out):
        partial = make_timeout_receipt(step, parent, log_text, run_id, sha, time.time() - t0, timeout_seconds)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as rf:
            json.dump(partial, rf, indent=2, sort_keys=True)
    head = f"Q480 request `{rid}` stage `{step['stage']}` run {run_id} sha `{sha[:12]}` exit {rc} wall {round(time.time() - t0)}s"
    if os.path.exists(out):
        rec = json.load(open(out))
        body = head + NL + NL + FENCE + "json" + NL + json.dumps(compact(rec), indent=1, sort_keys=True) + NL + FENCE + NL
    else:
        body = head + NL + NL + "FAILED or timed out. Log tail:" + NL + NL + FENCE + NL + tail + NL + FENCE + NL
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(body[:900000])
    post(int(os.environ.get("RECEIPT_ISSUE", "19")), body)
    print(head)
    return rc


def main():
    req = json.load(open(sys.argv[1]))
    steps = req.get("steps") or [req]
    for s in steps:
        s.setdefault("timeout_minutes", req.get("timeout_minutes", 60))
        validate(s)
    worst = 0
    for s in steps:
        rc = run_step(s, req)
        if rc != 0:
            worst = rc
            if not req.get("continue_on_failure"):
                break
    sys.exit(0 if worst == 0 else 1)


if __name__ == "__main__":
    main()
