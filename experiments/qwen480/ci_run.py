#!/usr/bin/env python3
"""CI driver: validates a committed request file, runs its steps, writes + posts compact receipts."""
import hashlib
import json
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
    timeout_minutes = int(req.get("timeout_minutes", 60))
    assert 1 <= timeout_minutes <= 345
    if req["stage"] == "full":
        # Full-model execution must always be resumable and the outer subprocess
        # deadline must leave time for the inner layer-boundary deadline to return
        # a receipt and upload its checkpoint.
        assert "--checkpoint" in args, "full stage requires identity-bound per-layer checkpointing"
        inner_deadline = None
        for j, flag in enumerate(args[:-1]):
            if flag == "--deadline-minutes":
                inner_deadline = float(args[j + 1])
                break
        if inner_deadline is not None and inner_deadline > 0:
            minimum_outer = int(inner_deadline) + (1 if inner_deadline % 1 else 0) + 3
            assert timeout_minutes >= minimum_outer, (
                f"outer timeout {timeout_minutes}m must exceed inner deadline "
                f"{inner_deadline:g}m by at least 3m"
            )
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


def run_step(step, parent):
    extra = validate(step)
    rid = step["id"]
    out = os.path.join(HERE, "receipts", f"{rid}.json")
    work = os.path.join(HERE, "work_q480")
    script = "stage_throughput.py" if step["stage"] == "throughput" else "run_stage.py"
    cmd = [sys.executable, os.path.join(HERE, script), "--stage", step["stage"], "--out", out, "--work", work] + extra
    log_path = os.path.join(HERE, f"{rid}.log")
    t0 = time.time()
    with open(log_path, "w") as lf:
        try:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=int(step.get("timeout_minutes", 60)) * 60).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    tail = open(log_path).read()[-2500:]
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    sha = os.environ.get("GITHUB_SHA", "")
    head = f"Q480 request `{rid}` stage `{step['stage']}` run {run_id} sha `{sha[:12]}` exit {rc} wall {round(time.time() - t0)}s"
    if rc == 0 and os.path.exists(out):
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
        rc = run_step(s, req["id"])
        if rc != 0:
            worst = rc
            if not req.get("continue_on_failure"):
                break
    sys.exit(0 if worst == 0 else 1)


if __name__ == "__main__":
    main()
