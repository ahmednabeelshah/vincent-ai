#!/usr/bin/env python3
"""CI driver: validates a committed request file, runs its steps, writes + posts compact receipts."""
import hashlib
import json
import os
import subprocess
import sys
import time
from progress_receipt import atomic_json, bounded_deadline_args, timeout_receipt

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


def run_step(step, parent):
    extra = bounded_deadline_args(validate(step), int(step.get("timeout_minutes",60))*60, step["stage"])
    rid = step["id"]
    out = os.path.join(HERE, "receipts", f"{rid}.json")
    work = os.path.join(HERE, "work_q480")
    script = "stage_throughput.py" if step["stage"] == "throughput" else "run_stage.py"
    cmd = [sys.executable, os.path.join(HERE, script), "--stage", step["stage"], "--out", out, "--work", work] + extra
    log_path = os.path.join(HERE, f"{rid}.log")
    if os.path.exists(out) or os.path.exists(out + ".progress.json"):
        raise RuntimeError("receipt path already exists; refuse stale evidence")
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
    if rc == 124:
        rec = timeout_receipt(out + ".progress.json", run_id, sha)
        atomic_json(out, rec)
    if os.path.exists(out):
        rec = json.load(open(out))
        if rec.get("status") == "INCOMPLETE" and rc == 0:
            rc = 1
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
