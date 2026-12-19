#!/usr/bin/env python3
"""CI driver: validates a committed request file, runs one stage, writes + posts a compact receipt."""
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NL = chr(10)
FENCE = chr(96) * 3
STAGES = {"retrieval", "router", "expert", "layer", "full"}
FLAGS = {"--workers": 1, "--cache-gb": 1, "--window": 1, "--verify-double": 0, "--probe-expert": 1, "--fetch-big": 0,
         "--hash-shard": 1, "--layers": 1, "--experts-per-layer": 1, "--tokens": 1, "--prompt": 1, "--chat": 0,
         "--new-tokens": 1, "--compare": 0, "--checkpoint": 0, "--deadline-minutes": 1, "--keep-layer-rows": 0}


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


def main():
    req_path = sys.argv[1]
    req = json.load(open(req_path))
    extra = validate(req)
    rid = req["id"]
    out = os.path.join(HERE, "receipts", f"{rid}.json")
    work = os.path.join(HERE, "work_q480")
    cmd = [sys.executable, os.path.join(HERE, "run_stage.py"), "--stage", req["stage"], "--out", out, "--work", work] + extra
    log_path = os.path.join(HERE, f"{rid}.log")
    t0 = time.time()
    with open(log_path, "w") as lf:
        try:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=int(req.get("timeout_minutes", 60)) * 60).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    tail = open(log_path).read()[-2500:]
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    sha = os.environ.get("GITHUB_SHA", "")
    head = f"Q480 request `{rid}` stage `{req['stage']}` run {run_id} sha `{sha[:12]}` exit {rc} wall {round(time.time() - t0)}s"
    if rc == 0 and os.path.exists(out):
        rec = json.load(open(out))
        body = head + NL + NL + FENCE + "json" + NL + json.dumps(compact(rec), indent=1, sort_keys=True) + NL + FENCE + NL
    else:
        body = head + NL + NL + "FAILED or timed out. Log tail:" + NL + NL + FENCE + NL + tail + NL + FENCE + NL
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(body[:900000])
    post(int(os.environ.get("RECEIPT_ISSUE", "19")), body)
    print(head)
    sys.exit(0 if rc == 0 else 1)


if __name__ == "__main__":
    main()
