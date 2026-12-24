"""Decides the one next step of the research loop from persisted files, so any run can resume it. Stdlib only, submits nothing.

SUBMISSIONS.json is the lease and history: a batch is reserved before submit, then holds its run id, then an outcome.
  python3 -m scripts.controller_next DIR next [--life L --result R --status NOTEBOOK_STATUS --quota]
  python3 -m scripts.controller_next DIR reserve BATCH COMMIT | release | submitted RUN_ID --job-id JOB_ID | settle collected|failed|quota"""
import argparse, json, time
from pathlib import Path

LEASE_S, COOLDOWN_S, MAX_FAILURES = 3600, 6 * 3600, 3
TERMINAL = {"TERMINATED", "SKIPPED", "INTERNAL_ERROR"}


def read(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def decide(state, receipt, subs, now, life=None, result=None, quota=False, status=None):
    last = subs[-1] if subs else None
    if last and not last.get("outcome"):
        if not last.get("run_id"):
            return "wait" if now - last["reserved_at"] < LEASE_S else "reconcile"
        if life is None:
            return "check_run"
        if life not in TERMINAL:
            return "wait"
        held = "_HOLD" in (status or "") and not status.endswith("_HOLD_HALTED")   # the job caught an error and did no research
        if life == "TERMINATED" and result == "SUCCESS" and not held:
            return "collect"
        return "settle_quota" if quota else "settle_failed"
    if last and last.get("outcome") == "quota" and now < last["settled_at"] + COOLDOWN_S:
        return "cooldown"
    tail = 0
    for s in reversed(subs):
        if s.get("outcome") not in ("failed", "quota"):
            break
        tail += 1
    if tail >= MAX_FAILURES:
        return "halt"
    if last and last.get("outcome") == "collected" and not str(state.get("latest", "")).endswith("_%s" % last["run_id"]):
        return "wait_ingest"
    if state.get("attention"):
        return "halt"
    if not state.get("work_remaining"):
        return "needs_research"
    if receipt.get("commit") and receipt["commit"] not in [s.get("commit") for s in subs]:
        return "submit" if receipt.get("conclusion") == "success" else "needs_reasoning"
    return "generate"


def main(argv=None, now=None):
    p = argparse.ArgumentParser()
    p.add_argument("root"), p.add_argument("command", choices=("next", "reserve", "release", "submitted", "settle")), p.add_argument("args", nargs="*")
    p.add_argument("--life"), p.add_argument("--job-id", type=int), p.add_argument("--result"), p.add_argument("--status"), p.add_argument("--quota", action="store_true")
    a = p.parse_args(argv)
    root, now = Path(a.root), time.time() if now is None else now
    path = root / "SUBMISSIONS.json"
    subs = read(path, [])
    receipt = read(root / "CI_RECEIPT.json", {})
    if a.command == "next":
        action = decide(read(root / "STATE.json", {}), receipt, subs, now, a.life, a.result, a.quota, a.status)
        batch = subs[-1]["batch"] if subs else 0
        out = {"action": action, "batch": batch + 1 if action in ("generate", "submit") else batch,
               "run_id": subs[-1].get("run_id") if subs else None, "commit": receipt.get("commit"), "ci_run": receipt.get("ci_run")}
        print(json.dumps(out, sort_keys=True))
        return out
    if a.command == "reserve":
        if subs and not subs[-1].get("outcome"):
            raise SystemExit("a batch is already reserved or running")
        subs.append({"batch": int(a.args[0]), "commit": a.args[1], "run_id": None, "reserved_at": now, "outcome": None})
    elif a.command == "release":   # the slot was taken before anything was submitted: not a failure
        if not subs or subs[-1].get("run_id") or subs[-1].get("outcome"):
            raise SystemExit("only an unsubmitted reservation can be released")
        subs.pop()
    elif a.command == "submitted":
        if not a.job_id:   # the watcher binds a batch by job ID, run ID and commit
            raise SystemExit("submitted needs --job-id")
        subs[-1].update(run_id=int(a.args[0]), job_id=a.job_id)
    else:
        if a.args[0] not in ("collected", "failed", "quota"):
            raise SystemExit("unknown outcome")
        subs[-1].update(outcome=a.args[0], settled_at=now)
    path.write_text(json.dumps(subs, sort_keys=True, indent=1) + "\n")


if __name__ == "__main__":
    main()
