"""Workstream 2: durable workflow engine under real process kills and deliberately failing tools (CPU).

Pipeline (files under a work dir; every stage verified by an independent postcondition):
  fetch   -> raw.jsonl (600 seeded records)   tools: fetch_flaky (transient errors), fetch_mirror (reliable, cost 2)
  clean   -> clean.jsonl (dedupe + filter)     tools: clean_fast (LIES: claims success, silently drops rows), clean_ok
  stats   -> stats.json                        tools: stats_hang (hangs -> timeout), stats_ok
  report  -> report.json (checksums of all)    tools: report_ok
  index   -> (independent branch)              tools: index_broken (permanent error) -> stage fails
  publish -> depends on index                  -> blocked; must not affect the main branch
Experiments
  reference         uninterrupted run, then a 2nd run with persisted ToolStats on a fresh work dir (tool learning)
  kill_resume       N trials: the engine runs in a child process that is SIGKILLed at random times, restarted until
                    it finishes; final report must equal the reference byte-for-byte, the ledger certificate must be
                    valid, and no stage's tool may run after that stage was recorded done
Run: python experiments/frontier_long_horizon.py -> docs/results/frontier_long_horizon.json
"""
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vincent.agents import workflow as W  # noqa: E402

N_REC = 600
TRIALS = int(os.environ.get("LH_TRIALS", "20"))


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(work: Path, slow: float = 0.0):
    work.mkdir(parents=True, exist_ok=True)
    effects = work / "effects.log"

    def effect(ctx, tool):
        with open(effects, "a") as f:
            f.write(json.dumps({"stage": ctx["stage"], "key": ctx["idempotency_key"], "tool": tool,
                                "t": time.time()}) + "\n")
        if slow:
            time.sleep(slow * random.random())

    def gen_records(path):
        rng = random.Random(1234)
        with open(path, "w") as f:
            for i in range(N_REC):
                v = rng.randint(-50, 150)
                f.write(json.dumps({"id": i % 550, "v": v}) + "\n")    # 50 duplicate ids
        return {"path": str(path), "sha": sha_file(path)}

    def fetch_flaky(inp, ctx):
        effect(ctx, "fetch_flaky")
        cnt = work / "flaky.count"                              # the first two calls fail transiently
        n = int(cnt.read_text()) if cnt.exists() else 0
        cnt.write_text(str(n + 1))
        if n < 2:
            raise W.TransientToolError("connection reset")
        return gen_records(work / "raw.jsonl")

    def fetch_mirror(inp, ctx):
        effect(ctx, "fetch_mirror")
        return gen_records(work / "raw.jsonl")

    def _clean(src, dst, drop_every=0):
        seen, kept = set(), 0
        with open(src) as f, open(dst, "w") as g:
            for k, line in enumerate(f):
                r = json.loads(line)
                if r["id"] in seen or r["v"] < 0:
                    continue
                seen.add(r["id"])
                if drop_every and kept % drop_every == 0:
                    kept += 1
                    continue                                    # the silent bug
                g.write(json.dumps(r) + "\n")
                kept += 1
        return {"path": str(dst), "sha": sha_file(dst), "claimed_ok": True}

    def clean_fast(inp, ctx):
        effect(ctx, "clean_fast")
        return _clean(inp["fetch"]["path"], work / "clean.jsonl", drop_every=7)

    def clean_ok(inp, ctx):
        effect(ctx, "clean_ok")
        return _clean(inp["fetch"]["path"], work / "clean.jsonl")

    def stats_hang(inp, ctx):
        effect(ctx, "stats_hang")
        time.sleep(30)
        return {}

    def stats_ok(inp, ctx):
        effect(ctx, "stats_ok")
        vals = [json.loads(line)["v"] for line in open(inp["clean"]["path"])]
        n = len(vals)
        mean = sum(vals) / n
        out = {"n": n, "mean": round(mean, 6), "var": round(sum((v - mean) ** 2 for v in vals) / n, 6)}
        (work / "stats.json").write_text(json.dumps(out, sort_keys=True))
        return out

    def report_ok(inp, ctx):
        effect(ctx, "report_ok")
        rep = {"stats": inp["stats"], "raw_sha": inp["fetch"]["sha"], "clean_sha": inp["clean"]["sha"],
               "stats_sha": sha_file(work / "stats.json")}
        (work / "report.json").write_text(json.dumps(rep, sort_keys=True))
        return {"path": str(work / "report.json"), "sha": sha_file(work / "report.json")}

    def index_broken(inp, ctx):
        effect(ctx, "index_broken")
        raise RuntimeError("index service schema mismatch (permanent)")

    def publish(inp, ctx):
        effect(ctx, "publish")
        return {"published": True}

    # ---- independent postconditions (never trust the tool's claim)
    def post_fetch(out, deps):
        p = Path(out["path"])
        ok = p.exists() and sha_file(p) == out["sha"] and sum(1 for _ in open(p)) == N_REC
        return ok, {"lines": N_REC if ok else None, "sha": out.get("sha")}

    def post_clean(out, deps):
        raw = [json.loads(line) for line in open(deps["fetch"]["path"])]
        expect, seen = [], set()
        for r in raw:                                           # independent recomputation of the spec
            if r["id"] in seen or r["v"] < 0:
                continue
            seen.add(r["id"])
            expect.append(r)
        p = Path(out["path"])
        got = [json.loads(line) for line in open(p)] if p.exists() else None
        return got == expect and sha_file(p) == out["sha"], {"rows": len(expect)}

    def post_stats(out, deps):
        vals = [json.loads(line)["v"] for line in open(deps["clean"]["path"])]
        n = len(vals)
        if not out or out.get("n") != n:
            return False, {"n": n}
        mean = sum(vals) / n
        ok = abs(out["mean"] - mean) < 1e-5 and abs(out["var"] - sum((v - mean) ** 2 for v in vals) / n) < 1e-4
        return ok, {"n": n, "mean": round(mean, 6)}

    def post_report(out, deps):
        p = Path(out["path"])
        if not p.exists() or sha_file(p) != out["sha"]:
            return False, {}
        rep = json.loads(p.read_text())
        ok = (rep["raw_sha"] == sha_file(deps["fetch"]["path"]) and rep["clean_sha"] == sha_file(deps["clean"]["path"])
              and rep["stats"] == deps["stats"])
        return ok, {"report_sha": out["sha"]}

    tools = {t.__name__: W.Tool(t.__name__, t, cost) for t, cost in
             [(fetch_flaky, 1.0), (fetch_mirror, 2.0), (clean_fast, 0.5), (clean_ok, 1.0), (stats_hang, 0.5),
              (stats_ok, 1.0), (report_ok, 1.0), (index_broken, 1.0), (publish, 1.0)]}
    stages = [
        W.Stage("fetch", ["fetch_flaky", "fetch_mirror"], postcondition=post_fetch, retries=2),
        W.Stage("clean", ["clean_fast", "clean_ok"], ["fetch"], postcondition=post_clean),
        W.Stage("stats", ["stats_hang", "stats_ok"], ["clean"], postcondition=post_stats, timeout=1.0, retries=0),
        W.Stage("report", ["report_ok"], ["fetch", "clean", "stats"], postcondition=post_report),
        W.Stage("index", ["index_broken"], postcondition=lambda o, d: (True, {})),
        W.Stage("publish", ["publish"], ["index"]),
    ]
    return stages, tools


def run_engine(work: Path, stats_path=None, slow=0.0):
    stages, tools = build(work, slow)
    eng = W.Engine(stages, tools, work / "journal.json", W.ToolStats(stats_path) if stats_path else None)
    summ = eng.run()
    return eng, summ


def child(work):
    random.seed(os.getpid())
    run_engine(Path(work), slow=0.15)


def effects_after_done(work: Path):
    """Tool calls of a stage that started after the stage was first recorded done (must be 0)."""
    j = json.loads((work / "journal.json").read_text())
    starts = {}
    for e in j["events"]:
        if e.get("kind") == "start":
            starts.setdefault(e["stage"], []).append(e["attempt"])
    effects = [json.loads(line) for line in open(work / "effects.log")]
    done_attempt = {sid: st["done_call"] for sid, st in j["stages"].items() if st["status"] == "done"}
    bad = 0
    for e in effects:
        sid, attempt = e["stage"], int(e["key"].split(":")[1])
        if sid in done_attempt and attempt > done_attempt[sid]:
            bad += 1
    return bad


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2])
        return
    t0 = time.perf_counter()
    base = Path(tempfile.mkdtemp(prefix="lh_"))
    res = {"what": "Real files, real SIGKILLs, deterministic failing tools; validates engine recovery semantics."}
    # reference + tool learning
    stats_path = base / "toolstats.json"
    eng, s1 = run_engine(base / "ref1", stats_path)
    cert1 = eng.certificate()
    ref_report = (base / "ref1" / "report.json").read_bytes()
    learning = [sum(s1["attempts"].values())]
    for k in range(2, 5):                                       # fresh work dirs, shared persisted ToolStats
        eng2, s2 = run_engine(base / f"ref{k}", stats_path)
        learning.append(sum(s2["attempts"].values()))
    res["tool_learning_attempts_per_run"] = learning
    res["reference"] = {"summary": s1, "certificate": cert1,
                        "history": {k: v["history"] for k, v in eng.j["stages"].items()}}
    res["second_run_with_experience"] = {"summary": s2, "certificate": eng2.certificate(),
                                         "history": {k: v["history"] for k, v in eng2.j["stages"].items()}}
    res["report_identical_across_runs"] = (base / "ref4" / "report.json").read_bytes() == ref_report
    # kill / resume trials
    trials = []
    rng = random.Random(7)
    for t in range(TRIALS):
        work = base / f"kill{t}"
        kills = restarts = 0
        while restarts < 40:
            p = subprocess.Popen([sys.executable, __file__, "--child", str(work)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            delay = rng.uniform(0.05, 1.2)
            try:
                p.wait(timeout=delay)
                finished = True
            except subprocess.TimeoutExpired:
                p.send_signal(signal.SIGKILL)
                p.wait()
                kills += 1
                finished = False
            restarts += 1
            if finished:
                break
        stages, tools = build(work)
        eng = W.Engine(stages, tools, work / "journal.json")
        cert = eng.certificate()
        rep = (work / "report.json").read_bytes() if (work / "report.json").exists() else b""
        trials.append({"trial": t, "kills": kills, "processes": restarts, "summary": eng.summary(),
                       "certificate_valid": cert["valid"], "main_branch_done":
                           all(eng.j["stages"][s]["status"] == "done" for s in ("fetch", "clean", "stats", "report")),
                       "report_identical": rep == ref_report, "effects_after_done": effects_after_done(work),
                       "total_attempts": sum(eng.summary()["attempts"].values())})
    res["kill_resume"] = {
        "trials": TRIALS, "total_kills": sum(x["kills"] for x in trials),
        "all_main_branch_completed": all(x["main_branch_done"] for x in trials),
        "all_reports_identical": all(x["report_identical"] for x in trials),
        "all_certificates_valid": all(x["certificate_valid"] for x in trials),
        "effects_after_done_total": sum(x["effects_after_done"] for x in trials),
        "index_failed_publish_blocked_everywhere": all(x["summary"]["failed"] == ["index"] and
                                                       x["summary"]["blocked"] == ["publish"] for x in trials),
        "mean_attempts_killed": sum(x["total_attempts"] for x in trials) / TRIALS,
        "mean_interrupted_calls": sum(sum(x["summary"]["interrupted"].values()) for x in trials) / TRIALS,
        "attempts_uninterrupted": sum(s1["attempts"].values()), "per_trial": trials}
    res["wall_seconds"] = time.perf_counter() - t0
    shutil.rmtree(base, ignore_errors=True)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results",
                       "frontier_long_horizon.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    kr = {k: v for k, v in res["kill_resume"].items() if k != "per_trial"}
    print(json.dumps({"reference": s1, "last": s2, "learning": learning, "cert": cert1,
                      "identical": res["report_identical_across_runs"],
                      "kill_resume": kr}, indent=1))
    print("histories run1:", json.dumps(res["reference"]["history"])[:1500])
    print("histories run2:", json.dumps(res["second_run_with_experience"]["history"])[:800])


if __name__ == "__main__":
    main()
