"""Merge shard artifacts (metrics.json + graded.jsonl) into one row per arm. Runs no model code."""
import json
import statistics
import sys
from pathlib import Path


def med(xs):
    xs = [x for x in xs if x]
    return round(statistics.median(xs), 2) if xs else None


def main(root: str, out: str):
    arms = {}
    for mf in sorted(Path(root).rglob("metrics.json")):
        m = json.loads(mf.read_text())
        a = arms.setdefault(m["arm"], {"coding": [], "reasoning": [], "tools": [], "agent": [], "grades": {}, "server": [], "skipped": 0, "shards": 0})
        a["shards"] += 1
        a["skipped"] += m.get("skipped", 0)
        for k in ("coding", "reasoning", "tools", "agent"):
            a[k] += m[k]
        g = mf.parent / "graded.jsonl"
        for line in g.read_text().splitlines() if g.is_file() else []:
            r = json.loads(line)
            a["grades"].setdefault(r["arm"], {})[r["prompt_id"]] = int(r["pass"])
        s = mf.parent / "server.json"
        if s.is_file():
            a["server"].append(json.loads(s.read_text()))
    summary = {}
    for name, a in arms.items():
        first, fixed = a["grades"].get(name, {}), a["grades"].get(name + "+repair", {})
        summary[name] = {
            "shards": a["shards"], "problems_skipped": a["skipped"],
            "coding_pass": sum(first.values()), "coding_n": len(first),
            "coding_pass_after_repair": sum(fixed.values()),
            "reasoning_pass": sum(x.get("pass", 0) for x in a["reasoning"]), "reasoning_n": len(a["reasoning"]),
            "tool_pass": sum(x["pass"] for x in a["tools"]), "tool_n": len(a["tools"]),
            "agent_pass": sum(x["pass"] for x in a["agent"]), "agent_n": len(a["agent"]),
            "errors": sum(1 for x in a["coding"] + a["reasoning"] if x.get("error")),
            "gen_tps_median": med([x.get("gen_tps") for x in a["coding"]]),
            "prompt_tps_median": med([x.get("prompt_tps") for x in a["coding"]]),
            "seconds_per_problem_median": med([x.get("seconds") for x in a["coding"]]),
            "server": a["server"][:1], "cpus": sorted({s["cpu"] for s in a["server"]}),
            "draft_accepted": sum(s.get("draft_accepted", 0) for s in a["server"]), "draft_generated": sum(s.get("draft_generated", 0) for s in a["server"]),
            "peak_rss_anon_gib_max": max((s.get("peak_rss_anon_gib", 0) for s in a["server"]), default=None),
            "passed_ids": sorted(k for k, v in first.items() if v),
        }
    Path(out).write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    for name, s in sorted(summary.items()):
        print(name, {k: v for k, v in s.items() if k not in ("passed_ids", "server")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
