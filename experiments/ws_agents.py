"""ws_agents experiment: policies x monitoring x recovery x fault level, noise sweep, paired contrasts.
Run: nice -n 10 /opt/vvenv/bin/python experiments/ws_agents.py   (writes docs/results/ws_agents.json)"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from vincent.agents import make_suite
from vincent.agents.bench import evaluate, mean_ci

SEEDS = [0, 1, 2, 3, 4]
POL = ["react", "plan_exec", "multi_agent"]
tasks = make_suite(60, seed=0)
res = {"meta": {"n_tasks": len(tasks), "steps_min": min(t.n_steps for t in tasks),
                "steps_max": max(t.n_steps for t in tasks), "seeds": SEEDS,
                "ci": "t-interval 95% over seed-level means (each seed = mean over 60 tasks)",
                "policies": "MOCK noisy oracle policies, not LLMs; see docs/research/ws_agents.md"}}
res["grid"] = {}
for f in ["none", "moderate", "severe"]:
    for p in POL:
        for mon in (False, True):
            for rec in ("off", "basic", "full"):
                res["grid"][f"{f}|{p}|mon={int(mon)}|rec={rec}"] = evaluate(tasks, p, mon, rec, f, SEEDS)
res["noise_sweep"] = {}
for sc in (0.5, 1.0, 2.0, 4.0):
    for p in POL:
        res["noise_sweep"][f"scale={sc}|{p}"] = evaluate(tasks, p, True, "full", "moderate", SEEDS, noise_scale=sc)


def paired(a, b):
    d = [x - y for x, y in zip(a["per_seed_success"], b["per_seed_success"])]
    m, c = mean_ci(d)
    return {"diff": round(m, 4), "ci95": round(c, 4), "significant": abs(m) > c}


ns, g = res["noise_sweep"], res["grid"]
res["contrasts"] = {}
for sc in (1.0, 2.0, 4.0):
    k = lambda p: ns[f"scale={sc}|{p}"]
    res["contrasts"][f"scale={sc}"] = {"plan_exec-react": paired(k("plan_exec"), k("react")),
                                      "multi_agent-plan_exec": paired(k("multi_agent"), k("plan_exec")),
                                      "multi_agent-react": paired(k("multi_agent"), k("react"))}
res["contrasts"]["recovery_full_minus_off(mon=1,moderate)"] = {
    p: paired(g[f"moderate|{p}|mon=1|rec=full"], g[f"moderate|{p}|mon=1|rec=off"]) for p in POL}
res["contrasts"]["monitoring_on_minus_off(rec=full,moderate)"] = {
    p: paired(g[f"moderate|{p}|mon=1|rec=full"], g[f"moderate|{p}|mon=0|rec=full"]) for p in POL}
res["cpu_seconds"] = round(__import__("time").process_time(), 1)
os.makedirs(os.path.join(ROOT, "docs/results"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "docs/results/ws_agents.json"), "w"), indent=1)
print("done", res["cpu_seconds"], "cpu-s")
