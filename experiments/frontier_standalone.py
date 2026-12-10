"""Workstream 4: capability-aware standalone execution with explicit fallback boundaries (CPU).

Models
  tinylm-add   REAL own weights: TinyLM (81k params) trained here on CPU for 2-operand addition (seed 0).
  sim-small    simulated local model (test_mock): per-family accuracy, correlated wrong answers.
  sim-large    simulated larger local model (test_mock), 4x cost.
  sim-upstream simulated hosted model (upstream_orchestration): only reachable when policy permits.
  tool         deterministic exact solver for math.recurrence (orchestration, NOT learned intelligence).
Tasks: arith.add / arith.mul (TinyLM-format prompts) + frontier families; capability profiles measured on fresh
probe seeds, routing evaluated on disjoint test seeds. Policies: offline (default) vs upstream-permitted for
public data. Reports attribution: learned (base single-sample) accuracy vs orchestration lift vs fallback share.
Run: OMP_NUM_THREADS=1 python experiments/frontier_standalone.py -> docs/results/frontier_standalone.json
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vincent.evalsuite import frontier as F  # noqa: E402
from vincent.serve import capability as CP  # noqa: E402
from vincent.training import tasks as T  # noqa: E402
from vincent.training.algolab import core as C  # noqa: E402
from vincent.training.tinylm import generate  # noqa: E402

FAMS = ["math.recurrence", "math.lattice", "science.units", "reason.deduction", "selfcorrect.locate"]
SIM_SMALL = {"math.recurrence": .35, "math.lattice": .55, "science.units": .80, "reason.deduction": .45,
             "selfcorrect.locate": .85}
SIM_LARGE = {"math.recurrence": .60, "math.lattice": .75, "science.units": .92, "reason.deduction": .70,
             "selfcorrect.locate": .93}
SIM_UP = {f: .90 for f in FAMS}
N_PROBE, N_TEST = 30, 40


class Task:
    def __init__(self, family, messages, gold, prompt_text, inst=None):
        self.family, self.messages, self.gold, self.prompt_text, self.inst = family, messages, gold, prompt_text, inst

    def correct(self, ans):
        if ans is None:
            return False
        if self.inst is not None:
            return F.score(self.inst, f"Final answer: {ans}").ok
        return ans.strip() == self.gold


def arith_tasks(op, n, ns):
    rng = random.Random(f"{ns}|{op}")
    out = []
    for _ in range(n):
        a, b = rng.randint(0, 30), rng.randint(0, 30)
        p = f"{a}{op}{b}="
        out.append(Task(f"arith.{'add' if op == '+' else 'mul'}", [{"role": "user", "content": p}],
                        str(T.OPS[op](a, b)), p))
    return out


def frontier_tasks(seed, n):
    out = []
    for inst in F.build(seed, n, families=FAMS):
        gold = inst.oracle.split("Final answer: ")[1].split("\n")[0]
        out.append(Task(inst.family, inst.messages, gold.lower(), inst.messages[-1]["content"], inst))
    return out


def tinylm_model(seed=0):
    torch.manual_seed(seed)
    m = C.fresh(seed)
    C.sft_on(m, T.make("+", 4000, 500 + seed), 1500, bs=64, seed=seed)

    def gen(messages, max_tokens, temperature):
        p = messages[-1]["content"].strip()
        if not re.fullmatch(r"\d+[+*\-]\d+=", p):
            return {"text": "", "prompt_tokens": len(p), "completion_tokens": 0}   # outside its input format
        g = torch.Generator().manual_seed(random.randrange(1 << 30))
        o = generate(m, [p], 6, temperature, 1, gen=g) if temperature > 0 else generate(m, [p], 6, 0.0, 1)
        return {"text": f"Final answer: {o[0][0].strip()}", "prompt_tokens": len(p), "completion_tokens": len(o[0][0])}
    return CP.LocalModel("tinylm-add", gen, CP.OWN, cost_per_token=0.1, context_tokens=24)


def sim_model(mid, acc, source, cost, tasks_by_text):
    calls = {"n": 0}

    def gen(messages, max_tokens, temperature):
        calls["n"] += 1
        t = tasks_by_text[messages[-1]["content"]]
        p = acc.get(t.family, 0.0)
        key = f"{mid}|{t.prompt_text}"
        # greedy (temperature 0) is deterministic per item; sampling adds per-call randomness
        rng = random.Random(key) if temperature == 0 else random.Random(f"{key}|{calls['n']}")
        if rng.random() < p:
            ans = t.gold
        else:                                   # correlated wrong answers: a per-item preferred wrong value
            wrongs = [f"w{zh}" for zh in range(3)]
            ans = random.Random(key + "|w").choice(wrongs) if rng.random() < 0.6 else rng.choice(wrongs)
        return {"text": f"Final answer: {ans}", "prompt_tokens": len(messages[-1]["content"]) // 4,
                "completion_tokens": 8}
    return CP.LocalModel(mid, gen, source, cost)


def recurrence_tool(text):
    m = re.search(r"a_0 = (\d+), a_1 = (\d+) and a_n = \((\d+)\*a_\(n-1\) \+ (\d+)\*a_\(n-2\) \+ (\d+)\) mod (\d+)"
                  r".*?What is a_(\d+)\?", text, re.S)
    if not m:
        return None
    a0, a1, p, q, r, mod, K = map(int, m.groups())
    a, b = a0, a1
    for _ in range(K - 1):
        a, b = b, (p * b + q * a + r) % mod
    return str(b if K else a0)


def run():
    t0 = time.perf_counter()
    random.seed(0)                              # TinyLM sampling draws its generator seeds from here
    probe = arith_tasks("+", N_PROBE, "PROBE") + arith_tasks("*", N_PROBE, "PROBE") + frontier_tasks(101, N_PROBE)
    test = arith_tasks("+", N_TEST, "TEST") + arith_tasks("*", N_TEST, "TEST") + frontier_tasks(202, N_TEST)
    by_text = {t.messages[-1]["content"]: t for t in probe + test}
    tiny = tinylm_model()
    small = sim_model("sim-small", SIM_SMALL, CP.MOCK, 1.0, by_text)
    large = sim_model("sim-large", SIM_LARGE, CP.MOCK, 4.0, by_text)
    up = sim_model("sim-upstream", SIM_UP, CP.UPSTREAM, 0.0, by_text)
    local = [tiny, small, large]
    profiles = {}
    for m in local:
        prof = CP.CapabilityProfile(m)
        prof.measure([(t.family, t.messages, (lambda txt, t=t: t.correct(CP._final(txt)))) for t in probe])
        profiles[m.id] = prof
    res = {"what": "tinylm-add is real own weights trained on CPU; sim-* models are simulated (labelled test_mock / "
                   "upstream); results validate routing/boundary logic and attribution, not model intelligence.",
           "profiles": {k: v.to_dict() for k, v in profiles.items()}, "policies": {}}
    configs = {
        "offline_no_tools": CP.FallbackPolicy(allow_tools=False),
        "offline_tools": CP.FallbackPolicy(),
        "upstream_public_only": CP.FallbackPolicy(offline=False, allow_upstream=True, max_upstream_calls=10 ** 6),
    }
    for name, pol in configs.items():
        router = CP.CapabilityRouter(local, profiles, pol, tools={"math.recurrence": recurrence_tool}, upstream=up)
        results = []
        for i, t in enumerate(test):
            dc = "public" if i % 2 == 0 else "private"         # half the tasks carry private data
            results.append(router.execute(t.family, t.messages, data_class=dc, prompt_text=t.prompt_text))
        att = CP.attribution(results, [t.correct for t in test])
        fam = {}
        for t, r in zip(test, results):
            d = fam.setdefault(t.family, {"n": 0, "correct": 0, "provenance": {}})
            d["n"] += 1
            d["correct"] += t.correct(r.answer)
            d["provenance"][r.provenance] = d["provenance"].get(r.provenance, 0) + 1
        leaked = sum(1 for i, r in enumerate(results) if r.provenance == CP.UPSTREAM and i % 2 == 1)
        res["policies"][name] = {"attribution": att, "by_family": fam, "private_tasks_sent_upstream": leaked,
                                 "upstream_calls": pol.upstream_calls}
    # single-model baselines (no routing): each local model answers everything greedily
    res["single_model_baselines"] = {}
    for m in local:
        ok = sum(t.correct(CP._final(m.generate(t.messages, 512, 0.0)["text"])) for t in test)
        res["single_model_baselines"][m.id] = ok / len(test)
    res["n_test"] = len(test)
    res["wall_seconds"] = time.perf_counter() - t0
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results",
                       "frontier_standalone.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("single_model_baselines", "n_test")}, indent=1))
    for k, v in res["policies"].items():
        print(k, json.dumps(v["attribution"]), "private->upstream", v["private_tasks_sent_upstream"])
    for k, v in res["profiles"].items():
        print(k, {f: round(x["lower"], 2) for f, x in v["families"].items()})


if __name__ == "__main__":
    run()
