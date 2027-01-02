"""Benchmark task generator. A task = decomposition into transactional *units* of oracle steps, a clean initial
world, and an end-state specification obtained by running the oracle plan on a fault-free world.
Argument strings may contain {var} templates filled from earlier step results."""
from __future__ import annotations
import random, re
from dataclasses import dataclass, field, replace
from typing import Optional
from .world import World, ToolError
from .tools import build_registry, ALL_GRANTS

NAMES = ["alpha", "bravo", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "jasper",
         "krypton", "lumen", "meridian", "nimbus"]
FACTS = ["capacity", "depth", "height", "span"]


@dataclass
class Step:
    tool: str
    args: dict
    save: Optional[str] = None


@dataclass
class Unit:
    steps: list
    targets: list = field(default_factory=list)   # ("fs", path, content) / ("kv", key, value) set by this unit


@dataclass
class Task:
    tid: str
    goal: str
    units: list
    files: dict
    docs: dict
    ro: tuple
    spec_fs: dict = field(default_factory=dict)
    spec_kv: dict = field(default_factory=dict)

    @property
    def steps(self): return [s for u in self.units for s in u.steps]
    @property
    def n_steps(self): return len(self.steps)

    def world(self) -> World:
        return World(self.files, {}, self.docs, self.ro)


def fill(args, vars_):
    def sub(v):
        if isinstance(v, str):
            def r(m):
                if m.group(1) not in vars_:
                    raise ToolError("invalid", f"unresolved variable {m.group(1)}")
                return str(vars_[m.group(1)])
            return re.sub(r"\{(\w+)\}", r, v)
        return v
    return {k: sub(v) for k, v in args.items()}


def _units(rng, n, docs):
    """Pick unit kinds whose sizes sum to n (sizes 2 or 3 compose any n>=2)."""
    sizes = []
    left = n
    while left > 0:
        s = 3 if left in (3, 5) or (left > 4 and rng.random() < .5) else 2
        s = min(s, left) if left >= 2 else 2
        sizes.append(s)
        left -= s
    us, nums, files = [], [], []     # numeric (kv_key) sources, files created
    for j, s in enumerate(sizes):
        p = f"u{j}"
        if s == 3:
            kinds = ["fact", "file"] + (["kvread"] if nums else [])
            k = rng.choice(kinds)
            if k == "fact":
                d = rng.choice(list(docs.values())); f = rng.choice(FACTS)
                steps = [Step("doc_search", {"query": d["title"].lower(), "limit": 1}, p + "s"),
                         Step("doc_get", {"id": "{" + p + "s}", "field": f}, p + "v"),
                         Step("kv_set", {"key": f"{d['title'].split()[-1].lower()}_{f}_{j}", "value": "{" + p + "v}"})]
                nums.append(steps[2].args["key"])
            elif k == "file":
                path = f"out/note{j}.txt"
                steps = [Step("fs_write", {"path": path, "content": f"entry {j} code {rng.randint(100, 999)}"}),
                         Step("fs_read", {"path": path}, p + "x"),
                         Step("kv_set", {"key": f"note{j}", "value": "{" + p + "x}"})]
                files.append(path)
            else:
                key = rng.choice(nums)
                steps = [Step("kv_get", {"key": key}, p + "g"),
                         Step("calc", {"expression": "{" + p + "g}*" + str(rng.randint(2, 9)) + "+" + str(rng.randint(1, 9))}, p + "r"),
                         Step("fs_write", {"path": f"out/calc{j}.txt", "content": "total={" + p + "r}"})]
        else:
            if files and rng.random() < .4:
                src = rng.choice(files)
                steps = [Step("fs_read", {"path": src}, p + "x"),
                         Step("fs_write", {"path": f"out/copy{j}.txt", "content": "copy:{" + p + "x}"})]
            else:
                expr = f"{rng.randint(10, 99)}*{rng.randint(2, 20)}-{rng.randint(1, 50)}"
                steps = [Step("calc", {"expression": expr}, p + "r"),
                         Step("kv_set", {"key": f"calc{j}", "value": "{" + p + "r}"})]
                nums.append(f"calc{j}")
        us.append(Unit(steps))
    return us


def make_task(seed: int, n_steps: int) -> Task:
    rng = random.Random(seed * 7919 + n_steps)
    docs = {f"d{i}": {"title": f"Station {NAMES[i]}", "text": f"Station {NAMES[i]} is a survey site.",
                      "facts": {f: rng.randint(10, 500) for f in FACTS}} for i in range(len(NAMES))}
    files = {"/work/ro/policy.txt": "read only policy", "/work/data/seed.txt": "42"}
    t = Task(f"t{seed}_{n_steps}", f"complete {n_steps}-step workflow", _units(rng, n_steps, docs),
             files, docs, ("/work/ro/policy.txt",))
    # oracle run on fault-free world -> spec + per-unit targets
    w, reg, vars_ = t.world(), build_registry(), {}
    for u in t.units:
        for s in u.steps:
            a = fill(s.args, vars_)
            res, canon, ca = reg.call(s.tool, a, ALL_GRANTS, w)
            if s.save:
                vars_[s.save] = res
            if canon == "fs_write":
                u.targets.append(("fs", w.resolve(ca["path"]), ca["content"]))
            elif canon == "kv_set":
                u.targets.append(("kv", ca["key"], ca["value"]))
    t.spec_fs, t.spec_kv = dict(w.fs), dict(w.kv)
    return t


def make_suite(n=60, seed=0):
    """>=50 tasks spanning 3..20 steps (round-robin over lengths)."""
    return [make_task(seed * 1000 + i, 3 + i % 18) for i in range(n)]


def diff_label(w: World, t: Task) -> str:
    """Classify end-state mismatch: extra side effect / wrong value / missing effect."""
    extra = [k for k in w.fs if k not in t.spec_fs] + [k for k in w.kv if k not in t.spec_kv]
    wrong = [k for k in t.spec_fs if k in w.fs and w.fs[k] != t.spec_fs[k]] + \
            [k for k in t.spec_kv if k in w.kv and w.kv[k] != t.spec_kv[k]]
    miss = [k for k in t.spec_fs if k not in w.fs] + [k for k in t.spec_kv if k not in w.kv]
    return "extra_side_effect" if extra else "wrong_value" if wrong else "missing_effect" if miss else "none"
