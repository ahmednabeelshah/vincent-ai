"""Automated hyper-parameter optimisation: random search + successive halving (SHA / Hyperband bracket) with a resumable
study log. `objective(config, budget) -> score` must be resumable-by-restart cheap (budget in steps); promoted trials are
re-run with the larger budget (simple and robust; checkpoint warm-start can be supplied by the objective).
Search space spec: {"lr": ("log", 1e-4, 1e-2), "r": ("choice", [4, 8, 16]), "wd": ("uniform", 0, 0.1), "k": ("int", 1, 5)}.
Study log (JSONL) stores every evaluated (config, budget, score); re-running a finished study makes zero objective calls.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

Space = Dict[str, Tuple]


def sample(space: Space, rng: random.Random) -> Dict[str, Any]:
    out = {}
    for k, s in space.items():
        if s[0] == "log":
            out[k] = math.exp(rng.uniform(math.log(s[1]), math.log(s[2])))
        elif s[0] == "uniform":
            out[k] = rng.uniform(s[1], s[2])
        elif s[0] == "int":
            out[k] = rng.randint(s[1], s[2])
        elif s[0] == "choice":
            out[k] = rng.choice(s[1])
        else:
            raise ValueError(s[0])
    return out


def successive_halving(objective: Callable[[Dict[str, Any], int], float], space: Space, n_configs: int = 16, min_budget: int = 100,
                       eta: int = 3, max_budget: int = 900, seed: int = 0, log_path: Optional[Path] = None,
                       maximize: bool = True) -> Dict[str, Any]:
    rng = random.Random(seed)
    cache: Dict[str, float] = {}
    if log_path and Path(log_path).exists():
        for line in Path(log_path).read_text().splitlines():
            r = json.loads(line)
            cache[json.dumps([r["config"], r["budget"]], sort_keys=True)] = r["score"]
    configs = [sample(space, rng) for _ in range(n_configs)]
    budget, alive, rounds, calls = min_budget, list(range(n_configs)), [], 0
    while True:
        scores = {}
        for i in alive:
            key = json.dumps([configs[i], budget], sort_keys=True)
            if key not in cache:
                cache[key] = float(objective(configs[i], budget))
                calls += 1
                if log_path:
                    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
                    with open(log_path, "a") as f:
                        f.write(json.dumps({"config": configs[i], "budget": budget, "score": cache[key]}) + "\n")
            v = cache[key]      # a diverged trial (NaN) ranks last; NaN compares False and could otherwise be promoted
            scores[i] = v if not math.isnan(v) else (-math.inf if maximize else math.inf)
        ranked = sorted(alive, key=lambda i: scores[i], reverse=maximize)
        rounds.append({"budget": budget, "n": len(alive), "best": scores[ranked[0]]})
        if budget >= max_budget or len(alive) <= 1:
            break
        alive = ranked[:max(1, len(alive) // eta)]
        budget = min(max_budget, budget * eta)
    best = ranked[0]
    return {"best_config": configs[best], "best_score": scores[best], "rounds": rounds, "objective_calls": calls}
