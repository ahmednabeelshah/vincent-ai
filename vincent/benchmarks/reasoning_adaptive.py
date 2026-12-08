"""Intelligence-per-token harness: fixed-budget baselines vs adaptive depth + routing + compression.

Every policy is scored by the independent checker of ``reasoning_bench`` (math: exact symbolic;
code: hidden cases in the real sandbox), and every policy reports accuracy AND tokens.

Policies (built from existing parts, nothing re-implemented):
  * ``single``        1 sample, full context (effort "none").
  * ``bon5`` / ``bon9`` fixed best-of-N, full context: math = plurality vote over all N samples
    (``engine.reasoning.adaptive_consistency`` with a threshold it can never reach); code = first
    sample that passes the *visible* example in the sandbox (cheap self-check), else sample 1.
  * ``adaptive``      difficulty router (``engine.router.NeuralRouter`` trained on the routing
    dataset's difficulty labels) picks an effort tier (``engine.reasoning.EFFORT`` max_samples);
    math uses Beta-posterior early stopping; code stops at the first visible-passing sample; the
    context is compressed with ``memory.compression.compress``.
  * ablations: ``adaptive_oracle`` (operator difficulty labels instead of the router: upper bound),
    ``adaptive_full_ctx`` (no compression), ``early_stop9`` (no routing, max 9, compressed).

The solver is a SIMULATED model with stated noise, NOT a language model: per-sample correctness
p = sigmoid(logit(p_d) + task offset), wrong answers drawn from the task's known wrong answers /
known wrong programs (so errors are correlated, as in real models), a small rate of unmarked
answers, and completion lengths drawn from a log-normal per difficulty. These parameters are
assumptions, not fitted to any model; the harness measures the *policies* given that noise.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field

import numpy as np

from ..engine.reasoning import EFFORT, adaptive_consistency
from ..memory.compression import compress
from ..memory.text import count_tokens
from .reasoning_bench import Suite, check_answer, code_reply

TIER_BY_DIFFICULTY = {1: "low", 2: "medium", 3: "high"}
DIFFICULTY_LABEL = {1: "easy", 2: "medium", 3: "hard"}
LABEL_TIER = {"easy": "low", "medium": "medium", "hard": "high"}

PROFILES = {
    # p_d = per-sample correctness by difficulty; completion length means by difficulty (tokens).
    "sim_strong": {"p": {1: 0.9, 2: 0.7, 3: 0.5}, "offset_sd": 0.8, "unmarked": 0.03,
                   "length": {1: 250, 2: 500, 3: 900}, "code_extra": 200},
    "sim_weak": {"p": {1: 0.7, 2: 0.45, 3: 0.3}, "offset_sd": 0.8, "unmarked": 0.05,
                 "length": {1: 250, 2: 500, 3: 900}, "code_extra": 200},
}

FILLER = [
    "Earlier in this session we discussed the deployment schedule for the staging cluster.",
    "The quarterly planning notes mention three open hiring requisitions.",
    "A colleague asked whether the coffee machine on the fourth floor was repaired.",
    "The style guide prefers active voice and short paragraphs in reports.",
    "Last week's incident review concluded that the alert thresholds were too noisy.",
    "Someone shared a link to a conference talk about distributed tracing.",
    "The design team is still choosing between two colour palettes for the dashboard.",
    "Travel requests for the offsite must be submitted by the end of the month.",
    "The build server was upgraded and now caches dependencies between runs.",
    "There was a long thread about naming conventions for feature flags.",
    "Marketing wants a short summary of the release notes for the newsletter.",
    "The legal team reviewed the open-source licence list again.",
    "We agreed to rotate the on-call schedule every two weeks.",
    "The meeting about the office move was rescheduled to Thursday afternoon.",
    "A reminder was posted to update the onboarding checklist.",
    "The analytics export job occasionally times out on large accounts.",
]


def _rng(*parts) -> random.Random:
    return random.Random(int(hashlib.sha256(repr(parts).encode()).hexdigest()[:16], 16))


def context_for(task: dict, n_filler: int = 36) -> list:
    """Deterministic chat history of irrelevant sentences followed by the question (one 'sentence')."""
    r = _rng("ctx", task["id"])
    return [r.choice(FILLER) for _ in range(n_filler)] + [task["question"]]


@dataclass
class Prompt:
    text: str
    tokens: int
    has_question: bool


def build_prompt(task: dict, compressed: bool, slack: int = 40) -> Prompt:
    sentences = context_for(task)
    if not compressed:
        text = " ".join(sentences)
        return Prompt(text, count_tokens(text), True)
    c = compress(task["question"], sentences, budget=count_tokens(task["question"]) + slack)
    return Prompt(c.text, c.tokens, (len(sentences) - 1) in c.kept)


@dataclass
class SimulatedSolver:
    """Noisy stand-in for a model. Deterministic given (profile, seed, task, sample index)."""
    profile: str
    seed: int
    calls: int = 0
    completion_tokens: int = 0
    params: dict = field(init=False)

    def __post_init__(self):
        self.params = PROFILES[self.profile]

    def p_correct(self, task: dict) -> float:
        base = self.params["p"][task["difficulty"]]
        offset = _rng("offset", self.profile, task["id"]).gauss(0, self.params["offset_sd"])
        z = math.log(base / (1 - base)) + offset
        return 1 / (1 + math.exp(-z))

    def sample(self, task: dict, prompt: Prompt, index: int) -> tuple:
        """Return (reply text, completion tokens)."""
        r = _rng("sample", self.profile, self.seed, task["id"], index)
        p = self.p_correct(task) if prompt.has_question else 0.0
        mean = self.params["length"][task["difficulty"]] + (self.params["code_extra"] if task["domain"] == "code" else 0)
        tokens = max(20, int(round(mean * math.exp(r.gauss(0, 0.3) - 0.045))))
        correct = r.random() < p
        if task["domain"] == "math":
            if correct:
                forms = [task["answer"]] + list(task.get("accepted_forms", []))
                ans = r.choice(forms)
            else:
                ans = r.choices(task["wrong_answers"], weights=[0.5, 0.3, 0.2][:len(task["wrong_answers"])])[0]
            text = (f"... so the result is {ans}" if r.random() < self.params["unmarked"]
                    else f"Reasoning steps ...\n\\boxed{{{ans}}}")
        else:
            text = code_reply(task["reference"] if correct else r.choice(task["cheats"])["code"])
        self.calls += 1
        self.completion_tokens += tokens
        return text, tokens


class CheckCache:
    """Sandbox verdicts are deterministic per (task, reply, visible_only): cache them to keep CPU modest."""

    def __init__(self):
        self.store, self.sandbox_runs = {}, 0

    def __call__(self, reply: str, task: dict, visible_only: bool = False):
        key = (task["id"], hashlib.sha256(reply.encode()).hexdigest(), visible_only)
        if key not in self.store:
            if task["domain"] == "code":
                self.sandbox_runs += 1
                self.store[key] = check_answer(reply, task, visible_only=visible_only)
            else:
                self.store[key] = check_answer(reply, task)
        return self.store[key]


@dataclass(frozen=True)
class Policy:
    name: str
    tier: str | None          # fixed tier name, or None = routed
    route: str | None         # "router" | "oracle" | None
    early_stop: bool
    compressed: bool
    max_samples: int | None = None
    select: str = "visible"   # code only: "visible" = first visible-passing sample; "diff" = code_selection


POLICIES = (
    Policy("single", "none", None, False, False),
    Policy("bon5", "medium", None, False, False),
    Policy("bon9", "high", None, False, False),
    Policy("adaptive", None, "router", True, True),
    Policy("adaptive_oracle", None, "oracle", True, True),
    Policy("adaptive_full_ctx", None, "router", True, False),
    Policy("early_stop9", "high", None, True, True),
)

#: Code-sample selection with independently generated inputs (``code_selection``), same budgets.
SELECT_POLICIES = (
    Policy("bon5_select", "medium", None, False, False, select="diff"),
    Policy("bon9_select", "high", None, False, False, select="diff"),
    Policy("early_stop9_select", "high", None, True, True, select="diff"),
)


def train_difficulty_router(seed: int = 0):
    """NeuralRouter over the routing dataset's difficulty labels (train split, coding/reasoning prompts)."""
    from ..engine.router import NeuralRouter
    from ..routing import dataset as routing_data
    rows = [r for r in routing_data.split(routing_data.load(), "train")
            if r["label"] in ("coding", "pro_code", "reasoning")]
    router = NeuralRouter(["easy", "medium", "hard"], seed=seed)
    router.fit([r["text"] for r in rows], [r["difficulty"] for r in rows])
    return router, len(rows)


def run_policy(policy: Policy, task: dict, solver: SimulatedSolver, check: CheckCache, routed_tier: str,
               prober=None) -> dict:
    tier = policy.tier or (routed_tier if policy.route == "router" else TIER_BY_DIFFICULTY[task["difficulty"]])
    max_samples = policy.max_samples or EFFORT[tier]["max_samples"]
    prompt = build_prompt(task, policy.compressed)
    replies, tokens = [], 0

    def draw():
        nonlocal tokens
        text, t = solver.sample(task, prompt, len(replies))
        replies.append(text)
        tokens += prompt.tokens + t       # the prompt is re-sent per sample (no prefix caching assumed)
        return text

    if task["domain"] == "math":
        if max_samples == 1:
            chosen = draw()
        else:
            out = adaptive_consistency(draw, max_samples, tau=None if policy.early_stop else 2.0)
            chosen = out["text"]
    elif policy.select == "diff" and max_samples > 1:
        from .code_selection import sample_until_agreement, select
        if policy.early_stop:
            chosen = sample_until_agreement(draw, task, prober, max_samples)["text"]
        else:
            for _ in range(max_samples):
                draw()
            chosen = replies[select(replies, task, prober)["index"]]
    else:
        chosen = None
        for _ in range(max_samples):
            reply = draw()
            if max_samples == 1:
                chosen = reply
                break
            if chosen is None and check(reply, task, visible_only=True).ok:
                chosen = reply
                if policy.early_stop:
                    break
        chosen = chosen or replies[0]
    verdict = check(chosen, task)
    return {"id": task["id"], "domain": task["domain"], "difficulty": task["difficulty"], "tier": tier,
            "samples": len(replies), "tokens": tokens, "prompt_tokens": prompt.tokens,
            "question_kept": prompt.has_question, "ok": bool(verdict.ok), "status": verdict.status}


def _ratio_boot(ok_a, tok_a, ok_b, tok_b, iters=2000, seed=0):
    """Paired bootstrap over tasks of acc-per-1k-tokens(a) - acc-per-1k-tokens(b) (ratio of sums)."""
    ok_a, tok_a, ok_b, tok_b = map(lambda v: np.asarray(v, float), (ok_a, tok_a, ok_b, tok_b))
    n = len(ok_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    diff = ok_a[idx].sum(1) / tok_a[idx].sum(1) * 1000 - ok_b[idx].sum(1) / tok_b[idx].sum(1) * 1000
    lo, hi = np.quantile(diff, [0.025, 0.975])
    return {"delta": float(ok_a.sum() / tok_a.sum() * 1000 - ok_b.sum() / tok_b.sum() * 1000),
            "lo": float(lo), "hi": float(hi), "p_better": float((diff > 0).mean())}


def evaluate(suite: Suite, *, profiles=("sim_strong", "sim_weak"), seeds=(0, 1, 2, 3, 4), policies=POLICIES,
             router=None, baselines=("single", "bon5", "bon9")) -> dict:
    from ..improve.stats import mean_std, paired_bootstrap, wilson
    if router is None:
        router, n_train = train_difficulty_router()
    else:
        n_train = None
    texts = [t["question"] for t in suite.tasks]
    labels = [lbl for lbl, _ in (router.route(q) for q in texts)]
    routed = {t["id"]: LABEL_TIER[lbl] for t, lbl in zip(suite.tasks, labels)}
    router_acc = float(np.mean([lbl == DIFFICULTY_LABEL[t["difficulty"]] for t, lbl in zip(suite.tasks, labels)]))
    check = CheckCache()
    from .code_selection import Prober
    prober = Prober()
    report = {"profiles": {}, "router": {"train_rows": n_train, "accuracy_vs_operator_difficulty": round(router_acc, 4),
                                         "predicted": dict(zip([t["id"] for t in suite.tasks], labels))},
              "prompt_tokens": {"full_mean": float(np.mean([build_prompt(t, False).tokens for t in suite.tasks])),
                                "compressed_mean": float(np.mean([build_prompt(t, True).tokens for t in suite.tasks])),
                                "question_retained": float(np.mean([build_prompt(t, True).has_question for t in suite.tasks]))}}
    for profile in profiles:
        rows = {p.name: [] for p in policies}
        for seed in seeds:
            for p in policies:
                solver = SimulatedSolver(profile, seed)
                for task in suite.tasks:
                    rows[p.name].append({**run_policy(p, task, solver, check, routed[task["id"]], prober), "seed": seed})
        ids = [t["id"] for t in suite.tasks]
        per_task = {name: {i: [r for r in rs if r["id"] == i] for i in ids} for name, rs in rows.items()}
        summary = {}
        for name, rs in rows.items():
            k, n, tok = sum(r["ok"] for r in rs), len(rs), sum(r["tokens"] for r in rs)
            seed_acc = [np.mean([r["ok"] for r in rs if r["seed"] == s]) for s in seeds]
            seed_eff = [sum(r["ok"] for r in rs if r["seed"] == s) / sum(r["tokens"] for r in rs if r["seed"] == s) * 1000
                        for s in seeds]
            summary[name] = {
                "accuracy": round(k / n, 4), "wilson95_pooled": [round(v, 4) for v in wilson(k, n)],
                "accuracy_seed_mean_std": {key: round(v, 4) if isinstance(v, float) else v for key, v in mean_std(seed_acc).items()},
                "tokens_per_task": round(tok / n, 1), "samples_per_task": round(np.mean([r["samples"] for r in rs]), 3),
                "acc_per_1k_tokens": round(k / tok * 1000, 4),
                "acc_per_1k_seed_mean_std": {key: round(v, 4) if isinstance(v, float) else v for key, v in mean_std(seed_eff).items()},
                "by_domain": {d: round(float(np.mean([r["ok"] for r in rs if r["domain"] == d])), 4)
                              for d in ("math", "code") if any(r["domain"] == d for r in rs)},
                "unverified": sum(r["status"] == "skipped" for r in rs),
            }
        comparisons = {}
        for cand in ("adaptive", "adaptive_oracle", "adaptive_full_ctx", "early_stop9"):
            if cand not in rows:
                continue
            for base in baselines:
                acc_c = [np.mean([r["ok"] for r in per_task[cand][i]]) for i in ids]
                acc_b = [np.mean([r["ok"] for r in per_task[base][i]]) for i in ids]
                tok_c = [np.mean([r["tokens"] for r in per_task[cand][i]]) for i in ids]
                tok_b = [np.mean([r["tokens"] for r in per_task[base][i]]) for i in ids]
                comparisons[f"{cand}_vs_{base}"] = {
                    "accuracy": {k2: round(v, 4) for k2, v in paired_bootstrap(acc_c, acc_b, seed=1).items()},
                    "token_ratio": round(sum(tok_c) / sum(tok_b), 4),
                    "acc_per_1k": {k2: round(v, 4) for k2, v in _ratio_boot(acc_c, tok_c, acc_b, tok_b, seed=2).items()},
                }
        code_ids = [t["id"] for t in suite.tasks if t["domain"] == "code"]
        code_cmp = {}
        for cand, base in (("bon5_select", "bon5"), ("bon9_select", "bon9"), ("early_stop9_select", "early_stop9"),
                           ("bon9_select", "single"), ("early_stop9_select", "single")):
            if cand in rows and base in rows and code_ids:
                acc_c = [np.mean([r["ok"] for r in per_task[cand][i]]) for i in code_ids]
                acc_b = [np.mean([r["ok"] for r in per_task[base][i]]) for i in code_ids]
                code_cmp[f"{cand}_vs_{base}"] = {
                    "code_accuracy": {k2: round(v, 4) for k2, v in paired_bootstrap(acc_c, acc_b, seed=3).items()},
                    "code_runs": len(code_ids) * len(seeds)}
        report["profiles"][profile] = {"params": PROFILES[profile], "policies": summary, "paired_vs_baselines": comparisons,
                                       "code_selection_vs_visible": code_cmp}
    report["sandbox_runs"] = check.sandbox_runs
    report["selection_sandbox"] = {"executions": prober.executions, "wall_seconds": round(prober.wall, 2),
                                   "distinct_programs": len(prober.cache)}
    report["seeds"] = list(seeds)
    report["n_tasks"] = len(suite.tasks)
    return report
