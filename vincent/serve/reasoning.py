"""Test-time reasoning inside the serving path (POST /v1/chat/completions), for any registry backend.

Opt-in per request with the extension field
    "vincent": {"effort": "none|low|medium|high|auto|early_stop", "verify": bool, "max_samples": int,
                "decompose": bool, "task_id": str}
(the legacy top-level `reasoning_effort` maps to `effort`), and per deployment with the version's `reasoning:` block
in models.yaml:
    reasoning: {enabled: true, default_effort: null, max_samples: 9, verify_by_default: false,
                suite: true, code_execution: true, code_seconds: 10}
`enabled: false` (or env VINCENT_REASONING=0) rejects any reasoning request with 400; `default_effort` applies it to
requests that did not ask; `max_samples` caps what a client may request.

Pipeline (every model call goes through the governed backend: same deadline, cancellation and token budget):
  1. adaptive effort: tier from vincent.engine.reasoning.EFFORT; `auto` = probe-then-escalate (2 samples, stop if
     they agree, else Beta-posterior early stopping up to 9; docs/research/efficiency.md);
  2. decomposition (planner call) when the tier or the request asks for it;
  3. alternative solutions: self-consistency samples with Beta early stopping; answers are grouped by exact symbolic
     equality (reasoning_bench.parse_exact) or numeric equality;
  4. verifier-backed checking when an OPERATOR verifier applies (clients can never supply gold answers or tests):
       - operator code contract for the exact prompt (VINCENT_CODE_CONTRACTS) -> sandbox (code_checks.check_reply)
       - the operator's reasoning_bench suite (exact question text or `task_id`): math by the exact sympy checker,
         code by the sandboxed hidden cases; unverified code candidates are ranked by code_selection (generated
         inputs + output clustering);
     a verified candidate wins over any plurality;
  5. self-correction: when no candidate verifies, the best one is sent back with the verifier's verdict (never the
     gold answer) for up to N rounds; a correction is adopted only if it verifies;
  6. uncertainty: agreement k/n of the selected answer and posterior (k+1)/(n+2), plus the verification status.
Prompts without any verifier degrade gracefully: plain self-consistency, `verified: null`,
`verification.status: "unverifiable"`; free-form replies with no extractable answer stop after two samples.

Accounting: every internal call (plan, samples, tool follow-ups, corrections) is metered. `worst_case()` gives the
reservation charged to the key's quota before any work, and the meter refuses a call that could exceed it, so the
settled usage can never exceed what was reserved.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..engine.reasoning import EFFORT, beta_gt_half, canon, run_tool_calls
from ..verifiers import extract_final_answer, math_equal
from . import governor as G

EFFORTS = ("none", "low", "medium", "high", "auto", "early_stop")
EXT_KEYS = {"effort", "verify", "max_samples", "decompose", "task_id"}
PLAN_TOKENS = 256
FEEDBACK_TOKENS = 96          # bound on the correction instruction we add


@dataclass
class Opts:
    effort: str
    verify: bool
    max_samples: int
    decompose: bool
    correct_rounds: int
    tool: bool
    task_id: Optional[str] = None


def deployment(meta: Dict[str, Any]) -> Dict[str, Any]:
    d = {"enabled": True, "default_effort": None, "max_samples": 9, "verify_by_default": False, "suite": True,
         "code_execution": True, "code_seconds": 10.0}
    d.update(meta.get("reasoning") or {})
    if os.environ.get("VINCENT_REASONING", "").strip().lower() in ("0", "false", "no", "off"):
        d["enabled"] = False
    return d


def parse(ext: Any, legacy_effort: Optional[str], deploy: Dict[str, Any]) -> Optional[Opts]:
    """Validate the request's reasoning options; None means a plain completion."""
    if ext is not None and not isinstance(ext, dict):
        raise G.ApiError(400, "'vincent' must be an object")
    ext = dict(ext or {})
    unknown = set(ext) - EXT_KEYS
    if unknown:
        raise G.ApiError(400, f"unknown 'vincent' option(s): {', '.join(sorted(unknown))}")
    effort = ext.get("effort", legacy_effort)
    if effort is not None and effort not in EFFORTS:
        raise G.ApiError(400, "effort/reasoning_effort must be one of " + "|".join(EFFORTS))
    verify = ext.get("verify")
    if verify is not None and not isinstance(verify, bool):
        raise G.ApiError(400, "'vincent.verify' must be a boolean")
    asked = bool(ext) or (effort not in (None, "none"))
    if asked and not deploy["enabled"]:
        raise G.ApiError(400, "reasoning is disabled for this deployment", code="reasoning_disabled")
    if not asked:
        if not deploy["enabled"] or not deploy.get("default_effort") or effort == "none":
            return None
        effort = deploy["default_effort"]
    effort = effort or "early_stop"
    verify = bool(deploy["verify_by_default"]) if verify is None else verify
    if effort == "none" and not verify:
        return None
    cfg = EFFORT["early_stop" if effort == "auto" else effort]
    cap = max(1, int(deploy["max_samples"]))
    ms = ext.get("max_samples")
    if ms is not None and (not isinstance(ms, int) or isinstance(ms, bool) or not 1 <= ms <= cap):
        raise G.ApiError(400, f"'vincent.max_samples' must be an integer in [1, {cap}]")
    dec = ext.get("decompose")
    if dec is not None and not isinstance(dec, bool):
        raise G.ApiError(400, "'vincent.decompose' must be a boolean")
    tid = ext.get("task_id")
    if tid is not None and (not isinstance(tid, str) or len(tid) > 128):
        raise G.ApiError(400, "'vincent.task_id' must be a short string")
    rounds = cfg["correct_rounds"] if cfg["verify"] else 0
    if verify:
        rounds = max(rounds, 1)
    return Opts(effort, bool(verify or cfg["verify"]), min(cap, ms or cfg["max_samples"]),
                cfg["decompose"] if dec is None else dec, rounds, cfg["tool"], tid)


# ------------------------------------------------------------------------------ verifiers (operator-owned only)
@dataclass
class Verdict:
    ok: bool
    status: str           # passed | failed | skipped
    detail: str


@dataclass
class Verifier:
    name: str
    domain: str                                        # math | code
    check: Callable[[str], Verdict]
    rank: Optional[Callable[[List[str]], Optional[int]]] = None     # unverified-candidate ranking (code_selection)


_SUITE: Dict[str, Any] = {}


def _suite_tasks() -> Dict[str, dict]:
    if "tasks" not in _SUITE:
        from ..benchmarks.reasoning_bench import load_suite
        try:
            tasks = load_suite().tasks
        except Exception:  # noqa: BLE001 - a missing suite only disables this verifier
            tasks = ()
        _SUITE["tasks"] = {t["id"]: t for t in tasks}
        _SUITE["by_q"] = {t["question"].strip(): t for t in tasks}
    return _SUITE["tasks"]


def find_verifier(question: str, opts: Opts, deploy: Dict[str, Any]) -> Optional[Verifier]:
    from ..code_checks import check_reply, load_contract
    seconds = float(deploy["code_seconds"])
    if deploy["code_execution"]:
        contract = load_contract(question)
        if contract is not None:
            def contract_check(text: str) -> Verdict:
                c = check_reply(text, contract, seconds)
                return Verdict(c.status == "passed", c.status, c.detail)
            return Verifier("operator_contract", "code", contract_check)
    if not deploy["suite"]:
        return None
    tasks = _suite_tasks()
    task = tasks.get(opts.task_id) if opts.task_id else _SUITE["by_q"].get(question.strip())
    if opts.task_id and task is None:
        raise G.ApiError(400, "unknown 'vincent.task_id'")
    if task is None:
        return None
    from ..benchmarks import reasoning_bench as rb
    if task["domain"] == "math":
        def math_check(text: str) -> Verdict:
            v = rb.check_math_answer(text, task)
            return Verdict(v.ok, v.status, v.detail)
        return Verifier(f"reasoning_bench:{task['id']}", "math", math_check)
    if not deploy["code_execution"]:
        return None
    from ..benchmarks.code_selection import Prober, select

    def code_check(text: str) -> Verdict:
        v = rb.check_code_answer(text, task, seconds=seconds)
        return Verdict(v.ok, v.status, v.detail)

    def rank(texts: List[str]) -> Optional[int]:
        try:
            return select(texts, task, Prober(seconds=2.0))["index"]
        except Exception:  # noqa: BLE001 - ranking is advisory
            return None
    return Verifier(f"reasoning_bench:{task['id']}", "code", code_check, rank)


# ------------------------------------------------------------------------------ metering
class BudgetExhausted(Exception):
    pass


@dataclass
class Meter:
    """Counts every internal call; refuses one whose worst case would exceed the reserved budget."""
    call: G.Call
    backend: Any
    token_budget: int
    byte_budget: int
    stop: Optional[List[str]] = None
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_bytes: int = 0
    completion_bytes: int = 0
    finish: List[str] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def gen(self, msgs: List[Dict[str, str]], max_tokens: int, temperature: float) -> str:
        pt = sum(self.backend.count_tokens(m["content"]) for m in msgs)
        pb = sum(len(m["content"].encode()) for m in msgs)
        if self.tokens + pt + max_tokens > self.token_budget or \
                self.prompt_bytes + self.completion_bytes + pb + 4 * max_tokens > self.byte_budget:
            raise BudgetExhausted()
        r = G.generate(self.call, self.backend, msgs, max_tokens, temperature, self.stop)
        self.calls += 1
        self.prompt_tokens += r["prompt_tokens"]
        self.completion_tokens += r["completion_tokens"]
        self.prompt_bytes += pb
        self.completion_bytes += len(r["text"].encode())
        self.finish.append(r["finish_reason"])
        return r["text"]


def max_calls(opts: Opts) -> int:
    return int(opts.decompose) + opts.max_samples * (2 if opts.tool else 1) + opts.correct_rounds


def worst_case(opts: Opts, prompt_tokens: int, prompt_bytes: int, max_tokens: int) -> tuple:
    """(tokens, bytes) reservation covering every call the pipeline may make (prompts grow by plan/answer/feedback)."""
    per_tokens = prompt_tokens + PLAN_TOKENS + FEEDBACK_TOKENS + 2 * max_tokens
    per_bytes = prompt_bytes + 4 * (PLAN_TOKENS + FEEDBACK_TOKENS + 2 * max_tokens)
    n = max_calls(opts)
    return n * per_tokens, n * per_bytes


# ------------------------------------------------------------------------------ answers
def _answer(text: str) -> Optional[str]:
    if "```" in text:
        from ..benchmarks.reasoning_bench import extract_single_code
        code = extract_single_code(text)
        return "code:" + hashlib.sha256(" ".join(code.split()).encode()).hexdigest()[:16] if code else None
    a = extract_final_answer(text)
    return a.strip() if a and a.strip() else None


def _same(a: str, b: str) -> bool:
    if canon(a) == canon(b):
        return True
    if a.startswith("code:") or b.startswith("code:") or len(a) > 200 or len(b) > 200:
        return False
    try:
        from ..benchmarks.reasoning_bench import _same as exact_same, parse_exact
        return bool(exact_same(parse_exact(a), parse_exact(b)))
    except Exception:  # noqa: BLE001
        return math_equal(a, b).ok


def _groups(answers: List[Optional[str]]) -> List[List[int]]:
    groups: List[List[int]] = []
    for i, a in enumerate(answers):
        if a is None:
            continue
        for g in groups:
            if _same(a, answers[g[0]]):
                g.append(i)
                break
        else:
            groups.append([i])
    return sorted(groups, key=lambda g: (-len(g), g[0]))


# ------------------------------------------------------------------------------ pipeline
def run(meter: Meter, messages: List[Dict[str, str]], opts: Opts, verifier: Optional[Verifier],
        max_tokens: int, temperature: float) -> Dict[str, Any]:
    trace: List[str] = [f"effort={opts.effort}"]
    question = messages[-1]["content"]
    base = messages[:-1]
    budget_hit = False
    if opts.decompose:
        try:
            plan = meter.gen(base + [{"role": "user", "content": "Break this problem into numbered sub-steps. "
                                      "Do not solve it.\n" + question}], min(max_tokens, PLAN_TOKENS), 0.2)
            question = f"{question}\n\nPlan:\n{plan}\nNow solve step by step and end with 'Final answer: ...'."
            trace.append("decomposed")
        except BudgetExhausted:
            budget_hit = True
    msgs = base + [{"role": "user", "content": question}]
    temp = 0.0 if opts.max_samples == 1 else max(temperature, 0.7)

    def draw() -> str:
        t = meter.gen(msgs, max_tokens, temp)
        tool = run_tool_calls(t) if opts.tool else None
        if tool:
            t = meter.gen(msgs + [{"role": "assistant", "content": t}, {"role": "user", "content": "Tool results:\n"
                                  + tool + "\nContinue and give the final answer."}], max_tokens, 0.0)
            trace.append("tool")
        return t

    texts: List[str] = []
    answers: List[Optional[str]] = []
    verdicts: List[Optional[Verdict]] = []
    tau = 0.85 if opts.max_samples <= 3 else 0.95
    check = verifier is not None and (opts.verify or opts.effort != "none")
    for n in range(1, opts.max_samples + 1):
        try:
            texts.append(draw())
        except BudgetExhausted:
            budget_hit = True
            break
        answers.append(_answer(texts[-1]))
        verdicts.append(verifier.check(texts[-1]) if check else None)
        if verdicts[-1] is not None and verdicts[-1].ok:
            trace.append(f"verified_sample={n}")
            break
        if n >= 2:
            if all(a is None for a in answers):
                trace.append("no_extractable_answer")
                break
            groups = _groups(answers)
            k = len(groups[0]) if groups else 0
            if opts.effort == "auto" and n == 2:
                if k == 2:
                    trace.append("probe_agree")
                    break
                trace.append("escalate")
            if beta_gt_half(k, n) >= tau:
                break
    if not texts:
        raise G.ApiError(429, "token budget too small for the requested reasoning", "rate_limit_error", "budget")

    groups = _groups(answers)
    passing = [i for i, v in enumerate(verdicts) if v is not None and v.ok]
    if passing:
        rule, idx = "verified", passing[0]
    elif verifier is not None and verifier.rank is not None and check and len(texts) > 1:
        r = verifier.rank(texts)
        rule, idx = ("code_selection", r) if r is not None else ("first", 0)
    elif groups:
        rule, idx = "plurality", groups[0][0]
    else:
        rule, idx = "first", 0
    text, verdict = texts[idx], verdicts[idx]
    group = next((g for g in groups if idx in g), [idx] if answers[idx] is not None else [])
    k, n = len(group), len(texts)
    corrected = False
    if check and verdict is not None and not verdict.ok:
        for _ in range(opts.correct_rounds):
            feedback = (f"Your answer failed independent verification ({verdict.detail[:160]}). Re-check carefully and "
                        "give a corrected answer" + (" as one Python code block." if verifier.domain == "code"
                                                     else ", ending with 'Final answer: ...'."))
            try:
                fixed = meter.gen(msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": feedback}],
                                  max_tokens, 0.3)
            except BudgetExhausted:
                budget_hit = True
                break
            trace.append("self_correct")
            v = verifier.check(fixed)
            if v.ok:                                   # adopt a correction only if it verifies
                text, verdict, corrected, rule = fixed, v, True, "self_corrected"
                break
    verified = None if verdict is None else (verdict.status == "passed")
    if verdict is None:
        status, detail = "unverifiable", "no operator verifier applies to this prompt"
    else:
        status, detail = verdict.status, verdict.detail
    conf = (k + 1) / (n + 2) if k else None
    if conf is not None and verified is False:
        conf *= 0.5
    if budget_hit:
        trace.append("budget_exhausted")
    return {"text": text, "finish_reason": "stop", "meta": {
        "effort": opts.effort, "samples": n, "calls": meter.calls, "decomposed": "decomposed" in trace,
        "selection": rule, "self_corrected": corrected, "verifier": verifier.name if verifier else None,
        "verified": verified, "verification": {"status": status, "detail": detail},
        "answer": answers[idx] if not corrected else _answer(text),
        "agreement": {"top": k, "of": n}, "confidence": None if conf is None else round(conf, 4),
        "budget_exhausted": budget_hit, "trace": trace}}
