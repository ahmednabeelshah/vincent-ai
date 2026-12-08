"""IntelligenceEngine: route -> (retrieve) -> adaptive compute -> candidates -> verify -> self-correct -> calibrate.

Policy (avoids unnecessary inference): a prompt whose router confidence is high AND estimated difficulty is low is
answered with ONE backend call (effort 'none'); everything else escalates by effort tier:
  low    : adaptive self-consistency up to 3 samples (+ tool calls)
  medium : up to 5 samples, independent verification, 1 self-correction round
  high   : up to 9 samples, planner decomposition, verification, 2 correction rounds, multi-agent debate on disagreement
`effort='early_stop'` (the default) skips difficulty routing and uses Beta-posterior early stopping up to 9 samples:
on held-out tasks prompt-based difficulty routing never beat it (docs/research/efficiency.md); disagreement among
the first samples is the useful difficulty signal, and early stopping already acts on it.
`effort='auto'` (legacy) picks the tier from difficulty + router uncertainty ONLY when the effort router is enabled
(`effort_router=True` or env VINCENT_EFFORT_ROUTER=1); otherwise 'auto' runs as 'early_stop' and the router is not
consulted. Independent held-out measurement (vincent/evalsuite/router_eval.py, docs/results/effort_router_eval.json)
found it does not beat fixed-effort baselines. Every call is metered (calls, tokens).
Backends are pluggable (Databricks API, local vLLM/transformers, mock) via the 3-method `Backend` protocol.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from ..datafactory.scoring import DifficultyModel
from ..verifiers import extract_final_answer, math_equal
from .memory import HierarchicalMemory
from .reasoning import EFFORT, Calibrator, adaptive_consistency, run_tool_calls, canon
from .router import NeuralRouter


class Backend(Protocol):
    name: str

    def generate(self, messages: List[Dict[str, str]], max_tokens: int = 512, temperature: float = 0.7) -> Dict[str, Any]:
        """-> {'text': str, 'prompt_tokens': int, 'completion_tokens': int}"""


@dataclass
class EngineResult:
    text: str
    answer: Optional[str]
    confidence: float
    effort: str
    route: str
    calls: int
    tokens: int
    verified: Optional[bool] = None
    trace: List[str] = field(default_factory=list)
    latency_s: float = 0.0


class _Meter:
    def __init__(self, backend: Backend):
        self.b, self.calls, self.tokens = backend, 0, 0

    def gen(self, msgs, max_tokens=512, temperature=0.7) -> str:
        r = self.b.generate(msgs, max_tokens=max_tokens, temperature=temperature)
        self.calls += 1
        self.tokens += int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0))
        return r["text"]


class IntelligenceEngine:
    def __init__(self, solver: Backend, verifier: Optional[Backend] = None, router: Optional[NeuralRouter] = None,
                 memory: Optional[HierarchicalMemory] = None, difficulty: Optional[DifficultyModel] = None,
                 calibrator: Optional[Calibrator] = None, parallel: int = 1, easy_conf: float = 0.8, easy_diff: float = 0.35,
                 effort_router: Optional[bool] = None):
        self.solver, self.verifier = solver, verifier or solver
        self.router, self.memory = router, memory
        self.diff = difficulty or DifficultyModel()
        self.calib, self.parallel, self.easy_conf, self.easy_diff = calibrator, parallel, easy_conf, easy_diff
        self.effort_router = (os.environ.get("VINCENT_EFFORT_ROUTER") == "1") if effort_router is None else effort_router

    def pick_effort(self, prompt: str, route: str, rconf: float) -> str:
        d = self.diff.predict(prompt)
        if rconf >= self.easy_conf and d < self.easy_diff and route in ("fast_chat", "general", "summarization"):
            return "none"
        if d < self.easy_diff and rconf >= self.easy_conf:
            return "low"
        return "medium" if d < 0.7 else "high"

    def solve(self, prompt: str, effort: str = "early_stop", system: str = "", verify_fn=None) -> EngineResult:
        t0 = time.perf_counter()
        note = []
        if effort == "auto" and not self.effort_router:
            effort, note = "early_stop", ["auto->early_stop (effort router disabled)"]
        use_router = self.router is not None and self.effort_router
        route, rconf = self.router.route(prompt) if use_router else ("general", 0.5)
        if effort == "auto":
            effort = self.pick_effort(prompt, route, rconf)
        cfg = EFFORT[effort]
        m = _Meter(self.solver)
        trace = [f"route={route}({rconf:.2f}) effort={effort}"] + note
        ctx = self.memory.build_context(prompt) if self.memory else ""
        base = ([{"role": "system", "content": system}] if system else []) + (
            [{"role": "system", "content": "Relevant verified memory:\n" + ctx}] if ctx else [])
        if ctx:
            trace.append("rag=on")
        question = prompt
        if cfg["decompose"]:
            plan = m.gen(base + [{"role": "user", "content": "Break this problem into numbered sub-steps. Do not solve it.\n" + prompt}], 256, 0.2)
            question = f"{prompt}\n\nPlan:\n{plan}\nNow solve step by step and end with 'Final answer: ...'."
            trace.append("decomposed")
        msgs = base + [{"role": "user", "content": question}]

        def sample() -> str:
            t = m.gen(msgs, 512, 0.0 if cfg["max_samples"] == 1 else 0.8)
            tool = run_tool_calls(t) if cfg["tool"] else None
            if tool:
                t = m.gen(msgs + [{"role": "assistant", "content": t}, {"role": "user", "content": "Tool results:\n" + tool + "\nContinue and give the final answer."}], 512, 0.0)
                trace.append("tool")
            return t

        if cfg["max_samples"] == 1:
            text = sample()
            ans = extract_final_answer(text)
            conf = rconf
            res = EngineResult(text, ans, self.calib(conf) if self.calib else conf, effort, route, m.calls, m.tokens, None, trace)
            res.latency_s = time.perf_counter() - t0
            return res
        r = adaptive_consistency(sample, cfg["max_samples"])
        text, ans, conf = r["text"], r["answer"], r["confidence"]
        trace.append(f"samples={r['samples']} agree={r['agree']}")
        cands = sorted({a for a in r["answers"] if a})
        if effort == "high" and r["agree"] / max(1, r["samples"]) < 0.5 and len(cands) > 1:
            # no clear plurality: debate round. The judge may only CHOOSE among candidates (a judge that
            # re-solves from scratch would just add one more noisy sample and can undo a good vote).
            d = _Meter(self.verifier).gen(base + [{"role": "user", "content": f"Question: {prompt}\nCandidate answers: {'; '.join(cands)}\nDecide which candidate is correct and end with 'Final answer: ...'."}], 384, 0.0)
            da = extract_final_answer(d)
            if da and any(canon(da) == canon(c) for c in cands):
                ans, text = da, d
                trace.append("debate")
        verified = None
        if cfg["verify"]:
            verified = self._verify(prompt, text, ans, verify_fn, trace)
            rounds = cfg["correct_rounds"]
            while verified is False and rounds > 0:
                rounds -= 1
                fixed = m.gen(msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": "That answer failed verification. Re-check carefully and give a corrected 'Final answer: ...'."}], 512, 0.3)
                fa = extract_final_answer(fixed)
                trace.append("self_correct")
                if fa is not None and self._verify(prompt, fixed, fa, verify_fn, trace):
                    text, ans, verified = fixed, fa, True       # adopt a correction only if it passes verification
            conf = conf * (1.0 if verified else 0.6) if verified is not None else conf
        if self.calib:
            conf = self.calib(conf)
        res = EngineResult(text, ans, conf, effort, route, m.calls, m.tokens, verified, trace)
        res.latency_s = time.perf_counter() - t0
        return res

    def _verify(self, prompt: str, text: str, ans: Optional[str], verify_fn, trace) -> Optional[bool]:
        """Check trusted callbacks and compare independently derived non-code answers."""
        if verify_fn is not None:
            return bool(verify_fn(text))
        if "```" in text:
            trace.append("code_requires_independent_tests")
            return None
        if ans is None:
            return None
        v = _Meter(self.verifier)
        out = v.gen([{"role": "user", "content": "Solve independently, end with 'Final answer: ...'.\n" + prompt}], 512, 0.0)
        va = extract_final_answer(out)
        ok = bool(va) and (canon(va) == canon(ans) or math_equal(va, ans).ok)
        trace.append(f"independent_check={'agree' if ok else 'disagree'}")
        return ok
