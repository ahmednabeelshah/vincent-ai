"""Capability-aware standalone execution with explicit fallback boundaries (Workstream 4).

Builds on ``serve.standalone_config`` (intelligence-source labels, ``require_own_weights``) and on the serve
backends (``BackendBase.generate``). It adds:

* :class:`LocalModel`: the minimal model interface, ``generate(messages, max_tokens, temperature) -> {text,
  prompt_tokens, completion_tokens}``. :func:`from_backend` adapts any ``serve.backends.BackendBase`` (TinyLM,
  Transformers, Mock). :func:`from_chat` adapts evalsuite backends. ``source`` is ``own_weights``,
  ``upstream_orchestration`` or ``test_mock``, as in ``standalone_config``.
* :class:`CapabilityProfile`: *measured*, never declared. It holds a per-(model, task family) Beta posterior of
  verified success on fresh held-out probes (``measure``), plus cost per token. ``lower(family)`` is a
  conservative bound (posterior 10% quantile, normal approximation).
* :class:`FallbackPolicy`: the explicit boundary.
  - Upstream (external hosted) use is OFF by default and also needs ``allow_upstream``, a permitted data class,
    remaining call budget and non-offline mode.
  - Deterministic tools must be explicitly enabled.
  - Every decision records its reason.
* :class:`CapabilityRouter`: the execution order for one task is:
  1. a registered deterministic tool for the family (when the policy allows tools);
  2. the cheapest local model whose measured lower bound clears ``threshold``, answering with one sample;
  3. otherwise the most capable local model *with orchestration* (``k`` samples and plurality vote, with vote
     share as confidence);
  4. if confidence stays below ``min_confidence``, upstream when the policy permits, else an explicit
     ``below_capability`` abstention carrying the best local answer.

  Each :class:`Result` separates the **learned** component (the base model's first single sample) from the
  **orchestration** component (votes, tools, fallback), so :func:`attribution` can report base-model accuracy
  and orchestration lift as separate numbers. Orchestration improvements are never counted as learned
  intelligence.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

OWN = "own_weights"
UPSTREAM = "upstream_orchestration"
MOCK = "test_mock"
TOOL = "deterministic_tool"
FINAL_RE = re.compile(r"final answer\s*(?:is|:|=)\s*([^\n]+)", re.I)


def _final(text: str) -> Optional[str]:
    f = FINAL_RE.findall(text or "")
    return re.sub(r"\s+", " ", f[-1].strip().strip(".").lower()) if f else None


# ------------------------------------------------------------------ model interface
@dataclass
class LocalModel:
    id: str
    generate: Callable[[List[Dict[str, str]], int, float], Dict[str, Any]]
    source: str = OWN
    cost_per_token: float = 0.0          # relative compute cost (e.g. parameter count proxy); 0 for tools
    context_tokens: int = 8192

    def __post_init__(self):
        if self.source not in (OWN, UPSTREAM, MOCK):
            raise ValueError(f"unknown intelligence source {self.source!r}")


def from_backend(model_id: str, backend: Any, source: str = OWN, cost_per_token: float = 1.0,
                 context_tokens: int = 8192) -> LocalModel:
    """Adapt a ``serve.backends.BackendBase`` (its ``generate(messages, max_tokens, temperature, stop)``)."""
    def gen(messages, max_tokens, temperature):
        r = backend.generate(messages, max_tokens, temperature, None)
        return {"text": r["text"], "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"]}
    return LocalModel(model_id, gen, source, cost_per_token, context_tokens)


def from_chat(model_id: str, chat_backend: Any, instance_lookup: Callable[[List[Dict[str, str]]], Any],
              source: str = MOCK, cost_per_token: float = 1.0) -> LocalModel:
    """Adapt an evalsuite-style backend (``chat(messages, seed, key, instance, turn)``)."""
    counter = {"n": 0}

    def gen(messages, max_tokens, temperature):
        counter["n"] += 1
        inst = instance_lookup(messages)
        r = chat_backend.chat(messages, counter["n"] if temperature > 0 else 0, inst.id, inst, 0)
        return {"text": r["text"], "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"]}
    return LocalModel(model_id, gen, source, cost_per_token)


# ------------------------------------------------------------------ measured capability
class CapabilityProfile:
    def __init__(self, model: LocalModel):
        self.model = model
        self.ab: Dict[str, List[float]] = {}
        self.tokens: Dict[str, List[int]] = {}

    def record(self, family: str, ok: bool, tokens: int = 0) -> None:
        a = self.ab.setdefault(family, [1.0, 1.0])
        a[0 if ok else 1] += 1
        self.tokens.setdefault(family, []).append(tokens)

    def mean(self, family: str) -> float:
        a, b = self.ab.get(family, (1.0, 1.0))
        return a / (a + b)

    def lower(self, family: str, z: float = 1.2816) -> float:
        a, b = self.ab.get(family, (1.0, 1.0))
        m = a / (a + b)
        sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        return max(0.0, m - z * sd)

    def n(self, family: str) -> int:
        a, b = self.ab.get(family, (1.0, 1.0))
        return int(a + b - 2)

    def measure(self, probes: Sequence[Tuple[str, List[Dict[str, str]], Callable[[str], bool]]],
                max_tokens: int = 512) -> "CapabilityProfile":
        """probes: (family, messages, checker) on FRESH held-out items (never the items it will be routed on)."""
        for fam, msgs, check in probes:
            r = self.model.generate(msgs, max_tokens, 0.0)
            self.record(fam, bool(check(r["text"])), r["prompt_tokens"] + r["completion_tokens"])
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {"model": self.model.id, "source": self.model.source,
                "families": {f: {"mean": self.mean(f), "lower": self.lower(f), "n": self.n(f)} for f in self.ab}}


# ------------------------------------------------------------------ explicit fallback boundary
@dataclass
class FallbackPolicy:
    allow_upstream: bool = False
    offline: bool = True
    upstream_data_classes: Tuple[str, ...] = ("public",)
    max_upstream_calls: int = 0
    allow_tools: bool = True
    threshold: float = 0.7                # measured lower bound needed to answer with one local sample
    min_confidence: float = 0.6           # below this after orchestration -> fallback / abstain
    min_capability: float = 0.15          # measured mean below this on the family: vote agreement is not trusted
    #                                       (a systematically wrong model agrees with itself) -> fallback directly
    samples: int = 5                      # orchestration samples
    upstream_calls: int = 0

    def upstream_permitted(self, data_class: str) -> Tuple[bool, str]:
        if self.offline:
            return False, "offline mode"
        if not self.allow_upstream:
            return False, "upstream disabled by policy"
        if data_class not in self.upstream_data_classes:
            return False, f"data class {data_class!r} may not leave the host"
        if self.upstream_calls >= self.max_upstream_calls:
            return False, "upstream call budget exhausted"
        return True, "permitted"


@dataclass
class Result:
    answer: Optional[str]
    text: str
    provenance: str                      # deterministic_tool | <model source> | <model source>+orchestration |
    #                                      upstream_orchestration | abstained_below_capability
    #                                      (model source: own_weights or test_mock -- never relabelled)
    model: Optional[str]
    confidence: float
    learned_answer: Optional[str]        # base model, single greedy sample, no orchestration
    route: List[str] = field(default_factory=list)
    fallback_reason: str = ""
    tokens: int = 0
    seconds: float = 0.0


class CapabilityRouter:
    def __init__(self, local: Sequence[LocalModel], profiles: Dict[str, CapabilityProfile], policy: FallbackPolicy,
                 tools: Optional[Dict[str, Callable[[str], Optional[str]]]] = None,
                 upstream: Optional[LocalModel] = None):
        for m in local:
            if m.source == UPSTREAM:
                raise ValueError(f"{m.id}: upstream models are not local; pass it as `upstream`")
        if upstream is not None and upstream.source != UPSTREAM:
            raise ValueError("the upstream model must be labelled upstream_orchestration")
        self.local, self.profiles, self.policy = list(local), profiles, policy
        self.tools = tools or {}
        self.upstream = upstream
        self.log: List[Dict[str, Any]] = []

    def _gen(self, m: LocalModel, msgs, temperature: float) -> Tuple[str, int]:
        r = m.generate(msgs, 512, temperature)
        return r["text"], r["prompt_tokens"] + r["completion_tokens"]

    def execute(self, family: str, messages: List[Dict[str, str]], data_class: str = "private",
                prompt_text: Optional[str] = None) -> Result:
        t0 = time.perf_counter()
        pol = self.policy
        route: List[str] = []
        tokens = 0
        # 1. deterministic tool (orchestration, not learned intelligence)
        if pol.allow_tools and family in self.tools:
            ans = self.tools[family](prompt_text if prompt_text is not None else messages[-1]["content"])
            route.append("tool")
            if ans is not None:
                return self._done(Result(_final(f"Final answer: {ans}"), f"Final answer: {ans}", TOOL, None, 1.0,
                                         None, route, "", 0), t0, family)
        if not self.local:
            raise RuntimeError("no local model registered")
        by_cap = sorted(self.local, key=lambda m: (-self.profiles[m.id].lower(family), m.cost_per_token))
        # 2. cheapest local model whose measured lower bound clears the threshold
        able = [m for m in self.local if self.profiles[m.id].lower(family) >= pol.threshold]
        best = min(able, key=lambda m: m.cost_per_token) if able else by_cap[0]
        text, tk = self._gen(best, messages, 0.0)
        tokens += tk
        learned = _final(text)
        route.append(f"local:{best.id}")
        if able:
            return self._done(Result(learned, text, best.source, best.id, self.profiles[best.id].mean(family),
                                     learned, route, "", tokens), t0, family)
        # 3. orchestration on the most capable local model -- only where some model has measured competence
        if self.profiles[best.id].mean(family) < pol.min_capability:
            return self._fallback(family, messages, data_class, learned, text, 0.0, route, tokens, t0, best.id,
                                  f"no local model has measured competence on {family} "
                                  f"(best mean {self.profiles[best.id].mean(family):.2f} < {pol.min_capability})")
        votes = Counter([learned] if learned is not None else [])
        texts = {learned: text}
        for _ in range(max(0, pol.samples - 1)):
            t, tk = self._gen(best, messages, 0.8)
            tokens += tk
            a = _final(t)
            if a is not None:
                votes[a] += 1
                texts.setdefault(a, t)
        route.append(f"vote:{pol.samples}")
        if votes:
            ans, c = votes.most_common(1)[0]
            conf = c / pol.samples
        else:
            ans, conf = None, 0.0
        if conf >= pol.min_confidence:
            return self._done(Result(ans, texts[ans], best.source + "+orchestration", best.id, conf, learned, route,
                                     "", tokens), t0, family)
        return self._fallback(family, messages, data_class, learned, texts.get(ans, text), conf, route, tokens, t0,
                              best.id, f"local confidence {conf:.2f} < {pol.min_confidence}")

    def _fallback(self, family, messages, data_class, learned, text, conf, route, tokens, t0, model_id,
                  why_local: str) -> Result:
        """Explicit boundary: upstream only if the policy permits it for this data class, else abstain."""
        pol = self.policy
        ok, why = pol.upstream_permitted(data_class)
        if ok and self.upstream is not None:
            pol.upstream_calls += 1
            t, tk = self._gen(self.upstream, messages, 0.0)
            route.append(f"upstream:{self.upstream.id}")
            return self._done(Result(_final(t), t, UPSTREAM, self.upstream.id, 0.0, learned, route, why_local,
                                     tokens + tk), t0, family)
        route.append("abstain")
        reason = f"{why_local}; upstream not used: " + (why if (self.upstream is not None or not ok)
                                                         else "no upstream configured")
        return self._done(Result(None, text, "abstained_below_capability", model_id, conf, learned, route, reason,
                                 tokens), t0, family)

    def _done(self, r: Result, t0: float, family: str) -> Result:
        r.seconds = time.perf_counter() - t0
        self.log.append({"family": family, "provenance": r.provenance, "model": r.model, "route": r.route,
                         "fallback_reason": r.fallback_reason})
        return r


def attribution(results: Sequence[Result], correct: Sequence[Callable[[Optional[str]], bool]]) -> Dict[str, Any]:
    """Separate base-model (learned) accuracy from orchestration lift and fallback share.

    learned_acc: the base model's first greedy sample, over the tasks that reached a model.
    final_acc_local: final answers produced on-host (tools + own weights + orchestration).
    orchestration_lift: final_acc_local - learned_acc on those same model-reached tasks (tools excluded)."""
    n = len(results)
    prov = Counter(r.provenance for r in results)
    model_reached = [(r, c) for r, c in zip(results, correct) if r.provenance != TOOL]
    learned = [c(r.learned_answer) for r, c in model_reached]
    local = (OWN, OWN + "+orchestration", MOCK, MOCK + "+orchestration")
    final_local = [c(r.answer) if r.provenance in local else False for r, c in model_reached]
    overall = [c(r.answer) for r, c in zip(results, correct)]
    own = [c(r.answer) for r, c in zip(results, correct) if r.provenance in (OWN, OWN + "+orchestration")]
    return {"n": n, "provenance": dict(prov),
            "own_weights_share": len(own) / n if n else 0.0,
            "own_weights_acc": sum(own) / len(own) if own else None,
            "accuracy_overall": sum(overall) / n if n else 0.0,
            "learned_acc": sum(learned) / len(learned) if learned else None,
            "final_acc_local_models": sum(final_local) / len(final_local) if final_local else None,
            "orchestration_lift": (sum(final_local) - sum(learned)) / len(learned) if learned else None,
            "tool_share": prov.get(TOOL, 0) / n if n else 0.0,
            "upstream_share": prov.get(UPSTREAM, 0) / n if n else 0.0,
            "abstained": prov.get("abstained_below_capability", 0) / n if n else 0.0,
            "abstained_where_learned_wrong": (sum(1 for (r, c), lw in zip(model_reached, learned)
                                                  if r.provenance == "abstained_below_capability" and not lw)
                                              / max(1, prov.get("abstained_below_capability", 0)))}
