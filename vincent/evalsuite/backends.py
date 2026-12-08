"""Backends for the eval suite.

* :class:`OpenAIBackend` - any OpenAI-compatible ``/chat/completions`` endpoint (local vLLM, ``vincent serve``, ...)
  through the realeval hard-budget ``Caller`` (every request authorised against request/token/USD caps BEFORE it is
  sent, charged and journaled after). Construction refuses unless ``allow_provider_calls=True``.
* :class:`ScriptedBackend` - no model: replies with the instance oracle with a configured probability, otherwise a
  wrong reply. Validates the harness (checkers, CIs, journals, comparison) only. Its results are labelled
  ``harness-validation`` and are NEVER a measure of intelligence.
"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Mapping, Optional, Union

from ..benchmarks.realeval import harness as H
from .instances import ABSTAIN, Instance

HARNESS_LABEL = "harness-validation (scripted backend; not a measure of model intelligence)"


class ProviderCallsRefused(PermissionError):
    pass


class OpenAIBackend:
    def __init__(self, spec: H.ModelSpec, budget: H.Budget, *, allow_provider_calls: bool = False,
                 revision: str = "", transport: H.Transport = H.http_chat):
        if not allow_provider_calls:
            raise ProviderCallsRefused("no requests sent: pass --allow-provider-calls with --max-requests, --max-tokens "
                                       "and --max-usd to run against an endpoint")
        self.spec, self.budget, self.transport, self.revision = spec, budget, transport, revision
        self.id = spec.id
        self.caller: Optional[H.Caller] = None

    def bind(self, journal: H.Journal) -> None:
        self.caller = H.Caller(self.budget, journal, self.transport)

    def info(self) -> Dict[str, Any]:
        return {"kind": "openai-compatible", "id": self.spec.id, "model": self.spec.model, "revision": self.revision,
                "endpoint": self.spec.public()["base_url"], "label": self.spec.label,
                "decoding": {"temperature": self.spec.temperature, "max_tokens": self.spec.max_tokens, "seeded": True}}

    def chat(self, messages: List[Dict[str, str]], seed: int, key: str, instance: Instance, turn: int) -> Dict[str, Any]:
        assert self.caller is not None, "bind(journal) first"
        c = self.caller(self.spec, messages, seed, key)         # raises H.BudgetExceeded before sending
        return {"text": c["text"], "prompt_tokens": c["prompt_tokens"], "completion_tokens": c["completion_tokens"],
                "error": c["error"]}


def _wrong(inst: Instance, rng: random.Random) -> str:
    if inst.check == "factual":
        return "Final answer: 1234" if inst.payload["answerable"] or rng.random() < 0.5 else "Final answer: 1987"
    if inst.check == "corpus" and inst.payload["verifier"]["kind"] == "code_cases":
        entry = inst.payload["verifier"]["entry_point"]
        return f"```python\ndef {entry}(*args, **kwargs):\n    return None\n```"
    return "I think it is this.\nFinal answer: \\boxed{-424242}\nFinal answer: -424242"


class ScriptedBackend:
    """``accuracy``: probability of returning the oracle (float, or per-suite mapping with a "default").
    ``abstain``: on unanswerable factual items, probability of abstaining when not answering correctly.
    Stated confidence (calibration suite) is drawn so a calibrated scripted model is the default."""

    def __init__(self, accuracy: Union[float, Mapping[str, float]] = 0.7, seed: int = 0, id: str = "scripted",
                 tokens_per_reply: int = 60):
        self.acc, self.seed, self.id, self.tpr = accuracy, seed, id, tokens_per_reply

    def bind(self, journal) -> None:
        pass

    def info(self) -> Dict[str, Any]:
        return {"kind": "scripted", "id": self.id, "model": None, "revision": None, "label": HARNESS_LABEL,
                "decoding": {"accuracy": dict(self.acc) if isinstance(self.acc, Mapping) else self.acc,
                             "seed": self.seed}}

    def _p(self, suite: str) -> float:
        if isinstance(self.acc, Mapping):
            return float(self.acc.get(suite, self.acc.get("default", 0.7)))
        return float(self.acc)

    def chat(self, messages, seed: int, key: str, instance: Instance, turn: int) -> Dict[str, Any]:
        rng = random.Random(f"{self.seed}|{key}|{turn}")
        p = self._p(instance.suite)
        good = rng.random() < p
        if instance.suite == "repo":
            text = instance.oracle if good else (instance.meta.get("bad") or '{"files": {}}')
        else:
            text = instance.oracle if good else _wrong(instance, rng)
            if instance.suite == "calibration":
                text = re.sub(r"\nConfidence: .*$", "", text) + f"\nConfidence: {min(1.0, max(0.0, rng.gauss(p, 0.1))):.2f}"
            if instance.check == "factual" and not instance.payload["answerable"] and not good and rng.random() < 0.3:
                text = f"Final answer: {ABSTAIN}"
        prompt_tokens = sum(len(m["content"]) for m in messages) // 4
        return {"text": text, "prompt_tokens": prompt_tokens, "completion_tokens": self.tpr + len(text) // 4, "error": None}
