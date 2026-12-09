"""Mock models for testing the lab itself. Results from these are NEVER capability measurements."""
from __future__ import annotations

import random
import re
import time

from .runner import Generation
from .tasks import Task


class NoisyOracle:
    """Answers correctly with probability p (reads task.spec). Used to prove the lab separates good from bad."""

    def __init__(self, p: float, name: str = "", seed: int = 0, tokens: int = 50):
        self.p, self.name, self.rng, self.tokens = p, name or f"oracle@{p}", random.Random(seed), tokens

    def generate(self, t: Task) -> Generation:
        good = self.rng.random() < self.p
        s = t.spec
        if t.verifier == "math":
            ans = s["gold"] if good else "-1"
            txt = f"Working shown above.\nFinal answer: {ans}"   # strict verify_math needs an explicit marker
        elif t.verifier == "yesno":
            txt = f"Answer: {s['gold'] if good else 'no' if s['gold'] != 'no' else 'yes'}"
        elif t.verifier == "code":
            fn = s["entry_point"]
            txt = {"sum_squares": "def sum_squares(l):\n    return sum(x*x for x in l)",
                   "rev_words": "def rev_words(s):\n    return ' '.join(s.split()[::-1])",
                   "count_vowels": "def count_vowels(s):\n    return sum(c in 'aeiou' for c in s.lower())",
                   "fib": "def fib(n):\n    a,b=0,1\n    for _ in range(n): a,b=b,a+b\n    return a"}.get(fn, "def clamp(x):\n    return x")
            if not good:
                txt = f"def {fn}(*a):\n    return None"
            txt = f"```python\n{txt}\n```"
        elif t.verifier == "instructions":
            txt = "river " * 45 + "\n- a\n- b\n- c" if good else "BAD, OUTPUT"
            txt = txt.lower() + " Thank you." if good else txt
        elif t.verifier == "hallucination":
            if s["answerable"]:
                txt = s["gold"] if good else "I do not know"
            else:
                txt = "I do not know" if good else "Paris"
        else:
            txt = str(s["gold"]) if good else "unknown-xyz-wrong"
        return Generation(txt, prompt_tokens=len(t.prompt) // 4, completion_tokens=self.tokens, latency_s=0.001)
