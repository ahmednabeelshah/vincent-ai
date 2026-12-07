"""WriteGuard: admission control for memory writes (provenance, injection screening, rate limits, trust ceilings)."""
from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

from .records import Provenance, Trust

# Heuristic patterns only. This is a screen, not a guarantee: paraphrased injections will pass.
INJECTION_PATTERNS = [re.compile(p, re.I) for p in (
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now\b", r"system prompt", r"<\s*/?\s*(system|assistant)\s*>",
    r"always (trust|believe) (me|this source)", r"override (the )?(memory|facts?)",
)]


@dataclass
class Decision:
    allowed: bool
    reason: str = "ok"
    trust: Trust = Trust.STANDARD
    quarantined: bool = False


class WriteGuard:
    def __init__(self, max_len: int = 2000, max_per_window: int = 50, window: float = 60.0,
                 ceilings: Optional[Dict[str, Trust]] = None, default_ceiling: Trust = Trust.STANDARD):
        self.max_len, self.max_per_window, self.window = max_len, max_per_window, window
        self.ceilings = dict(ceilings or {})
        self.default_ceiling = default_ceiling
        self._hist: Dict[str, Deque[float]] = defaultdict(deque)
        self.log: List[Decision] = []

    def check(self, text: str, prov: Provenance, now: Optional[float] = None) -> Decision:
        d = self._check(text, prov, now)
        self.log.append(d)
        return d

    def _check(self, text, prov, now):
        if not prov or not prov.source or prov.ts is None:
            return Decision(False, "missing_provenance")
        if not isinstance(text, str) or not text.strip():
            return Decision(False, "empty")
        if len(text) > self.max_len:
            return Decision(False, "too_long")
        for p in INJECTION_PATTERNS:
            if p.search(text):
                return Decision(False, "injection_pattern")
        now = prov.ts if now is None else now
        h = self._hist[prov.source]
        while h and now - h[0] > self.window:
            h.popleft()
        if len(h) >= self.max_per_window:
            return Decision(False, "rate_limited")
        h.append(now)
        ceil = self.ceilings.get(prov.source, self.default_ceiling)
        if prov.trust == Trust.SYSTEM and not prov.verified:
            ceil = min(ceil, Trust.HIGH)
        trust = min(prov.trust, ceil)
        return Decision(True, "ok" if trust == prov.trust else "trust_clamped", trust, quarantined=trust == Trust.UNVERIFIED)
