"""Dynamic reasoning budgets: cap thinking tokens by `reasoning_effort` and exit thinking early when confident.

Controller semantics (per sequence, fed one generated token at a time):
  * hard cap   - after `max_thinking` thinking tokens the next token is forced to the end-of-thinking marker
                 (`</think>` for Qwen3) - "budget forcing" (Muennighoff et al. 2025, s1).
  * early exit - after `min_thinking` tokens, if the windowed mean of the per-token max-probability
                 c_t = mean_{s in last W} max_v p_s(v)  >= tau, thinking is ended (token-confidence rule), or, if an
                 `answer probe` is supplied, when the probed answer is unchanged for `patience` consecutive probes with
                 probe confidence >= tau (answer-stability rule, cf. DEER / "dynamic early exit" papers).
Neither rule changes the answer distribution *given* the thinking prefix; they trade thinking tokens for accuracy and
the right tau is an empirical calibration (see experiments/ws_infer.py; synthetic there, not a large-model result).

`ThinkingBudgetLogitsProcessor` plugs the controller into transformers `generate` (and is the same callback shape vLLM
logits processors use): it masks every logit except the end-of-thinking id when the controller fires.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Tuple

import torch

# Thinking-token budgets for Qwen3-scale reasoning models (vLLM / Qwen3 recommend 32k max for hard problems).
EFFORT_BUDGETS = {"none": 0, "low": 1024, "medium": 4096, "high": 16384, "auto": 8192}


@dataclass
class BudgetConfig:
    max_thinking: int
    min_thinking: int = 16
    tau: float = 0.9
    window: int = 16
    patience: int = 2
    probe_every: int = 32

    @classmethod
    def for_effort(cls, effort: str, scale: float = 1.0, **kw) -> "BudgetConfig":
        if effort not in EFFORT_BUDGETS:
            raise ValueError(f"unknown reasoning_effort {effort!r}")
        mx = int(EFFORT_BUDGETS[effort] * scale)
        return cls(max_thinking=mx, min_thinking=min(kw.pop("min_thinking", 16), mx), **kw)


class ThinkingBudgetController:
    CONTINUE, END = "continue", "end_thinking"

    def __init__(self, cfg: BudgetConfig, probe: Optional[Callable[[int], Tuple[str, float]]] = None):
        self.cfg, self.probe = cfg, probe
        self.n = 0
        self.thinking = cfg.max_thinking > 0
        self.conf: Deque[float] = deque(maxlen=cfg.window)
        self.last_answer: Optional[str] = None
        self.stable = 0
        self.reason = ""

    def _end(self, reason: str) -> str:
        self.thinking, self.reason = False, reason
        return self.END

    def observe(self, token_prob_max: float) -> str:
        """Register one thinking token whose distribution had max-probability `token_prob_max`; returns the action
        for the NEXT token."""
        if not self.thinking:
            return self.CONTINUE
        self.n += 1
        self.conf.append(token_prob_max)
        c = self.cfg
        if self.n >= c.max_thinking:
            return self._end("budget")
        if self.n < c.min_thinking:
            return self.CONTINUE
        if self.probe is not None:
            if self.n % c.probe_every == 0:
                ans, pc = self.probe(self.n)
                self.stable = self.stable + 1 if (ans == self.last_answer and pc >= c.tau) else (1 if pc >= c.tau else 0)
                self.last_answer = ans
                if self.stable >= c.patience:
                    return self._end("confident_answer")
        elif len(self.conf) == c.window and sum(self.conf) / c.window >= c.tau:
            return self._end("confident_tokens")
        return self.CONTINUE

    def start_with_no_thinking(self) -> bool:
        """effort=none: the request should be sent with thinking disabled (Qwen3 `enable_thinking=False`)."""
        return self.cfg.max_thinking == 0


class ThinkingBudgetLogitsProcessor:
    """transformers LogitsProcessor: per batch row, force `end_id` once that row's controller fires.

    `prompt_len`: (left-padded) prompt length; positions after it are generated tokens."""

    def __init__(self, controllers: List[ThinkingBudgetController], end_id: int, prompt_len: int):
        self.ctl, self.end_id, self.prompt_len = controllers, end_id, prompt_len
        self.forced: List[bool] = [False] * len(controllers)
        self.prev_max: List[Optional[float]] = [None] * len(controllers)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        p = torch.softmax(scores.float(), -1)
        for i, ctl in enumerate(self.ctl):
            gen_len = input_ids.shape[1] - self.prompt_len
            if gen_len > 0 and int(input_ids[i, -1]) == self.end_id:
                ctl.thinking = False                     # model closed thinking on its own
            action = ctl.CONTINUE
            if gen_len > 0 and ctl.thinking and self.prev_max[i] is not None:
                action = ctl.observe(self.prev_max[i])
            elif ctl.cfg.max_thinking == 0 and gen_len == 0:
                action = ctl._end("no_thinking")
            self.prev_max[i] = float(p[i].max())
            if action == ctl.END and not self.forced[i]:
                self.forced[i] = True
                scores[i] = torch.full_like(scores[i], float("-inf"))
                scores[i, self.end_id] = 0.0
        return scores
