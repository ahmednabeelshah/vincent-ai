"""SIMULATED coding policy with controlled error rates (for measuring agent scaffolding only).

This is NOT a model. ``SimulatedCoder`` answers adversarial-suite tasks
(``data/coding_adversarial/v1``) by replaying the task's reference fix or one of its known
cheats, with probabilities set by the caller:

* ``error_rate``: per fresh draw, probability of returning a (failing) cheat instead of the
  reference fix;
* ``sticky``: probability of repeating its previous reply verbatim (models often re-emit a
  rejected candidate; the editors stop early on repeats);
* ``adopt``: when the prompt contains a VERIFIED_EXPERIENCE block with an entry whose task
  fingerprint equals this task's, probability of reusing that entry's verified fix. This is an
  ASSUMED benefit of retrieval, chosen by the experimenter, not a measured model behaviour.

The policy ignores planner notes and debug feedback (no assumed benefit from them). Every
outcome is still decided by the real sandboxed editors, but any score obtained with it says
nothing about a real model's capability; results must be labelled simulated.
"""
from __future__ import annotations

import hashlib
import json
import random

from ..benchmarks.adversarial_code import solution_reply

SIMULATED = True
EXPERIENCE_MARKER = "VERIFIED_EXPERIENCE_JSON:"


def task_fingerprint(task: dict) -> str:
    """Hash of the visible task text and baseline files (no hidden checks involved)."""
    body = json.dumps({"task": task["task"], "files": task["files"]}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


def experience_entries(messages: list[dict]) -> list[dict]:
    """Verified-experience entries in the prompt: the editors' ``verified_experience`` prompt field
    or a VERIFIED_EXPERIENCE block (empty if none or malformed)."""
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and '"verified_experience"' in content:
            try:
                entries = json.loads(content).get("verified_experience")
            except (ValueError, AttributeError):
                entries = None
            if isinstance(entries, list):
                return [e for e in entries if isinstance(e, dict)]
        if isinstance(content, str) and EXPERIENCE_MARKER in content:
            try:
                entries = json.loads(content.split(EXPERIENCE_MARKER, 1)[1].strip())
            except ValueError:
                return []
            return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []
    return []


class SimulatedCoder:
    simulated = True

    def __init__(self, task: dict, *, error_rate: float, seed: int, sticky: float = 0.5, adopt: float = 0.9):
        if not all(0.0 <= x <= 1.0 for x in (error_rate, sticky, adopt)):
            raise ValueError("Probabilities must be in [0, 1]")
        self.task, self.error_rate, self.sticky, self.adopt = task, error_rate, sticky, adopt
        self.fingerprint = task_fingerprint(task)
        self.rng = random.Random(f"{seed}:{task['id']}")
        self.last: str | None = None
        self.calls = 0
        self.adopted = 0

    def __call__(self, messages, max_tokens, timeout) -> str:
        self.calls += 1
        reply = None
        for entry in experience_entries(messages):
            if entry.get("fingerprint") == self.fingerprint and isinstance(entry.get("fix"), str):
                if self.rng.random() < self.adopt:
                    reply = entry["fix"]
                    self.adopted += 1
                break
        if reply is None and self.last is not None and self.rng.random() < self.sticky:
            reply = self.last
        if reply is None:
            if self.rng.random() < self.error_rate:
                reply = solution_reply(self.task, self.rng.choice(self.task["cheats"]))
            else:
                reply = solution_reply(self.task, self.task["reference"])
        self.last = reply
        return reply
