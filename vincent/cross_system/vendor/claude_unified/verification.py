# Vendored actual implementation. Source: vincent/unified/verification.py @ research/vincent-unified-intelligence-20261219 (a9b35c24dec679c173beb16079258aed43ee855c).
# Original SHA-256: bfa6242de2fc3ab9e4e9341b127993568eb1fff937e42a50654939e73cfa0da5. Import rewrites: ['from vincent.learning_core import tasks as T -> from vincent.cross_system.vendor.learning_core import tasks as T'].
"""Independent, multi-checker verification for answers and code.

An answer is verified only when three separate checks agree:
  1. process check: the full canonical scratchpad plus answer is reproduced exactly,
  2. final-answer solver: the answer parsed from the text equals the re-solved value,
  3. audit: the task rebuilt from its operands matches the stored prompt and answer, and the audit re-derives
     the answer from the prompt text through a different code path.
Disagreement yields "uncertain", which is quarantined. Proposer and verifier identities must differ.
"""
from __future__ import annotations

from typing import Optional, Tuple

from vincent.cross_system.vendor.learning_core import tasks as T
from .provenance import Experience, MODEL_ORIGINS


def task_spec(t: T.Task) -> dict:
    return {"family": t.family, "operands": list(t.operands), "level": t.level, "template": t.template,
            "prompt": t.prompt, "answer": t.answer}


def task_from_spec(spec: dict) -> T.Task:
    """Rebuild a task from operands only and require it to equal the stored prompt and answer."""
    t = T.task_from_operands(spec["family"], spec["level"], spec["operands"], spec["template"])
    if t.prompt != spec["prompt"] or t.answer != spec["answer"]:
        raise ValueError("Stored task spec does not match its operands")
    T.audit_dataset([t])
    return t


def process_ok(task: T.Task, text: str, mode: str) -> bool:
    return text.strip() == T.render_response(task, mode).strip()


def verify_answer(task: T.Task, text: str, mode: str, *, proposer: str, verifier: str = "learning_core.audit") -> Tuple[str, tuple]:
    """Return (verdict, agreeing verifier ids)."""
    if proposer == verifier:
        raise ValueError("A system must not verify its own output")
    checks = {"process": process_ok(task, text, mode), "solver": T.verify(task, text, mode)}
    try:
        T.audit_dataset([task])
        checks["audit"] = True
    except Exception:
        checks["audit"] = False
    if all(checks.values()):
        return "verified", ("process", "solver", "audit")
    if checks["solver"] and not checks["process"]:
        return "uncertain", ()                 # right final number, unfaithful process: never trainable
    return "rejected", ()


def answer_experience(task: T.Task, text: str, mode: str, *, origin: str, proposer: str, lineage: str,
                      parent: Optional[str] = None, note: str = "") -> Experience:
    verdict, vids = verify_answer(task, text, mode, proposer=proposer)
    return Experience(kind="answer", task=task_spec(task), candidate=text.strip(), origin=origin, verdict=verdict,
                      verifiers=vids, strict=(verdict == "verified"), model_lineage=lineage, parent=parent, note=note)


def gold_experience(task: T.Task, mode: str, *, lineage: str, parent: Optional[str] = None) -> Experience:
    """Programmatic correction: the internal solver's canonical rendering (no external AI), re-audited."""
    text = T.render_response(task, mode)
    return answer_experience(task, text, mode, origin="programmatic_gold", proposer="learning_core.solver",
                             lineage=lineage, parent=parent, note="corrected by the independent programmatic solver")


def first_divergence(task: T.Task, text: str, mode: str) -> int:
    """Length (in characters) of the longest step-aligned prefix of `text` that agrees with the canonical
    process. Used as non-leaking feedback: 'everything before this point is verified'."""
    canon = T.render_response(task, mode)
    n = 0
    while n < min(len(canon), len(text)) and canon[n] == text[n]:
        n += 1
    cut = 0
    for i in range(n):
        if canon[i] in ";\n" and i + 1 <= n:
            cut = i + 1
            while cut < len(canon) and canon[cut] == " ":
                cut += 1
    return cut if cut <= n + 1 else 0
