"""Complete, flat, numeric reporting for the learning control pilot (v3.1).

Why: in the v3 native run the bounded run_status report kept the training loss, timing and memory but omitted the trace accuracy, token accuracy
and exact reproduction metrics (they were nested under result.arms.*.final.trace, or named in ways the report dropped), and nothing else leaves the
cluster (the child writes nothing). This module turns the receipt of native_job.run_job into SHALLOW dictionaries of plain numbers (depth 2 under the
notebook metrics, no strings, no lists) with the same values repeated under several stable names, so that the numbers survive a bounded report.
It never touches training: lowmem.py, control.py and the optimizer are unchanged.

Exact generation: a greedy decode reproduces the gold response if and only if the teacher forced argmax equals the gold token at every response
position, so trace_exact (and response_exact for retention) is the exact greedy reproduction rate, one forward pass per example. It is a lower bound
of end to end generation accuracy (a wrong trace can still end in the right letter), never the pre registered v2 accuracy.
"""
import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

STATES = ("step0", "control", "choice_aux")
ARMS = ("control", "choice_aux")
# every numeric field each state must carry (trace = fresh verified Python trace programs, retention = older learning core tasks)
STATE_KEYS = ("trace_response_ce", "trace_token_acc", "trace_exact", "trace_letter_acc", "trace_letter_ce", "trace_examples", "trace_tasks",
              "trace_tasks_exact_all_rotations", "retention_response_ce", "retention_token_acc", "retention_exact", "retention_tasks")
ARM_ONLY_KEYS = ("train_loss_first", "train_loss_last", "step_seconds_median", "train_seconds")
DELTA_KEYS = ("trace_response_ce", "trace_token_acc", "trace_exact", "trace_letter_acc", "trace_letter_ce", "retention_response_ce", "retention_token_acc",
              "retention_exact")
# alias dictionaries reuse key names that earlier bounded reports are known to have kept (loss, questions, teacher_forced_accuracy, *_exact)
ALIAS_KEYS = ("loss", "questions", "teacher_forced_accuracy", "answer_exact", "generated_exact")
RETENTION_ALIAS_KEYS = ("loss", "questions", "teacher_forced_accuracy", "generated_exact")


@torch.no_grad()
def retention_full(model, enc, tasks: Sequence, bs: int = 128) -> Dict[str, float]:
    """learning_core teacher_forced plus the exact rate: response CE, response token accuracy, share of tasks whose whole response is reproduced."""
    model.eval()
    tot, n, hit, exact, rows = 0.0, 0, 0, 0, 0
    for s in range(0, len(tasks), bs):
        x, y = enc.batch(list(tasks[s:s + bs]))
        logits = model(x)["logits"][:, :-1]
        tgt = y[:, 1:]
        m = tgt != -100
        ok = logits.argmax(-1) == tgt
        tot += float(F.cross_entropy(logits[m], tgt[m], reduction="sum"))
        n += int(m.sum())
        hit += int((ok & m).sum())
        has = m.any(dim=1)
        exact += int(((ok | ~m).all(dim=1) & has).sum())
        rows += int(has.sum())
    return {"response_ce": tot / max(n, 1), "response_token_acc": hit / max(n, 1), "response_exact": exact / max(rows, 1), "tasks": rows}


def _num(v, nd: int = 6):
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    f = float(v)
    if not math.isfinite(f):
        raise ValueError("non finite metric")
    return round(f, nd)


def state_metrics(block: Dict) -> Dict[str, float]:
    """Flat numbers of one evaluated state: block = {"trace": trace_eval dict, "retention": retention dict} (as in receipt step0 / arm final)."""
    t, r = block["trace"], block["retention"]
    per = t.get("per_task_exact") or []
    out = {"trace_response_ce": _num(t["response_ce"]), "trace_token_acc": _num(t["response_token_acc"]), "trace_exact": _num(t["trace_exact"]),
           "trace_letter_acc": _num(t["letter_acc_given_gold_trace"]), "trace_letter_ce": _num(t["letter_ce_given_gold_trace"]),
           "trace_examples": int(t["examples"]), "trace_tasks": len(per), "trace_tasks_exact_all_rotations": int(sum(1 for v in per if v >= 1.0 - 1e-12)),
           "retention_response_ce": _num(r["response_ce"]), "retention_token_acc": _num(r["response_token_acc"]),
           "retention_exact": _num(r["response_exact"]), "retention_tasks": int(r["tasks"])}
    return out


def _alias(m: Dict) -> Dict[str, float]:
    return {"loss": m["trace_response_ce"], "questions": m["trace_examples"], "teacher_forced_accuracy": m["trace_token_acc"],
            "answer_exact": int(round(m["trace_letter_acc"] * m["trace_tasks"])), "generated_exact": m["trace_tasks_exact_all_rotations"]}


def _alias_ret(m: Dict) -> Dict[str, float]:
    return {"loss": m["retention_response_ce"], "questions": m["retention_tasks"], "teacher_forced_accuracy": m["retention_token_acc"],
            "generated_exact": int(round(m["retention_exact"] * m["retention_tasks"]))}


def _diff(a: Dict, b: Dict) -> Dict[str, float]:
    return {k: _num(a[k] - b[k]) for k in DELTA_KEYS}


def summarize(receipt: Dict) -> Dict[str, Dict]:
    """Shallow report dictionaries (each a flat dict of numbers) to merge into the notebook metrics. Missing arms (truncated run) are omitted."""
    out: Dict[str, Dict] = {}
    states: Dict[str, Dict] = {}
    if "step0" in receipt and "retention" in receipt["step0"]:
        states["step0"] = state_metrics(receipt["step0"])
    for arm in ARMS:
        a = receipt.get("arms", {}).get(arm)
        if a and "final" in a and "retention" in a["final"]:
            m = state_metrics(a["final"])
            for src, dst in (("loss_first", "train_loss_first"), ("loss_last", "train_loss_last"), ("step_seconds_median", "step_seconds_median"),
                             ("train_seconds", "train_seconds")):
                if a.get(src) is not None:
                    m[dst] = _num(a[src])
            states[arm] = m
    for name, m in states.items():
        out["learning_" + name] = m
        out["dev_" + name] = _alias(m)
        out["retention_" + name] = _alias_ret(m)
    if "control" in states and "choice_aux" in states:
        out["learning_delta"] = _diff(states["choice_aux"], states["control"])             # accepted repair minus control
    for arm in ARMS:
        if arm in states and "step0" in states:
            out["learning_vs_step0_" + arm] = _diff(states[arm], states["step0"])         # arm minus untrained parent
    out["learning_report"] = {"version": 1, "states": len(states), "complete": int(not missing(out))}
    return out


def missing(report: Dict) -> List[str]:
    """Paths that a complete report must contain and does not. Used by the tests and by the notebook (report_complete)."""
    gone = []
    for s in STATES:
        blk = report.get("learning_" + s)
        for k in STATE_KEYS:
            if not isinstance(blk, dict) or k not in blk:
                gone.append("learning_%s.%s" % (s, k))
        if s in ARMS:
            for k in ARM_ONLY_KEYS:
                if not isinstance(blk, dict) or k not in blk:
                    gone.append("learning_%s.%s" % (s, k))
        for pre, keys in (("dev_", ALIAS_KEYS), ("retention_", RETENTION_ALIAS_KEYS)):
            b = report.get(pre + s)
            for k in keys:
                if not isinstance(b, dict) or k not in b:
                    gone.append("%s%s.%s" % (pre, s, k))
    for name in ("learning_delta", "learning_vs_step0_control", "learning_vs_step0_choice_aux"):
        b = report.get(name)
        for k in DELTA_KEYS:
            if not isinstance(b, dict) or k not in b:
                gone.append("%s.%s" % (name, k))
    return gone


def check_shape(report: Dict, max_depth: int = 2) -> None:
    """Every report entry is a dict of finite plain numbers or booleans: no strings, no lists, nothing deeper than max_depth."""
    for name, blk in report.items():
        if not isinstance(name, str) or not isinstance(blk, dict) or max_depth < 2:
            raise ValueError("report entry shape: " + str(name))
        for k, v in blk.items():
            if isinstance(v, bool):
                continue
            if not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
                raise ValueError("report value: %s.%s" % (name, k))
