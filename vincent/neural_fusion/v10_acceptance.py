"""Fail-closed V10 acceptance helpers; no provider or model dependencies."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from math import comb


def correctness(result):
    rows = result["details"]
    values = {r["id"]: r["correct"] for r in rows}
    if not rows or len(values) != len(rows) or any(type(v) is not bool for v in values.values()):
        raise ValueError("Invalid evaluation identities or correctness")
    if result["tested"] != len(rows) or result["correct"] != sum(values.values()):
        raise ValueError("Evaluation counts disagree")
    return values


def paired(candidate, baseline):
    a, b = correctness(candidate), correctness(baseline)
    if a.keys() != b.keys():
        raise ValueError("Paired panel identity mismatch")
    wins = sum(a[k] and not b[k] for k in a)
    losses = sum(b[k] and not a[k] for k in a)
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n) if n else 1.0
    return dict(wins=wins, losses=losses, delta=wins-losses, mcnemar_p=p)


def majority_report(tasks, result):
    answers = defaultdict(Counter)
    by_family = defaultdict(int)
    correct = correctness(result)
    if len(tasks) != len(correct) or {t["id"] for t in tasks} != correct.keys():
        raise ValueError("Majority panel identity mismatch")
    for t in tasks:
        family = t["family"]
        answers[family][str(t["expected"]).strip().lower().replace(" ", "")] += 1
        by_family[family] += int(correct[t["id"]])
    families = {}
    for family, counts in sorted(answers.items()):
        label, count = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0]
        families[family] = dict(tested=sum(counts.values()), majority_label=label,
                                majority_correct=count, candidate_correct=by_family[family])
    return dict(families=families, majority_correct=sum(x["majority_correct"] for x in families.values()),
                candidate_correct=sum(by_family.values()), scope="descriptive per-family oracle constant baseline")


@contextmanager
def temporary_zero(tensors):
    """Caller supplies no-grad scope; restore even after partial mutation or exception."""
    tensors = list(tensors)
    if not tensors or len({id(t) for t in tensors}) != len(tensors):
        raise ValueError("Invalid ablation tensor inventory")
    saved = [t.detach().clone() for t in tensors]
    try:
        for t in tensors:
            t.zero_()
        yield
    finally:
        for t, value in zip(tensors, saved):
            t.copy_(value)
