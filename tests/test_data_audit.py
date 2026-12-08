"""Regression tests for defects found by the training-data audit (each fails on the pre-fix generators/data)."""
import random

from vincent.datafactory import train_guard
from vincent.datafactory.bench_recompute import audit_reasoning_bench
from vincent.datafactory.decontam import Decontaminator
from vincent.datafactory.generators import GENERATORS, coding, math_reasoning


def test_reasoning_bench_gold_answers_recomputed_independently():
    report = audit_reasoning_bench()
    assert report["checked"] == 24 and report["ok"], report["problems"]


class _Forced(random.Random):
    """rng whose randint always returns 360 and whose pick() lands on the sigma template."""

    def randint(self, a, b):
        return 360 if a <= 360 <= b else a

    def randrange(self, n):
        return n - 1                       # pick(..., [... , "sigma"]) -> last element


def test_sigma_never_emits_the_eval_instance():
    rec = math_reasoning.number_theory(_Forced(0), 1)
    assert rec["template"] == "math.nt.sigma"
    assert "360" not in rec["prompt"] and "sum of all positive divisors" not in rec["prompt"]


def test_eval_coding_task_not_a_training_family():
    assert "balanced" not in coding.FAMILIES and "balanced" not in coding.SRC


def test_generators_do_not_overlap_reasoning_and_adversarial_evals():
    index = Decontaminator(n=8)
    index.add_eval_texts(train_guard.reference_texts(reasoning=True))
    names = sorted(GENERATORS)
    hits = []
    for i in range(1200):
        name = names[i % len(names)]
        rec = GENERATORS[name](random.Random(f"audit:{name}:{i}"), 1 + i % 3)
        hit = index.contaminated(rec["prompt"] + "\n" + rec["response"])
        if hit:
            hits.append((name, hit))
    assert not hits, hits[:5]
