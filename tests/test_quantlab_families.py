"""quantlab generator families: exact solvers vs. independent solvers, split discipline, determinism, precision
helpers, and Monte Carlo cross-checks of probability answers."""
from __future__ import annotations

import math
import random
import statistics
from fractions import Fraction

import pytest

from vincent.quant.tasks.core import band_split, check
from vincent.quantlab.base import SYMBOLS, fexp, finv_phi, fln, fphi, fsqrt
from vincent.quantlab.families import FAMILIES, variants
from vincent.quantlab.verifier import reverify

SPLITS = ("train", "validation", "test")
ALL = [(f, v) for f in FAMILIES.values() for v in f.variants]


def _splits(v):
    return ("test",) if v.holdout else SPLITS


def test_registry_shape():
    assert len(FAMILIES) == 11
    assert len(variants()) >= 50
    for f in FAMILIES.values():
        assert len(f.variants) >= 4, f.name
        assert sum(not v.holdout for v in f.variants) >= 3, f.name
    assert sum(v.holdout for v in variants().values()) >= 6


@pytest.mark.parametrize("fam,v", ALL, ids=[v.name for _, v in ALL])
def test_variant_items_verified(fam, v):
    for split in _splits(v):
        rng = random.Random(f"t|{v.name}|{split}")
        for _ in range(6):
            it = fam.generate(rng, split, v.name)
            assert it.split == split and it.family == fam.name and it.meta["variant"] == v.name
            assert it.prompt.rstrip().endswith(("`ANSWER: <value>`.", "`ANSWER: <value>`", "as <value>."))
            assert "ANSWER: <value>" in it.prompt
            assert it.reference.splitlines()[-1] == f"ANSWER: {it.answer}"
            assert len(it.reference.splitlines()) >= 2                       # multi-step working
            assert check(it, it.reference).correct
            assert 1 <= it.meta["difficulty"] <= 5
            ok, why = reverify(it)
            assert ok, (v.name, why, it.meta["params"])


@pytest.mark.parametrize("fam,v", ALL, ids=[v.name for _, v in ALL])
def test_split_disjoint_templates_and_bands(fam, v):
    tids = {s: {t for t, _ in v.templates_for(s)} for s in _splits(v)}
    if not v.holdout:
        assert not (tids["train"] & tids["validation"]) and not (tids["train"] & tids["test"])
        assert not (tids["validation"] & tids["test"])
    bands = v.band_params()
    for split in _splits(v):
        rng = random.Random(f"b|{v.name}|{split}")
        for _ in range(5):
            it, _, p, _ = fam.generate_full(rng, split, v.name)
            assert it.meta["template"] in tids[split]
            for k, (lo, hi) in bands.items():
                if k in p and not v.holdout:
                    assert band_split(p[k], lo, hi) == split, (v.name, k, p[k])
            sym = p.get("sym")
            if isinstance(sym, str) and sym.endswith("USDT"):
                assert sym in SYMBOLS[split]


def test_holdout_variants_never_in_train_or_validation():
    for f in FAMILIES.values():
        for s in ("train", "validation"):
            assert not any(v.holdout for v in f.variants_for(s))
        hv = [v for v in f.variants if v.holdout]
        for v in hv:
            with pytest.raises(ValueError):
                f.generate(random.Random(0), "train", v.name)


def test_symbol_pools_disjoint():
    a, b, c = (set(SYMBOLS[s]) for s in SPLITS)
    assert not (a & b) and not (a & c) and not (b & c)


def test_determinism():
    for f in FAMILIES.values():
        a = [f.generate(random.Random(7), "train").id for _ in range(1)]
        b = [f.generate(random.Random(7), "train").id for _ in range(1)]
        assert a == b


def test_all_difficulty_levels_present():
    seen = set()
    for f, v in ALL:
        rng = random.Random(v.name)
        for _ in range(4):
            seen.add(f.generate(rng, _splits(v)[0], v.name).meta["difficulty"])
    assert seen == {1, 2, 3, 4, 5}


def test_precision_helpers():
    for x in ("-3.2", "-0.7", "0", "0.4", "1.9", "4.4"):
        assert abs(float(fphi(Fraction(x))) - 0.5 * (1 + math.erf(float(x) / math.sqrt(2)))) < 1e-15
    for p in ("0.001", "0.3", "0.5", "0.975"):
        z = finv_phi(Fraction(p))
        assert abs(fphi(z) - Fraction(p)) < Fraction(1, 10 ** 25)
        assert abs(float(z) - statistics.NormalDist().inv_cdf(float(p))) < 1e-12
    assert abs(float(fexp(Fraction(3, 2))) - math.exp(1.5)) < 1e-15
    assert abs(float(fln(Fraction(7))) - math.log(7)) < 1e-15
    assert abs(fsqrt(Fraction(2)) ** 2 - 2) < Fraction(1, 10 ** 60)


def _mc(seed, n, step):
    rng = random.Random(seed)
    return sum(step(rng) for _ in range(n)) / n


def test_monte_carlo_gamblers_ruin_and_binomial():
    fam = FAMILIES["ql_prob"]
    for vname, sim in (
        ("prob.gamblers_ruin", lambda p: (lambda rng: _ruin(rng, float(p["p"]), p["i"], p["N"]))),
        ("prob.binomial_tail", lambda p: (lambda rng: sum(rng.random() < float(p["p"]) for _ in range(p["n"])) >= p["k"])),
    ):
        rng = random.Random(vname)
        for _ in range(2):
            it, v, p, sol = fam.generate_full(rng, "train", vname)
            exact = float(Fraction(sol.exact) if sol.exact else Fraction(sol.answer))
            n = 20000
            est = _mc(vname + it.id, n, sim(p))
            se = math.sqrt(max(exact * (1 - exact), 1e-4) / n)
            assert abs(est - exact) < 5 * se, (vname, est, exact)


def _ruin(rng, p, i, N):
    x = i
    while 0 < x < N:
        x += 1 if rng.random() < p else -1
    return x == N


def test_monte_carlo_markov_stationary():
    fam = FAMILIES["ql_prob"]
    it, v, p, sol = fam.generate_full(random.Random(3), "train", "prob.markov_stationary")
    P = [[float(x) for x in row] for row in p["P"]]
    rng, s, hits, n = random.Random(11), 0, 0, 200000
    for _ in range(n):
        u, acc = rng.random(), 0.0
        for j, pr in enumerate(P[s]):
            acc += pr
            if u < acc:
                s = j
                break
        hits += s == p["target"]
    exact = float(Fraction(sol.exact) if sol.exact else Fraction(sol.answer))
    assert abs(hits / n - exact) < 0.01
