"""Question-clustered PUBLIC exploratory screening, adapted from AI Mode.

No READY, scientific qualification, promotion or submission API exists here.
The complete comparison family and all example identities are bound in receipts.
"""
from __future__ import annotations

import math
from vincent.factory.contracts import require, stable_digest
from vincent.factory.search import holm_bonferroni
from vincent.scientist.clustered_stats import paired_question_cluster_inference


def _grid(rows, seeds, questions):
    require(len(rows) == len(seeds) and all(len(r) == len(questions) for r in rows),
            "unmatched seeds/questions")
    require(all(type(v) is bool for row in rows for v in row), "binary outcomes only")
    return [list(r) for r in rows]


def compare_panel(*, question_ids, seeds, outcomes, family, resamples=2048):
    """One predeclared family on a common ordered public panel; no post-hoc selection."""
    require(len(seeds) == 4 and len(set(seeds)) == 4, "four distinct paired seeds")
    require(1 <= len(question_ids) <= 2688 and len(set(question_ids)) == len(question_ids),
            "unique bounded question clusters")
    require(1 <= len(family) <= 64 and len(set(family)) == len(family), "fixed family")
    require(1000 <= resamples <= 4096, "resampling budget")
    grids = {name: _grid(rows, seeds, question_ids) for name, rows in outcomes.items()}
    require(set(grids) == {a for pair in family for a in pair}, "unbound arm")
    results = []
    for control, candidate in family:
        require(control != candidate, "self comparison")
        r = paired_question_cluster_inference(grids[control], grids[candidate], resamples=resamples)
        require(all(math.isfinite(v) for v in (r.mean_delta, r.ci95_low, r.two_sided_signflip_p)),
                "nonfinite inference")
        results.append(dict(control=control, candidate=candidate, **r.to_dict()))
    binding = stable_digest(dict(question_ids=list(question_ids), seeds=list(seeds),
                                 outcomes=grids, family=list(family), resamples=resamples))
    return dict(binding=binding, comparisons=results, scope="public_development_only")


def finalize_family(panels):
    """Correct across ALL predeclared panel/metric contrasts, not one slice at a time."""
    require(1 <= len(panels) <= 16, "panel budget")
    require(len({p["label"] for p in panels}) == len(panels), "duplicate panel")
    rows = [dict(r, panel=p["label"], binding=p["binding"])
            for p in panels for r in p["comparisons"]]
    require(1 <= len(rows) <= 128, "family size")
    for row, p in zip(rows, holm_bonferroni([r["two_sided_signflip_p"] for r in rows])):
        row["holm_p"] = p
        row["exploratory_superiority"] = bool(p < .05 and row["mean_delta"] >= .02 and row["ci95_low"] > 0)
    return rows


def recommend(rows, candidate, controls):
    """Worst-group nonregression + positive stress evidence against all controls.

    Only proposes another public review. Actual gate remains separate and unchanged.
    """
    related = [r for r in rows if r["candidate"] == candidate]
    require(related and set(r["control"] for r in related) == set(controls), "missing controls")
    # Non-significant small drops are not proof of noninferiority. This conservative
    # diagnostic also requires no observed >2pp loss on any slice against any control.
    no_drop = all(r["mean_delta"] >= -.02 for r in related)
    stress = all(any(r["panel"] == "novel_stress/heldout_pair/plan" and
                     r["control"] == control and r["exploratory_superiority"]
                     for r in related) for control in controls)
    return dict(candidate=candidate, status="exploratory_followup" if no_drop and stress else "hold",
                no_observed_drop_over_2pp=no_drop, strong_stress_evidence=stress,
                scientific_qualification=False, auto_promoted=False)
