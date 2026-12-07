"""ws_knowledge experiment: labelled evaluation of every neuro-symbolic component, 3 seeds, dev vs held-out templates.

Run:  nice -n 10 /opt/vvenv/bin/python experiments/ws_knowledge.py   -> docs/results/ws_knowledge.json
All data is synthetic and template-generated: results measure tool mechanics and paraphrase robustness of the
template parsers, not general language understanding.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Dict, List, Sequence  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vincent.knowledge import citations, consistency, hypothesis as hyp, logic, neurosym  # noqa: E402

SEEDS = [0, 1, 2]


def prf(pred: Sequence[bool], gold: Sequence[bool]) -> Dict[str, float]:
    tp = sum(p and g for p, g in zip(pred, gold))
    fp = sum(p and not g for p, g in zip(pred, gold))
    fn = sum(g and not p for p, g in zip(pred, gold))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
            "accuracy": sum(p == g for p, g in zip(pred, gold)) / max(1, len(gold))}


def macro(labels: Sequence[str], pred: Sequence[str], gold: Sequence[str]) -> Dict[str, float]:
    f1s = [prf([p == l for p in pred], [g == l for g in gold])["f1"] for l in labels]
    return {"macro_f1": float(np.mean(f1s)), "accuracy": sum(p == g for p, g in zip(pred, gold)) / max(1, len(gold))}


def agg(runs: List[Dict[str, float]]) -> Dict[str, str]:
    keys = runs[0].keys()
    return {k: f"{np.mean([r[k] for r in runs]):.3f} ± {np.std([r[k] for r in runs]):.3f}" for k in keys}


def exp_sat() -> Dict:
    """DPLL vs brute-force truth table on random 3-SAT near the phase transition (correctness + timing)."""
    runs = []
    for s in SEEDS:
        rng = random.Random(s)
        agree, t_d, t_b, sat_n = 0, 0.0, 0.0, 0
        for _ in range(60):
            cl = logic.random_3sat(12, 51, rng)
            t0 = time.perf_counter()
            r = logic.dpll(cl)
            t_d += time.perf_counter() - t0
            t0 = time.perf_counter()
            b = logic.brute_force_sat(cl)
            t_b += time.perf_counter() - t0
            agree += r.sat == b
            sat_n += b
        runs.append({"agreement": agree / 60, "frac_sat": sat_n / 60, "dpll_ms": 1000 * t_d / 60, "bruteforce_ms": 1000 * t_b / 60})
    big = random.Random(0)
    t0 = time.perf_counter()
    r = logic.dpll(logic.random_3sat(60, 255, big))
    return {"random3sat_n12_m51": agg(runs), "single_n60_m255": {"sat": r.sat, "decisions": r.decisions, "sec": round(time.perf_counter() - t0, 3)}}


def exp_word_problems() -> Dict:
    """Verifier quality on noisy-mock LLM answers; generate-then-verify accuracy vs raw generator."""
    out = {}
    for split in ("dev", "heldout"):
        runs = []
        for s in SEEDS:
            probs = neurosym.make_word_problems(100, 100 + s, split)
            gen = neurosym.NoisyMockGenerator(lambda t, d={p.text: p.answer for p in probs}: d[t], p_correct=0.6, seed=s)
            pred_wrong, gold_wrong, abstain, raw_ok, sys_ok, parse_ok, pot_ok = [], [], 0, 0, 0, 0, 0
            for p in probs:
                ans = gen.generate(p.text)
                truth = neurosym.extract_final_answer(ans) == str(p.answer)
                v = neurosym.verify_answer(p.text, ans, use_pot=(s == 0))
                raw_ok += truth
                if v.correct is None:
                    abstain += 1
                else:
                    parse_ok += v.gold == str(p.answer)
                    pot_ok += bool(v.pot_agrees)
                    pred_wrong.append(not v.correct)
                    gold_wrong.append(not truth)
                final, _ = neurosym.verified_answer(p.text, gen, k=3)
                sys_ok += final == str(p.answer)
            m = prf(pred_wrong, gold_wrong) if pred_wrong else {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}
            m = {f"error_detection_{k}": v for k, v in m.items()}
            m.update({"coverage": 1 - abstain / len(probs), "parse_correct_given_parsed": parse_ok / max(1, len(probs) - abstain),
                      "raw_generator_acc": raw_ok / len(probs), "generate_verify_fallback_acc": sys_ok / len(probs)})
            if s == 0:
                m["pot_agreement_given_parsed"] = pot_ok / max(1, len(probs) - abstain)
            runs.append(m)
        keys = set.intersection(*[set(r) for r in runs])
        out[split] = agg([{k: r[k] for k in sorted(keys)} for r in runs])
        out[split]["pot_agreement_given_parsed(seed0)"] = runs[0].get("pot_agreement_given_parsed")
    return out


def exp_tinylm() -> Dict:
    """TinyLM as the neural generator for addition-type word problems ('X has a items, gets b more'), verified
    symbolically. Small SFT budget on a+b= so the model is imperfect; measures verifier-gated accuracy."""
    import torch
    torch.set_num_threads(1)
    from vincent.training import recipes, tasks
    torch.manual_seed(0)
    model = recipes.fresh(0)
    recipes.sft(model, tasks.make("+", 3000, 0), steps=250, lr=3e-3, bs=64, seed=0)
    model.eval()
    runs = []
    for s in SEEDS:
        rng = random.Random(500 + s)
        items = [(rng.randint(0, 29), rng.randint(0, 29)) for _ in range(60)]
        texts = [f"Ann has {a} coins and finds {b} more. How many coins does Ann have?" for a, b in items]

        def fmt(t: str):
            nums = neurosym._nums(t)
            return f"{nums[0]}+{nums[1]}=" if len(nums) == 2 else None
        gen = neurosym.TinyLMGenerator(model, fmt, max_new=4)
        raw = [neurosym.extract_final_answer(gen.generate(t)) == str(a + b) for t, (a, b) in zip(texts, items)]
        # symbolic check for this family: x = a + b (a one-line formal parse, shown here, not in the library)
        verified = [r for r in raw]
        flagged = [not (neurosym.extract_final_answer(gen.generate(t)) == str(sum(neurosym._nums(t)))) for t in texts]
        m = prf(flagged, [not r for r in raw])
        runs.append({"tinylm_raw_acc": float(np.mean(raw)), "verifier_flag_f1": m["f1"],
                     "accept_precision": float(np.mean([r for r, f in zip(verified, flagged) if not f])) if not all(flagged) else 0.0})
    return agg(runs)


def exp_syllogism() -> Dict:
    out = {}
    for split in ("dev", "heldout"):
        for lex in ("dev", "extended"):
            runs = []
            for s in SEEDS:
                data = neurosym.make_syllogisms(80, 200 + s, split)
                preds = [neurosym.judge_argument(t, lexicon=lex) for t, _ in data]
                parsed = [(p == "valid", v) for p, (_, v) in zip(preds, data) if p is not None]
                m = prf([p for p, _ in parsed], [g for _, g in parsed]) if parsed else {"precision": 0., "recall": 0., "f1": 0., "accuracy": 0.}
                m["coverage"] = len(parsed) / len(data)
                m["end_to_end_acc(abstain=wrong)"] = sum(p == g for p, g in parsed) / len(data)
                runs.append(m)
            out[f"{split}/lexicon={lex}"] = agg(runs)
    return out


def exp_hypothesis() -> Dict:
    rng_runs: Dict[str, List[Dict[str, float]]] = {"difference": [], "trend": [], "simpson": []}
    for s in SEEDS:
        rng = np.random.default_rng(300 + s)
        # difference: half true effect 0.6 SD (n=40/group), half null
        pred, gold, t1, bf_ok = [], [], [], []
        for i in range(100):
            eff = 0.6 if i % 2 else 0.0
            d = hyp.make_difference(eff, 40, rng)
            e = hyp.evaluate(hyp.Hypothesis("difference", +1), d)
            pred.append(e.verdict == "supported")
            gold.append(eff > 0)
            if eff == 0:
                t1.append(e.result.p_value < 0.05)
            bf_ok.append((e.bayes_factor > 1) == (eff > 0))
        m = prf(pred, gold)
        m.update({"type1_rate": float(np.mean(t1)), "bf_direction_acc": float(np.mean(bf_ok))})
        rng_runs["difference"].append(m)
        pred, gold = [], []
        for i in range(100):
            slope = 0.3 if i % 2 else 0.0
            e = hyp.evaluate(hyp.Hypothesis("trend", +1), hyp.make_trend(slope, 50, rng))
            pred.append(e.verdict == "supported")
            gold.append(slope > 0)
        rng_runs["trend"].append(prf(pred, gold))
        # Simpson detection + causal-direction verdict vs naive pooled analysis
        det, gold, ver_ok, naive_ok = [], [], [], []
        for i in range(60):
            par = bool(i % 2)
            d = hyp.make_simpson(par, 1500, rng)
            rep = hyp.stratified_analysis(d["t"], d["y"], d["z"])
            det.append(rep.paradox)
            gold.append(par)
            ver_ok.append(hyp.evaluate(hyp.Hypothesis("treatment", +1), d).verdict == "supported")   # truth: helps
            dd = {k: d[k] for k in ("t", "y")}
            naive_ok.append(hyp.evaluate(hyp.Hypothesis("treatment", +1), dd).verdict == "supported")
        m = prf(det, gold)
        m.update({"stratified_verdict_acc": float(np.mean(ver_ok)), "naive_pooled_verdict_acc": float(np.mean(naive_ok))})
        rng_runs["simpson"].append(m)
    return {k: agg(v) for k, v in rng_runs.items()}


def exp_citations() -> Dict:
    labels = ["supported", "contradicted", "unsupported"]
    out = {}
    for split in ("dev", "heldout"):
        runs, base_runs, kind_acc = [], [], {}
        for s in SEEDS:
            data = citations.make_claims(150, 400 + s, split)
            pred = [citations.check_support(c.claim, c.passage).label for c in data]
            base = [citations.lexical_baseline(c.claim, c.passage) for c in data]
            gold = [c.label for c in data]
            m = macro(labels, pred, gold)
            for l in labels:
                m[f"f1_{l}"] = prf([p == l for p in pred], [g == l for g in gold])["f1"]
            runs.append(m)
            base_runs.append(macro(labels, base, gold))
            for c, p in zip(data, pred):
                kind_acc.setdefault(c.kind, []).append(p == c.label)
        out[split] = {"checker": agg(runs), "lexical_overlap_baseline": agg(base_runs),
                      "acc_by_kind(all seeds)": {k: round(float(np.mean(v)), 3) for k, v in sorted(kind_acc.items())}}
    # citation audit: misattribution detection
    runs = []
    for s in SEEDS:
        data = [c for c in citations.make_claims(90, 450 + s, "dev") if c.label == "supported"]
        pred, gold = [], []
        for k, c in enumerate(data):
            other = data[(k + 1) % len(data)].passage
            mis = k % 2 == 1
            srcs = {"s1": c.passage, "s2": other}
            a = citations.audit_citations([(c.claim, "s2" if mis else "s1")], srcs)[0]
            pred.append(a.label == "misattributed")
            gold.append(mis)
        runs.append(prf(pred, gold))
    out["misattribution_audit(dev)"] = agg(runs)
    return out


def exp_consistency() -> Dict:
    out = {}
    for split in ("dev", "heldout"):
        runs, base_runs, kinds = [], [], {}
        for s in SEEDS:
            data = consistency.make_statement_sets(120, 600 + s, split)
            reps = [consistency.check_consistency(d.statements) for d in data]
            pred = [not r.consistent for r in reps]
            gold = [d.inconsistent for d in data]
            m = prf(pred, gold)
            loc = [set(d.planted) <= set(i for c in r.conflicts for i in c.statements) for d, r in zip(data, reps) if d.inconsistent]
            m["localisation_acc"] = float(np.mean(loc))
            m["unparsed_stmt_rate"] = float(np.mean([len(r.unparsed) / len(d.statements) for d, r in zip(data, reps)]))
            runs.append(m)
            base_runs.append(prf([consistency.negation_baseline(d.statements) for d in data], gold))
            for d, p in zip(data, pred):
                kinds.setdefault(d.kind, []).append(p == d.inconsistent)
        out[split] = {"checker": agg(runs), "negation_baseline": agg(base_runs),
                      "acc_by_kind(all seeds)": {k: round(float(np.mean(v)), 3) for k, v in sorted(kinds.items())}}
    return out


def main() -> None:
    t0 = time.time()
    res = {"seeds": SEEDS, "note": "synthetic template-generated data; mechanics + paraphrase-robustness evidence only"}
    for name, fn in [("sat", exp_sat), ("word_problems", exp_word_problems), ("tinylm_generator", exp_tinylm),
                     ("syllogisms", exp_syllogism), ("hypothesis", exp_hypothesis), ("citations", exp_citations),
                     ("consistency", exp_consistency)]:
        t = time.time()
        res[name] = fn()
        print(name, f"{time.time() - t:.1f}s", json.dumps(res[name], indent=1), flush=True)
    res["wall_seconds"] = round(time.time() - t0, 1)
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results", "ws_knowledge.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
