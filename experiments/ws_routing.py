"""ws_routing experiment: intent routers on the held-out cluster-split routing set (data/routing/routing_eval_v1).

Train on `train`, select hyper-parameters and fit the temperature on `dev`, report on `test` only. Stochastic routers
(hash-MLP, byte transformer) use >= 3 seeds (mean +- sample std); deterministic ones (logreg: convex, k-NN) are run once
and say so. Confidence intervals are percentile bootstrap over test prompts; differences use a paired bootstrap.
The regex baseline (orchestrator.classify_intent) is included only when `orchestrator` is importable.

Usage: python experiments/ws_routing.py [--seeds 0 1 2] [--quick] [--out docs/results/ws_routing.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from vincent.routing import dataset as D  # noqa: E402
from vincent.routing import metrics as Mx  # noqa: E402
from vincent.routing import routers as R  # noqa: E402


def report(P, y):
    r = Mx.classification_report(P, y, R.K)
    ci = Mx.bootstrap_ci(lambda idx: Mx.accuracy(P[idx].argmax(1), y[idx]), len(y), B=500)
    return {**r, "acc_ci95": [ci["lo"], ci["hi"]]}


def msd(xs):
    a = np.asarray(xs, float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": len(a), "values": [round(float(x), 4) for x in a]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="docs/results/ws_routing.json")
    a = ap.parse_args()
    rows = D.load()
    tr, dv, te = D.split(rows, "train"), D.split(rows, "dev"), D.split(rows, "test")
    Xtr, Xdv, Xte = ([r["text"] for r in s] for s in (tr, dv, te))
    ltr, ldv = [r["label"] for r in tr], [r["label"] for r in dv]
    yte, ydv = R.labels_to_idx([r["label"] for r in te]), R.labels_to_idx(ldv)
    t0 = time.time()
    out = {"experiment": "ws_routing", "git_commit": os.environ.get("VINCENT_COMMIT", "unknown (not run from a git checkout)"),
           "seeds": a.seeds, "quick": a.quick, "n": {"train": len(tr), "dev": len(dv), "test": len(te)},
           "overlap_audit": D.overlap_report(Xtr, Xte), "classes": D.CLASSES, "routers": {}}
    maj = np.bincount(R.labels_to_idx(ltr), minlength=R.K).argmax()
    out["majority_class_baseline_acc"] = float(np.mean(yte == maj))

    def finish(name, make, seeds):
        accs, f1s, eces, nlls, Ps = [], [], [], [], []
        for s in seeds:
            m = make(s).fit(Xtr, ltr)
            raw = report(m.proba(Xte), yte)
            m.calibrate(Xdv, ldv)
            P = m.proba(Xte)
            cal = report(P, yte)
            Ps.append(P)
            accs.append(cal["acc"]); f1s.append(cal["macro_f1"]); eces.append(cal["ece"]); nlls.append(cal["nll"])
        out["routers"][name] = {"acc": msd(accs), "macro_f1": msd(f1s), "ece_calibrated": msd(eces), "nll_calibrated": msd(nlls),
                                "T_dev": float(m.T), "uncalibrated_seed_last": raw,
                                "deterministic": len(seeds) == 1}
        print(f"{name:28s} acc {np.mean(accs):.3f} +- {np.std(accs, ddof=1) if len(accs) > 1 else 0:.3f} ece {np.mean(eces):.3f}", flush=True)
        return Ps, m

    # logreg: C chosen on dev from a small grid (convex => single run)
    best = max((1.0, 10.0, 100.0), key=lambda C: Mx.accuracy(R.LogRegRouter(C).fit(Xtr, ltr).proba(Xdv).argmax(1), ydv))
    out["logreg_C_selected_on_dev"] = best
    P_lr, m_lr = finish("logreg_char_tfidf", lambda s: R.LogRegRouter(best), [0])
    P_knn, _ = finish("knn_char_tfidf", lambda s: R.KNNRouter(), [0])
    P_nn, _ = finish("neural_router_hash_mlp", lambda s: R.NeuralRouterAdapter(s, epochs=15 if a.quick else 60), a.seeds)
    P_bt, _ = finish("byte_transformer", lambda s: R.ByteTransformerRouter(s, epochs=3 if a.quick else 30), a.seeds)
    # linear opinion pool of the calibrated probabilities (seed 0 members)
    ens = (P_lr[0] + P_nn[0] + P_bt[0]) / 3
    out["routers"]["ensemble_logreg_mlp_byte_seed0"] = report(ens, yte)
    # paired comparisons against logreg on per-item correctness
    c_lr = (P_lr[0].argmax(1) == yte).astype(float)
    out["paired_vs_logreg"] = {n: Mx.paired_bootstrap((P[0].argmax(1) == yte).astype(float), c_lr)
                               for n, P in (("knn", P_knn), ("neural_mlp_seed0", P_nn), ("byte_transformer_seed0", P_bt),
                                            ("ensemble", [ens]))}
    # breakdowns for the best single router
    pred = P_lr[0].argmax(1)
    for key in ("difficulty", "lang"):
        out.setdefault("logreg_by_" + key, {})
        for v in sorted({r[key] for r in te}):
            idx = [i for i, r in enumerate(te) if r[key] == v]
            out["logreg_by_" + key][v] = {"n": len(idx), "acc": float(np.mean(pred[idx] == yte[idx]))}
    amb = [i for i, r in enumerate(te) if r["ambiguous"]]
    ok_alt = [pred[i] == yte[i] or D.CLASSES[pred[i]] == te[i]["alt_label"] for i in amb]
    out["logreg_ambiguous"] = {"n": len(amb), "acc_gold": float(np.mean(pred[amb] == yte[amb])) if amb else None,
                               "acc_gold_or_alt": float(np.mean(ok_alt)) if amb else None}
    # cascade: logreg answers when calibrated confidence >= tau, else the byte transformer (seed 0 probs reused)
    conf = P_lr[0].max(1)
    casc = {}
    for tau in (0.0, 0.3, 0.5, 0.7, 0.9, 1.01):
        take = conf >= tau
        P = np.where(take[:, None], P_lr[0], P_bt[0])
        casc[str(tau)] = {"frac_stage1": float(take.mean()), "acc": float(np.mean(P.argmax(1) == yte))}
    out["cascade_logreg_then_byte"] = casc
    try:
        rr = R.RegexRouter()
        out["routers"]["regex_classify_intent"] = report(rr.proba(Xte), yte)
    except Exception as e:  # noqa: BLE001
        out["routers"]["regex_classify_intent"] = {"skipped": f"{type(e).__name__}: {e}"}
    out["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
