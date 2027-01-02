"""ws_mathaudit experiment: statistical calibration of the eval/data/reasoning statistics (fixed seeds).

Writes docs/results/ws_mathaudit.json. ~1-2 CPU-minutes single thread. Run:
  nice -n 10 /opt/vvenv/bin/python experiments/ws_mathaudit.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import math
import random
import sys
import zlib
from pathlib import Path

import numpy as np
import scipy.optimize as so
import scipy.stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vincent.datafactory.dedupe import MinHasher  # noqa: E402
from vincent.engine.reasoning import Calibrator, beta_gt_half  # noqa: E402
from vincent.evalab.runner import paired_bootstrap, wilson  # noqa: E402
from vincent.training.estimator import SPECS  # noqa: E402

P31 = (1 << 31) - 1


def wilson_coverage():
    out = {}
    for n in (10, 30, 100, 300):
        ks = np.arange(n + 1)
        cis = [wilson(int(k), n) for k in ks]
        covs = [float(sum(pm for pm, (lo, hi) in zip(st.binom.pmf(ks, n, p), cis) if lo <= p <= hi)) for p in np.linspace(0.02, 0.98, 49)]
        out[str(n)] = {"mean_coverage": round(float(np.mean(covs)), 4), "min_coverage": round(float(np.min(covs)), 4)}
    return out


def bootstrap_and_gate(seed=0):
    rng = random.Random(seed)
    cov, fpr = {}, {}
    for n in (10, 30, 100):
        hits = 0
        for r in range(200):
            a = [float(rng.random() < 0.6) for _ in range(n)]
            b = [float(rng.random() < 0.5) for _ in range(n)]
            ci = paired_bootstrap(a, b, iters=1000, seed=r)
            hits += ci["lo"] <= 0.1 <= ci["hi"]
        cov[str(n)] = hits / 200
    for n in (3, 5, 10, 30):
        flags = 0
        for r in range(400):        # H0: identical models (acc .7 each, independent per-task noise)
            a = [float(rng.random() < 0.7) for _ in range(n)]
            b = [float(rng.random() < 0.7) for _ in range(n)]
            flags += paired_bootstrap(a, b, iters=1000, seed=r)["hi"] < -0.02
        fpr[str(n)] = flags / 400
    return {"paired_bootstrap_coverage_nominal_0.95": cov, "regression_gate_false_positive_rate_per_domain_H0": fpr}


def _sig_modp(sh, a, b):
    x = np.fromiter(sh, dtype=np.uint64)[:, None] % np.uint64(P31)
    return ((x * a[None, :] + b[None, :]) % np.uint64(P31)).min(0)


def minhash_study(H=128, trials=150, seed=0):
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(3000)]
    res = {}
    for kind in ("random_u32", "crc32_shingles", "consecutive_from_0"):
        res[kind] = {}
        for J in (0.1, 0.3, 0.5, 0.7, 0.9):
            err_code, err_ref, ind = [], [], []
            for t in range(trials):
                n = 200
                inter = int(round(2 * n * J / (1 + J)))
                if kind == "random_u32":
                    u = rng.choice(2 ** 32, 2 * n - inter, replace=False).tolist()
                elif kind == "consecutive_from_0":
                    u = list(range(2 * n - inter))
                else:
                    toks = rng.choice(words, 2 * n - inter + 2)
                    u = list({zlib.crc32(" ".join(toks[i:i + 3]).encode()) for i in range(len(toks) - 2)})[: 2 * n - inter]
                A, B = set(u[:n]), set(u[:inter]) | set(u[n:])
                Jt = len(A & B) / len(A | B)
                mh = MinHasher(H, seed=1000 + t)
                eq = mh.signature(A) == mh.signature(B)
                err_code.append(eq.mean() - Jt)
                ind.append(eq)
                r2 = np.random.default_rng(5000 + t)
                a, b = r2.integers(1, P31, H, dtype=np.uint64), r2.integers(0, P31, H, dtype=np.uint64)
                err_ref.append((_sig_modp(A, a, b) == _sig_modp(B, a, b)).mean() - Jt)
            I = np.array(ind, float)
            C = np.corrcoef(I.T)
            off = C[~np.eye(H, dtype=bool)]
            res[kind][str(J)] = {"bias_code": round(float(np.mean(err_code)), 4), "sd_code": round(float(np.std(err_code)), 4),
                                 "bias_modp_ref": round(float(np.mean(err_ref)), 4), "sd_modp_ref": round(float(np.std(err_ref)), 4),
                                 "sd_ideal": round(math.sqrt(J * (1 - J) / H), 4),
                                 "mean_abs_corr_between_hashes": round(float(np.nanmean(np.abs(off))), 4)}
    return res


def reasoning_checks():
    beta_err = max(abs(beta_gt_half(k, n) - st.beta.sf(0.5, k + 1, n - k + 1)) for n in range(1, 41) for k in range(n + 1))
    stop_at = {str(tau): next(n for n in range(1, 50) if beta_gt_half(n, n) >= tau) for tau in (0.85, 0.95)}
    rng = np.random.default_rng(1)
    platt = {}
    for name, conf in (("mid", rng.uniform(.3, .9, 3000)), ("u_shaped", rng.beta(.3, .3, 3000)), ("overconfident", rng.uniform(.95, 1, 3000))):
        x = Calibrator._logit(conf)
        y = (rng.random(3000) < 1 / (1 + np.exp(-(0.5 * x - 0.3)))).astype(float)
        c = Calibrator().fit(conf, y)
        nll = lambda ab: float(np.mean(np.logaddexp(0, ab[0] * x + ab[1]) - y * (ab[0] * x + ab[1])))  # noqa: E731
        opt = so.minimize(nll, [1.0, 0.0], method="BFGS")
        platt[name] = {"gd_ab": [round(c.a, 4), round(c.b, 4)], "mle_ab": [round(float(v), 4) for v in opt.x],
                       "nll_gap": float(nll([c.a, c.b]) - opt.fun)}
    return {"beta_gt_half_max_abs_err_vs_scipy_n<=40": beta_err, "unanimous_samples_needed_to_stop": stop_at, "platt_gd_vs_mle": platt}


def estimator_checks():
    published = {"Qwen3-0.6B": 0.6, "Qwen3-1.7B": 1.7, "Qwen3-4B": 4.0, "Qwen3-8B": 8.2, "Qwen3-14B": 14.8, "Qwen3-32B": 32.8,
                 "Qwen3-30B-A3B": 30.5, "Qwen3-235B-A22B": 235.0}
    params = {k: {"est_B": round(SPECS[k].params()["total"] / 1e9, 3), "published_B": v} for k, v in published.items()}
    s = SPECS["Qwen3-32B"]
    h, q, kv, f = s.hidden, s.heads * s.head_dim, s.kv_heads * s.head_dim, s.ffn
    analytic = 8 * h + 6 * q + 6 * kv + 8 * f          # bf16 bytes/token/layer, flash-attn, SwiGLU, no dropout
    return {"param_counts": params, "qwen3_32b_activation_bytes_per_token_layer": {
        "estimator_no_ckpt": 68 * h, "analytic_swiglu_flashattn": analytic, "ratio": round(68 * h / analytic, 3),
        "estimator_recompute_working_set": 68 * h + 12 * f, "ratio_recompute": round((68 * h + 12 * f) / analytic, 3)}}


def main():
    summary = {"findings_total": 12, "code_bugs_fixed": 6, "doc_corrections": 5, "documented_not_fixed": 1,
               "by_severity": {"high": 1, "medium": 2, "low": 9},
               "tests": "tests/test_ws_mathaudit.py: 32 tests (float64 gradchecks: sft, kd, dml per-peer, dpo, grpo)",
               "router_fd_max_rel_err_bound_asserted": 1e-5, "temperature_grid_dlogT_bound_asserted": 0.035}
    out = {"summary": summary, "seeds": "fixed (0/1, per-trial seeds documented in code)","wilson_exact_coverage_nominal_0.95": wilson_coverage(),
           **bootstrap_and_gate(), "minhash_H128": minhash_study(), "reasoning": reasoning_checks(), "estimator": estimator_checks()}
    p = ROOT / "docs/results/ws_mathaudit.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
