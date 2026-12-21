"""Head-scope matched study with a PRETRAINED frozen body (the situation of the native parent): python -m vincent.learning_control.head_scope.

For each body seed: (1) pretrain the testbed body on verified arithmetic (learning_core), the stand-in for a parent that knows other things;
(2) freeze it, cache its hidden states once; (3) train only the output head scope (lm_head, plus head_bias / head_tie, with the objective
variants) on verified Python-trace tasks and evaluate the v2 forced choice on programs disjoint from training; (4) measure retention of the
pretrained capability (arithmetic response CE and exact match) before and after. Exact: the cached trainer equals full-model training of the
same parameters (tests). One CPU thread per process."""
from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import time
from pathlib import Path
from typing import Dict, List

import torch

from experiments.native_diagnostic_v2 import tasks as V2
from vincent.learning_core import tasks as LT
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import Encoder as LCEncoder
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer
from vincent.learning_core.train import Trainer as LCTrainer
from vincent.learning_core.train import evaluate as lc_evaluate
from vincent.learning_core.train import teacher_forced as lc_tf

from . import cached_head as H
from . import control as C
from . import mechanisms as M
from . import traces

EM_N = 120   # exact-match retention probe size (cross entropy uses all 300)

# arm -> (mechanisms, train_head, objective settings)
ARMS: Dict[str, Dict] = {
    "zero_shot": {"steps": 0},
    "control": {"mech": []},
    "head_bias": {"mech": ["head_bias"]},
    "head_tie": {"mech": ["head_tie"]},
    "head_both": {"mech": ["head_bias", "head_tie"]},
    "choice_aux": {"mech": [], "choice_aux": 0.5},
    "answer_weight": {"mech": [], "answer_weight": 3.0},
    "pcgrad": {"mech": [], "pcgrad": 2},
    "combined": {"mech": ["head_bias", "head_tie"], "choice_aux": 0.5, "answer_weight": 3.0},
    "frozen_head_bias": {"mech": ["head_bias"], "train_head": False},
    "frozen_head_both": {"mech": ["head_bias", "head_tie"], "train_head": False},
    "frozen_head_both_choice": {"mech": ["head_bias", "head_tie"], "train_head": False, "choice_aux": 0.5},
}


def _eval_model(body, hm, mechs, ctrl_cls=M.ControlLM):
    """Full model with the trained head scope loaded, for retention measurement."""
    cm = ctrl_cls(copy.deepcopy(body), [m for m in mechs if m in M.MECHANISMS])
    with torch.no_grad():
        cm.base.lm_head.weight.copy_(hm.head)
        if hm.bias is not None:
            cm.head_bias.copy_(hm.bias)
        if hm.tie is not None:
            cm.head_tie.copy_(hm.tie)
    return cm.eval()


def run(seed: int, pretrain_steps: int, head_steps: int, n_train: int, bs: int, lr: float) -> Dict:
    torch.set_num_threads(1)
    t0 = time.time()
    tok = get_tokenizer()
    digits = digit_token_ids(tok)
    lc_enc = LCEncoder(tok, "digit", "scratch2", max_len=112)
    model = build_testbed(tok, digits, seed=seed, max_seq_len=256)
    lc_train = LT.generate(6000, split="train", seed=seed + 100, strict=False)
    lc_test = LT.generate(300, split="test", seed=seed + 300, strict=False)
    tr = LCTrainer(model, lc_enc, lr=2e-3, bs=32, seed=seed)
    tr.run(pretrain_steps, lambda step, rng: [lc_train[rng.randrange(len(lc_train))] for _ in range(32)], log_every=max(50, pretrain_steps // 10))
    body = model.base.eval().requires_grad_(False)
    ret0 = {"em": lc_evaluate(model, lc_enc, lc_test[:EM_N])["em"], **lc_tf(model, lc_enc, lc_test)}
    ev = V2.generate_tasks(64)
    exclude = traces.sources(ev)
    train = traces.generate(n_train, seed + 11, exclude_sources=exclude)
    enc = C.ControlEncoder(tok, "digit", "letter", answer_weight=3.0)       # weights only used by arms that ask for them
    feat_model = M.ControlLM(body, ())
    ftrain = H.extract(feat_model, enc, train)
    fev = H.extract(feat_model, enc, ev)
    out = {"seed": seed, "pretrain_steps": pretrain_steps, "head_steps": head_steps, "n_train": len(train), "bs": bs, "lr": lr,
           "retention_before": ret0, "arms": {}, "feature_seconds": round(time.time() - t0, 1)}
    for name, spec in ARMS.items():
        a0 = time.time()
        hm = H.HeadModel(body, spec.get("mech", []), train_head=spec.get("train_head", True))
        steps = spec.get("steps", head_steps)
        ct = H.CachedHeadTrainer(hm, ftrain, train, enc.letter_ids, lr=lr, bs=bs, choice_aux=spec.get("choice_aux", 0.0),
                                 answer_weight="answer_weight" in spec, pcgrad_groups=spec.get("pcgrad", 0), seed=seed)
        losses = ct.run(steps) if steps else []
        fc = H.forced_choice(hm, fev, ev, enc.letter_ids)
        em = _eval_model(body, hm, spec.get("mech", []))
        ret = {"em": lc_evaluate(em, lc_enc, lc_test[:EM_N])["em"], **lc_tf(em, lc_enc, lc_test)}
        out["arms"][name] = {"v2": fc, "retention_after": ret, "final_train_loss": losses[-1] if losses else None,
                             "trainable": int(sum(p.numel() for p in hm.parameters() if p.requires_grad)), "seconds": round(time.time() - a0, 1),
                             "pcgrad_stats": ct.pc_stats}
    out["seconds"] = round(time.time() - t0, 1)
    return out


MIN_GAIN, CE_TOL, EM_TOL = 0.03, 0.02, 0.02


def summarize(results: List[Dict]) -> List[Dict]:
    rows = []
    names = [n for n in ARMS if n not in ("control",)]
    for n in names:
        gains, ce_d, em_d, accs, ret_loss = [], [], [], [], []
        per_task = []
        for r in results:
            a, c = r["arms"][n], r["arms"]["control"]
            gains.append(a["v2"]["forced_choice_mean"] - c["v2"]["forced_choice_mean"])
            per_task.append([x - y for x, y in zip(a["v2"]["per_task"], c["v2"]["per_task"])])
            ce_d.append(a["retention_after"]["response_ce"] - c["retention_after"]["response_ce"])
            em_d.append(a["retention_after"]["em"] - c["retention_after"]["em"])
            accs.append(a["v2"]["forced_choice_mean"])
            ret_loss.append(r["retention_before"]["em"] - a["retention_after"]["em"])
        rng = random.Random(3)
        nt = len(per_task[0])
        boots = sorted(sum(sum(d[i] for i in idx) / nt for d in per_task) / len(per_task) for idx in ([rng.randrange(nt) for _ in range(nt)] for _ in range(3000)))
        lo, hi = boots[int(0.025 * 3000)], boots[int(0.975 * 3000) - 1]
        g = statistics.mean(gains)
        ok = g >= MIN_GAIN and min(gains) > 0 and lo > 0 and statistics.mean(ce_d) <= CE_TOL and statistics.mean(em_d) >= -EM_TOL
        rows.append({"arm": n, "acc_mean": round(statistics.mean(accs), 4), "gain": round(g, 4), "gain_per_seed": [round(x, 4) for x in gains],
                     "gain_ci95": [round(lo, 4), round(hi, 4)], "retention_ce_delta_vs_control": round(statistics.mean(ce_d), 4),
                     "retention_em_delta_vs_control": round(statistics.mean(em_d), 4), "retention_em_loss_vs_before": round(statistics.mean(ret_loss), 4),
                     "verdict": "ACCEPTED" if ok else "REJECTED"})
    return rows


def render(rows: List[Dict], results: List[Dict]) -> str:
    c = [r["arms"]["control"]["v2"]["forced_choice_mean"] for r in results]
    lines = [f"control v2 forced choice per seed {c} mean {statistics.mean(c):.4f}; seeds {len(results)}",
             "| arm | v2 acc | gain vs control | per seed | gain CI95 | retention CE delta | retention EM delta | EM lost vs pre-adaptation | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| {arm} | {acc_mean} | {gain:+.4f} | {gain_per_seed} | {gain_ci95} | {retention_ce_delta_vs_control:+.4f} | {retention_em_delta_vs_control:+.4f} | {retention_em_loss_vs_before:.4f} | {verdict} |".format(**r))
    return chr(10).join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--pretrain-steps", type=int, default=1500)
    r.add_argument("--head-steps", type=int, default=1500)
    r.add_argument("--n-train", type=int, default=1200)
    r.add_argument("--bs", type=int, default=32)
    r.add_argument("--lr", type=float, default=2e-3)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("dir")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        res = run(a.seed, a.pretrain_steps, a.head_steps, a.n_train, a.bs, a.lr)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, sort_keys=True))
        print(a.seed, res["seconds"], {k: v["v2"]["forced_choice_mean"] for k, v in res["arms"].items()})
    else:
        res = [json.loads(p.read_text()) for p in sorted(Path(a.dir).glob("*.json"))]
        print(render(summarize(res), res))


if __name__ == "__main__":
    main()
