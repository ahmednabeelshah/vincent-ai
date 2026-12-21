"""Run one arm of the matched CPU learning control: python -m vincent.learning_control.run_control --arm NAME --seed S --out FILE.

One CPU thread. Every arm of one (format, encoding, seed) shares tasks, batch order, steps, optimizer and schedule; only the arm differs.
Evaluation is the native diagnostic v2 protocol (64 Python-trace tasks, 4 option rotations, unit = task, bootstrap CI) on task programs
that never occur in training, plus a wide in-distribution dev set."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import torch

from experiments.native_diagnostic_v2 import tasks as V2
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer

from . import control as C
from . import diagnostics as D
from . import mechanisms as M
from . import scope as S
from . import traces

# arm name -> settings. Everything not listed keeps the control default.
ARMS: Dict[str, Dict] = {
    "control": {},
    "head_bias": {"mech": ["head_bias"]},
    "head_tie": {"mech": ["head_tie"]},
    "embed_gain": {"mech": ["embed_gain"]},
    "layer_gain": {"mech": ["layer_gain"]},
    "fusion_gate": {"mech": ["fusion_gate"]},
    "balance": {"mech": ["embed_gain", "layer_gain"]},
    "all_mechanisms": {"mech": list(M.MECHANISMS)},
    "choice_aux": {"choice_aux": 0.5},
    "answer_weight": {"answer_weight": 3.0},
    "pcgrad": {"pcgrad": 2},
    "combined": {"mech": list(M.MECHANISMS), "choice_aux": 0.5, "answer_weight": 3.0},
}


def run(arm: str, seed: int, steps: int, bs: int, enc_kind: str, resp: str, n_train: int, probe_every: int, lr: float,
        scope: str = "full") -> Dict:
    torch.set_num_threads(1)
    spec = ARMS[arm]
    t0 = time.time()
    tok = get_tokenizer()
    digits = digit_token_ids(tok)
    ev = V2.generate_tasks(64)
    dev_small = V2.generate_tasks(64, seed=20261299)
    exclude = traces.sources(ev) | traces.sources(dev_small)
    train = traces.generate(n_train, seed + 11, exclude_sources=exclude)
    wide_dev = traces.generate(128, seed + 12, exclude_sources=exclude | traces.sources(train))
    assert not (traces.sources(train) & traces.sources(ev)), "training programs overlap the evaluation set"
    enc = C.ControlEncoder(tok, enc_kind, resp, max_len=250, answer_weight=spec.get("answer_weight", 1.0))
    # identical initial weights for every arm of this seed: build from the same seed, wrap afterwards
    base = build_testbed(tok, digits, seed=seed, max_seq_len=256).base
    model = M.ControlLM(base, spec.get("mech", []))
    S.apply_scope(model, scope)
    trainer = C.ControlTrainer(model, enc, lr=lr, bs=bs, choice_aux=spec.get("choice_aux", 0.0), pcgrad_groups=spec.get("pcgrad", 0), seed=seed)
    max_new = 3 if resp == "letter" else 110

    def quick():
        return {"dev_forced_choice": C.forced_choice(model, enc, dev_small)["forced_choice_mean"] if resp == "letter" else None}

    out: Dict = {"arm": arm, "seed": seed, "steps": steps, "bs": bs, "enc": enc_kind, "resp": resp, "lr": lr, "scope": scope,
                 "mechanisms": list(model.mechanisms), "spec": spec, "n_train": len(train),
                 "trainable": M.trainable_report(model), "init": {}}
    out["init"]["grad"] = D.gradient_report(model, enc, train, seed=seed)
    out["init"]["peer_ablation"] = D.peer_ablation(model, enc, wide_dev, seed=seed)
    out["init"]["head"] = D.head_stats(model)
    out["init"]["v2_forced_choice"] = C.forced_choice(model, enc, ev) if resp == "letter" else None
    trainer.run(steps, train, log_every=max(10, steps // 20), probe=quick, probe_every=probe_every)
    out["history"] = trainer.history
    out["pcgrad_stats"] = trainer.pc_stats
    out["final"] = {
        "v2_generation": C.generation_accuracy(model, enc, ev, max_new),
        "v2_forced_choice": C.forced_choice(model, enc, ev) if resp == "letter" else None,
        "dev_generation": C.generation_accuracy(model, enc, dev_small, max_new),
        "wide_teacher_forced": C.teacher_forced(model, enc, wide_dev),
        "grad": D.gradient_report(model, enc, train, seed=seed),
        "peer_ablation": D.peer_ablation(model, enc, wide_dev, seed=seed),
        "head": D.head_stats(model),
    }
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--enc", default="digit", choices=["digit", "bpe"])
    ap.add_argument("--resp", default="trace", choices=["letter", "trace"])
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--probe-every", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--scope", default="full", choices=list(S.SCOPES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = run(a.arm, a.seed, a.steps, a.bs, a.enc, a.resp, a.n_train, a.probe_every, a.lr, a.scope)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps({k: res[k] for k in ("arm", "seed", "seconds")} | {"final": {"v2_generation": res["final"]["v2_generation"]["task_accuracy"],
          "ce": res["final"]["wide_teacher_forced"]}}))


if __name__ == "__main__":
    main()
