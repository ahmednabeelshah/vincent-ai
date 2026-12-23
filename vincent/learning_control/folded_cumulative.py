"""Isolated folded training candidate: the cumulative chain's segment (cumulative.py) with only the trainer swapped for the exact folded one.

Same data, batch order, rotations, rehearsal, objective, optimizer, schedule, evaluation and save format as the chain; the frozen weight times bridge
products are formed once per update (vincent/neural_fusion/bridge_fold.py) instead of recomputing the int8 dequantization per micro batch. Every
folded chain has its own directory (cumulative_cpu_v1_fold_<arm>_s<seed>), so it can never load or overwrite a state of the running chain.
Pre-registration: docs/research_intelligence/FOLDED_CANDIDATE_PREREG_20261223.md. Nothing is promoted."""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

from vincent.neural_fusion.bridge_fold import BridgeFolder

from . import campaign as CP
from . import cumulative as CU

FOLD_PREFIX = CU.CHAIN_DIR + "_fold"
NOISE_PREFIX = FOLD_PREFIX + "_noise"
GRAD_NOISE_REL = 1.2e-6                           # the measured folded vs recompute gradient error on the actual parent (run 986995079637521)
_CHAIN_SEGMENT = CU.segment                       # bound at import: child_main patches CU.segment to the function below
_NOISE = {"rel": 0.0, "steps": 0}                 # the noise floor null only (FOLDED_NOISE_FLOOR_PREREG_20261223.md); off everywhere else


def fold_chain_dir(arm: str, seed: int) -> str:
    if arm not in CU.ARMS:
        raise ValueError("arm")
    return f"{FOLD_PREFIX}_{arm}_s{int(seed)}"


def noise_chain_dir(arm: str, seed: int) -> str:
    if arm not in CU.ARMS:
        raise ValueError("arm")
    return f"{NOISE_PREFIX}_{arm}_s{int(seed)}"


class FoldedCampaignTrainer(CP.CampaignTrainer):
    """CampaignTrainer with branch_mode off and one unfold per optimizer step, after the main batch and the rehearsal examples."""

    def __init__(self, model, enc, **kw):
        kw["branch_mode"] = "off"
        super().__init__(model, enc, **kw)
        self.folder = BridgeFolder(model)
        self.noise_gen = torch.Generator().manual_seed(int(kw.get("seed", 0)) * 9973 + 5)

    def _backward(self, tasks, rots):
        loss = super()._backward(tasks, rots)
        self.folder.unfold()
        if _NOISE["rel"] > 0:                     # null only: multiply every gradient element by 1 + rel x N(0, 1)
            with torch.no_grad():
                for p in self.params:
                    if p.grad is not None:
                        p.grad.mul_(1 + _NOISE["rel"] * torch.randn(p.grad.shape, generator=self.noise_gen, dtype=torch.float32).to(p.grad.dtype))
            _NOISE["steps"] += 1
        return loss

    def close(self) -> None:
        self.folder.close()


def make_folded_trainer(model, tok, cfg: Dict[str, Any], arm: str, plain, enc_letter, pool, bs: int, micro_bs: int) -> FoldedCampaignTrainer:
    """campaign.make_trainer with the folded class; every other argument is built exactly as there."""
    spec = CP._arm_spec(arm, cfg)
    e = CP.ClassWeightedEncoder(tok, wmap=CP.WEIGHTS, null=spec["null"], seed=cfg["seed"], max_len=cfg["max_len"]) if spec["weighted"] else plain
    return FoldedCampaignTrainer(model, e, rehearse_pool=pool, rehearse_enc=enc_letter, rehearse_n=spec["rehearse"], null_rehearse=spec["null"],
                                 lr=cfg["lr"], bs=bs, micro_bs=micro_bs, seed=cfg["seed"])


@contextlib.contextmanager
def folded_trainers():
    made = []

    def build(*a, **kw):
        tr = make_folded_trainer(*a, **kw)
        made.append(tr)
        return tr

    original = CP.make_trainer
    CP.make_trainer = build
    try:
        yield made
    finally:
        CP.make_trainer = original
        for tr in made:
            tr.close()


def segment(*args, **kw) -> Dict[str, Any]:
    """cumulative.segment with the folded trainer. The caller passes the folded chain directory as root."""
    root = Path(args[3])
    if not root.name.startswith(FOLD_PREFIX + "_") or (_NOISE["rel"] > 0) != root.name.startswith(NOISE_PREFIX + "_"):
        raise ValueError("a folded segment must use a folded chain directory")
    with folded_trainers() as made:
        out = _CHAIN_SEGMENT(*args, **kw)
    out["folded_trainers"] = len(made)
    return out


def _run_child(argv, dir_fn, extra: Dict[str, Any]) -> None:
    original_segment, original_dir = CU.segment, CU.chain_dir
    CU.segment, CU.chain_dir = segment, dir_fn
    try:
        CU.child_main(argv)
    finally:
        CU.segment, CU.chain_dir = original_segment, original_dir
    p = Path(argv[0]) / "receipt.json"
    if p.is_file():
        status = json.loads(p.read_text())
        status.update(extra, folded=1, chain_dir=dir_fn(argv[3], int(argv[4])))
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, sort_keys=True, default=str))
        tmp.replace(p)


def child_main(argv) -> None:
    """cumulative.child_main with the folded segment and the folded chain directory; same admission, parent vault, inventory and receipt."""
    _run_child(argv, fold_chain_dir, {})


def child_main_noise(argv) -> None:
    """The noise floor null: the folded segment from step 0 only, with per step gradient noise of the measured folding error size, in its own
    directory. Pre-registration: docs/research_intelligence/FOLDED_NOISE_FLOOR_PREREG_20261223.md."""
    if int(argv[5]) != 0:
        raise ValueError("the noise floor null runs from step 0 only")
    _NOISE.update(rel=GRAD_NOISE_REL, steps=0)
    try:
        _run_child(argv, noise_chain_dir, {"noise": 1, "noise_rel": GRAD_NOISE_REL})
        p = Path(argv[0]) / "receipt.json"
        if p.is_file():
            status = json.loads(p.read_text())
            status["noise_steps"] = _NOISE["steps"]
            p.write_text(json.dumps(status, sort_keys=True, default=str))
    finally:
        _NOISE.update(rel=0.0, steps=0)


if __name__ == "__main__":
    child_main(sys.argv[1:])
