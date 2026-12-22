"""Read only native bank contribution diagnostic: does each peer bank of the parent contribute useful computation on verified program trace tasks?

No optimizer, no gradient, no checkpoint write. For the unmodified parent the job measures teacher forced response CE, token accuracy, exact trace
reproduction and the answer letter readout (given the gold trace) on fixed verified tasks that are disjoint from the v2 evaluation programs, then
repeats the measurement once with each peer bank omitted from every layer (omit_peer, the ablation hook the native model already has), and compares.
A bank that matters raises the response CE and lowers accuracy when it is removed; a bank that only adds parameters changes nothing. The baseline is
measured twice: the two must be identical (deterministic CPU evaluation), which makes every nonzero difference an effect of the omitted bank.

The omission effect shows what the bank does inside this particular parent. It does not show what training could make of it, and it makes no claim
about generation quality or about any model other than the parent."""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from . import native_job as NJ
from . import report as RP
from . import traces

THRESHOLDS = {"small": 0.01, "medium": 0.05, "large": 0.20}      # response CE increase (nats) when a bank is omitted, fixed before the run


class _Omit(nn.Module):
    """Calls the native model with one peer omitted (the same hook as VincentNativeLM.forward omit_peer)."""

    def __init__(self, model, peer: Optional[str]):
        super().__init__()
        self.model, self.peer = model, peer

    def forward(self, x):
        return self.model(x, omit_peer=self.peer)


@torch.no_grad()
def param_fingerprint(model, stride: int = 4093) -> Dict[str, List[float]]:
    return {n: [float(p.numel()), float(p.detach().reshape(-1)[::stride].double().sum())] for n, p in model.named_parameters()}


@torch.no_grad()
def measure(model, peer: Optional[str], enc, ev, lc_enc, lc_tasks, rotations: Sequence[int], bs: int) -> Dict[str, float]:
    view = _Omit(model, peer)
    t = NJ.trace_eval(view, enc, ev, rotations, bs=bs)
    out = {"ce": t["response_ce"], "acc": t["response_token_acc"], "exact": t["trace_exact"], "letter": t["letter_acc_given_gold_trace"], "examples": t["examples"]}
    if lc_tasks:
        r = RP.retention_full(view, lc_enc, lc_tasks, bs=16)
        out.update(ret_ce=round(r["response_ce"], 4), ret_acc=round(r["response_token_acc"], 4), ret_exact=round(r["response_exact"], 4))
    return out


def run_bank_job(model, tok, cfg: Dict, *, deadline: Optional[float], clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = lambda s: None,
                 retention=None, guard: Optional[Callable[[], None]] = None) -> Dict:
    """cfg: seed, eval_tasks, rotations (list), eval_bs, max_len. Returns a JSON friendly receipt. Never trains, never writes."""
    from experiments.native_diagnostic_v2 import tasks as V2
    from . import control as C
    start = clock()
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=cfg.get("max_len", 256))
    exclude = traces.sources(V2.generate_tasks(64))
    ev = traces.generate(cfg.get("eval_tasks", 16), cfg["seed"] + 12, exclude_sources=exclude)
    if traces.sources(ev) & exclude:
        raise ValueError("evaluation and v2 programs overlap")
    lc_enc, lc_tasks = (retention[0], retention[1]) if retention is not None else (None, None)
    rotations = tuple(cfg.get("rotations", (0, 1)))
    bs = int(cfg.get("eval_bs", 8))
    peers = list(model.peer_ids)
    model.eval()
    fp_params, fp_frozen = param_fingerprint(model), NJ.frozen_fingerprint(model)
    receipt: Dict = {"seed": cfg["seed"], "eval_tasks": len(ev), "rotations": list(rotations), "n_banks": len(peers), "banks": [], "status": "RUNNING"}
    try:
        for name, peer in [("base", None), ("base_repeat", None)] + [("bank", p) for p in peers]:
            if guard is not None:
                guard()
            if deadline is not None and clock() > deadline:
                raise NJ.Truncated(f"stopped before {name} after {len(receipt['banks'])} banks")
            t0 = clock()
            m = measure(model, peer, enc, ev, lc_enc, lc_tasks, rotations, bs)
            m["seconds"] = round(clock() - t0, 1)
            if name == "bank":
                m["index"] = len(receipt["banks"])
                m["repo"] = peer
                receipt["banks"].append(m)
            else:
                receipt[name] = m
            log(f"{name} {len(receipt['banks'])}/{len(peers)} ce {m['ce']:.4f} {clock() - start:.0f}s")
        receipt["status"] = "COMPLETE"
    except NJ.Truncated as exc:
        receipt["status"] = "TRUNCATED"
        receipt["truncated"] = str(exc)
    finally:
        receipt["parameters_unchanged"] = param_fingerprint(model) == fp_params
        receipt["frozen_unchanged"] = NJ.frozen_fingerprint(model) == fp_frozen
        receipt["seconds"] = round(clock() - start, 1)
    return receipt


DELTAS = (("d_ce", "ce"), ("d_acc", "acc"), ("d_exact", "exact"), ("d_letter", "letter"), ("d_ret_ce", "ret_ce"), ("d_ret_acc", "ret_acc"))
BASE_KEYS = ("ce", "acc", "exact", "letter", "ret_ce", "ret_acc", "ret_exact")
SUMMARY_KEYS = ("n_banks", "n_complete", "repeat_d_ce", "mean_d_ce", "max_d_ce", "min_d_ce", "n_ce_small", "n_ce_medium", "n_ce_large", "share_top1_of_positive",
                "sum_positive_d_ce", "mean_d_acc", "max_d_ret_ce", "n_ret_ce_small")


def summarize_banks(receipt: Dict) -> Dict[str, Dict]:
    """Flat report: bank_base, bank_summary, bank_report and one bank_NN entry per bank. Every value is a finite number and every delta is omitted minus
    baseline: a positive d_ce or d_ret_ce means removing the bank hurt, a negative d_acc, d_exact, d_letter or d_ret_acc means removing it lowered accuracy."""
    out: Dict[str, Dict] = {}
    base = receipt.get("base")
    if not base:
        return out
    out["bank_base"] = {k: RP._num(base[k]) for k in BASE_KEYS if k in base}
    banks = receipt.get("banks", [])
    ds = []
    for b in banks:
        row = {}
        for dst, src in DELTAS:
            if src in b and src in base:
                row[dst] = RP._num(b[src] - base[src])
        out["bank_%02d" % b["index"]] = row
        ds.append(row)
    ce = [r["d_ce"] for r in ds if "d_ce" in r]
    pos = sorted((x for x in ce if x > 0), reverse=True)
    rep = receipt.get("base_repeat")
    summ = {"n_banks": int(receipt.get("n_banks", 0)), "n_complete": len(banks), "repeat_d_ce": RP._num(rep["ce"] - base["ce"]) if rep else 0.0}
    if ce:
        summ.update(mean_d_ce=RP._num(sum(ce) / len(ce)), max_d_ce=RP._num(max(ce)), min_d_ce=RP._num(min(ce)),
                    n_ce_small=sum(x > THRESHOLDS["small"] for x in ce), n_ce_medium=sum(x > THRESHOLDS["medium"] for x in ce),
                    n_ce_large=sum(x > THRESHOLDS["large"] for x in ce), sum_positive_d_ce=RP._num(sum(pos)),
                    share_top1_of_positive=RP._num(pos[0] / sum(pos)) if pos else 0.0)
    accs = [r["d_acc"] for r in ds if "d_acc" in r]
    if accs:
        summ["mean_d_acc"] = RP._num(sum(accs) / len(accs))
    rets = [r["d_ret_ce"] for r in ds if "d_ret_ce" in r]
    if rets:
        summ.update(max_d_ret_ce=RP._num(max(rets)), n_ret_ce_small=sum(x > THRESHOLDS["small"] for x in rets))
    out["bank_summary"] = summ
    out["bank_report"] = {"version": 1, "complete": int(receipt.get("status") == "COMPLETE" and len(banks) == receipt.get("n_banks") and not missing(out))}
    return out


def missing(report: Dict) -> List[str]:
    gone = []
    for k in BASE_KEYS:
        if not isinstance(report.get("bank_base"), dict) or k not in report["bank_base"]:
            gone.append("bank_base." + k)
    for k in SUMMARY_KEYS:
        if not isinstance(report.get("bank_summary"), dict) or k not in report["bank_summary"]:
            gone.append("bank_summary." + k)
    return gone
