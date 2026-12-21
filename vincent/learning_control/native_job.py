"""Model agnostic runner for the native learning control pilot (CPU only, no checkpoint writes).

run_job trains the accepted repair (the choice_aux objective on the trace response format with digit atomic encoding) and the matched
control from the SAME starting weights, the same task pool, the same batch order and rotations, the same optimizer and the same number
of steps, then measures the trace execution fidelity and retention before and after. The parent weights are only touched in memory:
trainable fp32 state is snapshotted, restored between arms and restored at the end; frozen tensors are fingerprinted before and after.

Evaluation uses exact teacher forced equivalence: a greedy decode reproduces the gold response if and only if the teacher forced argmax
equals the gold token at every response position. trace_exact is therefore the exact rate of fully correct greedy generations, one
forward pass per example instead of one per generated token. It is a LOWER bound of the v2 generation accuracy (a wrong trace can still
end in the right letter by chance); it is not the pre-registered v2 accuracy and must never be reported as such."""
from __future__ import annotations

import resource
import time
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from . import control as C
from . import lowmem as LM
from . import mechanisms as M
from . import traces

ARMS = {"control": {"choice_aux": 0.0}, "choice_aux": {"choice_aux": 0.5}}      # the accepted mechanism and its matched control


class Truncated(RuntimeError):
    """The wall clock deadline hit before the planned steps finished: the comparison is void, not partial."""


def make_trainable(model) -> List[torch.nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def snapshot(model) -> Dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def restore(model, snap: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(snap[n])


@torch.no_grad()
def frozen_fingerprint(model, stride: int = 4093) -> Dict[str, List[float]]:
    """Strided checksum of every non-parameter tensor (the int8 banks and buffers); equal before and after proves they were untouched."""
    out = {}
    for n, b in model.named_buffers():
        v = b.reshape(-1)
        out[n] = [float(v.numel()), float(v[::stride].double().sum())]
    return out


@torch.no_grad()
def trace_eval(model, enc: C.ControlEncoder, tasks: Sequence[Dict], rotations: Sequence[int] = (0, 1, 2, 3), bs: int = 8) -> Dict:
    """Teacher forced fidelity on the response of every (task, rotation): token accuracy, CE, exact greedy reproduction and letter readout."""
    model.eval()
    jobs = [(i, r) for i in range(len(tasks)) for r in rotations]
    ce_sum, n_tok, hit = 0.0, 0, 0
    exact: Dict[int, List[float]] = {}
    letter_ok: Dict[int, List[float]] = {}
    letter_ce, letter_n = 0.0, 0
    for s in range(0, len(jobs), bs):
        chunk = jobs[s:s + bs]
        rows = [(j, enc.example(tasks[j[0]], j[1])) for j in chunk]
        rows = [(j, r) for j, r in rows if r is not None]
        if not rows:
            continue
        n = max(len(r["input_ids"]) for _, r in rows)
        x = torch.full((len(rows), n), enc.pad, dtype=torch.long)
        for k, (_, r) in enumerate(rows):
            x[k, :len(r["input_ids"])] = torch.tensor(r["input_ids"])
        logits = model(x)["logits"]
        for k, ((ti, _), r) in enumerate(rows):
            pos = [p for p in range(len(r["labels"]) - 1) if r["labels"][p + 1] != -100]
            lg, tg = logits[k, pos], torch.tensor([r["labels"][p + 1] for p in pos])
            ok = lg.argmax(-1) == tg
            ce_sum += float(F.cross_entropy(lg, tg, reduction="sum"))
            n_tok += len(pos)
            hit += int(ok.sum())
            exact.setdefault(ti, []).append(float(bool(ok.all())))
            lp = r["letter_pos"]
            if lp is not None:
                at = lp - 1                                       # position whose logits predict the answer letter
                sc = logits[k, at][list(enc.letter_ids)]
                letter_ok.setdefault(ti, []).append(float(int(sc.argmax()) == enc.letter_ids.index(r["input_ids"][lp])))
                letter_ce += float(F.cross_entropy(sc[None], torch.tensor([enc.letter_ids.index(r["input_ids"][lp])])))
                letter_n += 1
    mean = lambda d: [sum(v) / len(v) for _, v in sorted(d.items())]
    per_task_exact = mean(exact)
    return {"response_ce": round(ce_sum / max(n_tok, 1), 4), "response_token_acc": round(hit / max(n_tok, 1), 4),
            "trace_exact": round(sum(per_task_exact) / max(len(per_task_exact), 1), 4), "per_task_exact": per_task_exact,
            "letter_acc_given_gold_trace": round(sum(sum(v) / len(v) for v in letter_ok.values()) / max(len(letter_ok), 1), 4),
            "letter_ce_given_gold_trace": round(letter_ce / max(letter_n, 1), 4), "examples": len(jobs)}


def evaluate(model, enc, lc_enc, eval_tasks, retention_tasks, *, rotations=(0, 1, 2, 3), tf: Optional[Callable] = None) -> Dict:
    out = {"trace": trace_eval(model, enc, eval_tasks, rotations)}
    if retention_tasks:
        out["retention"] = tf(model, lc_enc, retention_tasks)
    return out


def run_job(model, tok, cfg: Dict, *, deadline: Optional[float], clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = lambda s: None,
            retention=None, guard: Optional[Callable[[], None]] = None) -> Dict:
    """cfg: seed, steps, bs, lr, n_train, eval_tasks, arms (subset of ARMS). Returns a JSON friendly receipt dict.
    The evaluation tasks are fresh verified Python-trace programs (gold traces exist), disjoint from training and from the v2 evaluation programs."""
    from experiments.native_diagnostic_v2 import tasks as V2
    start = clock()
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=cfg.get("max_len", 256))
    v2 = V2.generate_tasks(64)
    exclude = traces.sources(v2)
    train = traces.generate(cfg["n_train"], cfg["seed"] + 11, exclude_sources=exclude)
    ev = traces.generate(cfg.get("eval_tasks", 64), cfg["seed"] + 12, exclude_sources=exclude | traces.sources(train))
    if (traces.sources(train) & traces.sources(ev)) or (traces.sources(train) & exclude) or (traces.sources(ev) & exclude):
        raise ValueError("training, evaluation and v2 programs overlap")
    lc_enc, lc_tasks, tf = None, None, None
    if retention is not None:
        lc_enc, lc_tasks, tf = retention
    params = make_trainable(model)
    model = M.ControlLM(model, ())          # exact no-op wrapper (proven bitwise on the real class): it only adds the keyword the trainer uses
    fp0 = frozen_fingerprint(model)
    snap = snapshot(model)
    receipt: Dict = {"seed": cfg["seed"], "steps": cfg["steps"], "bs": cfg["bs"], "lr": cfg["lr"], "n_train": len(train), "eval_tasks": len(ev),
                     "trainable_params": int(sum(p.numel() for p in params)), "arms": {}, "status": "RUNNING"}
    receipt["step0"] = evaluate(model, enc, lc_enc, ev, lc_tasks, tf=tf)
    log("step0 evaluated")
    try:
        for name in cfg.get("arms", list(ARMS)):
            restore(model, snap)
            if cfg.get("micro_bs"):                  # low memory exact step (same objective, optimizer and effective batch); see lowmem.py
                tr = LM.LowMemTrainer(model, enc, lr=cfg["lr"], bs=cfg["bs"], choice_aux=ARMS[name]["choice_aux"], seed=cfg["seed"],
                                      micro_bs=int(cfg["micro_bs"]), aux_mode=cfg.get("aux_mode", "exact"), branch_mode=cfg.get("branch_mode", "recompute"))
            else:
                tr = C.ControlTrainer(model, enc, lr=cfg["lr"], bs=cfg["bs"], choice_aux=ARMS[name]["choice_aux"], seed=cfg["seed"])
            t0, losses, step_s = clock(), [], []
            for s in range(cfg["steps"]):
                if guard is not None:
                    guard()                                            # resource envelope (memory); raises to stop the job
                if deadline is not None and clock() > deadline:
                    raise Truncated(f"{name} stopped at step {s} of {cfg['steps']}")
                batch = [train[tr.rng.randrange(len(train))] for _ in range(cfg["bs"])]
                ts = clock()
                losses.append(tr.step(batch, cfg["steps"]))
                step_s.append(round(clock() - ts, 2))
                if (s + 1) % cfg.get("log_every", 10) == 0:
                    log(f"{name} step {s + 1}/{cfg['steps']} loss {losses[-1]:.4f} {clock() - t0:.0f}s")
            if not all(l == l and abs(l) < 1e6 for l in losses):
                raise ValueError("non-finite training loss")
            receipt["arms"][name] = {"train_seconds": round(clock() - t0, 1), "step_seconds_first5": step_s[:5], "step_seconds_median": sorted(step_s)[len(step_s) // 2] if step_s else None,
                                     "peak_rss_gib_so_far": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2), "loss_first": round(losses[0], 4) if losses else None, "loss_last": round(losses[-1], 4) if losses else None,
                                     "final": evaluate(model, enc, lc_enc, ev, lc_tasks, tf=tf)}
        receipt["status"] = "COMPLETE"
    except Truncated as exc:
        receipt["status"] = "TRUNCATED"
        receipt["truncated"] = str(exc)
    finally:
        LM.disable(model)
        restore(model, snap)
        receipt["frozen_unchanged"] = frozen_fingerprint(model) == fp0
        receipt["trainable_restored"] = all(torch.equal(p, snap[n]) for n, p in model.named_parameters())
    receipt["seconds"] = round(clock() - start, 1)
    return receipt


def paired_summary(receipt: Dict) -> Dict:
    """Matched differences (accepted repair minus control) on the exact trace metrics; descriptive for a pilot, never a decision."""
    if receipt.get("status") != "COMPLETE":
        return {"status": receipt.get("status")}
    a, c = receipt["arms"]["choice_aux"]["final"], receipt["arms"]["control"]["final"]
    out = {"status": "COMPLETE", "trace_exact_gain": round(a["trace"]["trace_exact"] - c["trace"]["trace_exact"], 4),
           "token_acc_gain": round(a["trace"]["response_token_acc"] - c["trace"]["response_token_acc"], 4),
           "response_ce_delta": round(a["trace"]["response_ce"] - c["trace"]["response_ce"], 4),
           "trace_exact_vs_step0": round(a["trace"]["trace_exact"] - receipt["step0"]["trace"]["trace_exact"], 4)}
    if "retention" in a:
        out["retention_ce_delta_vs_control"] = round(a["retention"]["response_ce"] - c["retention"]["response_ce"], 4)
        out["retention_ce_delta_vs_step0"] = round(a["retention"]["response_ce"] - receipt["step0"]["retention"]["response_ce"], 4)
    return out
