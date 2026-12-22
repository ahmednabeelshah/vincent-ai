"""Gap study round B (pre-registered, free CPU, stand-in testbed): milder format weighting, copy, derive and answer token weighting,
a lighter retention rehearsal dose, long horizon runs, and bank contribution controls. New module only: gap.py, control.py, lowmem.py,
native_job.py are imported, never modified, so the gapA results stay reproducible.

Arms (every weighting arm has a matched null that places the SAME multiset of weights on random response positions of the same example):
  W5 / W5shuf  template weight 0.5 (gapA used 0.2 and failed the format guard)
  C  / Cshuf   number_copy tokens weight 3
  D  / Dshuf   number_derived tokens weight 3
  A  / Ashuf   answer letter token weight 5
  R1 / R1null, R4 / R4null  continual learning retention (protocol continual160): rehearse the earlier family set with 1 or 4 extra examples per step;
               the null rehearses examples whose response (trace and letter) is taken from a DIFFERENT example (format kept, knowledge destroyed)
  K  / Kshuf   lookup curriculum, unchanged (long horizon only here)
Bank contribution (what do the frozen peer banks compute?), identical trainable parameters in every arm:
  nobank   peer outputs removed (mixture is zero, routers unused)
  bankre   different random frozen banks (same shapes, other seed): does the specific weight content matter or any random bank?
  bankperm each peer output is replaced by the peer output of the neighbouring example in the batch (same statistics, no information
           about the own tokens; a single example batch gets zero): parameter count and activation scale preserved, computation destroyed
Control and the other gapA arms are reused from gap.py.
"""
from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from . import control as C
from . import gap as G
from . import mechanisms as M
from . import traces

WEIGHT_ARMS = {"W5": {0: 0.5}, "C": {1: 3.0}, "D": {2: 3.0}, "A": {3: 5.0}}
NULL_WEIGHT = {"W5shuf": "W5", "Cshuf": "C", "Dshuf": "D", "Ashuf": "A"}
REHEARSAL_ARMS = {"R1": (1, False), "R1null": (1, True), "R4": (4, False), "R4null": (4, True)}
BANK_ARMS = {"nobank": "none", "bankre": "normal", "bankperm": "perm"}
NEW_ARMS = tuple(list(WEIGHT_ARMS) + list(NULL_WEIGHT) + list(REHEARSAL_ARMS) + list(BANK_ARMS))
ARMS = tuple(["control", "K", "Kshuf"] + list(NEW_ARMS))
# target metric per arm, matched null per arm, minimum paired gain (decision rule in gapb_aggregate.py)
TARGET = {"W5": "content_acc", "C": "copy_number_acc", "D": "derived_number_acc", "A": "letter_acc_given_gold", "K": "letter_acc_given_gold",
          "R1": "A_content_acc", "R4": "A_content_acc"}
NULL_OF = {"W5": "W5shuf", "C": "Cshuf", "D": "Dshuf", "A": "Ashuf", "K": "Kshuf", "R1": "R1null", "R4": "R4null"}
PROTOCOL_ARMS = {"native160": ("control", "W5", "W5shuf", "C", "Cshuf", "D", "Dshuf", "A", "Ashuf", "nobank", "bankre", "bankperm"),
                 "long": ("control", "W5", "W5shuf", "K", "Kshuf", "nobank", "bankperm"),
                 "continual160": ("control", "R1", "R1null", "R4", "R4null")}
PROTOCOLS = list(G.PROTOCOLS) + ["continual160"]


# ---------------------------------------------------------------------------------------------- bank modes
def _bank_layer_forward(layer, x: torch.Tensor, bank_mode: str):
    """HeterogeneousPeerMoELayer.forward (as ControlLM uses it) with a bank mode: normal | none | perm. normal is bitwise ControlLM."""
    a = layer.attn(layer.attn_norm(x))
    x = x + a
    h = layer.moe_norm(x)
    logits = layer.router(h)
    if layer.num_peers == 1:
        probs = torch.sigmoid(logits)
        gates = probs
        aux = probs.new_zeros(())
    else:
        probs = F.softmax(logits, dim=-1)
        if layer.top_k < layer.num_peers:
            topk_vals, topk_idx = torch.topk(probs, layer.top_k, dim=-1)
            mask = torch.zeros_like(probs)
            mask.scatter_(-1, topk_idx, topk_vals)
            gates = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        else:
            gates = probs
        mean_prob = probs.mean(dim=(0, 1))
        top1 = F.one_hot(probs.argmax(dim=-1), num_classes=layer.num_peers).float().mean(dim=(0, 1))
        aux = layer.num_peers * torch.sum(mean_prob * top1)
    mixed = torch.zeros_like(h)
    if bank_mode != "none":
        for idx, peer in enumerate(layer.peers):
            out = peer(h)
            if bank_mode == "perm":
                out = torch.roll(out, shifts=1, dims=0) if out.shape[0] > 1 else torch.zeros_like(out)
            mixed = mixed + gates[..., idx:idx + 1] * out
    return x + mixed, aux


class BankLM(M.ControlLM):
    """ControlLM with a switchable peer bank treatment. bank_mode may be changed between evaluations (post hoc ablation of a trained model)."""

    def __init__(self, base, bank_mode: str = "normal"):
        super().__init__(base, ())
        if bank_mode not in ("normal", "none", "perm"):
            raise ValueError(bank_mode)
        self.bank_mode = bank_mode

    def forward(self, input_ids: torch.Tensor, *, labels: Optional[torch.Tensor] = None, aux_loss_coef: float = 0.01,
                token_weights: Optional[torch.Tensor] = None, omit_peer: Optional[str] = None):
        if omit_peer is not None:
            raise ValueError("omit_peer is not supported by BankLM; use bank_mode")
        b = self.base
        if input_ids.shape[1] > self.max_seq_len:
            raise ValueError("sequence longer than max_seq_len")
        h = b.embed(input_ids)
        aux = h.new_zeros(())
        for layer in b.layers:
            h, a = _bank_layer_forward(layer, h, self.bank_mode)
            aux = aux + a
        h = b.final_norm(h)
        logits = b.lm_head(h)
        out = {"logits": logits, "hidden": h, "aux_loss": aux / max(len(b.layers), 1)}
        if labels is not None:
            tgt = labels[:, 1:].reshape(-1)
            lg = logits[:, :-1].reshape(-1, self.vocab_size)
            if token_weights is None:
                ce = F.cross_entropy(lg, tgt, ignore_index=-100)
            else:
                per = F.cross_entropy(lg, tgt, ignore_index=-100, reduction="none")
                w = token_weights[:, 1:].reshape(-1) * (tgt != -100)
                ce = (per * w).sum() / w.sum().clamp_min(1e-8)
            out["ce_loss"] = ce
            out["loss"] = ce + aux_loss_coef * out["aux_loss"]
        return out


def refill_banks(base, seed: int) -> None:
    """Replace every frozen peer by a different random bank of the same shapes (bridges and scales re-drawn the same way as the testbed)."""
    from experiments.v9b_r3.cpu_inference_bench import _fill_branch
    gen = torch.Generator().manual_seed(seed + 90001)
    with torch.no_grad():
        for _, peer in base.iter_peers():
            _fill_branch(peer, gen)


# ---------------------------------------------------------------------------------------------- weighting trainer
class WeightTrainer(G.GapTrainer):
    """Per class token weights (and the null that shuffles the same weights over the response positions of each example)."""

    def __init__(self, model, enc, cm, arm: str, **kw):
        super().__init__(model, enc, cm, "control", **kw)
        self.arm = arm
        base = NULL_WEIGHT.get(arm, arm)
        self.wmap = WEIGHT_ARMS[base]
        self.null = arm in NULL_WEIGHT

    def _weights(self, rows, x) -> torch.Tensor:
        w = torch.ones(x.shape)
        for i, r in enumerate(rows):
            pos = [p for p, c in enumerate(r["cls"]) if c >= 0]
            vals = [self.wmap.get(r["cls"][p], 1.0) for p in pos]
            if self.null:
                self.aux_rng.shuffle(vals)
            for p, v in zip(pos, vals):
                w[i, p] = v
        return w

    def _loss(self, tasks, rots):
        rows, x, y = self._rows(tasks, rots, self.cm)
        out = self.model(x, labels=y, token_weights=self._weights(rows, x))
        return out["loss"]


def make_trainer(arm: str, model, enc, cm, *, lr, bs, seed, extra_pool, enc_letter):
    kw = dict(lr=lr, bs=bs, seed=seed, extra_pool=extra_pool, enc_letter=enc_letter)
    if arm in G.MODES:
        return G.GapTrainer(model, enc, cm, arm, **kw)
    if arm in WEIGHT_ARMS or arm in NULL_WEIGHT:
        return WeightTrainer(model, enc, cm, arm, **kw)
    if arm in BANK_ARMS:
        return G.GapTrainer(model, enc, cm, "control", **kw)
    raise ValueError(arm)


# ---------------------------------------------------------------------------------------------- format versus reasoning metrics
def _numbers(cls: List[int]):
    """Contiguous runs of number tokens: (class, positions)."""
    out, p = [], 0
    while p < len(cls):
        if cls[p] in (1, 2):
            q = p
            while q < len(cls) and cls[q] == cls[p]:
                q += 1
            out.append((cls[p], list(range(p, q))))
            p = q
        else:
            p += 1
    return out


@torch.no_grad()
def reasoning_metrics(model, cm: G.ClassMap, tasks: Sequence[Dict], rotations: Sequence[int] = (0, 1, 2, 3), bs: int = 16) -> Dict[str, Any]:
    """Teacher forced metrics that separate FORMAT from REASONING: whole number accuracy (a number counts only if every digit is right),
    format exact (every template token right), content exact (every number and the letter right, template ignored), full exact."""
    model.eval()
    enc = cm.enc
    jobs = [(t, r) for t in tasks for r in rotations]
    num_hit, num_cnt = {1: 0, 2: 0}, {1: 0, 2: 0}
    fmt_ok = cont_ok = both_ok = rows_n = 0
    for s in range(0, len(jobs), bs):
        rows = [cm.get(t, r) for t, r in jobs[s:s + bs]]
        rows = [r for r in rows if r is not None]
        if not rows:
            continue
        x = G._pad(rows, enc, "input_ids", enc.pad)
        pred = model(x)["logits"].argmax(-1)
        for k, r in enumerate(rows):
            ok = {p: int(pred[k, p - 1]) == r["input_ids"][p] for p in range(1, len(r["input_ids"])) if r["cls"][p] >= 0}
            tmpl = all(v for p, v in ok.items() if r["cls"][p] == 0)
            cont = all(v for p, v in ok.items() if r["cls"][p] >= 1)
            fmt_ok += int(tmpl)
            cont_ok += int(cont)
            both_ok += int(tmpl and cont)
            rows_n += 1
            for c, pos in _numbers(r["cls"]):
                num_cnt[c] += 1
                num_hit[c] += int(all(ok.get(p, False) for p in pos))
    n = max(rows_n, 1)
    return {"copy_number_acc": round(num_hit[1] / max(num_cnt[1], 1), 4), "derived_number_acc": round(num_hit[2] / max(num_cnt[2], 1), 4),
            "format_exact": round(fmt_ok / n, 4), "content_exact": round(cont_ok / n, 4), "full_exact": round(both_ok / n, 4),
            "numbers_copy": num_cnt[1], "numbers_derived": num_cnt[2], "rows": rows_n}


def _measure(model, cm, enc, enc_letter, wide, dev_small, ev_v2, *, gen: bool, steps_done: int, bs: int, n_tf: int, posthoc: bool) -> Dict[str, Any]:
    out = G._measure(model, cm, enc, enc_letter, wide, dev_small, ev_v2, gen=gen, steps_done=steps_done, bs=bs, n_tf=n_tf)
    out["reasoning"] = reasoning_metrics(model, cm, wide[:n_tf])
    out["retention_acc"] = out["retention"]["response_token_acc"]
    if posthoc and getattr(model, "bank_mode", None) == "normal":     # same trained model, banks removed or scrambled only at test time
        saved = model.bank_mode
        out["posthoc"] = {}
        for mode in ("none", "perm"):
            model.bank_mode = mode
            tf = G.tf_class_metrics(model, cm, wide[:n_tf])
            rs = reasoning_metrics(model, cm, wide[:n_tf])
            out["posthoc"][mode] = {"token_acc": tf["token_acc"], "content_acc": tf["content_acc"], "template_acc": tf["acc_by_class"]["template"],
                                    "letter_acc_given_gold": tf["letter_acc_given_gold"], "copy_number_acc": rs["copy_number_acc"],
                                    "derived_number_acc": rs["derived_number_acc"], "content_exact": rs["content_exact"], "full_exact": rs["full_exact"]}
        model.bank_mode = saved
    return out


def run(arm: str, seed: int, protocol: str, *, steps: Optional[int] = None) -> Dict[str, Any]:
    from vincent.learning_core.arch import build_testbed
    from vincent.learning_core.encoding import digit_token_ids
    from vincent.learning_core.run_arm import get_tokenizer
    if arm not in ARMS or arm not in PROTOCOL_ARMS.get(protocol, ()):
        raise ValueError(f"{arm} is not an arm of {protocol}")
    torch.set_num_threads(1)
    P = dict(G.PROTOCOLS[protocol])
    if steps is not None:
        P["steps"] = steps
        P["probes"] = [s for s in P["probes"] if s < steps] + [steps]
        P["gen_at"] = [steps] if P["gen_at"] else []
    t0 = time.time()
    tok = get_tokenizer()
    digits = digit_token_ids(tok)
    d = G.build_data(seed, P["n_train"])
    ev_v2, dev_small, train, wide, pool = d["ev_v2"], d["dev_small"], d["train"], d["wide"], d["pool"]
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=250)
    enc_letter = C.ControlEncoder(tok, "digit", "letter", max_len=250)
    cm = G.ClassMap(enc)
    base = build_testbed(tok, digits, seed=seed, max_seq_len=256).base       # identical initial weights for every arm of this seed
    if arm == "bankre":
        refill_banks(base, seed)
    model = BankLM(base, BANK_ARMS.get(arm, "normal"))
    tr = make_trainer(arm, model, enc, cm, lr=P["lr"], bs=P["bs"], seed=seed, extra_pool=pool, enc_letter=enc_letter)
    out: Dict[str, Any] = {"arm": arm, "seed": seed, "protocol": protocol, "bs": P["bs"], "steps": P["steps"], "lr": P["lr"], "n_train": len(train),
                           "retention_pool": len(pool), "bank_mode": model.bank_mode, "history": [], "trainable": M.trainable_report(model)}
    out["history"].append(_measure(model, cm, enc, enc_letter, wide, dev_small, ev_v2, gen=False, steps_done=0, bs=P["bs"], n_tf=64, posthoc=False))
    for s in range(P["steps"]):
        batch = [train[tr.rng.randrange(len(train))] for _ in range(P["bs"])]
        loss = tr.step(batch, P["steps"])
        if (s + 1) in P["probes"]:
            last = (s + 1) == P["steps"]
            h = _measure(model, cm, enc, enc_letter, wide, dev_small, ev_v2, gen=(s + 1) in P["gen_at"], steps_done=s + 1, bs=P["bs"],
                         n_tf=128 if last else 64, posthoc=last)
            h["train_loss"] = round(loss, 4)
            h["seconds"] = round(time.time() - t0, 1)
            out["history"].append(h)
    out["final"] = out["history"][-1]
    out["extra_tokens"] = tr.extra_tokens
    out["seconds"] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------------------------------------- continual learning (knowledge retention)
FAMILY_A = tuple(traces.FAMILIES[:4])      # learned first, then must be retained
FAMILY_B = tuple(traces.FAMILIES[4:])      # learned second, disjoint program families


class RehearseTrainer(G.GapTrainer):
    """Continual phase trainer: the current batch plus k rehearsal examples of the earlier family set in ONE forward (share k / (bs + k)).
    null=True keeps the rehearsal programs but gives each the response (trace and letter) of a different rehearsal example."""

    def __init__(self, model, enc, cm, rehearsal_pool, k: int, null: bool, **kw):
        super().__init__(model, enc, cm, "control", **kw)
        self.pool, self.k, self.null = list(rehearsal_pool), k, null
        self.partner_rng = random.Random(kw["seed"] * 1299709 + 11)   # partner draws never disturb the program draws

    def _extra(self):
        out = []
        for _ in range(self.k):
            t = self.pool[self.aux_rng.randrange(len(self.pool))]
            rot = self.aux_rng.randrange(4)
            if self.null:
                u = self.pool[self.partner_rng.randrange(len(self.pool))]
                t = dict(t)
                t["trace"], t["answer_index"] = u["trace"], u["answer_index"]
            out.append((t, rot))
        return out

    def _loss(self, tasks, rots):
        ex = self._extra()
        rows, x, y = self._rows(list(tasks) + [t for t, _ in ex], list(rots) + [r for _, r in ex], self.cm)
        self.extra_tokens += int((y != -100).sum()) * len(ex) // max(len(rows), 1)
        return self.model(x, labels=y)["loss"]


def _eval_sets(model, cm, sets):
    out = {}
    for name, tasks in sets.items():
        tf = G.tf_class_metrics(model, cm, tasks)
        rs = reasoning_metrics(model, cm, tasks)
        out[name] = {"token_acc": tf["token_acc"], "content_acc": tf["content_acc"], "template_acc": tf["acc_by_class"]["template"],
                     "copy_number_acc": rs["copy_number_acc"], "derived_number_acc": rs["derived_number_acc"], "letter_acc_given_gold": tf["letter_acc_given_gold"],
                     "format_exact": rs["format_exact"], "content_exact": rs["content_exact"], "full_exact": rs["full_exact"], "ce": tf["ce"], "rows": tf["rows"]}
    return out


def run_continual(arm: str, seed: int) -> Dict[str, Any]:
    from vincent.learning_core.arch import build_testbed
    from vincent.learning_core.encoding import digit_token_ids
    from vincent.learning_core.run_arm import get_tokenizer
    if arm not in PROTOCOL_ARMS["continual160"]:
        raise ValueError(arm)
    torch.set_num_threads(1)
    P = G.PROTOCOLS["native160"]
    t0 = time.time()
    tok = get_tokenizer()
    digits = digit_token_ids(tok)
    from experiments.native_diagnostic_v2 import tasks as V2
    ev, dev = V2.generate_tasks(64), V2.generate_tasks(64, seed=20261299)
    excl = traces.sources(ev) | traces.sources(dev)
    trainA = traces.generate(1600, seed + 11, exclude_sources=excl, families=FAMILY_A)
    trainB = traces.generate(1600, seed + 13, exclude_sources=excl | traces.sources(trainA), families=FAMILY_B)
    used = excl | traces.sources(trainA) | traces.sources(trainB)
    wideA = traces.generate(128, seed + 12, exclude_sources=used, families=FAMILY_A)
    wideB = traces.generate(128, seed + 14, exclude_sources=used | traces.sources(wideA), families=FAMILY_B)
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=250)
    cm = G.ClassMap(enc)
    base = build_testbed(tok, digits, seed=seed, max_seq_len=256).base
    model = BankLM(base, "normal")
    sets = {"A": wideA, "B": wideB}
    out: Dict[str, Any] = {"arm": arm, "seed": seed, "protocol": "continual160", "families_A": list(FAMILY_A), "families_B": list(FAMILY_B),
                           "train_A": len(trainA), "train_B": len(trainB)}
    out["step0"] = _eval_sets(model, cm, sets)
    tr1 = G.GapTrainer(model, enc, cm, "control", lr=P["lr"], bs=P["bs"], seed=seed)           # phase 1 is identical for every arm of a seed
    for _ in range(P["steps"]):
        tr1.step([trainA[tr1.rng.randrange(len(trainA))] for _ in range(P["bs"])], P["steps"])
    out["phase1"] = _eval_sets(model, cm, sets)
    if arm == "control":
        tr2 = G.GapTrainer(model, enc, cm, "control", lr=P["lr"], bs=P["bs"], seed=seed + 1000)
    else:
        k, null = REHEARSAL_ARMS[arm]
        tr2 = RehearseTrainer(model, enc, cm, trainA, k, null, lr=P["lr"], bs=P["bs"], seed=seed + 1000)
    for _ in range(P["steps"]):
        tr2.step([trainB[tr2.rng.randrange(len(trainB))] for _ in range(P["bs"])], P["steps"])
    out["final"] = _eval_sets(model, cm, sets)
    out["extra_tokens"] = tr2.extra_tokens
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protocol", default="native160", choices=sorted(PROTOCOLS))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = run_continual(a.arm, a.seed) if a.protocol == "continual160" else run(a.arm, a.seed, a.protocol, steps=a.steps)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
    if a.protocol == "continual160":
        print(json.dumps({"arm": a.arm, "seed": a.seed, "seconds": res["seconds"], "A_phase1": res["phase1"]["A"]["content_acc"], "A_final": res["final"]["A"]["content_acc"],
                          "B_final": res["final"]["B"]["content_acc"]}))
        return
    f = res["final"]
    print(json.dumps({"arm": a.arm, "seed": a.seed, "protocol": a.protocol, "seconds": res["seconds"], "token_acc": f["tf"]["token_acc"], "content_acc": f["tf"]["content_acc"],
                      "copy_number_acc": f["reasoning"]["copy_number_acc"], "derived_number_acc": f["reasoning"]["derived_number_acc"],
                      "letter_acc_given_gold": f["tf"]["letter_acc_given_gold"], "retention_acc": f["retention_acc"], "retention_ce": f["retention"]["response_ce"]}))


if __name__ == "__main__":
    main()
