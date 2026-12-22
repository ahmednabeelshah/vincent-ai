"""Teacher forced versus free running generation gap study (CPU only, no checkpoint access).

Question: the v3.1 native pilot reached teacher forced response token accuracy 0.76 (control) yet exact generation 0 and answer letter accuracy at
chance given the gold trace. This module measures WHERE a model is right or wrong, by token class, and implements corrective mechanisms with matched
null controls. It adds new code only: control.py, lowmem.py and native_job.py (pinned by the v3.1 notebook) are imported, never modified.

Token classes of a response (digit atomic encoding, every digit is its own token):
  template        fixed trace text such as "len=", "sum=", ";", "ans=", "|", spaces and the end token
  number_copy     a number whose digits equal a number that occurs in the program source (copying from the prompt)
  number_derived  a number that does not occur in the source (the model has to compute it)
  letter          the final option letter (a lookup of the value among the options)

Exactness identity (also stated in native_job.py): greedy decoding reproduces the gold response if and only if the teacher forced argmax equals
the gold token at every response position, so exact generation can never exceed the product of per position correctness.
"""
from __future__ import annotations

import math
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from experiments.native_diagnostic_v2.tasks import LETTERS, rotated, render_prompt

from . import control as C
from . import traces

CLASSES = ("template", "number_copy", "number_derived", "letter")
MODES = ("control", "W", "Wshuf", "S", "Snoise", "K", "Kshuf", "R", "Rshuf")
TARGET = {"W": "content_acc", "Wshuf": "content_acc", "S": "content_acc", "Snoise": "content_acc",
          "K": "letter_acc_given_gold", "Kshuf": "letter_acc_given_gold", "R": "retention_ce", "Rshuf": "retention_ce"}
NULL_OF = {"W": "Wshuf", "S": "Snoise", "K": "Kshuf", "R": "Rshuf"}


# ---------------------------------------------------------------------------------------------- token classes
class ClassMap:
    """Caches, per (task, rotation), the encoded example and the class index of every position (-1 for prompt and padding)."""

    def __init__(self, enc: C.ControlEncoder):
        self.enc = enc
        self._cache: Dict[Tuple, Optional[Dict[str, Any]]] = {}
        self._ids = {}

    def _tok_str(self, i: int) -> str:
        if i not in self._ids:
            self._ids[i] = self.enc.tok.decode([i], skip_special_tokens=False)
        return self._ids[i]

    def get(self, task: Dict, rot: int) -> Optional[Dict[str, Any]]:
        # ids are NOT unique across task sets (every traces.generate call numbers from 0), so the key is the program text, options, label and trace;
        # the label is part of it because the shuffled-label null controls reuse the same program with another label
        key = (task["source"], tuple(task["options"]), task["answer_index"], task.get("trace"), rot)
        if key in self._cache:
            return self._cache[key]
        e = self.enc.example(task, rot)
        if e is None:
            self._cache[key] = None
            return None
        ids, lab, p0 = e["input_ids"], e["labels"], e["prompt_len"]
        cls = [-1] * len(ids)
        src_numbers = set(re.findall(r"\d+", task["source"]))
        j = p0
        while j < len(ids):
            if lab[j] == -100:
                j += 1
                continue
            if j == e["letter_pos"]:
                cls[j] = 3
                j += 1
                continue
            s = self._tok_str(ids[j]).strip()
            if len(s) == 1 and s.isdigit():
                k = j
                while k < len(ids) and lab[k] != -100 and k != e["letter_pos"] and len(self._tok_str(ids[k]).strip()) == 1 and self._tok_str(ids[k]).strip().isdigit():
                    k += 1
                num = "".join(self._tok_str(ids[m]).strip() for m in range(j, k))
                c = 1 if num in src_numbers else 2
                for m in range(j, k):
                    cls[m] = c
                j = k
            else:
                cls[j] = 0
                j += 1
        out = dict(e)
        out["cls"] = cls
        self._cache[key] = out
        return out


def class_shares(cm: ClassMap, tasks: Sequence[Dict], rotations: Sequence[int] = (0, 1, 2, 3)) -> Dict[str, Any]:
    counts = [0, 0, 0, 0]
    rows, tasks_scored = 0, set()
    per_example: List[List[int]] = []
    for t in tasks:
        for r in rotations:
            e = cm.get(t, r)
            if e is None:
                continue
            rows += 1
            tasks_scored.add(t["id"])
            c = [0, 0, 0, 0]
            for k in e["cls"]:
                if k >= 0:
                    c[k] += 1
            per_example.append(c)
            counts = [a + b for a, b in zip(counts, c)]
    n = sum(counts)
    return {"rows": rows, "tasks_scored": len(tasks_scored), "response_tokens": n, "mean_response_tokens": round(n / max(rows, 1), 3),
            "share": {k: round(v / max(n, 1), 4) for k, v in zip(CLASSES, counts)}, "per_example_counts": per_example}


# ---------------------------------------------------------------------------------------------- compounding model
def format_only_accuracy(shares: Dict[str, float]) -> float:
    """Token accuracy of a predictor that has learned every template token and no content token (the format baseline)."""
    return shares["template"]


def content_accuracy_lower_bound(token_acc: float, shares: Dict[str, float]) -> float:
    """Smallest content (non template) token accuracy consistent with the measured token accuracy: attained when every template token is right."""
    content = 1.0 - shares["template"]
    return max(0.0, (token_acc - shares["template"]) / content) if content > 0 else 0.0


def predicted_exact(per_example_counts: Sequence[Sequence[int]], acc_by_class: Sequence[float]) -> float:
    """Mean over examples of prod_c acc_c ** n_c (independent positions): the exact rate implied by per class accuracies."""
    vals = []
    for c in per_example_counts:
        lg = 0.0
        for a, n in zip(acc_by_class, c):
            if n:
                lg += n * math.log(max(a, 1e-12))
        vals.append(math.exp(lg))
    return sum(vals) / max(len(vals), 1)


def required_content_accuracy(per_example_counts: Sequence[Sequence[int]], target_exact: float, template_acc: float = 0.99) -> Optional[float]:
    """Smallest content accuracy (copy, derived and letter tokens alike) for which predicted_exact reaches target_exact, by bisection."""
    lo, hi = 0.0, 1.0
    f = lambda a: predicted_exact(per_example_counts, (template_acc, a, a, a))
    if f(hi) < target_exact:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target_exact else (lo, mid)
    return round(hi, 4)


# ---------------------------------------------------------------------------------------------- measurements
def _pad(rows: List[Dict], enc: C.ControlEncoder, key: str, fill: int):
    n = max(len(r["input_ids"]) for r in rows)
    out = torch.full((len(rows), n), fill, dtype=torch.long)
    for i, r in enumerate(rows):
        v = r[key]
        out[i, :len(v)] = torch.tensor(v)
    return out


@torch.no_grad()
def tf_class_metrics(model, cm: ClassMap, tasks: Sequence[Dict], rotations: Sequence[int] = (0, 1, 2, 3), bs: int = 16) -> Dict[str, Any]:
    """Teacher forced accuracy and CE per token class, exact reproduction, first error class, letter readout given the gold trace."""
    model.eval()
    enc = cm.enc
    jobs = [(t, r) for t in tasks for r in rotations]
    hit, cnt, ce = [0] * 4, [0] * 4, [0.0] * 4
    exact, first_err = [], [0] * 5               # 4 classes + "none"
    letter_ok, letter_nll, letter_n = 0, 0.0, 0
    for s in range(0, len(jobs), bs):
        rows = [cm.get(t, r) for t, r in jobs[s:s + bs]]
        rows = [r for r in rows if r is not None]
        if not rows:
            continue
        x = _pad(rows, enc, "input_ids", enc.pad)
        logits = model(x)["logits"]
        for k, r in enumerate(rows):
            L = len(r["input_ids"])
            first = None
            for p in range(1, L):
                c = r["cls"][p]
                if c < 0:
                    continue
                tgt = r["input_ids"][p]
                lg = logits[k, p - 1]
                ok = int(lg.argmax()) == tgt
                cnt[c] += 1
                hit[c] += int(ok)
                ce[c] += float(F.cross_entropy(lg[None], torch.tensor([tgt])))
                if not ok and first is None:
                    first = c
            exact.append(1.0 if first is None else 0.0)
            first_err[4 if first is None else first] += 1
            lp = r["letter_pos"]
            if lp is not None:
                sc = logits[k, lp - 1][list(enc.letter_ids)]
                tgt_i = enc.letter_ids.index(r["input_ids"][lp])
                letter_ok += int(int(sc.argmax()) == tgt_i)
                letter_nll += float(F.cross_entropy(sc[None], torch.tensor([tgt_i])))
                letter_n += 1
    tot, tot_hit = sum(cnt), sum(hit)
    content_n = cnt[1] + cnt[2] + cnt[3]
    rows_n = len(exact)
    return {"rows": rows_n, "token_acc": round(tot_hit / max(tot, 1), 4), "ce": round(sum(ce) / max(tot, 1), 4),
            "acc_by_class": {c: round(hit[i] / max(cnt[i], 1), 4) for i, c in enumerate(CLASSES)},
            "ce_by_class": {c: round(ce[i] / max(cnt[i], 1), 4) for i, c in enumerate(CLASSES)},
            "content_acc": round((hit[1] + hit[2] + hit[3]) / max(content_n, 1), 4),
            "number_acc": round((hit[1] + hit[2]) / max(cnt[1] + cnt[2], 1), 4),
            "exact_tf": round(sum(exact) / max(rows_n, 1), 4),
            "first_error_share": {c: round(first_err[i] / max(rows_n, 1), 4) for i, c in enumerate(CLASSES + ("none",))},
            "letter_acc_given_gold": round(letter_ok / max(letter_n, 1), 4), "letter_nll_given_gold": round(letter_nll / max(letter_n, 1), 4),
            "letter_rows": letter_n}


@torch.no_grad()
def free_run(model, cm: ClassMap, tasks: Sequence[Dict], max_new: int = 110, batch: int = 128, rotations: Sequence[int] = (0, 1, 2, 3)) -> Dict[str, Any]:
    """Greedy autoregressive generation from the prompt only; compares with the gold response token by token (own prefix, no teacher forcing)."""
    model.eval()
    enc = cm.enc
    jobs = []
    for t in tasks:
        for r in rotations:
            e = cm.get(t, r)
            if e is not None:
                jobs.append(e)
    order = sorted(range(len(jobs)), key=lambda i: jobs[i]["prompt_len"])
    exact, first_div = 0, {c: 0 for c in CLASSES + ("early_stop", "overrun", "none")}
    pos_ok, pos_n = [0] * 4, [0] * 4
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and j - i < batch and jobs[order[j]]["prompt_len"] == jobs[order[i]]["prompt_len"]:
            j += 1
        idx = order[i:j]
        p0 = jobs[idx[0]]["prompt_len"]
        cur = torch.tensor([jobs[k]["input_ids"][:p0] for k in idx])
        gen = [[] for _ in idx]
        done = [False] * len(idx)
        for _ in range(max_new):
            if cur.shape[1] >= model.max_seq_len:
                break
            nxt = model(cur)["logits"][:, -1].argmax(-1)
            for r_, tid in enumerate(nxt.tolist()):
                if not done[r_]:
                    gen[r_].append(tid)
                    done[r_] = tid in enc.stop
            cur = torch.cat([cur, nxt[:, None]], 1)
            if all(done):
                break
        for r_, k in enumerate(idx):
            e = jobs[k]
            gold, gcls = [], []
            for p in range(e["prompt_len"], len(e["input_ids"])):
                if e["cls"][p] < 0:
                    continue
                gold.append(e["input_ids"][p])
                gcls.append(e["cls"][p])
                if e["input_ids"][p] in enc.stop:
                    break
            g = gen[r_]
            div = None
            for q in range(min(len(g), len(gold))):
                pos_n[gcls[q]] += 1
                if g[q] == gold[q]:
                    pos_ok[gcls[q]] += 1
                elif div is None:
                    div = gcls[q]
            if div is not None:
                first_div[CLASSES[div]] += 1
            elif len(g) < len(gold):
                first_div["early_stop"] += 1
            elif len(g) > len(gold):
                first_div["overrun"] += 1
            else:
                first_div["none"] += 1
                exact += 1
        i = j
    n = len(jobs)
    return {"rows": n, "exact_free": round(exact / max(n, 1), 4), "first_divergence_share": {k: round(v / max(n, 1), 4) for k, v in first_div.items()}}


# ---------------------------------------------------------------------------------------------- corrective mechanisms
def lookup_task(task: Dict, rng: Optional[random.Random] = None) -> Dict:
    """Short program print(V) with the real options: only the value copy and the value to letter lookup remain. rng given: wrong random label (null control)."""
    idx = task["answer_index"] if rng is None else rng.randrange(4)
    return {"id": "lk-" + task["id"], "family": task["family"], "source": f"print({task['value']})", "options": task["options"], "answer_index": idx,
            "trace": f"ans={task['value']}", "value": task["value"]}


def shuffled_label_task(task: Dict, rng: random.Random) -> Dict:
    t = dict(task)
    t["answer_index"] = rng.randrange(4)
    return t


class GapTrainer(C.ControlTrainer):
    """ControlTrainer with one corrective mechanism (or its matched null) selected by mode. Same init, data order, optimizer and schedule per seed."""

    def __init__(self, model, enc, cm: ClassMap, mode: str, *, lr, bs, seed, extra_pool: Optional[Sequence[Dict]] = None, enc_letter: Optional[C.ControlEncoder] = None,
                 w_template: float = 0.2, q: float = 0.25, extra: Optional[int] = None):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__(model, enc, lr=lr, bs=bs, seed=seed)
        self.cm, self.mode, self.w_template, self.q = cm, mode, w_template, q
        self.extra = extra if extra is not None else bs
        self.aux_rng = random.Random(seed * 6151 + 9)              # draws that only the aux mechanisms use; never touches the batch order stream
        self.torch_gen = torch.Generator().manual_seed(seed * 15485863 + 7)
        self.extra_pool, self.enc_letter = list(extra_pool or []), enc_letter
        if mode in ("R", "Rshuf") and (not self.extra_pool or enc_letter is None):
            raise ValueError("retention rehearsal needs extra_pool and enc_letter")
        self.resp_vocab: List[int] = []
        self.aux_loss_last = 0.0
        self.extra_tokens = 0

    def _rows(self, tasks, rots, cm: ClassMap):
        rows = [cm.get(t, r) for t, r in zip(tasks, rots)]
        rows = [r for r in rows if r is not None]
        if not rows:
            raise ValueError("empty batch after length filtering")
        x = _pad(rows, self.enc, "input_ids", self.enc.pad)
        y = _pad(rows, self.enc, "labels", -100)
        for i, r in enumerate(rows):
            y[i, len(r["labels"]):] = -100
        return rows, x, y

    def _weights(self, rows, x) -> torch.Tensor:
        w = torch.ones(x.shape)
        for i, r in enumerate(rows):
            pos = [p for p, c in enumerate(r["cls"]) if c >= 0]
            vals = [self.w_template if r["cls"][p] == 0 else 1.0 for p in pos]
            if self.mode == "Wshuf":
                self.aux_rng.shuffle(vals)
            for p, v in zip(pos, vals):
                w[i, p] = v
        return w

    def _vocab(self, rows) -> None:
        if not self.resp_vocab:
            s = set()
            for r in rows:
                for p, c in enumerate(r["cls"]):
                    if c >= 0:
                        s.add(r["input_ids"][p])
            self.resp_vocab = sorted(s)

    def _loss(self, tasks, rots):
        rows, x, y = self._rows(tasks, rots, self.cm)
        w = None
        if self.mode in ("W", "Wshuf"):
            w = self._weights(rows, x)
        elif self.mode in ("S", "Snoise"):
            self._vocab(rows)
            with torch.no_grad():
                self.model.eval()
                pred = self.model(x)["logits"].argmax(-1)               # pred[:, j] guesses token j+1
                self.model.train()
            guess = torch.zeros_like(x)
            guess[:, 1:] = pred[:, :-1]
            if self.mode == "Snoise":
                vocab = torch.tensor(self.resp_vocab)
                guess = vocab[torch.randint(len(vocab), x.shape, generator=self.torch_gen)]
            mask = (y != -100) & (torch.rand(x.shape, generator=self.torch_gen) < self.q)
            mask[:, 0] = False
            x = torch.where(mask, guess, x)
        out = self.model(x, labels=y, token_weights=w)
        loss = out["loss"]
        if self.mode in ("K", "Kshuf"):
            lk = [lookup_task(t, self.aux_rng if self.mode == "Kshuf" else None) for t in tasks]
            erows, ex, ey = self._rows(lk, rots, ClassMap_for(self.enc, "lk"))
            eout = self.model(ex, labels=ey)
            loss = loss + eout["loss"]
            self.extra_tokens += int((ey != -100).sum())
        elif self.mode in ("R", "Rshuf"):
            pick = [self.extra_pool[self.aux_rng.randrange(len(self.extra_pool))] for _ in range(self.extra)]
            if self.mode == "Rshuf":
                pick = [shuffled_label_task(t, self.aux_rng) for t in pick]
            rr = [self.aux_rng.randrange(4) for _ in pick]
            erows, ex, ey = self._rows(pick, rr, ClassMap_for(self.enc_letter, "rt"))
            eout = self.model(ex, labels=ey)
            loss = loss + eout["loss"]
            self.extra_tokens += int((ey != -100).sum())
        return loss


_CM_CACHE: Dict[Tuple[int, str], ClassMap] = {}


def ClassMap_for(enc: C.ControlEncoder, tag: str) -> ClassMap:
    """One ClassMap per (encoder, tag); the lookup and retention examples need their own cache because their ids are synthetic."""
    key = (id(enc), tag)
    if key not in _CM_CACHE:
        _CM_CACHE[key] = ClassMap(enc)
    return _CM_CACHE[key]


# ---------------------------------------------------------------------------------------------- runner
PROTOCOLS: Dict[str, Dict[str, Any]] = {
    # the native pilot budget: 160 steps of batch 4 (640 examples seen), same task pool size as the native run.
    # lr 4e-3 was calibrated on the separate calibration seed 99 only (never a result seed) so that the control matches the native control:
    # token accuracy 0.766 (native 0.761), letter accuracy given the gold trace 0.25 (chance), exact about 0 (native 0).
    "native160": {"bs": 4, "steps": 160, "lr": 4e-3, "n_train": 1600, "probes": [40, 80, 160], "gen_at": []},
    # long horizon: where does each capability appear as exposure grows (batch 32, up to 48000 examples)
    "long": {"bs": 32, "steps": 1500, "lr": 2e-3, "n_train": 2400, "probes": [4, 10, 20, 40, 80, 160, 320, 640, 1000, 1500], "gen_at": [640, 1500]},
}


def _measure(model, cm, enc, enc_letter, wide, dev_small, ev_v2, *, gen: bool, steps_done: int, bs: int, n_tf: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"step": steps_done, "examples_seen": steps_done * bs}
    out["tf"] = tf_class_metrics(model, cm, wide[:n_tf])
    out["retention"] = C.teacher_forced(model, enc_letter, dev_small)
    if gen:        # free running first divergence equals the teacher forced first error (identity, tested), so only real generation accuracy is added
        g = C.generation_accuracy(model, enc, ev_v2, 100)
        out["v2_generation"] = {k: g[k] for k in ("task_accuracy", "ci95", "valid_format_rate", "letter_pick_counts")}
    return out


def build_data(seed: int, n_train: int) -> Dict[str, List[Dict]]:
    """All task sets of one seed. Training, the wide dev set, the v2 evaluation set, the v2 dev set and the retention pool never share program text."""
    from experiments.native_diagnostic_v2 import tasks as V2
    ev_v2 = V2.generate_tasks(64)
    dev_small = V2.generate_tasks(64, seed=20261299)
    exclude = traces.sources(ev_v2) | traces.sources(dev_small)
    train = traces.generate(n_train, seed + 11, exclude_sources=exclude)
    wide = traces.generate(128, seed + 12, exclude_sources=exclude | traces.sources(train))
    pool = [t for t in V2.generate_tasks(128, seed=20261301) if t["source"] not in exclude and t["source"] not in traces.sources(wide) and t["source"] not in traces.sources(train)]
    return {"ev_v2": ev_v2, "dev_small": dev_small, "train": train, "wide": wide, "pool": pool}


def run(arm: str, seed: int, protocol: str, *, lr: Optional[float] = None, steps: Optional[int] = None) -> Dict[str, Any]:
    from experiments.native_diagnostic_v2 import tasks as V2
    from vincent.learning_core.arch import build_testbed
    from vincent.learning_core.encoding import digit_token_ids
    from vincent.learning_core.run_arm import get_tokenizer
    from . import mechanisms as M
    torch.set_num_threads(1)
    P = dict(PROTOCOLS[protocol])
    if lr is not None:
        P["lr"] = lr
    if steps is not None:
        P["steps"] = steps
        P["probes"] = [s for s in P["probes"] if s < steps] + [steps]
        P["gen_at"] = [steps] if P["gen_at"] else []
    t0 = time.time()
    tok = get_tokenizer()
    digits = digit_token_ids(tok)
    d = build_data(seed, P["n_train"])
    ev_v2, dev_small, train, wide, pool = d["ev_v2"], d["dev_small"], d["train"], d["wide"], d["pool"]
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=250)
    enc_letter = C.ControlEncoder(tok, "digit", "letter", max_len=250)
    cm = ClassMap(enc)
    base = build_testbed(tok, digits, seed=seed, max_seq_len=256).base       # identical initial weights for every arm of this seed
    model = M.ControlLM(base, [])
    tr = GapTrainer(model, enc, cm, arm, lr=P["lr"], bs=P["bs"], seed=seed, extra_pool=pool, enc_letter=enc_letter)
    out: Dict[str, Any] = {"arm": arm, "seed": seed, "protocol": protocol, "bs": P["bs"], "steps": P["steps"], "lr": P["lr"], "n_train": len(train),
                           "retention_pool": len(pool), "shares": {k: v for k, v in class_shares(cm, wide[:64]).items() if k != "per_example_counts"},
                           "history": [], "trainable": M.trainable_report(model)}
    out["history"].append(_measure(model, cm, enc, enc_letter, wide, dev_small, ev_v2, gen=False, steps_done=0, bs=P["bs"], n_tf=64))
    for s in range(P["steps"]):
        batch = [train[tr.rng.randrange(len(train))] for _ in range(P["bs"])]
        loss = tr.step(batch, P["steps"])
        if (s + 1) in P["probes"]:
            last = (s + 1) == P["steps"]
            h = _measure(model, cm, enc, enc_letter, wide, dev_small, ev_v2, gen=(s + 1) in P["gen_at"], steps_done=s + 1, bs=P["bs"], n_tf=128 if last else 64)
            h["train_loss"] = round(loss, 4)
            h["seconds"] = round(time.time() - t0, 1)
            out["history"].append(h)
    out["final"] = out["history"][-1]
    out["extra_tokens"] = tr.extra_tokens
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=MODES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protocol", default="native160", choices=sorted(PROTOCOLS))
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = run(a.arm, a.seed, a.protocol, lr=a.lr, steps=a.steps)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
    f = res["final"]
    print(json.dumps({"arm": a.arm, "seed": a.seed, "protocol": a.protocol, "seconds": res["seconds"], "token_acc": f["tf"]["token_acc"], "content_acc": f["tf"]["content_acc"],
                      "letter_acc_given_gold": f["tf"]["letter_acc_given_gold"], "exact_tf": f["tf"]["exact_tf"], "retention_ce": f["retention"]["response_ce"]}))


# ---------------------------------------------------------------------------------------------- analysis of the real v3.1 pilot
def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)


def binom_two_sided_p(k: int, n: int, p0: float) -> float:
    """Exact two sided binomial test (sum of probabilities not larger than the observed one)."""
    pmf = [math.comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(n + 1)]
    return round(min(1.0, sum(v for v in pmf if v <= pmf[k] * (1 + 1e-9))), 4)


def analyze_v31(observed: Dict[str, Any], tok=None) -> Dict[str, Any]:
    """The teacher forced versus generation gap of the real v3.1 pilot, from its returned report and the reconstructed (deterministic) eval set."""
    from experiments.native_diagnostic_v2 import tasks as V2
    from vincent.learning_core.run_arm import get_tokenizer
    tok = tok or get_tokenizer()
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=observed["config"]["max_len"])
    v2 = V2.generate_tasks(64)
    excl = traces.sources(v2)
    train = traces.generate(observed["config"]["n_train"], observed["config"]["seed"] + 11, exclude_sources=excl)
    ev = traces.generate(observed["config"]["eval_tasks"], observed["config"]["seed"] + 12, exclude_sources=excl | traces.sources(train))
    cm = ClassMap(enc)
    sh = class_shares(cm, ev)
    shares, counts = sh["share"], sh.pop("per_example_counts")
    states = {"step0": "dev_step0", "control": "dev_control", "repair": "dev_choice_aux"}
    diff = observed["dev_control"]["hits"] - sh["tasks_scored"]
    out: Dict[str, Any] = {"reconstruction": {"rows": sh["rows"], "tasks_scored": sh["tasks_scored"], "observed_hits": observed["dev_control"]["hits"],
                                              "task_difference": diff, "within_one_task": abs(diff) <= 1,
                                              "note": "the repo tokenizer scores one task fewer than the run (a task at the max_len boundary); the longest programs are dropped by the length filter in both"},
                           "response_tokens_per_example": sh["mean_response_tokens"], "class_share": shares, "format_only_token_accuracy": format_only_accuracy(shares), "states": {}}
    for name, key in states.items():
        acc = observed[key]["teacher_forced_accuracy"]
        out["states"][name] = {"token_accuracy": acc, "margin_over_format_only": round(acc - shares["template"], 4),
                               "content_accuracy_lower_bound": round(content_accuracy_lower_bound(acc, shares), 4)}
    n_content = [c[1] + c[2] + c[3] for c in counts]
    out["content_tokens_per_example_mean"] = round(sum(n_content) / len(n_content), 2)
    out["required_content_accuracy_for_exact"] = {str(t): required_content_accuracy(counts, t) for t in (0.01, 0.1, 0.5)}
    out["predicted_exact_if_content_accuracy_equals"] = {str(a): round(predicted_exact(counts, (0.99, a, a, a)), 6) for a in (0.17, 0.3, 0.5, 0.7, 0.9, 0.97)}
    for name, key in (("step0", "dev_step0"), ("control", "dev_control"), ("repair", "dev_choice_aux")):
        rows = sh["rows"]
        k = round(observed[key]["acc"] * rows)
        out["states"][name]["letter_given_gold"] = {"acc": observed[key]["acc"], "rows": rows, "wilson95": wilson(k, rows), "p_vs_chance_0.25": binom_two_sided_p(k, rows, 0.25)}
    nat = observed["learning_control"]["step_seconds_median"]
    out["native_throughput"] = {"examples_per_second": round(observed["config"]["bs"] / nat, 4), "examples_seen_per_arm": observed["config"]["steps"] * observed["config"]["bs"],
                                "seconds_for_48000_examples": round(48000 / (observed["config"]["bs"] / nat))}
    return out


if __name__ == "__main__":
    main()
