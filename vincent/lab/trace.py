"""Matched generative ablation, not a financial forecast or a promotion gate."""
from collections import Counter
import random
import re
import time

import torch
from torch import nn
from torch.nn import functional as F

from vincent.factory.contracts import stable_digest, require
from vincent.research_v2.trading_admission import (
    BoundedAsciiCodec, build_sign_balanced_trading_cohorts, verify_trace_admission_preflight,
)
from vincent.scientist.trading_output_audit import arithmetic_oracle
from vincent.scientist.clustered_stats import paired_question_cluster_inference
from vincent.factory.search import holm_bonferroni

SEEDS = (71011, 71023, 71039, 71047, 71059)
ARMS = {"direct96": (96, 8, False), "direct192": (192, 8, False),
        "trace192": (192, 72, True)}
STEPS, BATCH = 64, 12
CODEC = BoundedAsciiCodec()


def cohort():
    rows = build_sign_balanced_trading_cohorts(master_seed=810791, train_per_sign=48,
            dev_per_sign=12, confirm_per_sign=24, ood_per_sign=20, retention_per_sign=16)
    # Use a distinct price band, preserving every difference and cost.
    from dataclasses import replace
    for split, items in rows.items():
        for i, item in enumerate(items):
            p = re.sub(r"(entry|exit)=(\d+)",
                       lambda m: m[1] + "=" + str(int(m[2])+4100), item.prompt)
            key = ":".join(re.findall(r"\d+", p))
            require(str(arithmetic_oracle(p)) == item.answer, "independent oracle")
            items[i] = replace(item, prompt=p, semantic_key=key, item_id=stable_digest(key))
    return rows


def admit(rows):
    audit = {}
    for name, (width, budget, trace) in ARMS.items():
        audit[name] = verify_trace_admission_preflight(rows, max_seq_len=width,
                       max_new_tokens=budget, include_trace=trace)
        require(audit[name]["admitted"], str(audit[name]))
    return audit


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(128, 24, padding_idx=0)
        self.rnn = nn.GRU(24, 48, batch_first=True)
        self.head = nn.Linear(48, 128)

    def forward(self, x, hidden=None):
        h, state = self.rnn(self.emb(x), hidden)
        return self.head(h), state


def fit(seed, arm, rows):
    torch.manual_seed(seed)
    net = Reader()
    opt = torch.optim.AdamW(net.parameters(), lr=.009)
    rng = random.Random(seed)
    width, _, trace = ARMS[arm]
    counts = Counter()
    for _ in range(STEPS):
        batch = rng.sample(rows, BATCH)
        x, y = CODEC.collate(batch, max_seq_len=width, include_trace=trace)
        counts["supervised"] += int((y != -100).sum())
        counts["nonpad"] += int(x.ne(0).sum())
        # Equal dense positions for the two 192 arms. Short arm costs less.
        x, y = F.pad(x, (0, width-x.size(1))), F.pad(y, (0, width-y.size(1)), value=-100)
        logits, _ = net(x[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), y[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return net.eval(), dict(counts, dense=STEPS*BATCH*(width-1))


@torch.inference_mode()
def generate(net, items, arm):
    width, budget, trace = ARMS[arm]
    buckets = {}
    for i, item in enumerate(items):
        p = CODEC.encode_prompt(item.prompt, max_len=width-budget)
        buckets.setdefault(len(p), []).append((i, p))
    answers = [None]*len(items)
    for group in buckets.values():
        ids = torch.tensor([p for _, p in group])
        hidden, tokens = None, []
        for _ in range(budget):
            logits, hidden = net(ids, hidden)
            ids = logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(ids)
        for (i, _), row in zip(group, torch.cat(tokens, 1).tolist()):
            if CODEC.EOS_ID not in row:
                continue
            raw = row[:row.index(CODEC.EOS_ID)]
            if any(t < 32 or t > 126 for t in raw):
                continue
            s = bytes(raw).decode("ascii")
            pat = (r"gross=-?\d+ fees=\d+ funding=\d+ net=-?\d+ \| ANSWER: " if trace else "")
            m = re.fullmatch(pat+r"(-?\d+)", s)
            if m:
                answers[i] = m[1]
    return answers


def run():
    start = time.perf_counter()
    rows = cohort()
    receipt = dict(preflight=admit(rows), seeds=SEEDS, steps=STEPS, batch=BATCH,
                   binding=stable_digest({k: [i.item_id for i in v] for k,v in rows.items()}),
                   scope="synthetic generated final answers only, unequal supervision, exploratory")
    outcomes, budgets = {}, {}
    for split in rows:
        if split != "train":
            outcomes[split] = {k: [] for k in ARMS}
    for seed in SEEDS:
        for arm in ARMS:
            net, costs = fit(seed, arm, rows["train"])
            budgets.setdefault(arm, []).append(costs)
            for split, grid in outcomes.items():
                a = generate(net, rows[split], arm)
                grid[arm].append([p == q.answer for p,q in zip(a,rows[split])])
    tests, scores = [], {}
    for split, grid in outcomes.items():
        scores[split] = {}
        for arm, mat in grid.items():
            scores[split][arm] = {s:sum(ok for row in mat for ok,q in zip(row,rows[split])
                                     if q.sign_class == s) for s in ("positive","negative","zero")}
        for ctrl in ("direct96", "direct192"):
            result = paired_question_cluster_inference(grid[ctrl], grid["trace192"], resamples=2048)
            tests.append(dict(split=split, control=ctrl, **result.to_dict()))
    for t,p in zip(tests,holm_bonferroni([t["two_sided_signflip_p"] for t in tests])):
        t["holm_p"] = p
    receipt.update(budgets=budgets, correct=scores, comparisons=tests, outcomes=outcomes,
                   elapsed=time.perf_counter()-start, auto_promoted=False)
    return receipt
