"""Public diagnostic: systematic neural addition generalization, not an LM or solver.

Only the synthetic label generator computes sums. All prediction paths operate
on aligned operand digits and learned tensors; no true intermediate carry,
answer prefix, arithmetic executor, output correction or private inputs.
The fixed digit-column interface is a research scaffold, NOT free-text generation.
"""
from __future__ import annotations

import json
import os
import random
import time
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

from vincent.factory.compiler import FactoryTransformerBlock, FactoryRMSNorm
from vincent.factory.contracts import (
    assert_public_cpu_isolation, model_state_digest, process_memory_stats,
    require, stable_digest,
)
from vincent.factory.search import holm_bonferroni
from vincent.scientist.clustered_stats import paired_question_cluster_inference

SEEDS = (473019, 473041, 473063, 473087)
D, BATCH, STEPS = 32, 32, 512
LR = .003
SPARSE_N, TRAIN_N, DEV_N, FRESH_N = 96, 1024, 128, 256
ARMS = OrderedDict([
    ("attention_sparse", ("attention", "sparse")),
    ("attention_diverse", ("attention", "diverse")),
    ("recurrent_sparse", ("recurrent", "sparse")),
    ("recurrent_diverse", ("recurrent", "diverse")),
    ("reset_diverse", ("reset", "diverse")),
])
FRESH = ("fresh2", "fresh3", "fresh4")
COMPARISONS = (
    ("attention_sparse", "attention_diverse"),
    ("recurrent_sparse", "recurrent_diverse"),
    ("attention_diverse", "recurrent_diverse"),
    ("reset_diverse", "recurrent_diverse"),
)
POSITION_CAP = len(SEEDS) * len(ARMS) * STEPS * BATCH * 3
WALL_CAP = 240
RSS_CAP = 2 * (1 << 30)


def panels():
    """One sorted operand identity per question, including commutative aliases."""
    rows = [(a, b) for a in range(10, 100) for b in range(a, 100)]
    random.Random(326957).shuffle(rows)
    diverse = rows[:TRAIN_N]
    out = {
        "sparse": diverse[:SPARSE_N],
        "diverse": diverse,
        "development": rows[TRAIN_N:TRAIN_N + DEV_N],
        "fresh2": rows[TRAIN_N + DEV_N:TRAIN_N + DEV_N + FRESH_N],
    }
    for width in (3, 4):
        gen = random.Random(326957 + width)
        seen = set()
        ordered = []
        while len(ordered) < FRESH_N:
            a, b = sorted((gen.randrange(10 ** (width - 1), 10 ** width),
                           gen.randrange(10 ** (width - 1), 10 ** width)))
            if (a, b) not in seen:
                ordered.append((a, b))
                seen.add((a, b))
        out[f"fresh{width}"] = ordered
    keys = [p for k, data in out.items() if k != "sparse" for p in data]
    require(len(keys) == len(set(keys)), "overlapping semantic questions")
    require(set(out["sparse"]) < set(out["diverse"]), "sparse subset")
    return out


def transition_coverage(pairs):
    """Offline curriculum diagnostic only; never part of model inputs."""
    seen = set()
    for a, b in pairs:
        carry = 0
        for da, db in zip(str(a)[::-1], str(b)[::-1]):
            x, y = int(da), int(db)
            seen.add((min(x, y), max(x, y), carry))
            carry = (x + y + carry) // 10
    return dict(unique_local_digit_carry_cases=len(seen),
                incoming_carry_0=sum(t[-1] == 0 for t in seen),
                incoming_carry_1=sum(t[-1] == 1 for t in seen))


def encode_inputs(pairs, digits):
    """Fixed LSD-first positional alignment; final empty column is structural."""
    require(2 <= digits <= 4 and len(pairs) > 0, "bounded task width")
    values = []
    for a, b in pairs:
        require(10 ** (digits - 1) <= a <= b < 10 ** digits, "pair width/order")
        sa, sb = str(a)[::-1], str(b)[::-1]
        values.append([[int(x), int(y)] for x, y in zip(sa, sb)] + [[0, 0]])
    return torch.tensor(values, dtype=torch.long)


def encode_labels(pairs, digits):
    # Offline synthetic ground truth only; never called by a neural forward.
    return torch.tensor([[int(c) for c in str(a + b).zfill(digits + 1)[::-1]]
                         for a, b in pairs], dtype=torch.long)


class NeuralColumns(nn.Module):
    """Same learned encoder/readout; equal-size causal, recurrent, reset bodies.

    The reset control shares the entire recurrent parameterization and initial
    weights, but replaces input-dependent history with a learned constant
    state at every column. No true carries enter any arm.
    """
    def __init__(self, mode, seed):
        super().__init__()
        require(mode in ("attention", "recurrent", "reset"), "unknown body")
        self.mode = mode
        torch.manual_seed(seed)
        self.embed = nn.Embedding(10, D)
        self.input_proj = nn.Linear(2 * D, D)
        self.head = nn.Linear(D, 10)
        if mode == "attention":
            self.body = FactoryTransformerBlock(D, 4, 64, max_seq_len=5)
        else:
            self.cell = nn.GRUCell(D, D)
            self.initial = nn.Parameter(torch.randn(D) * .05)
            self.norm = FactoryRMSNorm(D)
            # 61 gives EXACT parameter matching including the learned initial state.
            self.ff = nn.Sequential(nn.Linear(D, 61, bias=False), nn.SiLU(),
                                    nn.Linear(61, D, bias=False))

    def forward(self, x):
        require(x.ndim == 3 and x.shape[2] == 2 and 1 <= x.shape[1] <= 5,
                "digit-column tensor shape")
        h = self.input_proj(self.embed(x).flatten(-2))
        if self.mode == "attention":
            h = self.body(h)
        elif self.mode == "reset":
            b, t, d = h.shape
            reset = self.initial.expand(b * t, -1)
            h = self.cell(h.reshape(b * t, d), reset).reshape(b, t, d)
            h = h + self.ff(self.norm(h))
        else:
            state = self.initial.expand(h.shape[0], -1)
            timeline = []
            for step in h.unbind(1):
                state = self.cell(step, state)
                timeline.append(state)
            h = torch.stack(timeline, dim=1)
            h = h + self.ff(self.norm(h))
        return self.head(h)


def size(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.inference_mode()
def score(model, pairs, digits):
    model.eval()
    x = encode_inputs(pairs, digits)
    # Predictions completed from operands alone before labels are constructed.
    pred = torch.cat([model(chunk).argmax(-1) for chunk in x.split(64)])
    expected = encode_labels(pairs, digits)
    correct = pred.eq(expected)
    rows = correct.all(dim=1)
    # Carry column accuracy is descriptive, not an oracle used for inference.
    return dict(n=len(pairs), exact=float(rows.float().mean()),
                digit=float(correct.float().mean()), top_column=float(correct[:, -1].float().mean()),
                bits="".join("1" if v else "0" for v in rows.tolist()))


def train_one(model, pairs, seed, start):
    x, y = encode_inputs(pairs, 2), encode_labels(pairs, 2)
    initial = model_state_digest(model)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, foreach=False)
    gen = torch.Generator().manual_seed(seed + 934957)
    loss_first = None
    t0 = time.monotonic()
    model.train()
    positions = 0
    for step in range(STEPS):
        idx = torch.randint(len(pairs), (BATCH,), generator=gen)
        opt.zero_grad(set_to_none=True)
        logits = model(x[idx])
        loss = F.cross_entropy(logits.flatten(0, 1), y[idx].flatten())
        require(bool(torch.isfinite(loss)), "nonfinite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        require(bool(torch.isfinite(norm)), "nonfinite gradients")
        opt.step()
        positions += y[idx].numel()
        if step == 0:
            loss_first = float(loss.detach())
        if step % 32 == 0:
            require(time.monotonic() - start < WALL_CAP, "campaign wall cap")
            require(process_memory_stats()["peak_rss_bytes"] <= RSS_CAP, "RSS cap")
    require(positions == STEPS * BATCH * 3, "matched supervised column count")
    clocks = [int(opt.state[p]["step"]) for p in model.parameters()]
    require(set(clocks) == {STEPS}, "optimizer clocks")
    require(all(bool(torch.isfinite(v).all()) for state in opt.state.values()
                for v in state.values() if isinstance(v, torch.Tensor)), "optimizer finite")
    final = model_state_digest(model)
    require(final != initial and all(bool(torch.isfinite(p).all()) for p in model.parameters()),
            "no update or nonfinite parameters")
    return dict(initial_digest=initial, frozen_digest=final, parameters=size(model),
                optimizer_steps=STEPS, columns=positions,
                loss_first=loss_first, loss_last=float(loss.detach()),
                wall_seconds=round(time.monotonic()-t0, 6))


def infer_comparisons(records):
    rows = []
    for control, candidate in COMPARISONS:
        for split in FRESH:
            c = [[v == "1" for v in r[split]["bits"]] for r in records[control]]
            t = [[v == "1" for v in r[split]["bits"]] for r in records[candidate]]
            result = paired_question_cluster_inference(c, t).to_dict()
            rows.append(dict(control=control, candidate=candidate, split=split, **result))
    for r, p in zip(rows, holm_bonferroni([r["two_sided_signflip_p"] for r in rows])):
        r["holm_p"] = p
    return rows


def summarize(records):
    metrics = {}
    for name, runs in records.items():
        metrics[name] = {
            split: dict(mean_exact=sum(r[split]["exact"] for r in runs)/len(runs),
                        min_seed_exact=min(r[split]["exact"] for r in runs),
                        mean_digit=sum(r[split]["digit"] for r in runs)/len(runs),
                        mean_top_column=sum(r[split]["top_column"] for r in runs)/len(runs))
            for split in ("train", "development", *FRESH)
        }
    comparisons = infer_comparisons(records)
    # Diagnostic only: criterion frozen before training; not private acceptance.
    mastery = all(metrics["recurrent_diverse"][split]["min_seed_exact"] >= .90 for split in FRESH)
    primary = [r for r in comparisons if r["candidate"] == "recurrent_diverse"
               and r["control"] in ("attention_diverse", "reset_diverse")
               and r["split"] in ("fresh3", "fresh4")]
    superiority = len(primary) == 4 and all(r["mean_delta"] >= .05 and r["ci95_low"] > 0
                                           and r["holm_p"] <= .05 for r in primary)
    return dict(metrics=metrics, comparisons=comparisons, developmental_mastery=mastery,
                recurrent_ood_superiority=superiority,
                diagnostic_pass=mastery and superiority)


def run():
    from experiments.v9b_engine.resources import ensure
    require(os.environ.get("GITHUB_ACTIONS") == "true"
            and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted"
            and os.environ.get("GITHUB_REPOSITORY") == "ahmednabeelshah/vincent-ai"
            and os.environ.get("VINCENT_CPU_PROFILE") == "github-public",
            "public hosted CI only")
    ensure()
    assert_public_cpu_isolation()
    require(torch.get_num_threads() <= 2 and POSITION_CAP <= 1_000_000, "budget")
    start = time.monotonic()
    data = panels()
    # No heldout scores during fitting. Freeze EVERY trained arm before any fresh scoring.
    models = {name: [] for name in ARMS}
    records = {name: [] for name in ARMS}
    for seed in SEEDS:
        for name, (mode, pool) in ARMS.items():
            model = NeuralColumns(mode, seed)
            info = train_one(model, data[pool], seed, start)
            info.update(seed=seed, mode=mode, pool=pool,
                        train=score(model, data[pool], 2),
                        development=score(model, data["development"], 2))
            models[name].append(model)
            records[name].append(info)
    require(len({r["parameters"] for rs in records.values() for r in rs}) == 1, "parameter match")
    require(sum(r["columns"] for rs in records.values() for r in rs) == POSITION_CAP,
            "campaign accounting")
    freeze = stable_digest({name: [r["frozen_digest"] for r in rs] for name, rs in records.items()})
    print("SYSTEMATIC_FROZEN", freeze, flush=True)
    for name, rs in records.items():
        for model, r in zip(models[name], rs):
            for split, digits in zip(FRESH, (2, 3, 4)):
                r[split] = score(model, data[split], digits)
            require(model_state_digest(model) == r["frozen_digest"], "frozen arm changed")
            print("SYSTEMATIC_ARM", json.dumps(dict(arm=name, **r), sort_keys=True), flush=True)
    result = summarize(records)
    require(time.monotonic()-start <= WALL_CAP and process_memory_stats()["peak_rss_bytes"] <= RSS_CAP,
            "final resource cap")
    result.update(scope="public_synthetic_column_prediction_only", seeds=list(SEEDS), steps=STEPS,
                  batch=BATCH, lr=LR, optimizer="adamw", arms=dict(ARMS),
                  source_sha=os.environ.get("GITHUB_SHA"), run_id=os.environ.get("GITHUB_RUN_ID"),
                  parameter_count=next(iter(records.values()))[0]["parameters"],
                  optimizer_updates=len(ARMS)*len(SEEDS)*STEPS, supervised_columns=POSITION_CAP,
                  panel_sizes={k:len(v) for k,v in data.items()},
                  train_transition_coverage={k:transition_coverage(data[k]) for k in ("sparse", "diverse")},
                  panel_digests={k:stable_digest(v) for k,v in data.items()}, freeze_digest=freeze,
                  wall_seconds=round(time.monotonic()-start,6),
                  peak_rss_bytes=process_memory_stats()["peak_rss_bytes"],
                  actual_617m_training=False, free_text_generation=False, external_llm=False,
                  private_acceptance=False, qualified_for_review=False, auto_promoted=False)
    print("SYSTEMATIC_RESULT", json.dumps(result, sort_keys=True), flush=True)
    return result
