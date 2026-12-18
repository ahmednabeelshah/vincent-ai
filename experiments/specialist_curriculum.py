"""Bounded public neural research: state supervision, frozen expert portfolio.

Outputs are learned classifications, not evaluated arithmetic expressions.
Ground-truth transitions appear only in offline supervision/evaluation.
All inputs are structured digits/symbols; this is not a free-text LM.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments.systematic_generalization import NeuralColumns
from experiments.v9b_engine.resources import ensure
from vincent.factory.contracts import (
    assert_public_cpu_isolation, model_state_digest, process_memory_stats,
    require, stable_digest,
)
from vincent.factory.search import holm_bonferroni
from vincent.scientist.clustered_stats import paired_question_cluster_inference

TASKS = ("addition", "subtraction", "multiply_digit", "divide_digit", "symbolic")
ARMS = ("direct", "state", "shuffled_state")
SEEDS = (681023, 681043, 681061, 681071)
STEPS = 1024
TRAIN_WIDTHS = (3, 4)
DEV_WIDTHS = (3, 4, 5)
FRESH_WIDTHS = (3, 4, 5, 6)
COUNTS = {"train": 2048, "fit": 128, "select": 128, "fresh": 256}
ROOT = Path("public-specialist")
SCHEMA = "public-state-specialist-v1"
MAX_BYTES = 12 * 1024 * 1024


def panel(task, width, phase):
    """Deterministic disjoint semantic splits. No result-dependent sampling."""
    require(task in TASKS and width in FRESH_WIDTHS and phase in COUNTS, "panel request")
    if phase == "train":
        require(width in TRAIN_WIDTHS, "no OOD training")
    if phase in ("fit", "select"):
        require(width in DEV_WIDTHS, "no final-only width development")
    rng = random.Random(961327 + TASKS.index(task) * 101 + width)
    seen = set()
    lo, hi = 10 ** (width - 1), 10 ** width
    for name, n in COUNTS.items():
        rows = []
        if name == "train" and width not in TRAIN_WIDTHS:
            continue
        if name in ("fit", "select") and width not in DEV_WIDTHS:
            continue
        for _ in range(60 * n):
            if task == "symbolic":
                # Two extra symbols give capacity for unique training examples.
                item = tuple(rng.randrange(10) for _ in range(width + 2))
            else:
                a = rng.randrange(lo, hi)
                b = rng.randrange(lo, hi) if task in TASKS[:2] else rng.randrange(1, 10)
                if task == "addition":
                    a, b = sorted((a, b))
                if task == "subtraction":
                    a, b = max(a, b), min(a, b)
                item = (a, b)
            if item in seen:
                continue
            seen.add(item)
            rows.append(item)
            if len(rows) == n:
                break
        require(len(rows) == n, "bounded panel exhausted")
        if phase == name:
            return rows
    raise ValueError("unreachable panel")


def encode_input(task, item, width):
    """Raw operand alignment / structural padding only; no labels."""
    if task == "symbolic":
        require(len(item) == width + 2, "symbolic width")
        return [[v, 0] for v in item]
    a, b = item
    if task == "divide_digit":
        return [[int(d), b] for d in str(a).zfill(width + 1)]
    aa = str(a).zfill(width + 1)[::-1]
    if task == "multiply_digit":
        return [[int(d), b] for d in aa]
    return [[int(i), int(j)] for i, j in zip(aa, str(b).zfill(width + 1)[::-1])]


def supervision(task, item, width):
    """Offline teacher labels only. Independently check exact final answers."""
    x = encode_input(task, item, width)
    output, states, state = [], [], 0
    for a, b in x:
        if task == "addition":
            state, digit = divmod(a + b + state, 10)
        elif task == "subtraction":
            diff = a - b - state
            state, digit = int(diff < 0), diff % 10
        elif task == "multiply_digit":
            state, digit = divmod(a * b + state, 10)
        elif task == "divide_digit":
            digit, state = divmod(state * 10 + a, b)
        else:
            if a == 8:
                state = 1
            elif a == 9:
                state = 0
            digit = a if a >= 8 or state == 0 else 7 - a
        output.append(digit)
        states.append(state)
    if task != "symbolic":
        a, b = item
        correct = {"addition": a + b, "subtraction": a - b,
                   "multiply_digit": a * b, "divide_digit": a // b}[task]
        digits = output if task == "divide_digit" else output[::-1]
        require(int("".join(map(str, digits))) == correct, "teacher inconsistency")
    return output, states


def inputs(task, rows, width):
    return torch.tensor([encode_input(task, p, width) for p in rows])


def targets(task, rows, width):
    y, s = zip(*(supervision(task, p, width) for p in rows))
    return torch.tensor(y), torch.tensor(s)


class Expert(NeuralColumns):
    """Vincent recurrent columns plus optional supervision-only state head."""
    def __init__(self, seed):
        super().__init__("recurrent", seed)
        self.aux = nn.Linear(32, 10)

    def forward(self, x, return_state=False):
        require(x.ndim == 3 and 1 <= x.size(1) <= 8 and x.size(2) == 2, "bounded input")
        h = self.input_proj(self.embed(x).flatten(-2))
        state = self.initial.expand(h.shape[0], -1)
        timeline = []
        for column in h.unbind(1):
            state = self.cell(column, state)
            timeline.append(state)
        h = torch.stack(timeline, dim=1)
        h = h + self.ff(self.norm(h))
        out = self.head(h)
        if return_state:
            return out, self.aux(h)
        return out


class Selector(nn.Module):
    """Predict per-expert success from operands, not answer or true state."""
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(10, 8)
        self.net = nn.Sequential(nn.Linear(49, 32), nn.SiLU(), nn.Linear(32, len(ARMS)))

    def forward(self, x):
        z = self.emb(x).flatten(-2)
        width = torch.full((x.shape[0], 1), x.size(1) / 8, dtype=z.dtype)
        return self.net(torch.cat((z[:, 0], z[:, -1], z.mean(1), width), 1))


def guard(start, seconds=240):
    require(time.monotonic() - start < seconds, "wall cap")
    require(process_memory_stats()["peak_rss_bytes"] < 2**31, "RSS cap")


def admit():
    ensure()
    assert_public_cpu_isolation()
    require(os.environ.get("GITHUB_ACTIONS") == "true", "public CI only")
    torch.set_num_threads(2)
    require(torch.get_num_threads() <= 2, "thread limit")


def filehash(path):
    require(path.stat().st_size <= MAX_BYTES, "public snapshot size cap")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def predictions(model, x):
    model.eval()
    return torch.cat([model(batch).argmax(-1) for batch in x.split(64)])


def train(task):
    admit()
    start = time.monotonic()
    path = ROOT / task
    path.mkdir(parents=True, exist_ok=False)
    pools = {}
    train_ids = {}
    for w in TRAIN_WIDTHS:
        rows = panel(task, w, "train")
        pools[w] = (inputs(task, rows, w), *targets(task, rows, w))
        train_ids[str(w)] = stable_digest(rows)
    models = {}
    records = []
    for seed in SEEDS:
        for arm in ARMS:
            model = Expert(seed)
            initial = model_state_digest(model)
            opt = torch.optim.AdamW(model.parameters(), lr=.003, foreach=False)
            rng = torch.Generator().manual_seed(seed + 93)
            positions = 0
            for step in range(STEPS):
                w = TRAIN_WIDTHS[step % len(TRAIN_WIDTHS)]
                x, y, s = pools[w]
                # Equal batch and sequence budget across arms for this task.
                idx = torch.randint(len(x), (24,), generator=rng)
                opt.zero_grad(set_to_none=True)
                out, aux = model(x[idx], return_state=True)
                loss = F.cross_entropy(out.flatten(0, 1), y[idx].flatten())
                if arm != "direct":
                    target = s[idx] if arm == "state" else s[idx].roll(1, 0)
                    loss = loss + .5 * F.cross_entropy(aux.flatten(0, 1), target.flatten())
                require(bool(torch.isfinite(loss)), "finite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                positions += y[idx].numel()
                if step % 32 == 0:
                    guard(start)
            model.eval().requires_grad_(False)
            digest = model_state_digest(model)
            require(digest != initial, "weights unchanged")
            model_id = f"{seed}-{arm}"
            models[model_id] = model.state_dict()
            records.append(dict(seed=seed, arm=arm, initial=initial, digest=digest,
                                parameters=sum(p.numel() for p in model.parameters()),
                                updates=STEPS, supervised_positions=positions,
                                auxiliary_positions=0 if arm=="direct" else positions))
    torch.save(models, path / "weights.pt")
    receipt = dict(schema=SCHEMA, task=task, source=os.environ["GITHUB_SHA"],
                   train_ids=train_ids, records=records, weights_sha256=filehash(path / "weights.pt"),
                   updates=sum(r["updates"] for r in records),
                   positions=sum(r["supervised_positions"] for r in records),
                   wall_seconds=time.monotonic()-start, peak_rss_bytes=process_memory_stats()["peak_rss_bytes"],
                   public_only=True, actual_617m_training=False)
    write_json(path / "training.json", receipt)
    print("SPECIALIST_TRAIN", json.dumps(receipt, sort_keys=True), flush=True)


def predict_all(models, x):
    return torch.stack([predictions(m, x) for m in models], dim=1)


def correctness(pred, y):
    return pred.eq(y[:, None]).all(-1)


def fit_selector(selector, data, seed):
    rng = torch.Generator().manual_seed(seed+1230)
    opt = torch.optim.AdamW(selector.parameters(), lr=.003, foreach=False)
    for step in range(128):
        x, ok = data[step % len(data)]
        idx = torch.randint(len(x), (32,), generator=rng)
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(selector(x[idx]), ok[idx].float())
        require(bool(torch.isfinite(loss)), "router loss")
        loss.backward()
        opt.step()
    return selector.eval().requires_grad_(False)


@torch.inference_mode()
def choose(selector, x):
    return selector(x).argmax(-1)


def routed(ok, choice):
    return ok.gather(1, choice[:, None]).flatten()


def restore(task):
    path = ROOT / task
    rec = json.loads((path / "training.json").read_text())
    require(rec["schema"] == SCHEMA and rec["task"] == task and
            rec["source"] == os.environ["GITHUB_SHA"], "source identity")
    require(rec["weights_sha256"] == filehash(path / "weights.pt"), "weight archive digest")
    require(rec["updates"] == len(SEEDS)*len(ARMS)*STEPS, "update count")
    for w in TRAIN_WIDTHS:
        require(rec["train_ids"][str(w)] == stable_digest(panel(task, w, "train")), "train panel")
    raw = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
    require(set(raw) == {f"{s}-{a}" for s in SEEDS for a in ARMS}, "snapshot identities")
    result = {}
    for r in rec["records"]:
        m = Expert(r["seed"])
        m.load_state_dict(raw[f'{r["seed"]}-{r["arm"]}'], strict=True)
        require(model_state_digest(m) == r["digest"], "model digest")
        result[r["seed"], r["arm"]] = m.eval().requires_grad_(False)
    require(len(result) == len(SEEDS)*len(ARMS), "complete restore")
    return result, rec


def evaluate():
    """Separate runner, fresh test generated only after dev-only recipe frozen."""
    admit()
    start = time.monotonic()
    summaries, comparisons, hypotheses, sources = {}, [], {}, {}
    assessment = {}
    selector_states = {}
    for task in TASKS:
        restored, source = restore(task)
        sources[task] = source
        decisions, all_scores = [], {}
        for seed in SEEDS:
            models = [restored[seed, arm] for arm in ARMS]
            initial = [model_state_digest(m) for m in models]
            fit_data = []
            select_data = []
            for phase, dest in (("fit", fit_data), ("select", select_data)):
                for w in DEV_WIDTHS:
                    rows = panel(task, w, phase)
                    x = inputs(task, rows, w)
                    p = predict_all(models, x)
                    y, _ = targets(task, rows, w)
                    dest.append((x, correctness(p, y)))
            selector = fit_selector(Selector(seed + 71), fit_data, seed)
            static_scores = torch.cat([ok for _, ok in select_data]).float().mean(0)
            best = int(static_scores.argmax())
            adaptive = torch.cat([routed(ok, choose(selector,x)) for x,ok in select_data]).float().mean().item()
            # Freeze a recipe from held-out development, require a real margin.
            use_adaptive = adaptive >= float(static_scores[best]) + .02
            selected_dev = [float((routed(ok, choose(selector,x)) if use_adaptive else ok[:,best]).float().mean())
                            for x,ok in select_data]
            decisions.append(dict(seed=seed, best=ARMS[best], dev_arm_scores=static_scores.tolist(),
                                  dev_adaptive=adaptive, deploy_recipe="adaptive" if use_adaptive else ARMS[best],
                                  dev_by_width=selected_dev, selector_digest=model_state_digest(selector)))
            all_scores[seed] = (models, selector, best, use_adaptive, initial)
            selector_states[f"{task}-{seed}"] = selector.state_dict()
        # Decision made without fresh outcomes, including a development-derived next hypothesis.
        worst = min((value, w) for d in decisions for value,w in zip(d["dev_by_width"], DEV_WIDTHS))
        hypotheses[task] = dict(lowest_dev_accuracy=worst[0], width=worst[1],
             next_test=("length_extrapolation" if worst[1] == 5 else "transition_coverage_or_capacity")
                       if worst[0] < .9 else "retention_and_cross_task_transfer")
        recipe_digest = stable_digest(decisions)
        print("FROZEN_RECIPE", task, recipe_digest, json.dumps(decisions, sort_keys=True), flush=True)
        # No training or selection after this point for this independent skill.
        names = (*ARMS, "adaptive", "dev_static", "portfolio", "uniform_random")
        bits = {n:{w:[] for w in FRESH_WIDTHS} for n in names}
        per_seed = []
        for seed in SEEDS:
            models, selector, best, use_adaptive, initial = all_scores[seed]
            seed_record = {"seed":seed, "accuracy":{}, "route_counts":{}}
            for w in FRESH_WIDTHS:
                rows = panel(task, w, "fresh")
                x = inputs(task, rows, w)
                p = predict_all(models, x)
                y, _ = targets(task, rows, w)
                ok = correctness(p, y)
                choices = choose(selector,x)
                adapted = routed(ok, choices)
                random_choice = torch.randint(len(ARMS), (len(x),), generator=torch.Generator().manual_seed(seed + w))
                outcome = {a:ok[:,i] for i,a in enumerate(ARMS)}
                outcome.update(adaptive=adapted, dev_static=ok[:,best],
                               portfolio=adapted if use_adaptive else ok[:,best],
                               uniform_random=routed(ok, random_choice))
                for name, vals in outcome.items():
                    bits[name][w].append(vals.tolist())
                seed_record["accuracy"][str(w)] = {n:float(v.float().mean()) for n,v in outcome.items()}
                seed_record["route_counts"][str(w)] = torch.bincount(choices,minlength=len(ARMS)).tolist()
            require([model_state_digest(m) for m in models] == initial, "expert drift")
            require(model_state_digest(selector) == decisions[SEEDS.index(seed)]["selector_digest"], "selector drift")
            per_seed.append(seed_record)
        for control, candidate in (("direct","state"),("shuffled_state","state"),
                                   ("dev_static","adaptive"),("direct","portfolio")):
            ca = [bits[control][5][i]+bits[control][6][i] for i in range(len(SEEDS))]
            cb = [bits[candidate][5][i]+bits[candidate][6][i] for i in range(len(SEEDS))]
            result = paired_question_cluster_inference(ca, cb, resamples=2048).to_dict()
            comparisons.append(dict(task=task, control=control, candidate=candidate, **result))
        mastery = all(r["accuracy"][str(w)]["portfolio"] >= .9 for r in per_seed for w in FRESH_WIDTHS)
        summaries[task] = dict(recipe_digest=recipe_digest, decisions=decisions, per_seed=per_seed,
                               mastery_public_only=mastery,
                               fresh_ids={str(w):stable_digest(panel(task,w,"fresh")) for w in FRESH_WIDTHS},
                               mean_accuracy={str(w):{n:sum(r["accuracy"][str(w)][n] for r in per_seed)/len(SEEDS)
                                                       for n in names} for w in FRESH_WIDTHS})
        assessment[task] = bits
        guard(start, seconds=360)
    adjusted = holm_bonferroni([r["two_sided_signflip_p"] for r in comparisons])
    for r, p in zip(comparisons, adjusted):
        r["holm_p"] = p
        r["exploratory_superiority"] = r["mean_delta"] >= .02 and p < .05 and r["ci95_low"] > 0
    receipt = dict(schema=SCHEMA, source=os.environ["GITHUB_SHA"], sources=sources,
                   results=summaries, comparisons=comparisons, proposed_next=hypotheses,
                   fresh_questions=len(TASKS)*len(FRESH_WIDTHS)*COUNTS["fresh"],
                   frozen_expert_recovery=True, expert_updates_repeated=0,
                   selector_updates=len(TASKS)*len(SEEDS)*128,
                   total_expert_updates=sum(r["updates"] for r in sources.values()),
                   total_supervised_positions=sum(r["positions"] for r in sources.values()),
                   private_acceptance=False, actual_617m_training=False, auto_promoted=False,
                   wall_seconds=time.monotonic()-start, peak_rss_bytes=process_memory_stats()["peak_rss_bytes"])
    torch.save(selector_states, ROOT/"selector-weights.pt")
    receipt["selector_weights_sha256"] = filehash(ROOT/"selector-weights.pt")
    write_json(ROOT/"final-receipt.json", receipt)
    write_json(ROOT/"paired-outcomes.json", assessment)
    # Compact log receipt; full immutable-source artifact contains paired item outcomes.
    print("HYBRID_RESULT", json.dumps({k:v for k,v in receipt.items() if k not in ("sources",)},sort_keys=True),flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "train" and sys.argv[2] in TASKS:
        train(sys.argv[2])
    elif sys.argv[1:] == ["evaluate"]:
        evaluate()
    else:
        raise SystemExit("train <task> | evaluate")
