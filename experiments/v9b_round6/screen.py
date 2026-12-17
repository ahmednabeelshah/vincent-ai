"""Public paired fixture with conflicting binary rules. No persistent states."""
from time import perf_counter
import copy

import torch

from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import tensors, digest
from experiments.v9b_round5.fixture import synthetic
from experiments.v9b_round5.curriculum import Row
from experiments.v9b_round5.diagnostics import evaluate, paired
from .repair import ARMS, update


def fixture(seed):
    parent, tok, _ = synthetic(seed)
    def rows(marker, count, split):
        out = []
        for i in range(count):
            a, b = i % 2, (i // 2) % 2
            # Old rule reads the first bit. New rule returns equality.
            value = a if marker == "P" else int(a == b)
            q = f"{marker}{a}{b}/{i + (40 if split == 'validation' else 0)}?"
            enc = tok.encode_chat([dict(role="user", content=q),
                                   dict(role="assistant", content="AB"[value])])
            p = enc["prompt_tokens"]
            out.append(Row(digest(q),marker,1,tuple(enc["input_ids"]),p,p,p+1,split))
        return out
    return (parent, tok, rows("Q",10,"train"),rows("P",12,"train"),
            rows("Q",8,"validation"), rows("P",4,"validation"))


def compare(guard):
    report = dict(scope="synthetic", promotion=False, trials=[])
    for seed in (13,29,47):
        model, tok, current, replay, dev, old = fixture(seed)
        require(not {r.key for r in current+replay} & {r.key for r in dev+old}, "leakage")
        frozen = tensors(model.named_buffers())
        def optimizer(lr):
            return torch.optim.AdamW(model.parameters(), lr=lr, foreach=False, fused=False)
        warm = optimizer(.001)
        for i in range(10):
            guard()
            update(model, warm, replay[i:i+1], replay[i+2:i+3], step=i)
        parent = copy.deepcopy(model.state_dict())
        def score():
            return [evaluate(model, tok, rows, 3, guard) for rows in (dev,old)]
        base = score()
        trial = dict(seed=seed, parent=[r["correct"] for r in base], arms={},
                     draws=digest([[a.key,b.key] for a,b in zip(current,replay)]))
        for arm in ARMS:
            model.load_state_dict(parent, strict=True)
            opt = optimizer(.0005)
            tic = perf_counter()
            for i in range(10):
                guard()
                stats = update(model, opt, [current[i]], [replay[i]], arm, step=i)
            elapsed = perf_counter()-tic
            results = score()
            require(tensors(model.named_buffers()) == frozen, "buffer drift")
            if arm == "control":
                control = results
            trial["arms"][arm] = dict(correct=[r["correct"] for r in results],
                vs_control=[paired(a,b) for a,b in zip(control,results)],
                vs_parent=[paired(a,b) for a,b in zip(base,results)],
                steps=10, seconds=elapsed, last_update_ce=stats["ce"])
        report["trials"].append(trial)
    return report
