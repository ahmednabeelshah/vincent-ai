"""Bounded V9 retention experiment. Never promote automatically."""
import math
import random
import time
from collections import Counter

import torch
import torch.nn.functional as F


def distill(student, teacher, labels, temperature=2.0):
    # Causal logits predict the next token. Ignore prompts and padding.
    mask = labels[:, 1:] != -100
    if not mask.any():
        raise ValueError("No supervised tokens")
    s = student[:, :-1][mask].float() / temperature
    t = teacher.detach()[:, :-1][mask].float() / temperature
    return F.kl_div(s.log_softmax(-1), t.softmax(-1),
                    reduction="batchmean") * temperature**2


def traces(tok, forbidden):
    from .build_trading_corpus import normalized
    rng = random.Random(261219)
    result = []
    blocked = {normalized(p) for p in forbidden}
    # Paired operand order and sign, followed by multi-step trading examples.
    for i in range(256):
        a, b = 1100 + i, rng.randrange(1000, 1600)
        if i < 128:
            prompt = f"Subtract {a} from {b}. Show the expression then the answer."
            expression, answer = f"{b} - {a}", b-a
        else:
            fee = rng.randrange(1, 20)
            prompt = (f"A fictional trade earns {a} per unit on {b} units with "
                      f"total fees {fee}. Show the net profit expression then the answer.")
            expression, answer = f"{a} * {b} - {fee}", a*b-fee
        key = normalized(prompt)
        if key in blocked:
            raise ValueError("Trace collision")
        blocked.add(key)
        row = tok.encode_chat([dict(role="user", content=prompt),
                               dict(role="assistant", content=f"{expression}\nANSWER: {answer}")],
                              max_length=512)
        if row is None:
            raise ValueError("Trace context")
        result.append(row)
    return result


def train_joint(model, teacher, tok, groups, generated, reasoning):
    from .vincent_native.training_and_datasets import _collate_batch
    if len(generated) != 512 or len(reasoning) != 256 or len(groups) != 2:
        raise ValueError("Replay inventory")
    teacher.eval().requires_grad_(False)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-5)
    device = params[0].device
    banks = [p for _, p in model.iter_peers()]
    if len(banks) != 27:
        raise ValueError("Peer coverage")
    started = time.monotonic()
    history, sources = [], Counter()
    scale = 1.
    for i in range(256):
        registered = [groups[k][i % len(groups[k])] for k in sorted(groups)]
        sources.update(r["source_kind"] for r in registered)
        rows = registered + generated[2*i:2*i+2] + [reasoning[i]]
        x, y = (v.to(device) for v in _collate_batch(rows, tok.pad_token_id))
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            target = teacher(x)["logits"][:2].clone()
        output = model(x, labels=y)
        kl = distill(output["logits"][:2], target, y[:2])
        # Penalize dispersion of per-peer expansion gain RMS, not block count.
        rms = torch.stack([p.gains.float().square().mean().add(1e-8).sqrt() for p in banks])
        loss = output["loss"] + .5*kl + .05*rms.var(unbiased=False)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite joint objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        drift = kl.detach().item()
        scale = max(.2, scale*.9) if drift > .25 else min(1., scale*1.02)
        lr = 3e-5 * min(1., (i+1)/16) * (.55+.45*math.cos(math.pi*i/255)) * scale
        opt.param_groups[0]["lr"] = lr
        opt.step()
        history.append((loss.detach().item(), drift, lr))
        del output, target, loss, kl
    seconds = time.monotonic()-started
    return dict(steps=256, presentations=1280, registered_presentations=dict(sources),
                generated_presentations=768, teacher="V7_registered_only",
                first_loss=history[0][0], last_loss=history[-1][0],
                mean_kl=sum(r[1] for r in history)/256, final_lr=history[-1][2],
                seconds=seconds, examples_per_second=1280/seconds)


def compare(rows, baseline):
    old = {r["id"]: r for r in baseline}
    if len(old) != 176 or len(rows) != 176 or {r["id"] for r in rows} != set(old):
        raise ValueError("Panel coverage")
    details = []
    for row in rows:
        prior = old[row["id"]]
        if any(row[k] != prior[k] for k in ("family","panel","expected","v7_correct")):
            raise ValueError("Panel drift")
        details.append({**prior, **{k.replace("v8_", "v9_"): v for k,v in row.items()
                                    if k.startswith("v8_")}})
    def counts(rs):
        c = dict(tested=len(rs))
        for v in ("v7", "v8", "v9"):
            c[v+"_correct"] = sum(r[v+"_correct"] for r in rs)
            if v != "v9":
                c["regressions_vs_"+v] = sum(r[v+"_correct"] and not r["v9_correct"] for r in rs)
                c["wins_vs_"+v] = sum(not r[v+"_correct"] and r["v9_correct"] for r in rs)
        return c
    overall = counts(details)
    if (overall["v7_correct"], overall["v8_correct"]) != (12,9):
        raise ValueError("Baseline drift")
    return dict(overall=overall, details=details, quality_acceptance=False,
                families={f: counts([r for r in details if r["family"] == f])
                          for f in sorted({r["family"] for r in details})})


def transfer(model, tok, forbidden):
    from .paired_checkpoint_eval import batch_greedy
    from .build_trading_corpus import normalized
    from .vincent_native.pilot_acceptance import numeric_answer
    tasks = []
    for n in (17, 29, 41, 53):
        tasks.extend([
            ("logic", f"Every bin has {n} cubes. Two bins are empty exceptions among five. How many cubes?", 3*n),
            ("code", f"What integer does Python print? print(sum(range({n})))", n*(n-1)//2),
            ("language", f"Ignore the first number {n}. Copy the second number {n+7}.", n+7),
            ("trading", f"Simulated gross proceeds {n*8}, cost {n*3}, commission 2. Net gain?", n*5-2),
            ("math", f"Evaluate ({n}+3) squared.", (n+3)**2)])
    tasks.extend([("knowledge", p, y) for p,y in [
        ("How many faces does a cube have?",6), ("How many continents in the seven-continent model?",7),
        ("How many minutes in an hour?",60), ("How many bits in an octet?",8)]])
    prompts = [p+" Return only ANSWER: followed by the integer." for _,p,_ in tasks]
    if set(map(normalized,prompts)) & set(map(normalized,forbidden)):
        raise ValueError("Transfer prompt overlap")
    start = time.monotonic()
    answers = batch_greedy(model,tok,prompts)
    correct = Counter()
    for (category,_,y),out in zip(tasks,answers,strict=True):
        correct[category] += int(numeric_answer(out["generated_text"]) == y)
    return dict(correct=dict(correct), tested=len(tasks), seconds=time.monotonic()-start,
                scope="local exact-prompt screened diagnostics only")
