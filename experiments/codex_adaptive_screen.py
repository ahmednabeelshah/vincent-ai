"""Public deterministic bank routing screening, not evidence about native V9B."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import statistics
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from vincent.research.codex_adaptive.fusion import route_banks, dispatch_banks, fit_ridge_alignment
from vincent.research.codex_adaptive.utilization import parameter_inventory
from vincent.research.codex_adaptive.learning import verified_transfer_loss, project_retention_gradients

SEEDS = (31415, 92653, 58979)
STEPS = 160
BATCH = 96
K = 2


class Bank(torch.nn.Module):
    """Fixed public exact rule for one domain; no private models."""
    def __init__(self, domain):
        super().__init__()
        self.domain = domain
        self.calls = 0
        self.rows = 0

    def forward(self, x):
        self.calls += 1
        self.rows += x.numel() // x.shape[-1]
        score = 3 * x[..., self.domain]
        return torch.stack((-score, score, torch.zeros_like(score), torch.zeros_like(score)), dim=-1)


def fixture(seed, n, shift=1.0):
    g = torch.Generator().manual_seed(seed)
    domain = torch.randint(4, (n,), generator=g)
    data = torch.randn(n, 4, generator=g) * shift
    labels = (data[torch.arange(n), domain] > 0).long()
    ctx = F.one_hot(domain, 4).float()
    # Irrelevant context is genuinely independent, rather than leaking held-out labels.
    unrelated = F.one_hot(torch.randint(4, (n,), generator=g), 4).float()
    return data, labels, ctx, unrelated, domain


def metrics(router, banks, rows, real, fixed=False):
    x, y, ctx, unrelated, domain = rows
    start = time.process_time()
    with torch.no_grad():
        z = router(ctx if real else unrelated)
        if fixed:
            z = torch.zeros_like(z)
        dec = route_banks(z, enabled=True, top_k=K)
        before = sum(b.rows for b in banks)
        result = dispatch_banks(x, banks, dec, sparse=True, rowwise=True)[..., :2]
        calls = sum(b.rows for b in banks) - before
        match = result.argmax(-1) == y
        return {"correct": int(match.sum()), "n": len(y), "accuracy": float(match.float().mean()),
                "by_domain": [float(match[domain == i].float().mean()) for i in range(4)],
                "bank_rows": calls, "expected_bank_rows": len(y) * K,
                "inference_cpu_seconds": time.process_time()-start}


def trial(seed, real):
    torch.manual_seed(seed)
    banks = [Bank(j) for j in range(4)]
    router = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(router.parameters(), lr=0.03)
    x, y, ctx, unrelated, _ = fixture(seed + 1, BATCH * STEPS)
    start = time.process_time()
    for step in range(STEPS):
        sl = slice(step * BATCH, (step+1)*BATCH)
        dec = route_banks(router((ctx if real else unrelated)[sl]), enabled=True, top_k=K)
        prediction = dispatch_banks(x[sl], banks, dec, sparse=True, rowwise=True)[..., :2]
        loss = F.cross_entropy(prediction, y[sl]) + 0.01 * dec.aux_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    elapsed = time.process_time() - start
    train_rows = sum(b.rows for b in banks)
    test = metrics(router, banks, fixture(seed+2, 1024), real)
    ood = metrics(router, banks, fixture(seed+3, 1024, 2.5), real)
    assert train_rows == STEPS * BATCH * K
    assert test["bank_rows"] == test["expected_bank_rows"]
    assert ood["bank_rows"] == ood["expected_bank_rows"]
    return {"seed": seed, "arm": "task_context" if real else "irrelevant_context",
            "steps": STEPS, "bank_rows_train": train_rows,
            "router_parameters": parameter_inventory(router)["parameter_count"],
            "train_cpu_seconds": elapsed, "test": test, "ood": ood}


def alignment(seed):
    g = torch.Generator().manual_seed(seed)
    rotation, _ = torch.linalg.qr(torch.randn(6, 6, generator=g))
    train = torch.randn(256, 6, generator=g)
    test = torch.randn(512, 6, generator=g)
    src_train, src_test = train @ rotation, test @ rotation
    correct = fit_ridge_alignment(src_train, train, ridge=0.01)
    shuffled = fit_ridge_alignment(src_train, train[torch.randperm(len(train), generator=g)], ridge=0.01)
    labels = test[:, 0] > 0
    rows = []
    for name, representation in (("unaligned", src_test), ("paired_bridge", correct(src_test)),
                                 ("shuffled_bridge", shuffled(src_test))):
        rows.append({"seed": seed, "arm": name,
             "heldout_feature_mse": float(F.mse_loss(representation, test)),
             "heldout_answer_accuracy": float(((representation[:,0]>0)==labels).float().mean())})
    return rows


def transfer(seed, arm):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed+9)
    data = torch.randn(80*32, 2, 4, generator=gen)
    heldout = torch.randn(512, 2, 4, generator=gen)
    # Independent exact oracle: sign of a known expression; teacher not label source.
    def oracle(x):
        return (x[...,0] + 0.5*x[...,1] > 0).long()
    def teacher(x):
        h = torch.tanh(x)
        score = 2*(x[...,0] + 0.5*x[...,1])
        return torch.stack((-score,score), -1), h
    model = torch.nn.Sequential(torch.nn.Linear(4,4), torch.nn.Tanh(), torch.nn.Linear(4,2))
    opt = torch.optim.AdamW(model.parameters(), lr=0.025)
    start = time.process_time()
    for t in range(80):
        x = data[t*32:(t+1)*32]
        y = oracle(x)
        h = model[:2](x)
        logits = model[2](h)
        tl, th = teacher(x)
        # Execute all loss terms in every arm to control optimizer steps, examples,
        # model capacity and feature/logit forward calls. Backward graph is matched.
        answer = torch.ones_like(y, dtype=torch.bool)
        verified = torch.ones(len(x), dtype=torch.bool)
        ce, _ = verified_transfer_loss(logits, y, answer, verified)
        kd, _ = verified_transfer_loss(logits, y, answer, verified,
                   teacher_logits=tl, logit_weight=1.0, token_identity_verified=True)
        feat, _ = verified_transfer_loss(logits, y, answer, verified,
                   student_hidden=h, teacher_hidden=th, feature_weight=1.0, feature_mode="mse")
        loss = ce + (0.3 if arm=="logit" else 0.0)*(kd-ce) + (0.3 if arm=="representation" else 0.0)*(feat-ce)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    elapsed = time.process_time()-start
    with torch.no_grad():
        def test(x):
            hits = model(x).argmax(-1) == oracle(x)
            return {"token_exact":float(hits.float().mean()), "row_exact":float(hits.all(-1).float().mean())}
        return {"seed":seed,"arm":arm,"steps":80,"parameters":parameter_inventory(model)["parameter_count"],
                "train_cpu_seconds":elapsed,"heldout":test(heldout),"shifted":test(2.5*heldout)}


def conflict(seed, protected):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed+12)
    x = torch.randn(96, 2, generator=gen)
    heldout = torch.randn(512,2,generator=gen)
    # Intentional task conflict in one shared feature; no claim that native has this geometry.
    retention = x[:,0] > 0
    acquire = x[:,1] - x[:,0] > 0
    model = torch.nn.Linear(2,2,bias=False)
    opt = torch.optim.SGD(model.parameters(),lr=0.05)
    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x),retention.long()).backward()
        opt.step()
    before = float((model(heldout).argmax(-1)==(heldout[:,0]>0)).float().mean())
    start = time.process_time()
    conflict_steps = 0
    for _ in range(50):
        # Both arms compute both gradients with identical task exposures.
        gr = torch.autograd.grad(F.cross_entropy(model(x),retention.long()),model.weight)[0]
        ga = torch.autograd.grad(F.cross_entropy(model(x),acquire.long()),model.weight)[0]
        grads,stats = project_retention_gradients({"weight":ga},{"weight":gr},{"weight":"core"},enabled=protected)
        conflict_steps += int(stats["core"]["conflict"])
        opt.zero_grad(set_to_none=True)
        model.weight.grad = grads["weight"] + 0.2*gr
        opt.step()
    elapsed = time.process_time()-start
    return {"seed":seed,"arm":"protected" if protected else "replay_control","updates":50,
            "conflict_steps":conflict_steps,"parameters":4,"cpu_seconds":elapsed,
            "retention_before":before,
            "retention_after":float((model(heldout).argmax(-1)==(heldout[:,0]>0)).float().mean()),
            "acquisition_after":float((model(heldout).argmax(-1)==(heldout[:,1]-heldout[:,0]>0)).float().mean())}


def summarize(rows):
    deltas = [rows[i]["test"]["accuracy"] - rows[i+1]["test"]["accuracy"]
              for i in range(0, len(rows), 2)]
    ood = [rows[i]["ood"]["accuracy"] - rows[i+1]["ood"]["accuracy"]
           for i in range(0, len(rows), 2)]
    # n=3 seed-level summary, not pooled token-level confidence interval.
    return {"test_delta_mean": statistics.mean(deltas), "test_delta_seed_sd": statistics.stdev(deltas),
            "ood_delta_mean": statistics.mean(ood), "ood_delta_seed_sd": statistics.stdev(ood),
            "all_seeds_positive": all(d > 0 for d in deltas+ood)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from vincent.research.codex_adaptive import fusion, learning
    identities = {Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "fusion.py": hashlib.sha256(Path(fusion.__file__).read_bytes()).hexdigest(),
                  "learning.py": hashlib.sha256(Path(learning.__file__).read_bytes()).hexdigest()}
    report = {"scope": "PUBLIC_SYNTHETIC_ONLY", "head_sha": os.getenv("GITHUB_SHA"),
              "run_id": os.getenv("GITHUB_RUN_ID"), "source_sha256": identities,
              "fixture": "independent-generated-domain-sign-v1", "torch": torch.__version__,
              "seeds": SEEDS, "routing": [], "alignment": [], "transfer": [], "conflict": [],
              "native_candidate_eligible": False, "complete": False,
              "limitations": "Prerequisite mechanism screens only. Routing specialization is constructed; OOD is amplitude shift, not real tasks. No native weights, coding or retention evidence."}
    destination = Path(a.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    def save():
        report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        tmp = destination.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(destination)
    save()
    for seed in SEEDS:
        for real in (True,False):
            report["routing"].append(trial(seed,real)); save()
        report["alignment"].extend(alignment(seed)); save()
        for arm in ("answers","logit","representation"):
            report["transfer"].append(transfer(seed,arm)); save()
        for protected in (False,True):
            report["conflict"].append(conflict(seed,protected)); save()
    report["summary"] = summarize(report["routing"])
    report["complete"] = True
    save()
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result)

if __name__ == "__main__":
    main()
