"""Read-only native counterfactual representation and gradient diagnosis.

No optimizer, no promotion, no sealed data. Private execution only. Synthetic
fixtures test the measurement contracts, not actual model quality.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import resource
import time

from .durable_pair_design import PairRow, pair_indices, diagnostics
from .supervised_native import encode_rows

TOTAL = 617426443
SKILLS = ("arithmetic", "logic", "instruction", "trading")
SEED = 19127831
GIB = 1024**3


def fresh_pairs():
    """New diagnostic-only operands/templates, disjoint from prior 20k-30k pool."""
    import hashlib
    rng = random.Random(SEED)
    rows = []
    for skill in SKILLS:
        for a in rng.sample(range(41000, 42000), 2):
            b = rng.randint(3, 9)
            key = hashlib.sha256(f"upstream:{skill}:{a}:{b}".encode()).hexdigest()
            for truth in (True, False):
                if skill == "arithmetic":
                    c = a + b + (-2 if truth else 2)
                    prompt = f"Is the sum of {a} and {b} greater than {c}?"
                    expected = a + b > c
                elif skill == "logic":
                    left, right = (a, a+b) if truth else (a+b, a)
                    prompt = f"Two numbers are {left} on the left and {right} on the right. Is the left smaller?"
                    expected = left < right
                elif skill == "instruction":
                    code = "Y" if truth else "N"
                    prompt = f"Identifier {a}. Output the code inside parentheses ({code})."
                    expected = code == "Y"
                else:
                    entry, exit_ = (a, a+b+2) if truth else (a+b+2, a)
                    prompt = f"Hypothetical trade opened at {entry}, closed at {exit_}, fee {b}. Is net profit positive?"
                    expected = exit_ - entry - b > 0
                if expected is not truth:
                    raise ValueError("oracle")
                prompt += " Answer only Y or N."
                rows.append(PairRow(skill, hashlib.sha256(prompt.encode()).hexdigest(),
                                    key, prompt, "Y" if truth else "N"))
    pair_indices(rows)
    return rows


def pair_separation(rows, values):
    """Relative L2 distance of matched rows; report per skill, no vectors."""
    import torch
    if values.ndim != 2 or values.shape[0] != len(rows) or not torch.isfinite(values).all():
        raise ValueError("feature coverage")
    result = {}
    pairs = pair_indices(rows)
    for label in ("overall", *SKILLS):
        pick = [(i,j) for i,j in pairs if label == "overall" or rows[i].skill == label]
        if not pick:
            continue
        a,b = values[[i for i,j in pick]], values[[j for i,j in pick]]
        gap = (a-b).norm(dim=-1)
        rel = gap / (.5*(a.norm(dim=-1)+b.norm(dim=-1))).clamp_min(1e-12)
        result[label] = dict(pairs=len(pick), identical=int((gap==0).sum()),
                             mean_relative_distance=float(rel.mean()))
    return result


def gates(logit, top_k):
    """Match the native router's sigmoid/softmax/top-k gate, not a new router."""
    import torch
    if logit.ndim != 1 or not logit.numel() or not torch.isfinite(logit).all():
        raise ValueError("router logits")
    if logit.numel() == 1:
        return logit.sigmoid()
    prob = logit.softmax(dim=-1)
    if top_k < logit.numel():
        v,i = prob.topk(top_k)
        mask = torch.zeros_like(prob).scatter_(-1,i,v)
        return mask / mask.sum().clamp_min(1e-8)
    return prob


def gradient_summary(vectors):
    """Pairwise cross-skill cosine; zero norms are undefined, never counted as agreement."""
    import torch
    import itertools
    if not vectors or any(v.ndim != 1 or not torch.isfinite(v).all() for v in vectors.values()):
        raise ValueError("gradient coverage")
    if len({v.shape for v in vectors.values()}) != 1:
        raise ValueError("gradient shape")
    norms = {k:float(v.norm()) for k,v in vectors.items()}
    cos = {}
    for a,b in itertools.combinations(vectors,2):
        den = norms[a]*norms[b]
        cos[a+"__"+b] = None if den == 0 else max(-1.,min(1.,float(torch.dot(vectors[a],vectors[b]))/den))
    finite = [v for v in cos.values() if v is not None]
    return dict(norms=norms, cosines=cos, comparisons=len(finite),
                conflicts=sum(v<0 for v in finite), undefined=len(cos)-len(finite))


def run(deadline, row):
    from experiments.v9b_round7_pilot.admit import private, VOLUME, require
    private()
    from experiments.v9b_round7_pilot.runtime import preflight
    row["stage"] = "PREFLIGHT"
    threads = preflight()
    require(threads == 4, "CPU threads")
    import torch
    import torch.nn.functional as F
    from bridge.private_v9b_bundle import PARENT, inventory
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint, PeerBlockBank
    from experiments.vincent_b.convert import promote_disposable
    from experiments.v9b_engine.resources import available_memory
    from experiments.v9b_engine.workload import tensors
    def guard(ram=GIB):
        require(time.monotonic() < deadline and available_memory() >= ram, "CPU budget")
    row["stage"] = "PARENT"
    before = inventory(VOLUME)
    require(len(before)==16, "parent inventory")
    guard(6*GIB)
    model,tok,_ = restore_expanded_checkpoint(VOLUME/PARENT)
    require(len(model.peer_ids)==27 and sum(len(p.blocks) for _,p in model.iter_peers()
             if isinstance(p,PeerBlockBank))==56 and sum(p.numel() for p in model.parameters())==73586059,
             "parent topology")
    guard(TOTAL*4+GIB)
    conversion = promote_disposable(model)
    require(conversion["total"]==TOTAL and len(list(model.parameters()))==520, "full native topology")
    model.eval().requires_grad_(False)
    fingerprint = (tensors(model.named_parameters()),tensors(model.named_buffers()))
    row.update(actual_model=True, full_parameters=TOTAL, threads=threads,
               native_banks=27, expansion_blocks=56)
    rows = fresh_pairs()
    encoded = encode_rows(tok,rows,model.max_seq_len)
    prompts = [a[:-3] for a in encoded]
    y,n = tok.encode("Y"),tok.encode("N")
    require(len(y)==len(n)==1 and y!=n, "answer token identity")
    y,n = y[0],n[0]
    require(all(p==tok.encode(tok.render_chat([{"role":"user","content":r.prompt}],
                add_generation_prompt=True)) for r,p in zip(rows,prompts,strict=True)), "causal boundary")
    row["tokenization"] = dict(rows=len(rows), pairs=len(pair_indices(rows)),
         identical_pair_prompts=sum(prompts[i]==prompts[j] for i,j in pair_indices(rows)),
         different_token_lengths=sum(len(prompts[i])!=len(prompts[j]) for i,j in pair_indices(rows)),
         single_token_labels=True)
    require(row["tokenization"]["identical_pair_prompts"]==0, "token collision")
    row["stage"] = "REPRESENTATION"
    captures = {}
    handles = []
    def capture(name, transform):
        def hook(mod, args, out):
            if name in captures:
                raise ValueError("duplicate hook")
            captures[name] = transform(out).detach().cpu().clone()
        return hook
    handles.append(model.embed.register_forward_hook(capture("embedding",lambda z:z[0,-1])))
    for i,layer in enumerate(model.layers):
        handles.append(layer.register_forward_hook(capture("layer_"+str(i),lambda z:z[0][0,-1])))
        handles.append(layer.router.register_forward_hook(capture("router_"+str(i),
            lambda z, k=layer.top_k:gates(z[0,-1],k))))
    handles.append(model.final_norm.register_forward_hook(capture("final",lambda z:z[0,-1])))
    feature_rows = {}
    predictions=[]; restricted=[]; complete=[]; margins=[]
    stop={tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
    expected_keys = {"embedding","final"}|{"layer_"+str(i) for i in range(len(model.layers))}|{"router_"+str(i) for i in range(len(model.layers))}
    try:
        with torch.no_grad():
            for i,p in enumerate(prompts):
                guard()
                captures.clear()
                z=model(torch.tensor([p]))["logits"][0,-1]
                require(set(captures)==expected_keys and torch.isfinite(z).all(),"layer and logit coverage")
                for key,val in captures.items():
                    feature_rows.setdefault(key,[]).append(val)
                first=int(z.argmax())
                predictions.append("Y" if first==y else "N" if first==n else "OTHER")
                restricted.append("Y" if float(z[y])>float(z[n]) else "N")
                margins.append(float(z[y]-z[n]))
    finally:
        for h in handles:h.remove()
    with torch.no_grad():
        for r,p,pred in zip(rows,prompts,predictions,strict=True):
            guard()
            # Unrestricted argmax at correct first token, then unrestricted stop.
            if pred != r.answer:
                complete.append(False)
            else:
                a=y if pred=="Y" else n
                z=model(torch.tensor([p+[a]]))["logits"][0,-1]
                require(torch.isfinite(z).all(),"termination logits")
                complete.append(int(z.argmax()) in stop)
    row["output"]=diagnostics(rows,predictions,complete,restricted)
    row["output"]["mean_signed_label_margin"]=sum(m if r.answer=="Y" else -m
                      for r,m in zip(rows,margins,strict=True))/len(rows)
    row["representation"]={k:pair_separation(rows,torch.stack(v)) for k,v in feature_rows.items()}
    row["stage"]="GRADIENT_CONFLICT"
    # The very same pairs are a diagnostic probe, not train/acceptance data.
    # Cross-skill mean first-token CE gradients by head and each actual router.
    named={"head":model.lm_head.weight}
    named.update({"router_"+str(i):layer.router.weight for i,layer in enumerate(model.layers)})
    for p in named.values():p.requires_grad_(True)
    group_grad={k:{} for k in named}
    for skill in SKILLS:
        ids=[i for i,r in enumerate(rows) if r.skill==skill]
        accum={k:torch.zeros_like(p) for k,p in named.items()}
        for i in ids:
            guard(2*GIB)
            z=model(torch.tensor([prompts[i]]))["logits"][0,-1]
            target=torch.tensor([y if rows[i].answer=="Y" else n])
            loss=F.cross_entropy(z.unsqueeze(0),target)
            grad=torch.autograd.grad(loss,tuple(named.values()),allow_unused=False)
            for (key,g) in zip(named,grad,strict=True):
                require(torch.isfinite(g).all(),"nonfinite gradient")
                accum[key].add_(g.detach()/len(ids))
        for key,g in accum.items():group_grad[key][skill]=g.flatten()
    row["gradient_conflict"]={k:gradient_summary(v) for k,v in group_grad.items()}
    model.requires_grad_(False)
    row["stage"]="INTEGRITY"
    require(all(p.grad is None for p in model.parameters()),"no accumulated gradients")
    require((tensors(model.named_parameters()),tensors(model.named_buffers()))==fingerprint and inventory(VOLUME)==before,
            "read-only parent unchanged")
    row.update(parent_unchanged=True, status="COMPLETE", stage="COMPLETE")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("receipt",type=Path)
    p.add_argument("deadline",type=float)
    a=p.parse_args()
    row=dict(status="HOLD",stage="PRIVATE",actual_model=False,optimizer_steps=0,
             checkpoint_committed=False,promotion_allowed=False,acceptance_opened=False)
    t=time.monotonic()
    try:run(a.deadline,row)
    except Exception as exc:row["status"]="HOLD_"+row["stage"]+"_"+type(exc).__name__
    finally:
        row.update(elapsed_s=time.monotonic()-t,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        with a.receipt.open("x") as f:json.dump(row,f,sort_keys=True,allow_nan=False)


if __name__=="__main__":main()
