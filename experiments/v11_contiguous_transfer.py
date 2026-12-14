"""Three-seed controlled V11 transfer experiment on the V10 modular task.

The source is intentionally trained on all triples, including those withheld
from the student. Student training, adapter fitting and distillation see only
the seen split; the held split is evaluated once per condition. Source is
synthetic and frozen, not a proprietary or production checkpoint. Source
readout is excluded from both contiguous conditions. Compare same student
initialization, stage-2 example stream, steps and held IDs. Random contiguous
control matches architecture/parameter count; distillation uses source logits
only for seen prompts. Report paired counts, not claims of real-model transfer.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import torch
import v10_bridge_alignment as v10
from vincent.neural_fusion.v11_contiguous import ContiguousFusion

CONDITIONS = ("student_only", "isolated_aligned", "contiguous_trained",
              "contiguous_random", "seen_distillation")
SEEDS = (0, 1, 2)


def sha_tensors(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        t = tensor.detach().cpu().contiguous()
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def counts(a, b):
    return dict(wins=int((a & ~b).sum()), losses=int((~a & b).sum()))


def run(seed, source_steps, student_steps, adapt_steps):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    random.seed(seed)
    start = time.monotonic()
    seen, held = v10.build_split(seed, 0.25)
    assert not set(seen).intersection(held)
    assert len(seen) + len(held) == 3 * v10.P**2
    xh, yh = v10.fixed_eval(held, v10.EVAL_TEMPLATES, seed + 2)
    xs, ys = v10.fixed_eval(seen, v10.TRAIN_TEMPLATES, seed + 3)
    source = v10.TinyLM(64, 512)
    v10.train(source, source_steps, 3e-3, seen + held,
              v10.TRAIN_TEMPLATES + v10.EVAL_TEMPLATES, seed + 1)
    source.eval().requires_grad_(False)
    source_hash = sha_tensors(source)
    source_vec = v10.accuracy_vector(source, xh, yh)

    torch.manual_seed(seed + 10)
    student = v10.TinyLM(48, 96)
    v10.train(student, student_steps, 3e-3, seen, v10.TRAIN_TEMPLATES, seed + 4)
    stage1 = v10.accuracy_vector(student, xh, yh)
    anchor_x, _ = v10.fixed_eval(seen, v10.TRAIN_TEMPLATES, seed + 7)
    torch.manual_seed(seed + 20)
    random_source = v10.TinyLM(64, 512).eval().requires_grad_(False)
    results, vectors = {}, {}
    for name in CONDITIONS:
        torch.manual_seed(seed + 100)
        graft = None
        if name.startswith("contiguous"):
            m = ContiguousFusion(student, source if name.endswith("trained") else random_source)
            frozen_hash = sha_tensors(m.source_path)
            assert all(not p.requires_grad for p in m.source_path.parameters())
            assert not hasattr(m.source_path, "head")
            bridge = [m.gain, *m.bridge.parameters()]
            groups = [{"params": list(m.student.parameters()), "lr": 1e-3},
                      {"params": bridge, "lr": 3e-3}]
        else:
            m = v10.clone(student)
            groups = None
            if name == "isolated_aligned":
                graft = v10.attach(m, source, "anchor_io", seed, anchor_x)
                groups = [{"params": [p for n,p in m.named_parameters() if p.requires_grad and not n.startswith("graft.")], "lr": 1e-3},
                          {"params": [p for n,p in m.named_parameters() if p.requires_grad and n.startswith("graft.")], "lr": 3e-3}]
        # Identical minibatch seed and seen-only data for every condition.
        v10.train(m, adapt_steps, 1e-3, seen, v10.TRAIN_TEMPLATES, seed + 8,
                  groups=groups, parent=source if name == "seen_distillation" else None,
                  kl_w=1.0 if name == "seen_distillation" else 0.0)
        vec = v10.accuracy_vector(m, xh, yh)
        vectors[name] = vec
        r = dict(correct=int(vec.sum()), seen_correct=int(v10.accuracy_vector(m,xs,ys).sum()),
                 trainable=sum(p.numel() for p in m.parameters() if p.requires_grad))
        if isinstance(m, ContiguousFusion):
            assert sha_tensors(m.source_path) == frozen_hash
            with m.without_source():
                ablated = v10.accuracy_vector(m, xh, yh)
            assert torch.equal(vec, v10.accuracy_vector(m,xh,yh))
            r.update(frozen_exact=True, ablated_correct=int(ablated.sum()),
                     ablation=counts(vec,ablated), gain=float(m.gain.detach()))
        elif graft is not None:
            with v10.gains_zeroed([graft]):
                ablated = v10.accuracy_vector(m,xh,yh)
            assert torch.equal(vec,v10.accuracy_vector(m,xh,yh))
            r.update(ablated_correct=int(ablated.sum()),ablation=counts(vec,ablated))
        results[name] = r
    assert sha_tensors(source) == source_hash
    for name in CONDITIONS:
        results[name]["vs_student"] = counts(vectors[name], vectors["student_only"])
    results["contiguous_trained"]["vs_random"] = counts(vectors["contiguous_trained"],vectors["contiguous_random"])
    # Canonical task identities and per-item paired correctness retained.
    return dict(seed=seed, held_items=len(held), seen_items=len(seen),
                source_correct=int(source_vec.sum()), source_strong=int(source_vec.sum()) >= math.ceil(0.8*len(held)),
                stage1_correct=int(stage1.sum()), held_ids=["%d:%d:%d"%tuple(t) for t in held],
                correctness={k: [int(x) for x in v.tolist()] for k,v in vectors.items()},
                conditions=results, seconds=round(time.monotonic()-start,3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-steps", type=int, default=3000, choices=(3000,))
    p.add_argument("--student-steps", type=int, default=1500, choices=(1500,))
    p.add_argument("--adapt-steps", type=int, default=1000, choices=(1000,))
    args=p.parse_args()
    result=run(args.seed,args.source_steps,args.student_steps,args.adapt_steps)
    with args.out.open("x") as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
    print("V11_RESULT",json.dumps({k:v for k,v in result.items() if k not in ("held_ids","correctness")},sort_keys=True,allow_nan=False))


if __name__ == "__main__":
    main()
