"""V10 controlled mechanism experiment: does a grafted pretrained block transfer?

The experiment reproduces the V7 to V9B fusion pattern at toy scale on CPU
and isolates the bridge-initialisation and training-regime variables.

Task: modular arithmetic (add, subtract, multiply mod P) written in varied
templates with paraphrased operation words and filler tokens. Each prompt
needs operation identification, operand extraction and computation.

* Source: an independently initialised transformer (its own width,
  embedding and basis) trained on every (op, a, b) triple. It stands in for
  a pretrained peer that holds knowledge in its FFN.
* Student: a narrower transformer trained on only ``coverage`` of the
  triples (the V7 analogue). It cannot know the held-out triples.
* Stage 2: the source FFN (frozen) is grafted beside the student FFN through
  in and out bridges and a gain, exactly as ``HeterogeneousPeerBranch`` does,
  and training continues on the same limited data. Any held-out gain must
  come from the source block.

Conditions (stage 2, same stage-1 student per seed):
  no_graft            continue training without a graft
  no_graft_aux        same, plus operation and operand auxiliary heads
  graft_random        random orthonormal bridges
  graft_svd           repo spectral_bridge_basis (the V7 to V9B method)
  graft_svd_v9b       spectral bridges plus the V9B regime (lr x1/15, gain 5e-4, KL x4 to parent)
  graft_anchor_emb    v10 anchor bridges fitted on shared token embeddings
  graft_anchor_act    v10 anchor bridges fitted on paired activations of unlabeled prompts
  graft_anchor_act_aux  anchor_act plus auxiliary heads
  graft_anchor_io     follow-up: in-bridge fitted on mid residuals, out-bridge fitted from the source
                      expert output to the student's own FFN output (both interfaces aligned)
  *_replace           follow-up: the student FFN is switched off so the grafted block must carry
                      the computation (forced use), with gain 1

Metrics on held-out triples rendered with unseen templates: answer accuracy,
the same with the graft gain zeroed (causal contribution), and paired exact
McNemar tests against no_graft.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from math import comb

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vincent.neural_fusion.vincent_native.alignment_and_compression import spectral_bridge_basis  # noqa: E402
from vincent.neural_fusion.v10_fusion import (  # noqa: E402
    ReasoningAuxHeads, align_peer_branch, bridge_alignment_report, cosine_lr, gains_zeroed,
)

torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

P = 23
OPS = ("add", "sub", "mul")
OP_WORDS = {"add": ["plus", "sum", "combine"], "sub": ["minus", "less", "remove"], "mul": ["times", "product", "scale"]}
FILLERS = ["what", "is", "the", "of", "and", "value", "please", "find", "result", "compute", "tell", "me"]
SPECIAL = ["<q>", "<pad>"]
VOCAB = SPECIAL + [str(i) for i in range(P)] + [w for ws in OP_WORDS.values() for w in ws] + FILLERS
TOK = {t: i for i, t in enumerate(VOCAB)}
L = 9
# Templates: sequences of slot names. 'A' and 'B' are operands (A before B), 'O' the op word, 'F' filler.
TRAIN_TEMPLATES = [
    "F F A O B F F F", "A O B F F F F F", "F F F F A O B F", "O A B F F F F F",
    "F A F O F B F F", "F F O F A B F F",
]
EVAL_TEMPLATES = ["F F F A F F O B", "F O F F F A F B", "A F F F O F F B"]


def answer(op, a, b):
    return (a + b) % P if op == "add" else (a - b) % P if op == "sub" else (a * b) % P


def render(op, a, b, template, rng):
    toks, tags = ["<q>"], [0]
    for slot in template.split():
        if slot == "A":
            toks.append(str(a)); tags.append(1)
        elif slot == "B":
            toks.append(str(b)); tags.append(2)
        elif slot == "O":
            toks.append(rng.choice(OP_WORDS[op])); tags.append(0)
        else:
            toks.append(rng.choice(FILLERS)); tags.append(0)
    return [TOK[t] for t in toks], tags


def build_split(seed, coverage):
    rng = random.Random(seed)
    triples = [(o, a, b) for o in range(3) for a in range(P) for b in range(P)]
    rng.shuffle(triples)
    k = int(len(triples) * coverage)
    return triples[:k], triples[k:]


def make_batch(triples, templates, rng, n):
    xs, ys, ops, tags = [], [], [], []
    for _ in range(n):
        o, a, b = triples[rng.randrange(len(triples))]
        ids, tg = render(OPS[o], a, b, rng.choice(templates), rng)
        xs.append(ids); tags.append(tg); ys.append(answer(OPS[o], a, b)); ops.append(o)
    return torch.tensor(xs), torch.tensor(ys), torch.tensor(ops), torch.tensor(tags)


def fixed_eval(triples, templates, seed):
    rng = random.Random(seed)
    xs, ys = [], []
    for o, a, b in triples:
        ids, _ = render(OPS[o], a, b, templates[rng.randrange(len(templates))], rng)
        xs.append(ids); ys.append(answer(OPS[o], a, b))
    return torch.tensor(xs), torch.tensor(ys)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__(); self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate = nn.Linear(d, h, bias=False); self.up = nn.Linear(d, h, bias=False); self.down = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Graft(nn.Module):
    """HeterogeneousPeerBranch analogue: in_bridge -> frozen source norm+FFN -> out_bridge -> norm -> gain."""

    def __init__(self, d_student, source_norm, source_ffn, gain=0.25):
        super().__init__()
        d_src = source_ffn.gate.in_features
        self.in_bridge = nn.Linear(d_student, d_src, bias=False)
        self.out_bridge = nn.Linear(d_src, d_student, bias=False)
        self.expert_norm = source_norm
        self.expert = source_ffn
        for p in list(self.expert.parameters()) + list(self.expert_norm.parameters()):
            p.requires_grad_(False)
        self.branch_norm = RMSNorm(d_student)
        self.gain = nn.Parameter(torch.tensor(float(gain)))

    def forward(self, h):
        z = self.in_bridge(h)
        return self.gain * self.branch_norm(self.out_bridge(self.expert(self.expert_norm(z))))


class TinyLM(nn.Module):
    def __init__(self, d, ffn, heads=4):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        self.n1 = RMSNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = RMSNorm(d)
        self.ffn = SwiGLU(d, ffn)
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, P)
        self.graft = None
        self.replace_ffn = False

    def residual_mid(self, x):
        h = self.emb(x) + self.pos
        a = self.n1(h)
        return h + self.attn(a, a, a, need_weights=False)[0]

    def forward(self, x, return_hidden=False):
        h = self.residual_mid(x)
        delta = self.ffn(self.n2(h)) if not self.replace_ffn else torch.zeros_like(h)
        if self.graft is not None:
            delta = delta + self.graft(h)
        h = h + delta
        logits = self.head(self.nf(h[:, 0]))
        return (logits, h) if return_hidden else logits


def train(model, steps, lr, data, templates, seed, *, groups=None, aux=None, parent=None, kl_w=0.0, aux_w=0.3, batch=128):
    rng = random.Random(seed)
    params = groups if groups is not None else [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    if aux is not None and groups is None:
        params.append({"params": list(aux.parameters()), "lr": lr})
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    base = [g["lr"] for g in opt.param_groups]
    model.train()
    for step in range(steps):
        mult = cosine_lr(step, steps, warmup=max(1, steps // 20))
        for g, b0 in zip(opt.param_groups, base):
            g["lr"] = b0 * mult
        x, y, o, tg = make_batch(data, templates, rng, batch)
        logits, h = model(x, return_hidden=True)
        loss = F.cross_entropy(logits, y)
        if aux is not None:
            out = aux(h, torch.ones_like(x, dtype=torch.bool))
            loss = loss + aux_w * ReasoningAuxHeads.loss(out, o, tg)
        if parent is not None and kl_w > 0:
            with torch.no_grad():
                pl = parent(x)
            loss = loss + kl_w * F.kl_div(F.log_softmax(logits / 2, -1), F.log_softmax(pl / 2, -1), log_target=True, reduction="batchmean") * 4
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
    model.eval()


@torch.no_grad()
def accuracy_vector(model, x, y):
    model.eval()
    return (model(x).argmax(-1) == y)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def clone(model):
    import copy
    return copy.deepcopy(model)


def attach(student, source, mode, seed, anchor_x):
    g = Graft(student.emb.embedding_dim, clone(source.n2), clone(source.ffn))
    with torch.no_grad():
        if mode == "random":
            gen = torch.Generator().manual_seed(seed + 5)
            for lin in (g.in_bridge, g.out_bridge):
                w = torch.randn(lin.weight.shape, generator=gen)
                q, _ = torch.linalg.qr(w if w.shape[0] >= w.shape[1] else w.T)
                lin.weight.copy_(q if w.shape[0] >= w.shape[1] else q.T)
        elif mode == "svd":
            src = g.expert
            in_basis, _ = spectral_bridge_basis(src.gate.weight, student.emb.embedding_dim, side="input", seed=seed)
            out_basis, _ = spectral_bridge_basis(src.down.weight, student.emb.embedding_dim, side="output", seed=seed + 1)
            g.in_bridge.weight.copy_(in_basis.T)
            g.out_bridge.weight.copy_(out_basis)
        elif mode == "anchor_emb":
            # Shared token strings: identical vocab here, so every token is an anchor.
            align_peer_branch(g, student.emb.weight.detach(), source.emb.weight.detach())
        elif mode == "anchor_act":
            # Paired activations on unlabeled prompts at the graft point (post-attention residual).
            hs = student.residual_mid(anchor_x).reshape(-1, student.emb.embedding_dim)
            hr = source.residual_mid(anchor_x).reshape(-1, source.emb.embedding_dim)
            align_peer_branch(g, hs, hr)
        elif mode == "anchor_io":
            # In-bridge: student mid residual -> source mid residual. Out-bridge: the source FFN's
            # output (through the frozen expert) -> the student's own FFN output on the same prompts.
            # Anchors are unlabeled prompts; only input text is shared.
            hs = student.residual_mid(anchor_x)[:, 0]
            hr = source.residual_mid(anchor_x)[:, 0]
            from vincent.neural_fusion.v10_fusion import anchor_bridge
            w_in, _ = anchor_bridge(hs, hr)
            g.in_bridge.weight.copy_(w_in.T)
            src_out = g.expert(g.expert_norm(hs @ w_in))
            stu_out = student.ffn(student.n2(student.residual_mid(anchor_x)))[:, 0]
            w_out, _ = anchor_bridge(src_out, stu_out)
            g.out_bridge.weight.copy_(w_out.T)
            # branch_norm would rescale the fitted output, so it is replaced by identity and the gain set to 1.
            g.branch_norm = nn.Identity()
            g.gain.fill_(1.0)
        else:
            raise ValueError(mode)
    student.graft = g
    return g


def alignment_quality(student, source, graft, anchor_x):
    with torch.no_grad():
        hs = student.residual_mid(anchor_x)[:, 0]
        hr = source.residual_mid(anchor_x)[:, 0]
        return bridge_alignment_report(graft.in_bridge.weight, hs, hr)


def run_seed(seed, args):
    t0 = time.time()
    torch.manual_seed(seed); random.seed(seed)
    seen, held = build_split(seed, args.coverage)
    everything = seen + held
    source = TinyLM(args.d_source, args.ffn_source)
    train(source, args.source_steps, 3e-3, everything, TRAIN_TEMPLATES + EVAL_TEMPLATES, seed + 1)
    xh, yh = fixed_eval(held, EVAL_TEMPLATES, seed + 2)
    xs, ys = fixed_eval(seen, TRAIN_TEMPLATES, seed + 3)
    source_acc = float(accuracy_vector(source, xh, yh).float().mean())

    torch.manual_seed(seed + 10)
    student = TinyLM(args.d_student, args.ffn_student)
    train(student, args.student_steps, 3e-3, seen, TRAIN_TEMPLATES, seed + 4)
    stage1 = {"held_acc": float(accuracy_vector(student, xh, yh).float().mean()),
              "seen_acc": float(accuracy_vector(student, xs, ys).float().mean())}

    pool = seen if args.anchor_pool == "seen" else everything
    anchor_x, _ = fixed_eval(random.Random(seed + 6).sample(pool, min(512, len(pool))), TRAIN_TEMPLATES, seed + 7)
    conditions = {}
    base_vec = None
    for name in args.conditions:
        m = clone(student)
        aux = ReasoningAuxHeads(args.d_student, 3, 2) if name.endswith("_aux") else None
        graft = None
        align = None
        groups = None
        lr = args.stage2_lr
        parent = None
        kl_w = 0.0
        if name.startswith("graft_"):
            mode = name.split("_", 1)[1].replace("_aux", "").replace("_v9b", "").replace("_replace", "")
            graft = attach(m, source, mode, seed, anchor_x)
            if name.endswith("_replace"):
                m.replace_ffn = True
                if mode != "anchor_io":
                    with torch.no_grad():
                        graft.gain.fill_(1.0)
            align = alignment_quality(m, source, graft, anchor_x)
            if name.endswith("_v9b"):
                with torch.no_grad():
                    graft.gain.fill_(5e-4)
                lr = args.stage2_lr / 15.0
                parent = clone(student); kl_w = 4.0
            else:
                bridge = [p for n_, p in m.named_parameters() if p.requires_grad and n_.startswith("graft.")]
                trunk = [p for n_, p in m.named_parameters() if p.requires_grad and not n_.startswith("graft.")]
                groups = [{"params": trunk, "lr": lr}, {"params": bridge, "lr": lr * args.bridge_lr_mult}]
                if aux is not None:
                    groups.append({"params": list(aux.parameters()), "lr": lr})
        zero_shot = None
        if graft is not None:
            zero_shot = float(accuracy_vector(m, xh, yh).float().mean())
        train(m, args.stage2_steps, lr, seen, TRAIN_TEMPLATES, seed + 8, groups=groups, aux=aux, parent=parent, kl_w=kl_w)
        vec = accuracy_vector(m, xh, yh)
        rec = {"held_acc": float(vec.float().mean()), "seen_acc": float(accuracy_vector(m, xs, ys).float().mean())}
        if graft is not None:
            rec["zero_shot_held_acc_after_attach"] = zero_shot
            rec["final_gain"] = float(graft.gain.detach())
            rec["alignment"] = align
            with gains_zeroed([graft]):
                rec["held_acc_gain_zeroed"] = float(accuracy_vector(m, xh, yh).float().mean())
            rec["causal_contribution"] = rec["held_acc"] - rec["held_acc_gain_zeroed"]
        if name == "no_graft":
            base_vec = vec
        if base_vec is not None and name != "no_graft":
            wins = int((vec & ~base_vec).sum()); losses = int((~vec & base_vec).sum())
            rec["vs_no_graft"] = {"wins": wins, "losses": losses, "mcnemar_exact_p": mcnemar_exact(wins, losses)}
        conditions[name] = rec
    return {"seed": seed, "source_held_acc": source_acc, "stage1": stage1, "conditions": conditions,
            "held_items": int(len(yh)), "seconds": time.time() - t0}


def summarize(runs, names):
    out = {}
    for n in names:
        vals = [r["conditions"][n]["held_acc"] for r in runs]
        mean = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1))
        rec = {"held_acc_mean": mean, "held_acc_sd": sd, "held_acc_per_seed": vals}
        if "causal_contribution" in runs[0]["conditions"][n]:
            cc = [r["conditions"][n]["causal_contribution"] for r in runs]
            rec["causal_contribution_mean"] = sum(cc) / len(cc)
            rec["alignment_mean_cosine"] = sum(r["conditions"][n]["alignment"]["mean_cosine"] for r in runs) / len(runs)
        if "vs_no_graft" in runs[0]["conditions"][n]:
            w = sum(r["conditions"][n]["vs_no_graft"]["wins"] for r in runs)
            l = sum(r["conditions"][n]["vs_no_graft"]["losses"] for r in runs)
            rec["pooled_vs_no_graft"] = {"wins": w, "losses": l, "mcnemar_exact_p": mcnemar_exact(w, l)}
        out[n] = rec
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--coverage", type=float, default=0.25)
    ap.add_argument("--d-source", type=int, default=64)
    ap.add_argument("--ffn-source", type=int, default=512)
    ap.add_argument("--d-student", type=int, default=48)
    ap.add_argument("--ffn-student", type=int, default=96)
    ap.add_argument("--source-steps", type=int, default=3000)
    ap.add_argument("--student-steps", type=int, default=1500)
    ap.add_argument("--stage2-steps", type=int, default=1500)
    ap.add_argument("--stage2-lr", type=float, default=1e-3)
    ap.add_argument("--bridge-lr-mult", type=float, default=3.0)
    ap.add_argument("--conditions", nargs="+", default=[
        "no_graft", "no_graft_aux", "graft_random", "graft_svd", "graft_svd_v9b",
        "graft_anchor_emb", "graft_anchor_act", "graft_anchor_act_aux"])
    ap.add_argument("--anchor-pool", choices=["all", "seen"], default="all",
                    help="Unlabeled prompts used as alignment anchors: all triples (inputs only) or the student's seen triples")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    runs = [run_seed(s, args) for s in args.seeds]
    result = {"schema": "vincent.v10.bridge_alignment_experiment.v1", "config": vars(args),
              "task": {"modulus": P, "ops": OPS, "train_templates": TRAIN_TEMPLATES, "eval_templates": EVAL_TEMPLATES},
              "runs": runs, "summary": summarize(runs, args.conditions)}
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w") as f:
            print(text, file=f)
    print(json.dumps(result["summary"], indent=1))
    return result


if __name__ == "__main__":
    main()
