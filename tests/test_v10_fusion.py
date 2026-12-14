import json
import os
import subprocess
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vincent.neural_fusion.v10_fusion import (  # noqa: E402
    ReasoningAuxHeads, align_peer_branch, anchor_bridge, bridge_alignment_report, cosine_lr,
    gains_zeroed, normalize_token_string, orthogonal_procrustes, shared_token_anchors,
    v10_loss, v10_param_groups,
)
from vincent.neural_fusion.v10_fresh_eval import FAMILIES, fresh_v10_tasks, key, score  # noqa: E402
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch  # noqa: E402
from vincent.neural_fusion.vincent_native.alignment_and_compression import spectral_bridge_basis  # noqa: E402


def test_anchor_bridge_recovers_linear_map():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(16, 24, generator=g)
    x = torch.randn(400, 16, generator=g)
    y = x @ w
    est, stats = anchor_bridge(x, y, ridge=1e-6)
    assert stats["r2"] > 0.999
    assert torch.allclose(est, w, atol=1e-2)


def test_orthogonal_procrustes_recovers_rotation():
    g = torch.Generator().manual_seed(1)
    q, _ = torch.linalg.qr(torch.randn(12, 12, generator=g))
    x = torch.randn(200, 12, generator=g)
    est = orthogonal_procrustes(x, x @ q)
    assert torch.allclose(est, q, atol=1e-4)


def test_shared_token_anchors_normalizes_markers():
    student = {"▁price": 3, "fee": 4, "<s>": 0, "alpha": 9}
    source = {"Ġprice": 10, "Fee": 11, "<s>": 1, "beta": 12}
    pairs = shared_token_anchors(student, source, exclude=["<s>"])
    assert pairs == [(3, 10), (4, 11)]
    assert normalize_token_string("##Fee") == "fee"


def _branch(d_model=12, d_src=20):
    spec = {"repo": "toy/peer", "revision": "0" * 40, "kind": "swiglu_expert", "in_dim": d_src, "out_dim": d_src, "mid_dim": 32}
    b = HeterogeneousPeerBranch(spec, d_model, use_int8=False)
    g = torch.Generator().manual_seed(2)
    b.load_peer_tensors({
        "gate_proj.weight": torch.randn(32, d_src, generator=g),
        "up_proj.weight": torch.randn(32, d_src, generator=g),
        "down_proj.weight": torch.randn(d_src, 32, generator=g),
    })
    return b


def test_align_peer_branch_beats_spectral_on_paired_anchors():
    torch.manual_seed(3)
    b = _branch()
    # Ground truth: source space is a fixed linear image of student space.
    true_map = torch.randn(12, 20)
    student = torch.randn(300, 12)
    source = student @ true_map + 0.01 * torch.randn(300, 20)
    before = bridge_alignment_report(b.in_bridge.weight, student, source)["mean_cosine"]
    stats = align_peer_branch(b, student, source)
    after = bridge_alignment_report(b.in_bridge.weight, student, source)["mean_cosine"]
    assert stats["in_r2"] > 0.99 and stats["anchors"] == 300
    assert after > 0.99 and after > before + 0.5
    # Forward still runs and gradients reach the bridges.
    out = b(torch.randn(2, 5, 12)) if b.forward.__code__.co_argcount == 2 else None
    if out is not None:
        out.sum().backward()
        assert b.in_bridge.weight.grad is not None


def test_spectral_bridge_is_not_functionally_aligned():
    # The repo's SVD-energy bridge ignores the student basis: its cosine with true source anchors is near zero.
    torch.manual_seed(4)
    gate = torch.randn(32, 20)
    basis, _ = spectral_bridge_basis(gate, 12, side="input")
    true_map = torch.randn(12, 20)
    student = torch.randn(300, 12)
    source = student @ true_map
    cos = bridge_alignment_report(basis.T, student, source)["mean_cosine"]
    assert abs(cos) < 0.35


def test_v10_loss_kl_only_on_replay_rows():
    torch.manual_seed(5)
    logits = torch.randn(4, 6, 11, requires_grad=True)
    parent = torch.randn(4, 6, 11)
    labels = torch.randint(0, 11, (4, 6))
    none = v10_loss(logits, labels, parent_logits=parent, replay_mask=torch.zeros(4, dtype=torch.bool))
    assert "kl_replay" not in none and torch.allclose(none["loss"], none["ce"])
    some = v10_loss(logits, labels, parent_logits=parent, replay_mask=torch.tensor([True, False, False, False]))
    assert "kl_replay" in some and float(some["loss"].detach()) > float(some["ce"])
    # KL equals zero when the replay row matches the parent exactly.
    same = v10_loss(parent.clone(), labels, parent_logits=parent, replay_mask=torch.ones(4, dtype=torch.bool))
    assert float(same["kl_replay"]) < 1e-6


def test_param_groups_split_and_freeze():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Linear(4, 4)
            self.in_bridge = nn.Linear(4, 4)
            self.gains = nn.Parameter(torch.zeros(2))
            self.expert = nn.Linear(4, 4)

    m = M()
    aux = ReasoningAuxHeads(4, 3)
    groups = v10_param_groups(m, trunk_lr=1e-5, bridge_lr=1e-3, aux=aux)
    names = {g["name"]: g for g in groups}
    assert names["trunk"]["lr"] == 1e-5 and names["bridges_and_gains"]["lr"] == 1e-3
    assert len(names["bridges_and_gains"]["params"]) == 3
    assert not m.expert.weight.requires_grad


def test_aux_heads_shapes_and_loss():
    heads = ReasoningAuxHeads(8, 4, max_operands=2)
    h = torch.randn(3, 7, 8)
    out = heads(h, torch.ones(3, 7, dtype=torch.bool))
    assert out["op_logits"].shape == (3, 4) and out["operand_logits"].shape == (3, 7, 3)
    tags = torch.full((3, 7), -100); tags[:, 1] = 1; tags[:, 3] = 2; tags[:, 2] = 0
    loss = ReasoningAuxHeads.loss(out, torch.tensor([0, 1, 3]), tags)
    assert torch.isfinite(loss)


def test_gains_zeroed_restores():
    m = nn.Module(); m.gain = nn.Parameter(torch.tensor(0.7))
    with gains_zeroed([m]):
        assert float(m.gain) == 0.0
    assert abs(float(m.gain) - 0.7) < 1e-7


def test_cosine_lr_schedule():
    assert cosine_lr(0, 100, warmup=10) == 0.1
    assert abs(cosine_lr(10, 100, warmup=10) - 1.0) < 1e-9
    assert abs(cosine_lr(99, 100, warmup=10, floor=0.1) - 0.1) < 0.01


def test_fresh_eval_deterministic_and_screened():
    t1, p1 = fresh_v10_tasks(per_family=10)
    t2, p2 = fresh_v10_tasks(per_family=10)
    assert t1 == t2 and p1["task_sha256"] == p2["task_sha256"]
    assert len(t1) == 10 * len(FAMILIES) and len({t["id"] for t in t1}) == len(t1)
    forbidden = [t1[0]["prompt"], t1[5]["prompt"]]
    t3, p3 = fresh_v10_tasks(forbidden, per_family=10)
    keys = {key(t["prompt"]) for t in t3}
    assert key(forbidden[0]) not in keys and key(forbidden[1]) not in keys
    assert p3["rejected"]["exact_overlap"] + p3["rejected"]["ngram_overlap"] >= 2


def test_fresh_eval_screens_against_earlier_panels():
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels
    from vincent.neural_fusion.v8_progressive import training_rows
    tasks, _ = build_panels([], [])
    forbidden = [t["prompt"] for t in tasks] + [r["messages"][0]["content"] for r in training_rows()]
    fresh, prov = fresh_v10_tasks(forbidden, per_family=24)
    assert prov["forbidden_prompts_checked"] == len(forbidden)
    assert not {key(t["prompt"]) for t in fresh} & {key(f) for f in forbidden}


def test_fresh_eval_answers_verified():
    tasks, _ = fresh_v10_tasks(per_family=24)
    for t in tasks:
        if "Trace this Python" in t["prompt"]:
            code = t["prompt"].split(chr(10), 1)[1].rsplit(" Give only", 1)[0]
            import io, contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(code, {})
            assert buf.getvalue().strip() == t["expected"], t["prompt"]
    perfect = score(tasks, [f"ANSWER: {t['expected']}" for t in tasks])
    assert perfect["correct"] == len(tasks)
    empty = score(tasks, ["" for _ in tasks])
    assert empty["correct"] == 0


def test_evidence_stats_script(tmp_path):
    out = tmp_path / "s.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "v10_evidence_stats.py"), str(out)], check=True, capture_output=True)
    d = json.loads(out.read_text())
    assert d["versions"]["v9b"]["correct"] == 12 and d["paired_vs_v7"]["v9b"]["mcnemar_exact_p"] == 1.0
    assert d["scanner"]["always_0_correct"] == 11
    assert all(v["mcnemar_exact_p"] > 0.5 for v in d["paired_vs_v7"].values())


def test_curriculum_disjoint_from_fresh_eval_and_spans_valid():
    from vincent.neural_fusion.v10_curriculum import OPS, training_curriculum
    fresh, _ = fresh_v10_tasks(per_family=24)
    rows, prov = training_curriculum([t["prompt"] for t in fresh], n=2000)
    assert len(rows) == 2000 and set(prov["per_op"]) == set(OPS)
    assert not {key(r["messages"][0]["content"]) for r in rows} & {key(t["prompt"]) for t in fresh}
    for r in rows[:300]:
        p = r["messages"][0]["content"]
        for s, e in r["operand_spans"]:
            assert p[s:e].isdigit()
        assert r["messages"][1]["content"].splitlines()[-1].startswith("ANSWER: ")
