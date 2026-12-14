"""V10 joint training on the real VincentNativeLM architecture with synthetic peers (CPU)."""
import copy
from types import SimpleNamespace

import torch

from vincent.neural_fusion.expanded_fusion import install_blocks
from vincent.neural_fusion.v10_curriculum import training_curriculum
from vincent.neural_fusion.v10_joint import encode_curriculum_row, router_entropy, train_v10_joint
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch, build_vincent_native_model
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer


def _model():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(18)
    rows, _ = training_curriculum(n=64)
    corpus = [r["messages"][0]["content"] + " " + r["messages"][1]["content"] for r in rows]
    tok = VincentNeutralTokenizer.train(corpus + ["What is margin? Collateral for a position."], num_merges=32)
    peers = []
    for i in range(27):
        h = 8 + (i % 3) * 2
        peers.append(SimpleNamespace(repo=f"fixture/{i:02}", revision="a" * 40, kind="matrix_proj", quant_format="F32",
                                     tensors={"weight": torch.randn(h, h, generator=gen)}, source_hashes={"weight": "a" * 64},
                                     rights={"resolution_category": "FIXTURE"}))
    parent, _ = build_vincent_native_model(peers, vocab_size=tok.vocab_size, d_model=16, num_heads=2, kv_latent_dim=8,
                                           num_layers=3, max_seq_len=256)
    specs, weights = {}, {}
    for i in (0, 13, 26):
        repo = peers[i].repo
        specs[repo] = [dict(repo=repo, revision="a" * 40, kind="swiglu_expert", block_id="new", in_dim=10, mid_dim=12,
                            out_dim=10, source_hashes={"fixture": "b" * 64}, quant_format="F32")]
        weights[(repo, "new")] = {"gate_proj.weight": torch.randn(12, 10, generator=gen),
                                  "up_proj.weight": torch.randn(12, 10, generator=gen),
                                  "down_proj.weight": torch.randn(10, 12, generator=gen)}
    model = install_blocks(parent, specs, HeterogeneousPeerBranch, tensors=weights)
    return model, tok, rows


def _encode(tok, rows):
    out = []
    for r in rows:
        ids, labels, tags = encode_curriculum_row(tok, r, 256)
        out.append(dict(input_ids=ids, labels=labels, tags=tags, op=r["op"]))
    return out


def test_encode_curriculum_row_tags_operands():
    model, tok, rows = _model()
    ids, labels, tags = encode_curriculum_row(tok, rows[0], 256)
    assert len(ids) == len(labels) == len(tags)
    assert any(t >= 1 for t in tags) and any(t == 0 for t in tags)
    assert all(l == -100 for l, t in zip(labels, tags) if t != -100)
    text = tok.decode([i for i, t in zip(ids, tags) if t == 1])
    s, e = rows[0]["operand_spans"][0]
    assert rows[0]["messages"][0]["content"][s:e] in text.replace(" ", "")


def test_train_v10_joint_learns_and_moves_bridges():
    model, tok, rows = _model()
    parent = copy.deepcopy(model).eval()
    cur = _encode(tok, rows[:48])
    replay = [dict(input_ids=r["input_ids"], labels=r["labels"], source_kind="fixture_replay") for r in _encode(tok, rows[48:])]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    report = train_v10_joint(model, parent, tok, replay, cur, steps=40, replay_per_step=2, curriculum_per_step=4,
                             trunk_lr=1e-3, bridge_lr=1e-2)
    assert report["last_window"]["ce"] < report["first_window"]["ce"]
    moved = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert any("in_bridge" in n for n in moved) and any("gains" in n for n in moved)
    assert report["param_groups"]["bridges_and_gains"] > 0 and report["param_groups"]["trunk"] > 0
    assert 0.0 < report["router"]["mean_normalized_entropy"] <= 1.0
    # Saved model has no auxiliary-head parameters.
    assert not any("aux" in n or n.startswith("op.") for n, _ in model.named_parameters())


def test_router_entropy_uniform_router_is_one():
    model, tok, rows = _model()
    with torch.no_grad():
        for layer in model.layers:
            layer.router.weight.zero_()
    x = torch.tensor([tok.encode("What is margin?")])
    r = router_entropy(model, x)
    assert abs(r["mean_normalized_entropy"] - 1.0) < 1e-5


def test_resume_exact_cpu(tmp_path):
    from vincent.neural_fusion.v10_resume import Store
    model,tok,rows=_model()
    baseline=copy.deepcopy(model)
    restored=copy.deepcopy(model)
    parent=copy.deepcopy(model).eval()
    cur=_encode(tok,rows[:12])
    replay=[dict(input_ids=r["input_ids"],labels=r["labels"]) for r in _encode(tok,rows[48:])]
    kwargs=dict(steps=4,replay_per_step=1,curriculum_per_step=2)
    torch.manual_seed(77)
    full=train_v10_joint(baseline,parent,tok,replay,cur,**kwargs)
    torch.manual_seed(77)
    store=Store(tmp_path,{"fixture":"resume"})
    class Stop:
        calls=0
        def remaining(self):
            self.calls+=1
            return 1000 if self.calls<=2 else 0
    paused=train_v10_joint(model,parent,tok,replay,cur,resume_store=store,budget=Stop(),checkpoint_every=2,**kwargs)
    assert not paused["complete"] and paused["steps"]==2
    result=train_v10_joint(restored,parent,tok,replay,cur,resume_store=store,checkpoint_every=2,**kwargs)
    assert result["complete"] and result["steps"]==4
    assert result["last_window"]==full["last_window"]
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in baseline.state_dict().items())


def test_fixed_first_slice_keeps_full_schedule_and_exact_resume(tmp_path):
    from vincent.neural_fusion.v10_resume import Store
    model,tok,rows=_model()
    baseline=copy.deepcopy(model)
    restored=copy.deepcopy(model)
    parent=copy.deepcopy(model).eval()
    cur=_encode(tok,rows[:12])
    replay=[dict(input_ids=r["input_ids"],labels=r["labels"]) for r in _encode(tok,rows[48:])]
    kwargs=dict(steps=4,replay_per_step=1,curriculum_per_step=2)
    torch.manual_seed(77)
    full=train_v10_joint(baseline,parent,tok,replay,cur,**kwargs)
    torch.manual_seed(77)
    store=Store(tmp_path,{"fixture":"first_slice"},first_slice=True)
    paused=train_v10_joint(model,parent,tok,replay,cur,resume_store=store,checkpoint_every=2,stop_after_step=2,**kwargs)
    assert not paused["complete"] and paused["steps"]==2 and paused["target_steps"]==4
    assert store.latest_step()["next_step"]==2
    assert len(list(tmp_path.glob("step-*"))) == 1
    reopened=Store(tmp_path,{"fixture":"first_slice"})
    result=train_v10_joint(restored,parent,tok,replay,cur,resume_store=reopened,checkpoint_every=2,**kwargs)
    assert result["complete"] and result["last_window"]==full["last_window"]
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in baseline.state_dict().items())
