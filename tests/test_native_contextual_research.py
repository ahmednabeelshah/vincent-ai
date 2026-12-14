import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from vincent.neural_fusion.vincent_native.architecture import build_vincent_native_model
from vincent.neural_fusion.native_contextual_research import (
    capture_native_context, ContextualCandidate, retention_loss, validated_paired_context, paired_exact_report)

def fixture():
    g=torch.Generator().manual_seed(99)
    peers=[SimpleNamespace(repo=f"fixture/{i:02}",revision="a"*40,kind="matrix_proj",quant_format="F32",
              tensors={"weight":torch.randn(8,8,generator=g)},source_hashes={"weight":"a"*64},
              rights={"resolution_category":"FIXTURE"}) for i in range(27)]
    model,_=build_vincent_native_model(peers,vocab_size=32,d_model=8,num_heads=2,kv_latent_dim=4,
                num_layers=3,max_seq_len=32,use_int8_peer_weights=False)
    return model,torch.randint(0,32,(2,8),generator=g)

def test_native_capture():
    m,x=fixture()
    baseline=m(x)["logits"].detach()
    out,ctx,r=capture_native_context(m,x)
    assert torch.equal(out["logits"],baseline)
    assert r["peers_captured"]==27 and not r["missing_peers"] and not r["publisher_native_context"]
    assert len(ctx)==30 and all(v.shape==(2,8,8) for v in ctx.values())
    with pytest.raises(ValueError,match="cap"):capture_native_context(m,x,max_bytes=1)
    assert not any(p._forward_hooks for layer in m.layers for p in [layer,*layer.peers])
    assert torch.equal(m(x)["logits"],baseline)

def test_bridge_retention_and_reload(tmp_path):
    m,x=fixture();m.eval()
    original={k:v.detach().clone() for k,v in m.state_dict().items()}
    c=ContextualCandidate(m,rank=4).eval()
    assert c.peer_ids==m.peer_ids and torch.equal(c(x)["logits"],m(x)["logits"])
    assert c.config["source_backbone"] is None
    y=x.roll(1,0);labels=y.clone();labels[:,:2]=-100
    opt=torch.optim.AdamW(c.bridges.parameters(),lr=.01)
    for _ in range(4):
        opt.zero_grad()
        loss,r=retention_loss(c,m,y,labels,x,x)
        loss.backward();opt.step()
    assert all(b.gain.grad is not None and torch.isfinite(b.gain.grad) for b in c.bridges)
    assert all(p.grad is None for p in c.base.parameters())
    assert all(torch.equal(original[k],v) for k,v in m.state_dict().items())
    assert all(torch.equal(original[k],v) for k,v in c.base.state_dict().items())
    assert not torch.equal(c(x)["logits"],m(x)["logits"])
    path=tmp_path/"bridges.pt";torch.save(c.bridges.state_dict(),path)
    restored=ContextualCandidate(m,rank=4).eval()
    restored.bridges.load_state_dict(torch.load(path,weights_only=True),strict=True)
    assert torch.equal(c(x)["logits"],restored(x)["logits"])
    with pytest.raises(ValueError,match="labels"):retention_loss(c,m,y,torch.full_like(y,-100),x,x)

def test_paired_contract():
    a=torch.randn(4,9);b=torch.randn(4,8);keys=["a","b","c","d"]
    with pytest.raises(PermissionError):validated_paired_context(a,b,source_keys=keys,student_keys=keys,admitted=False,source_revision="a"*40)
    with pytest.raises(ValueError,match="identity"):validated_paired_context(a,b,source_keys=keys,student_keys=keys[::-1],admitted=True,source_revision="a"*40)
    x,y=validated_paired_context(a,b,source_keys=keys,student_keys=keys,admitted=True,source_revision="a"*40)
    assert x.shape==(4,9) and y.shape==(4,8)
    r=paired_exact_report(["2","3","4"],["2","x","4"],["2","3","x"])
    assert r=={"total":3,"parent_correct":2,"candidate_correct":2,"wins":1,"regressions":1,"retained_correct":1,"quality_accepted":False}

def test_real_source_core_context():
    """Real sampled cores in native wrappers, not publisher-model context."""
    from vincent.neural_fusion.real_glm_expansion import load_batch
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    receipt=json.loads((Path(__file__).resolve().parents[1]/"vincent/neural_fusion/ALL_PEER_CPU_LIVE_RECEIPT.json").read_text())
    specs,tensors,records=load_batch()
    prior={(r["repo"],r["revision"]):r["source_hashes"] for r in receipt["report"]["source_evidence"] if r["repo"] in specs and r.get("kind")=="swiglu_expert"}
    assert len(records)==len(prior)==2
    payloads=[]
    for r in records:
        assert r["source_hashes"]==prior[(r["repo"],r["revision"])]
        s=specs[r["repo"]][0]
        payloads.append(SimpleNamespace(repo=r["repo"],revision=r["revision"],kind="swiglu_expert",
            quant_format="BF16_LOSSLESS_FP32",tensors=tensors[(r["repo"],s["block_id"])],source_hashes=r["source_hashes"],
            rights={"resolution_category":"PINNED_MIT_DECLARATION_PRIVATE_RESEARCH"}))
    texts=["What is seven plus five?","Explain a logical contradiction.","Find an error in a function."]
    tok=VincentNeutralTokenizer.train(texts,num_merges=8)
    model,_=build_vincent_native_model(payloads,vocab_size=tok.vocab_size,d_model=8,num_heads=2,kv_latent_dim=4,
                                      num_layers=1,max_seq_len=64,use_int8_peer_weights=True)
    ids=torch.tensor([tok.encode(texts[0],add_bos=True,add_eos=True)])
    out,ctx,r=capture_native_context(model,ids)
    assert r["peers_captured"]==2 and r["missing_peers"]==[]
    assert all(ctx["peer:"+p].abs().sum()>0 for p in model.peer_ids)
    deltas={}
    with torch.no_grad():
        for p in model.peer_ids:
            deltas[p]=float((out["logits"]-model(ids,omit_peer=p)["logits"]).abs().max())
    assert all(v>0 for v in deltas.values())
    c=ContextualCandidate(model,rank=4)
    assert torch.equal(c(ids)["logits"],out["logits"])
    loss,r_loss=retention_loss(c,model,ids,ids,ids,ids)
    loss.backward()
    assert c.bridges[0].gain.grad is not None and torch.isfinite(c.bridges[0].gain.grad)
    print("NATIVE_CONTEXT_RESULT "+json.dumps({"sampled_real_cores":2,"decoded_elements":sum(r["decoded_elements"] for r in records),
        "source_hashes_verified":True,"native_wrapped_context_count":r["peers_captured"],"publisher_native_context":False,
        "ablation_max_logit_delta":deltas,"zero_gain_parity":True,"retention_loss_finite":True,
        "bridge_gain_gradient":float(c.bridges[0].gain.grad),"native_checkpoint_trained":False,"quality_accepted":False}))
