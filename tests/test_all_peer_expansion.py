"""One-graph all-source regression; fixture weights are synthetic."""
from types import SimpleNamespace
import pytest
import torch
from vincent.neural_fusion.all_peer_expansion import retained, candidates, slice_extent, expand, activate, short_probe, save_reload, GLM, M2, KIMI
from vincent.neural_fusion.expanded_fusion import verify_expansion
from vincent.neural_fusion.vincent_native.architecture import build_vincent_native_model
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer

def test_selection_and_bounds():
    idx={"model.layers.24.self_attn.q_proj.weight":"a","model.layers.24.mlp.gate.weight":"b",
        "model.layers.24.mlp.down_proj.weight":"c","vision.layers.24.self_attn.q_proj.weight":"d",
        "lm_head.weight":"e","model.layers.24.self_attn.v_proj.weight":"a"}
    got=candidates(idx,{"model.layers.24.self_attn.q_proj.weight"})
    assert got==["model.layers.24.self_attn.v_proj.weight","model.layers.24.mlp.down_proj.weight","lm_head.weight"]
    e=slice_extent([1000,200],"BF16",[50,400050],"q",limit=10000)
    assert e[1]==25 and e[3]==10000 and 50<=e[2]<=400050-e[3]
    assert slice_extent([10,200],"BF16",[0,4000],"q") is None
    assert slice_extent([1000,200],"F8_E4M3",[0,200000],"q") is None
    with pytest.raises(ValueError):slice_extent([1000,200],"BF16",[0,1],"q")

def test_real_native_27_peer_mixed_adapter_graph(tmp_path):
    torch.set_num_threads(1)
    rows=retained()
    gen=torch.Generator().manual_seed(121)
    tok=VincentNeutralTokenizer.train(["Position margin and trading fees"],num_merges=8)
    payloads=[];specs={};tensors={}
    for repo,row in rows.items():
        rev=row["revision"]
        payloads.append(SimpleNamespace(repo=repo,revision=rev,kind="matrix_proj",quant_format="F32",
            tensors={"weight":torch.randn(10,10,generator=gen)},source_hashes={"base":"a"*64},rights={"resolution_category":"FIXTURE"}))
        specs[repo]=[]
        for i in range(2 if repo in KIMI else 1):
            block=str(i)
            base=dict(repo=repo,revision=rev,block_id=block,quant_format="F32",source_hashes={"fixture":"b"*64},in_dim=10)
            if repo in set(GLM)|M2|set(KIMI):
                base.update(kind="kimi_situ_expert" if repo in KIMI else "swiglu_expert",out_dim=10,mid_dim=12)
                if repo in KIMI:base.update(activation="situ",beta=4.,linear_beta=25.)
                w={"gate_proj.weight":torch.randn(12,10,generator=gen),"up_proj.weight":torch.randn(12,10,generator=gen),"down_proj.weight":torch.randn(10,12,generator=gen)}
            else:
                base.update(kind="linear_projection_slice",out_dim=16,mid_dim=16,projection_scope="source_linear_rows_not_full_layer")
                w={"weight":torch.randn(16,10,generator=gen)}
            specs[repo].append(base);tensors[(repo,block)]=w
    parent,_=build_vincent_native_model(payloads,vocab_size=tok.vocab_size,d_model=8,num_heads=2,kv_latent_dim=4,num_layers=3,max_seq_len=64)
    candidate=expand(parent,specs,tensors)
    ids,labels=short_probe(parent)
    report=verify_expansion(parent,candidate,ids,labels)
    assert report["peers"]==27 and report["blocks_verified"]==29 and report["parent_parity"]
    activate(candidate)
    saved=save_reload(candidate,tok,tmp_path/"expanded",ids,{"fixture_only":True})
    assert saved["reload_exact"] and saved["generated_tokens"]>0
    assert "peer_expansion" not in parent.config


def test_v41_ue8m0_reference_block_scales():
    from vincent.neural_fusion.all_peer_expansion import decode_ue8m0_fp8
    # E4M3 0x38=1, 0xb8=-1; E8M0 127=1, 128=2, 126=0.5.
    x=bytearray([0x38]*(64*64))
    x[0]=0xb8
    z=decode_ue8m0_fp8(bytes(x),(64,64),bytes([127,128,126,129]),(2,2))
    assert z[0,0]==-1 and z[0,32]==2 and z[32,0]==0.5 and z[32,32]==4
    assert torch.equal(z[1:32,:32],torch.ones(31,32))
    with pytest.raises(ValueError):decode_ue8m0_fp8(bytes(x),(64,64),bytes([255,128,126,129]),(2,2))
    with pytest.raises(ValueError):decode_ue8m0_fp8(bytes(x),(64,64),bytes([127]),(1,1))
