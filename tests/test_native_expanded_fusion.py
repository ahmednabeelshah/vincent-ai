"""Real Vincent architecture integration with synthetic fixtures, no source weights."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from vincent.neural_fusion.expanded_fusion import install_blocks, verify_expansion, restore_expanded_checkpoint, PeerBlockBank, kimi_specs, load_kimi_blocks
from vincent.neural_fusion.vincent_native.architecture import build_vincent_native_model, HeterogeneousPeerBranch, save_vincent_checkpoint
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer

def test_native_27_peer_expansion(tmp_path):
    torch.set_num_threads(1)
    gen=torch.Generator().manual_seed(18)
    tok=VincentNeutralTokenizer.train(["What is margin? Collateral for a position."],num_merges=8)
    peers=[]
    for i in range(27):
        h=8+(i%3)*2
        peers.append(SimpleNamespace(repo=f"fixture/{i:02}",revision="a"*40,kind="matrix_proj",quant_format="F32",tensors={"weight":torch.randn(h,h,generator=gen)},source_hashes={"weight":"a"*64},rights={"resolution_category":"FIXTURE"}))
    parent,_=build_vincent_native_model(peers,vocab_size=tok.vocab_size,d_model=8,num_heads=2,kv_latent_dim=4,num_layers=3,max_seq_len=64)
    specs={};weights={}
    for i in (0,26):
        repo=peers[i].repo
        specs[repo]=[dict(repo=repo,revision="a"*40,kind="swiglu_expert",block_id="new",in_dim=10,mid_dim=12,out_dim=10,source_hashes={"fixture":"b"*64},quant_format="F32")]
        weights[(repo,"new")]={"gate_proj.weight":torch.randn(12,10,generator=gen),"up_proj.weight":torch.randn(12,10,generator=gen),"down_proj.weight":torch.randn(10,12,generator=gen)}
    model=install_blocks(parent,specs,HeterogeneousPeerBranch,tensors=weights)
    x=torch.randint(0,tok.vocab_size,(2,12),generator=gen)
    report=verify_expansion(parent,model,x,x)
    assert report["peers"]==27 and report["blocks_verified"]==2 and report["parent_parity"]
    with torch.no_grad():
        for _,p in model.iter_peers():
            if isinstance(p,PeerBlockBank):p.gains.fill_(.125)
        expected=model(x)["logits"]
    model.eval()
    path=tmp_path/"expanded"
    save_vincent_checkpoint(model,tok,path)
    restored,restored_tok,_=restore_expanded_checkpoint(path)
    restored.eval()
    assert torch.equal(expected,restored(x)["logits"])
    assert restored.peer_ids==parent.peer_ids and restored.config["source_backbone"] is None
    assert restored.generate(restored_tok,"Margin?",max_new_tokens=3)["generated_tokens"]>0
    with (path/"config.json").open("a") as f:f.write(" ")
    with pytest.raises(ValueError,match="checksum"):restore_expanded_checkpoint(path)

def test_kimi_native_semantics_fail_closed():
    root=Path(__file__).resolve().parents[1]/"vincent/neural_fusion"
    receipt=json.loads((root/"kimi_expert_receipt_2026-12-13.json").read_text())
    specs=kimi_specs(receipt)
    assert sum(map(len,specs.values()))==4
    assert all(s["activation"]=="situ" and not s["semantics_verified"] and s["kind"]!="swiglu_expert" for ss in specs.values() for s in ss)
    with pytest.raises(ValueError,match="SiTU"):load_kimi_blocks(receipt,{},review={})
