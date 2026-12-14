"""Bounded real Kimi expert-core integration; no model weights uploaded."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from .kimi_situ_expansion import load_blocks,branch_factory
from .expanded_fusion import install_blocks,verify_expansion,restore_expanded_checkpoint,PeerBlockBank
from .vincent_native.architecture import build_vincent_native_model,save_vincent_checkpoint
from .vincent_native.tokenizer import VincentNeutralTokenizer
from .real_glm_expansion import diagnostic_batch

def run(out):
    root=Path(__file__).resolve().parent
    receipt=json.loads((root/"kimi_expert_receipt_2026-12-13.json").read_text())
    recovery=json.loads((root/"unresolved_recovery_receipt_2026-12-13.json").read_text())
    specs,weights=load_blocks(receipt,recovery)
    peers=[]
    for repo,ss in specs.items():
        s=ss[0]
        w=weights[(repo,s["block_id"])]["gate_proj.weight"]
        peers.append(SimpleNamespace(repo=repo,revision=s["revision"],kind="matrix_proj",quant_format=s["quant_format"],tensors={"weight":w},source_hashes=s["source_hashes"],rights={"resolution_category":"OWNER_RETAINED_RESEARCH_INVENTORY"}))
    tok=VincentNeutralTokenizer.train(["What is net PnL after fees? Subtract fees from gross profit.","What does position margin mean? Collateral required to hold a position."],num_merges=32)
    parent,_=build_vincent_native_model(peers,vocab_size=tok.vocab_size,d_model=16,num_heads=2,kv_latent_dim=8,num_layers=1,max_seq_len=128)
    ids,labels=diagnostic_batch(tok)
    expanded=install_blocks(parent,specs,branch_factory,tensors=weights)
    report=verify_expansion(parent,expanded,ids,labels)
    if report["blocks_verified"]!=4:raise ValueError("Incomplete Kimi expansion")
    with torch.no_grad():
        for _,p in expanded.iter_peers():
            if isinstance(p,PeerBlockBank):p.gains.fill_(.125)
        expected=expanded(ids)["logits"]
        ce0=parent(ids,labels=labels)["ce_loss"].item()
        ce1=expanded(ids,labels=labels)["ce_loss"].item()
        if not torch.isfinite(expected).all():raise ValueError("Nonfinite output")
    save_vincent_checkpoint(expanded,tok,out,extra_provenance={"private_research_only":True,"full_fusion":False,"scope":"Kimi latent expert core"})
    restored,rtok,_=restore_expanded_checkpoint(out)
    restored.eval()
    with torch.no_grad():
        if not torch.equal(expected,restored(ids)["logits"]):raise ValueError("Reload mismatch")
        n=restored.generate(rtok,"Margin?",max_new_tokens=4)["generated_tokens"]
    return {**report,"reload_exact":True,"generated_tokens":n,"diagnostic_ce_parent":ce0,"diagnostic_ce_expanded":ce1,"decoded_weight_elements":sum(w.numel() for t in weights.values() for w in t.values()),"packed_and_scale_bytes":sum(v["bytes"] for r in receipt["sources"] for v in r["tensor_evidence"].values()),"publisher_native_full_graph":False,"quality_acceptance":False,"scope":"two real Kimi peers, four latent expert cores; not the existing 27-peer parent"}
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(Path(a.out)),sort_keys=True,allow_nan=False))
