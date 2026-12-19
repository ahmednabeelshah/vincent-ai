"""Bounded real-weight expansion for MIT-declared GLM peer revisions.
No hosted inference, custom-license admission, public weight artifact or full-fusion claim.
"""
import hashlib
import json
import struct
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import torch
from .compatibility_probe import parse_header, HEADER_CAP
from .phase1_preflight import BoundedRange
from .source_review import get
from .unified_preparation import inventory
from .native_expert_validation import source_record
from .vincent_native.rights_and_sources import PeerTensorPayload, _decode_safetensors_raw
from .vincent_native.architecture import (HeterogeneousPeerBranch, build_vincent_native_model,
    load_vincent_checkpoint, save_vincent_checkpoint)
from .vincent_native.tokenizer import VincentNeutralTokenizer
from .expanded_fusion import install_blocks, verify_expansion, restore_expanded_checkpoint, PeerBlockBank

PINNED = {
    "zai-org/GLM-4.6": ("be72194883d968d7923a07e2f61681ea9a2826d1", "d96ae299bba652f051a0c2c3ac037abbeb06ad7804b17844d62662c70a0d276f"),
    "zai-org/GLM-4.7": ("602d01efcdd332c5238ca4bcede555defbe83eb7", "ad072cbe81374f18149a107f2e1cbed93f27a6b220409a6bb34ba97a4d36757e"),
}
CFG_SHA = "f713924a536ac1965d8af2a3144d3a0ce0acae94f0fbfd7407240cbafcb08c53"
PARENT_SHA = "94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a"
CAP = 64*1024**2

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def load_new_expert(repo):
    """New layer-3 expert-2 payload at immutable source; first-read hashes are recorded,
    not misrepresented as independently pre-existing publisher tensor digests."""
    rev, card_sha = PINNED[repo]
    item = inventory(dict(repo=repo,revision=rev))
    card = get(item["url"]("README.md"), cap=512*1024)
    if item["license_declared"] != "mit" or digest(card) != card_sha or not any(l.strip()=="license: mit" for l in card.decode().splitlines()):
        raise PermissionError("Pinned publisher MIT declaration mismatch")
    raw_cfg = get(item["url"]("config.json"),cap=2*1024**2)
    if digest(raw_cfg)!=CFG_SHA:
        raise ValueError("Configuration revision drift")
    cfg=json.loads(raw_cfg)
    if cfg["model_type"]!="glm4_moe" or cfg["hidden_act"]!="silu" or cfg.get("quantization_config"):
        raise ValueError("Unverified expert semantics")
    h,m=cfg["hidden_size"],cfg["moe_intermediate_size"]
    if not (0<h<=8192 and 0<m<=4096 and cfg["n_routed_experts"]>2):
        raise ValueError("Expert dimension bounds")
    prefix="model.layers.3.mlp.experts.2."
    shapes={"gate_proj.weight":[m,h],"up_proj.weight":[m,h],"down_proj.weight":[h,m]}
    groups={}
    for name in shapes:
        slot=prefix+name
        groups.setdefault(item["index"][slot],[]).append(name)
    by={v["name"]:v["bytes"] for v in item["shards"]}
    tensors={};hashes={};total=0
    for shard,names in groups.items():
        reader=BoundedRange(item["url"](shard),by[shard],cap=CAP+HEADER_CAP+8)
        length=struct.unpack("<Q",reader.read(8))[0]
        if not 0<length<=HEADER_CAP:raise ValueError("Header cap")
        header=parse_header(reader.read(length),by[shard])
        for name in names:
            slot=prefix+name; entry=header[slot];a,b=entry["data_offsets"]
            if entry["dtype"]!="BF16" or entry["shape"]!=shapes[name] or b-a!=2*h*m or total+b-a>CAP:
                raise ValueError("Unexpected source tensor schema")
            reader.seek(8+length+a);raw=reader.read(b-a);total+=len(raw)
            hashes[slot]=digest(raw)
            tensors[name]=_decode_safetensors_raw(raw,"BF16",shapes[name])
    spec=dict(repo=repo,revision=rev,kind="swiglu_expert",block_id="layer-3-expert-2",
              in_dim=h,mid_dim=m,out_dim=h,source_hashes=hashes,quant_format="BF16_LOSSLESS_FP32",
              rights_category="PINNED_MIT_DECLARATION_PRIVATE_RESEARCH")
    return spec,tensors,dict(repo=repo,revision=rev,source_bytes=total,decoded_elements=sum(t.numel() for t in tensors.values()),
                           source_hashes=hashes,publisher_card_sha256=card_sha,first_read_tensor_hashes=True)

def load_batch():
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(load_new_expert,sorted(PINNED)))
    return {s["repo"]:[s] for s,_,_ in rows},{(s["repo"],s["block_id"]):t for s,t,_ in rows},[r for _,_,r in rows]

def diagnostic_batch(tokenizer):
    prompts=[("What is net PnL after fees?","Subtract fees from gross profit."),
             ("What does position margin mean?","Collateral required to hold a position.")]
    enc=[tokenizer.encode_chat([{"role":"user","content":q},{"role":"assistant","content":a}],max_length=128) for q,a in prompts]
    if any(e is None for e in enc):raise ValueError("Diagnostic text too long")
    n=max(len(e["input_ids"]) for e in enc)
    ids=torch.full((len(enc),n),tokenizer.pad_token_id,dtype=torch.long)
    labels=torch.full_like(ids,-100)
    for i,e in enumerate(enc):
        k=len(e["input_ids"]);ids[i,:k]=torch.tensor(e["input_ids"]);labels[i,:k]=torch.tensor(e["labels"])
    return ids,labels

def verify_and_save(parent,tokenizer,specs,tensors,out):
    ids,labels=diagnostic_batch(tokenizer)
    expanded=install_blocks(parent,specs,HeterogeneousPeerBranch,tensors=tensors)
    report=verify_expansion(parent,expanded,ids,labels)
    with torch.no_grad():
        for _,p in expanded.iter_peers():
            if isinstance(p,PeerBlockBank):p.gains.fill_(0.125)
        logits=expanded(ids)["logits"]
        ce0=parent(ids,labels=labels)["ce_loss"].item()
        ce1=expanded(ids,labels=labels)["ce_loss"].item()
    save_vincent_checkpoint(expanded,tokenizer,out,extra_provenance={"private_research_only":True,"full_fusion":False,"promoted":False})
    restored,tok,_=restore_expanded_checkpoint(out)
    restored.eval()
    with torch.no_grad():
        if not torch.equal(logits,restored(ids)["logits"]):raise ValueError("Expanded reload mismatch")
        generated=restored.generate(tok,"What is margin?",max_new_tokens=4)
    return {**report,"reload_exact":True,"generated_tokens":generated["generated_tokens"],
            "diagnostic_ce_parent":ce0,"diagnostic_ce_expanded":ce1,"promoted":False,
            "quality_acceptance":False,"new_source_blocks":sum(map(len,specs.values()))}

def run_probe(prior_path,out):
    prior=json.loads(Path(prior_path).read_text())
    family=next(f for f in prior["families"] if f["layer"]==3 and f["expert"]==1 and {s["repo"] for s in f["sources"]}==set(PINNED))
    specs,tensors,source_report=load_batch()
    payloads=[]
    for old in family["sources"]:
        repo=old["repo"];rev,_=PINNED[repo]
        if old["revision"]!=rev:raise ValueError("Prior revision drift")
        weights,info=source_record(inventory(dict(repo=repo,revision=rev)),old)
        payloads.append(PeerTensorPayload(repo,rev,"swiglu_expert","BF16_LOSSLESS_FP32",weights,
                         info["weight_sha256"],info["bytes_read"],{"resolution_category":"PINNED_MIT_DECLARATION_PRIVATE_RESEARCH"},{}))
    tok=VincentNeutralTokenizer.train(["What is net PnL after fees? Subtract fees from gross profit.","What does position margin mean? Collateral required to hold a position."],num_merges=32)
    parent,_=build_vincent_native_model(payloads,vocab_size=tok.vocab_size,d_model=16,num_heads=2,kv_latent_dim=8,num_layers=1,max_seq_len=128)
    result=verify_and_save(parent,tok,specs,tensors,Path(out))
    return {**result,"source_report":source_report,"scope":"two real GLM peers in isolated CPU fusion probe, not the existing 27-peer checkpoint","full_fusion":False}

def run_private(parent_path,out):
    """For an authorized workspace with the existing 27-peer checkpoint."""
    parent_path=Path(parent_path)
    if digest((parent_path/"provenance_manifest.json").read_bytes())!=PARENT_SHA:
        raise ValueError("Existing parent manifest mismatch")
    parent,tok,_=load_vincent_checkpoint(parent_path)
    if len(parent.peer_ids)!=27:raise ValueError("Expected 27 existing peers")
    specs,tensors,source_report=load_batch()
    result=verify_and_save(parent,tok,specs,tensors,Path(out))
    return {**result,"source_report":source_report,"scope":"existing 27-peer private parent plus two GLM expert blocks","full_fusion":False}

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run_probe(a.prior,a.out),sort_keys=True,allow_nan=False))
