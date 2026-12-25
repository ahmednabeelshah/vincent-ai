"""Kimi routed expert core with native SiTU-GLU activation.
Native latent-space expert math, not the entire publisher MoE/router/attention.
Reference: https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py
Pinned configuration and payload identity checked independently at acquisition.
"""
import hashlib
import json
import math
import torch
from torch.nn import functional as F

PINNED={
    "moonshotai/Kimi-K3": ("0352df43ab9ad7b90c37b473adbcdda2d4a7a66b","9710e121a58d03ac92c8d6da287a19541994319afbbe6d6202af001ffd379213"),
    "moonshotai/Kimi-K3.1-Pro": ("80aff651e9b2d2f5b9f70f92a0a7a77054418e16","d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202"),
}

def situ(gate,up,beta=4.0,linear_beta=25.0):
    if gate.shape!=up.shape or gate.dtype!=up.dtype or not gate.is_floating_point():
        raise ValueError("SiTU input mismatch")
    if not math.isfinite(beta) or not math.isfinite(linear_beta) or min(beta,linear_beta)<=0:
        raise ValueError("Invalid SiTU beta")
    g,u=gate.float(),up.float()
    return ((beta*torch.tanh(g/beta)*torch.sigmoid(g))*(linear_beta*torch.tanh(u/linear_beta))).to(gate.dtype)

def expert_core(x,gate,up,down,beta=4.0,linear_beta=25.0):
    return F.linear(situ(F.linear(x,gate),F.linear(x,up),beta,linear_beta),down)

def branch_factory(spec,d_model,*,use_int8=True):
    from .vincent_native.architecture import HeterogeneousPeerBranch
    if spec["kind"]=="linear_projection_slice":
        if spec.get("projection_scope")!="source_linear_rows_not_full_layer":
            raise ValueError("Missing projection scope")
        class LinearSliceBranch(HeterogeneousPeerBranch):
            def __init__(self):
                super().__init__({**spec,"kind":"matrix_proj"},d_model,use_int8=use_int8)
            def forward(self,x):
                v=self.in_bridge(x)
                y=F.linear(v,self._get_weight("weight",v.dtype))
                return self.branch_scale*self.branch_norm(self.out_bridge(y))
        return LinearSliceBranch()
    if spec["kind"] in ("swiglu_expert", "swiglu_expert_paired"):
        return HeterogeneousPeerBranch(spec,d_model,use_int8=use_int8)
    if spec["kind"]!="kimi_situ_expert" or spec.get("activation")!="situ" or spec.get("beta")!=4.0 or spec.get("linear_beta")!=25.0:
        raise ValueError("Unknown expansion semantics")
    if spec["repo"] not in PINNED or spec["revision"]!=PINNED[spec["repo"]][0]:
        raise ValueError("Kimi revision mismatch")
    class SiTUBranch(HeterogeneousPeerBranch):
        def __init__(self):
            # Reuse storage, spectral initialization and bridge parameters only.
            super().__init__({**spec,"kind":"swiglu_expert"},d_model,use_int8=use_int8)
        def forward(self,x):
            v=self.in_bridge(x)
            y=expert_core(v,self._get_weight("gate",v.dtype),self._get_weight("up",v.dtype),self._get_weight("down",v.dtype),spec["beta"],spec["linear_beta"])
            return self.branch_scale*self.branch_norm(self.out_bridge(y))
    return SiTUBranch()

def checked_config(raw,repo):
    rev,h=PINNED[repo]
    if hashlib.sha256(raw).hexdigest()!=h:raise ValueError("Pinned Kimi config drift")
    cfg=json.loads(raw)["text_config"];q=cfg["quantization_config"];w=q["config_groups"]["group_0"]["weights"]
    if (cfg["hidden_act"],cfg["activation_situ_beta"],cfg["activation_situ_linear_beta"],cfg["routed_expert_hidden_size"],cfg["moe_intermediate_size"],cfg["latent_moe_use_norm"])!=("situ",4,25,3584,3072,True):
        raise ValueError("Kimi expert semantics drift")
    if q["format"]!="mxfp4-pack-quantized" or w["group_size"]!=32 or w["num_bits"]!=4 or w["scale_dtype"]!="torch.uint8":
        raise ValueError("Kimi format drift")
    return cfg

def load_blocks(receipt,recovery):
    """Reuse the owner's existing approved 27-source inventory; no repeated license review.
    Reacquire only exact previously verified packed expert bytes and scales.
    Never distribute weights. Latent input/output bridges belong to Vincent.
    """
    from .expanded_fusion import kimi_specs
    from .kimi_cross_layer_audit import inventory
    from .kimi_mxfp4_reference import read,decode
    from .source_review import get
    specs=kimi_specs(receipt)
    old={r["repo"]:r for r in receipt["sources"]}
    rows={r["repo"]:r for r in recovery["sources"]}
    result={}
    for repo,blocks in specs.items():
        rev,_=PINNED[repo]
        if old[repo]["revision"]!=rev or rows[repo]["revision"]!=rev:
            raise ValueError("Kimi source revision drift")
        item=inventory(rows[repo])
        cfg=checked_config(get(item["url"]("config.json"),cap=2*1024**2),repo)
        for s in blocks:
            if (s["in_dim"],s["out_dim"],s["mid_dim"])!=(3584,3584,3072):
                raise ValueError("Kimi latent shape mismatch")
            weights={}
            for key in s["source_hashes"]:
                if not key.endswith(".weight_packed"):continue
                scale=key.rsplit(".",1)[0]+".weight_scale";ev=old[repo]["tensor_evidence"]
                name={"w1":"gate_proj.weight","w2":"down_proj.weight","w3":"up_proj.weight"}[key.split(".")[-2]]
                weights[name]=torch.from_numpy(decode(read(item,key,ev[key]),read(item,scale,ev[scale])).astype("float32"))
                if not torch.isfinite(weights[name]).all():raise ValueError("Nonfinite Kimi weight")
            s.update(kind="kimi_situ_expert",beta=float(cfg["activation_situ_beta"]),linear_beta=float(cfg["activation_situ_linear_beta"]),rights_category="OWNER_RETAINED_RESEARCH_INVENTORY",expert_formula="published_SiTU",semantics_verified=False)
            result[(repo,s["block_id"])]=weights
    return specs,result
