"""Exact MoE permutation parity reference for unified graph validation.
Only dense, unquantized toy/reference expert tensors; does not rewrite frontier checkpoints.
"""
def reorder_experts(router_weight,router_bias,expert_weights,mapping):
    import torch
    n=len(expert_weights)
    if n<2 or len(mapping)!=n or set(mapping)!=set(range(n)):
        raise ValueError("Complete bijection required")
    if router_weight.ndim!=2 or router_weight.shape[0]!=n or router_bias.shape!=(n,):
        raise ValueError("Router schema mismatch")
    if any(x.shape!=expert_weights[0].shape or x.dtype!=expert_weights[0].dtype for x in expert_weights):
        raise ValueError("Expert schema mismatch")
    ix=torch.tensor(mapping,device=router_weight.device,dtype=torch.long)
    return router_weight.index_select(0,ix),router_bias.index_select(0,ix),[expert_weights[i] for i in mapping]

def reference_moe(x,router_weight,router_bias,expert_weights):
    import torch
    # Dense weighted reference, deliberately not a substitute for native top-k kernels.
    logits=x@router_weight.T+router_bias
    probs=logits.softmax(dim=-1)
    outputs=torch.stack([x@w.T for w in expert_weights],dim=-2)
    return (outputs*probs.unsqueeze(-1)).sum(dim=-2)

def permutation_parity(x,router_weight,router_bias,expert_weights,mapping,*,atol=1e-12,rtol=1e-12):
    import torch
    a=reference_moe(x,router_weight,router_bias,expert_weights)
    new=reorder_experts(router_weight,router_bias,expert_weights,mapping)
    b=reference_moe(x,*new)
    return {"passed":bool(torch.allclose(a,b,atol=atol,rtol=rtol)),"max_abs_error":float((a-b).abs().max()),"native_sparse_router_verified":False}
