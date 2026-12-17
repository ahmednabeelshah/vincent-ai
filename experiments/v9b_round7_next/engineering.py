"""Bounded public engineering checks; no learning score or private access."""
import os,sys,time,json
from experiments.v9b_engine.resources import enter,memory,require
if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("VINCENT_CPU_PROFILE")!="github-public":
    raise PermissionError("public engineering CI only")
admission=enter(threads=2,limit=4*1024**3)
import torch
from torch import nn

def subspace():
    from .subspace import replay_basis,ReplayNullResidual
    report=[]
    for seed in (741,753,769):
        torch.manual_seed(seed)
        # Disjoint constructed linear subspaces; no real model or learning data.
        old=torch.randn(24,6)@torch.eye(32)[:6]
        # Use exact coordinate support rather than a rounded low-rank product.
        q=replay_basis(old,max_rank=8)
        m=ReplayNullResidual(q,16,rank=4)
        fresh=torch.randn(12,32);fresh[:,:6]=0
        require(torch.count_nonzero(m(fresh))==0,"zero init")
        initial=m.up.weight.detach().clone()
        loss=(m(fresh)-1).square().mean();loss.backward()
        require(torch.count_nonzero(m.up.weight.grad)>0,"new direction disconnected")
        # One explicit numerical perturbation, NOT a learning screen.
        with torch.no_grad():m.up.weight.copy_(torch.randn_like(m.up.weight))
        err=float(m(old).detach().abs().max());novel=float(m(fresh).detach().norm())
        require(err<=1e-6 and novel>0 and not torch.equal(initial,m.up.weight),"subspace invariant")
        report.append(dict(seed=seed,protected_rank=q.shape[1],old_residual_max=err,novel_residual_norm=novel,
                           trainable=sum(p.numel() for p in m.parameters()),basis_bytes=q.numel()*q.element_size()))
    for bad in (torch.eye(8),torch.zeros(8,8),torch.eye(8)*float("nan")):
        try:replay_basis(bad,max_rank=4)
        except ValueError:continue
        raise AssertionError("invalid basis admitted")
    return dict(trials=report,invalid_rejected=3,quality_claim_allowed=False)

def decode():
    from .compact_decode import compact_greedy
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model,inventory
    tok=VincentNeutralTokenizer([])
    class StopFixture(nn.Module):
        # A causal deterministic network with a known staggered EOS schedule.
        def __init__(self):
            super().__init__();self.p=nn.Parameter(torch.zeros(1));self.max_seq_len=128
        def forward(self,x):
            z=torch.full((*x.shape,tok.vocab_size),-1.)
            for i in range(x.shape[0]):
                first=int(x[i,2])-tok.byte_offset
                target=first-ord("0")
                seen=0
                for j in range(x.shape[1]):
                    seen+=int(x[i,j]==tok.byte_offset+ord("~"))
                    k=tok.eos_token_id if seen>=target else tok.byte_offset+ord("~")
                    z[i,j,k]=1.
            return dict(logits=z)
    prompts=["0","1","2","3","4","5"]
    # Verify the token position used by this fixture instead of assuming schema.
    require(all(tok.encode(tok.render_chat([{"role":"user","content":p}],add_generation_prompt=True))[2]==tok.byte_offset+ord(p) for p in prompts),"fixture prompt layout")
    ref=batch_greedy(StopFixture(),tok,prompts,max_new_tokens=8,batch_size=3)
    got,work=compact_greedy(StopFixture(),tok,prompts,max_new_tokens=8,batch_size=3)
    require(ref==got and work["executed_rows"]<work["reference_rows"],"staggered EOS parity")
    trials=[]
    for seed in (741,753):
        m,_=build_bench_model(scale=.03,seed=seed,vocab_size=tok.vocab_size,max_seq_len=128)
        meta=inventory(m);require(meta["peers"]==27 and meta["blocks"]==56,"native shape")
        prompts=["1+2?", "A toy ledger?", "3 plus 4?", "Return 5.", "A longer fictional exercise.", "6"]
        t=time.monotonic();a=batch_greedy(m,tok,prompts,max_new_tokens=8,batch_size=3);baseline=time.monotonic()-t
        t=time.monotonic();b,stats=compact_greedy(m,tok,prompts,max_new_tokens=8,batch_size=3);candidate=time.monotonic()-t
        same=sum(x==y for x,y in zip(a,b,strict=True))
        trials.append(dict(seed=seed,exact=same,cases=len(a),reference_seconds=baseline,compact_seconds=candidate,work=stats))
        del m
    return dict(staggered=work,staggered_exact=6,native_trials=trials,quality_claim_allowed=False,
                actual_model=False,eligible_for_private_speedup=False)
if __name__=="__main__":
    t=time.monotonic()
    result={"subspace":subspace,"decode":decode}[sys.argv[1]]()
    print("R7_NEXT_RESULT "+json.dumps(dict(mode=sys.argv[1],admission=admission,result=result,
            seconds=time.monotonic()-t,peak_rss_bytes=memory()["peak_rss"]),sort_keys=True,allow_nan=False))
