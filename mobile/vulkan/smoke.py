"""Hardware parity and toy learning smoke; standard-library only by default."""
import argparse
import json
import math
import random
import time
from pathlib import Path
from vk_backend import Vulkan, torch_matmul
from portable_fixture import forward, reference_gemm, weights, CONFIG, IDS

def reference(a,b,m,n,k,ta=False,tb=False):
    return [sum(a[t*m+i if ta else i*k+t]*b[j*k+t if tb else t*n+j]
                for t in range(k)) for i in range(m) for j in range(n)]

def compare(actual, expected):
    if len(actual)!=len(expected):
        raise AssertionError("Length mismatch")
    err=max(abs(x-y) for x,y in zip(actual,expected))
    if any(not math.isfinite(x) or abs(x-y)>2e-4+2e-5*abs(y)
           for x,y in zip(actual,expected)):
        raise AssertionError(f"Parity failed: max abs {err}")
    return err

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--allow-software", action="store_true")
    p.add_argument("--torch", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args=p.parse_args()
    rng=random.Random(20261215)
    def values(n): return [rng.uniform(-1,1) for _ in range(n)]
    with Vulkan(args.build,allow_software=args.allow_software) as vk:
        errors=[]
        for m,n,k in [(1,1,1),(3,5,7),(9,17,13),(32,24,48),(65,33,19)]:
            for ta in (False,True):
                for tb in (False,True):
                    a,b=values(m*k),values(k*n)
                    errors.append(compare(vk.gemm(a,b,m,n,k,ta,tb),reference(a,b,m,n,k,ta,tb)))
        # Forward and both reverse products from an actual squared-error loss.
        m,k,n=17,9,5
        x,w,target=values(m*k),values(k*n),values(m*n)
        y=vk.gemm(x,w,m,n,k)
        dy=[2*(a-b)/(m*n) for a,b in zip(y,target)]
        dx=vk.gemm(dy,w,m,k,n,tb=True)
        dw=vk.gemm(x,dy,k,n,m,ta=True)
        errors.extend([compare(dx,reference(dy,w,m,k,n,tb=True)),
                       compare(dw,reference(x,dy,k,n,m,ta=True))])
        # Check both analytic gradients independently against finite differences.
        def loss(x,w):
            return sum((a-b)**2 for a,b in zip(reference(x,w,m,n,k),target))/(m*n)
        for src,grad,is_x in [(x,dx,True),(w,dw,False)]:
            for idx in (0,len(src)//2,len(src)-1):
                hi,lo=src[:],src[:]
                hi[idx]+=.001; lo[idx]-=.001
                fd=((loss(hi,w)-loss(lo,w)) if is_x else (loss(x,hi)-loss(x,lo)))/.002
                compare([grad[idx]],[fd])
        # A bounded toy learning task with GPU forward and gradient matrix products.
        teacher=values(k*n)
        target=reference(x,teacher,m,n,k)
        w=[0.]*(k*n)
        losses=[]
        for step in range(41):
            y=vk.gemm(x,w,m,n,k)
            losses.append(sum((a-b)**2 for a,b in zip(y,target))/(m*n))
            if step==40: break
            dy=[2*(a-b)/(m*n) for a,b in zip(y,target)]
            dw=vk.gemm(x,dy,k,n,m,ta=True)
            w=[a-.5*g for a,g in zip(w,dw)]
        if not losses[-1]<losses[0]*.5:
            raise AssertionError("Toy learning loss did not fall sufficiently")
        # Host-to-host timed GEMM (includes allocation and transfer, not peak FLOPS).
        dim=256
        a,b=values(dim*dim),values(dim*dim)
        started=time.perf_counter()
        z=vk.gemm(a,b,dim,dim,dim)
        elapsed=time.perf_counter()-started
        for i,j in [(0,0),(42,71),(255,255)]:
            compare([z[i*dim+j]],[sum(a[i*dim+t]*b[t*dim+j] for t in range(dim))])
        # Reuse the exact plan with changed inputs: no stale buffer contents.
        aa,bb=values(dim*dim),values(dim*dim)
        t0=time.perf_counter(); warm=vk.gemm(aa,bb,dim,dim,dim); warm_seconds=time.perf_counter()-t0
        for i,j in [(0,0),(42,71),(255,255)]:
            compare([warm[i*dim+j]],[sum(aa[i*dim+t]*bb[t*dim+j] for t in range(dim))])
        before=vk.dispatches
        model_logits=forward(vk.gemm)
        model_error=compare(sum(model_logits,[]),sum(forward(reference_gemm),[]))
        model_dispatches=vk.dispatches-before
        if model_dispatches<15: raise AssertionError('Model did not dispatch expected GPU operations')
        torch_model_checked=False
        torch_checked=False
        if args.torch:
            import torch
            torch.manual_seed(42)
            a=torch.randn(13,17,requires_grad=True)
            b=torch.randn(19,17).t().requires_grad_()
            g=torch.randn(13,19)
            out=torch_matmul(vk,a,b)
            grads=torch.autograd.grad(out,(a,b),g)
            expected=a@b
            base=torch.autograd.grad(expected,(a,b),g)
            torch.testing.assert_close(out,expected,rtol=2e-5,atol=2e-4)
            for actual,ref in zip(grads,base):
                torch.testing.assert_close(actual,ref,rtol=2e-5,atol=2e-4)
            torch_checked=True
            import sys, copy
            sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
            from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM
            from model_bridge import VincentVulkanMode
            native=VincentNativeLM(CONFIG)
            state={k:torch.tensor(v,dtype=torch.float32).reshape(shape) for k,(shape,v) in weights().items()}
            native.load_state_dict(state,strict=True)
            baseline=copy.deepcopy(native)
            tokens=torch.tensor([IDS])
            ref=baseline(tokens,labels=tokens)
            torch.testing.assert_close(torch.tensor(model_logits),ref['logits'][0],rtol=2e-4,atol=2e-5)
            ref['loss'].backward()
            with VincentVulkanMode(vk) as mode:
                result=native(tokens,labels=tokens)
                result['loss'].backward()
            torch.testing.assert_close(result['logits'],ref['logits'],rtol=2e-4,atol=2e-5)
            torch.testing.assert_close(result['loss'],ref['loss'],rtol=2e-4,atol=2e-5)
            for (name,p),(name2,q) in zip(native.named_parameters(),baseline.named_parameters()):
                assert name==name2
                if q.grad is None: assert p.grad is None
                else: torch.testing.assert_close(p.grad,q.grad,rtol=5e-4,atol=3e-5,msg=name)
            assert mode.linear_calls>=15 and mode.attention_calls==1
            torch_model_checked=True
        for invalid in [(0,1,1),(4097,1,1),(4096,4096,4096)]:
            try: vk.gemm([],[],*invalid)
            except ValueError: pass
            else: raise AssertionError("Invalid dimensions accepted")
        cache=vk.cache_stats()
        assert cache['cache_hits']>0 and cache['cache_hits']+cache['cache_misses']==vk.dispatches
        assert cache['cached_bytes']<=64*1024**2
        receipt=dict(**cache,portable_model_parity=True,portable_model_error=model_error,
                     portable_model_dispatches=model_dispatches,torch_model_parity=torch_model_checked,
                     warm_gemm_256_seconds=warm_seconds,status="PASS",device=vk.device,device_type=vk.device_type,
                     hardware=vk.device_type in (1,2),dispatches=vk.dispatches,
                     forward_transpose_cases=20,finite_difference_checks=6,
                     max_abs_error=max(errors),torch_parity=torch_checked,
                     initial_loss=losses[0],final_loss=losses[-1],
                     gemm_256_seconds=elapsed,gemm_256_end_to_end_gflops=2*dim**3/elapsed/1e9,
                     evidence="TENSOR_AND_SYNTHETIC_TRAINING_ONLY",full_vincent_validated=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(json.dumps(receipt,indent=2))
if __name__=="__main__": main()
