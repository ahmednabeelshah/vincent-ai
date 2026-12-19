"""Engineering inputs only. No questions, user files, acceptance labels or production writes."""
import hashlib
import json

from .resources import require


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),
                                      allow_nan=False).encode()).hexdigest()


def tensors(items):
    h=hashlib.sha256()
    for name,t in items:
        require(t is not None and t.device.type=='cpu', 'missing CPU tensor')
        h.update(digest([name,str(t.dtype),list(t.shape)]).encode())
        h.update(memoryview(t.detach().contiguous().numpy()).cast('B'))
    return h.hexdigest()


def fixture(scale, seed=261216):
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model,inventory
    require(0.03<=scale<=1,'shape bound')
    m,_=build_bench_model(scale=scale,seed=seed)
    info=inventory(m)
    require(info['peers']==27 and info['blocks']==56 and
            info['block_kinds']==dict(kimi_situ_expert=6,swiglu_expert=10,
                                      linear_projection_slice=40),'inventory drift')
    if scale==1:
        require(info['int8_elements']==518578176,'wrong full inventory')
    return m.train().requires_grad_(True),info


def stress(batch,width,seed=1216):
    """Fixed-shape training load. A deterministic next-symbol stream with masked prefixes."""
    import torch
    require(1<=batch<=64 and 8<=width<=512,'invalid stress shape')
    gen=torch.Generator().manual_seed(seed)
    starts=torch.randint(0,24,(batch,1),generator=gen)
    step=torch.randint(1,5,(batch,1),generator=gen)
    x=(starts+step*torch.arange(width))%24+20
    x[:,0]=1
    x[:,-2]=6
    x[:,-1]=2
    y=x.clone()
    y[:,:width//2]=-100
    return x,y
