"""Measure raw gradient drift before clipping and optimizer amplification."""
from pathlib import Path
import sys
import json
import tempfile
import math
from .resources import enter, memory, require


def compare(model,x,y,case):
    from .objective import objective,fractions
    from .workspace import Workspace
    from .composition import Composed
    from .workload import tensors
    import torch
    def backward(backend,micro,head='all'):
        total=0.
        model.zero_grad(set_to_none=True)
        with backend(model).active():
            parts=list(zip(x.split(micro),y.split(micro)))
            counts=fractions(model,parts,None) if len(parts)>1 else None
            for a,b in parts:
                loss=objective(model,a,b,int(y.ne(-100).sum()),x.numel(),counts,head=head)
                total+=loss.item()
                loss.backward()
        return total,tensors((k,p.grad) for k,p in model.named_parameters())
    ref_loss,baseline=backward(Workspace,len(x))
    errors=[]
    norm=err=0.
    with tempfile.TemporaryFile(buffering=0) as tmp:
        # Keep only one gradient tensor from the reference in RAM during comparison.
        for p in model.parameters():
            require(tmp.write(memoryview(p.grad.numpy()).cast('B'))==p.nbytes,'gradient spool write')
            p.grad=None
        tmp.seek(0)
        loss,got=backward(Composed if case=='compose' else Workspace,
                          2 if case=='split' else len(x),
                          'supervised' if case=='supervised' else 'all')
        for k,p in model.named_parameters():
            ref=torch.empty_like(p.grad)
            require(tmp.readinto(memoryview(ref.numpy()).cast('B'))==p.nbytes,'gradient spool read')
            delta=(p.grad-ref).double()
            norm+=ref.double().square().sum().item()
            err+=delta.square().sum().item()
            errors.append((delta.abs().max().item(),k))
            p.grad=None
    return dict(case=case,shape=list(x.shape),reference=baseline,candidate=got,
                exact=baseline==got and loss==ref_loss,reference_loss=ref_loss,loss=loss,
                rel_l2=math.sqrt(err/norm),max_abs=max(errors)[0],worst=max(errors)[1],
                different=sum(e>0 for e,_ in errors),total=len(errors))


if __name__=='__main__':
    path=Path(sys.argv[1])
    require(not path.exists(),'new receipt')
    env=enter()
    from .workload import fixture,stress
    m,inventory=fixture(1)
    rows=[]
    for case,batch,width in [('compose',1,512),('split',5,27),('supervised',3,35)]:
        x,y=stress(batch,width)
        if batch>1:
            y[0,:-1]=-100
            y[1,1:]=x[1,1:]
        row=compare(m,x,y,case)
        rows.append(row)
        print(case,row['rel_l2'],row['different'],flush=True)
    with path.open('x') as f:
        json.dump(dict(env=env,source='synthetic VincentNativeLM',memory=memory(),
                       comparisons=rows,inventory=inventory),f,indent=1,allow_nan=False)
