"""One full-size staged cycle. Require gradients and parameter changes separately."""
import argparse
import json
from pathlib import Path

from .resources import enter, memory, require


def run(schedule):
    import torch
    from .train import Trainer,Policy
    from .workload import fixture,stress,tensors,digest
    from .objective import capture

    model,inventory=fixture(1)
    x,y=stress(1,32)
    before=tensors(model.named_buffers())
    changed=set()
    reached=set()
    gates=[]
    steps=[]
    with Trainer(model,Policy('workspace',schedule=schedule,micro=1)) as tr:
        with torch.no_grad(),capture(model) as logits:
            model(x)
        for z in logits:
            p=z.softmax(-1)
            gates.append(dict(minimum=p.min().item(),zeros=int(p.eq(0).sum()),count=p.numel()))
        for i,names in enumerate(tr.groups):
            expected=set(names)
            inactive=[n for n in tr.params if n not in expected]
            def frozen():
                return tensors((n,tr.params[n]) for n in inactive)
            old=frozen()
            record=tr.update(x,y,audit=True)
            require(old==frozen(),'changed inactive group')
            for k,seen in [('changed',changed),('nonzero',reached)]:
                items=record.pop(k)
                require(expected==set(items),'inactive or disconnected trainable')
                seen.update(items)
                record[k]=len(items)
            steps.append(record)
        params=set(tr.params)
        require(params==changed==reached==set(tr.opt.count) and
                tensors(model.named_buffers())==before,'incomplete cycle or buffer mutation')
        coverage=[]
        for idx,l in enumerate(model.layers):
            for j,bank in enumerate(l.peers):
                prefix=f'layers.{idx}.peers.{j}.'
                def count(s):
                    return sum(n.startswith(prefix+s) for n in reached)
                coverage.append(dict(layer=idx,peer=j,base=count('base.'),
                                     blocks=[count(f'blocks.{k}.') for k in range(len(bank.blocks))]))
        require(all(b['base'] and all(b['blocks']) for b in coverage),'component missed')
        return dict(source='synthetic VincentNativeLM',inventory=inventory,steps=steps,
                    schedule=schedule,coverage=coverage,tensors=len(params),
                    tensor_names_sha=digest(sorted(params)),gates=gates,
                    min_updates=min(tr.opt.count.values()),max_updates=max(tr.opt.count.values()),
                    resident_moments=tr.opt.resident,frozen_unchanged=True,memory=memory())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('schedule',choices=['blocks','rotate','thaw'])
    a=p.parse_args()
    require(not a.path.exists(),'existing receipt')
    env=enter(4)
    out=run(a.schedule)
    with a.path.open('x') as f:
        json.dump(dict(env=env,**out),f,indent=1,allow_nan=False)
    print(a.schedule,out['tensors'],out['memory']['peak_rss'])
