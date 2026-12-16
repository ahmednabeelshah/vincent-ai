"""One fresh, address-limited process per benchmark case. No provider or real data."""
import argparse
import json
from pathlib import Path
import statistics
import time

from .resources import enter, memory, require


def torch_update(m,opt,x,y,cuts,audit):
    import torch
    from .remat import cut_layers
    from .workload import tensors
    start=time.perf_counter()
    opt.zero_grad(set_to_none=True)
    with cut_layers(m,cuts):
        begin=time.perf_counter()
        loss=m(x,labels=y)['loss']
        fwd=time.perf_counter()
        loss.backward()
        bwd=time.perf_counter()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    clip=time.perf_counter()
    if audit:
        grad=tensors((n,p.grad) for n,p in m.named_parameters())
    before=time.perf_counter()
    opt.step()
    end=time.perf_counter()
    result=dict(loss=float(loss.detach()),norm=float(norm),micro=len(x),tokens=int((y[:,1:]!=-100).sum()),
                prep=begin-start,forward=fwd-begin,backward=bwd-fwd,clipping=clip-bwd,
                optimizer=end-before,seconds=end-start)
    if audit:
        result.update(gradient=grad,weights=tensors(m.named_parameters()),
                      moments=tensors((k+n,opt.state[p][v]) for n,p in m.named_parameters()
                      for k,v in [('mean.','exp_avg'),('variance.','exp_avg_sq')]))
    return result


def run(args,doc):
    from contextlib import ExitStack
    t0=time.perf_counter()
    import torch
    from .train import Trainer,Policy
    from .workload import fixture,stress,tensors
    start=time.perf_counter()
    m,info=fixture(args.scale,args.seed)
    x,y=stress(args.batch,args.width)
    doc.update(load=time.perf_counter()-start,inventory=info,
               input=tensors([('x',x),('y',y)]),parameters=sum(p.numel() for p in m.parameters()),
               tensors=len(list(m.parameters())),after_load=memory())
    cuts=tuple(map(int,args.cuts))
    rows=doc['steps']
    setup=time.perf_counter()
    with ExitStack() as stack:
        if args.backend=='torch':
            require(args.optimizer=='ram' and args.head=='all' and args.micro==0,'reference settings')
            opt=torch.optim.AdamW(m.parameters(),lr=.0003,foreach=False,fused=False)
            def update(audit):
                return torch_update(m,opt,x,y,cuts,audit)
        else:
            backend=args.backend
            if backend=='compose':
                from .composition import Composed
                require(args.micro>0,'explicit batch required for experimental composition')
                comp=stack.enter_context(Composed(m).active())
                doc['experimental_composition_bytes']=comp.bytes
                backend='native'
            pol=Policy(backend,cuts,args.optimizer,head=args.head,micro=args.micro,defer_routes=not args.prepass)
            trainer=stack.enter_context(Trainer(m,pol))
            doc['setup_info']=trainer.setup
            def update(audit):
                # Only the historical allocator-sensitivity diagnostic replans per step.
                plan=trainer.plan(len(x),x.size(1)) if args.replan_probe else None
                return trainer.update(x,y,audit=audit,micro=plan)
        doc['setup']=time.perf_counter()-setup
        doc['before_fit']=memory()
        for i in range(args.steps):
            row=update(False)
            rows.append(row)
            print(i+1,round(row['seconds'],3),round(row['loss'],7),memory()['peak_rss'],flush=True)
        doc['fit_wall']=time.perf_counter()-start
        doc['pre_audit']=memory()
        doc['seconds_with_setup_and_import']=time.perf_counter()-t0
        warm=rows[1:] or rows
        doc['median']={k:statistics.median(r[k] for r in warm)
                       for k in ('forward','backward','optimizer','seconds')}
        doc['supervised_per_sec']=sum(r['tokens'] for r in warm)/sum(r['seconds'] for r in warm)
        doc['status']='timed'
        if args.audit:
            row=update(True)
            for key in ('nonzero','changed'):
                if key in row:
                    names=row.pop(key)
                    row[key]=len(names)
                    by_group={'banks':0,'expansions':0}
                    for i,layer in enumerate(m.layers):
                        for j,b in enumerate(layer.peers):
                            prefix=f'layers.{i}.peers.{j}.'
                            by_group['banks']+=int(any(n.startswith(prefix+'base.') for n in names))
                            for k in range(len(b.blocks)):
                                by_group['expansions']+=int(any(n.startswith(prefix+f'blocks.{k}.') for n in names))
                    row[key+'_groups']=by_group
            doc['audit']=row
        doc['status']='complete'


def main():
    start=time.perf_counter()
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('backend',choices=['torch','native','tape','fused_tape','workspace','selective','compose'])
    p.add_argument('--optimizer',default='ram')
    p.add_argument('--replan-probe',action='store_true')
    p.add_argument('--prepass',action='store_true')
    p.add_argument('--head',default='all')
    p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--seed',type=int,default=261216)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--micro',type=int,default=0)
    p.add_argument('--cuts',default='')
    p.add_argument('--no-audit',dest='audit',action='store_false')
    args=p.parse_args()
    require(not args.out.exists() and args.steps>=1,'new receipt and positive updates required')
    doc=dict(source='synthetic VincentNativeLM',args={k:v for k,v in vars(args).items() if k!='out'},
             steps=[],env=enter(args.threads),status='initializing')
    try:
        run(args,doc)
    except (RuntimeError,MemoryError,ValueError) as exc:
        msg=str(exc)
        if isinstance(exc,MemoryError) or any(x in msg for x in
                ('allocate memory','insufficient headroom','out of memory','Cannot allocate','bad_alloc')):
            doc['failure']=dict(kind=type(exc).__name__,phase=doc['status'],reason='memory limit')
            doc['status']='budget_blocked'
        else:
            raise
    doc.update(end=memory(),elapsed=time.perf_counter()-start)
    with args.out.open('x') as f:
        json.dump(doc,f,sort_keys=True,indent=1,allow_nan=False)
        f.write('\n')
    print(doc['status'],round(doc['elapsed'],2),flush=True)


if __name__=='__main__':
    main()
