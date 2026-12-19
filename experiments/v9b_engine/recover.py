"""Run one phase in a new process. Synthetic weights only. No external checkpoint needed."""
import argparse
import json
import os
from pathlib import Path
import time
from .resources import enter,require,memory


def main():
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('stage',choices=('continuous','first','interrupt','resume','export','verify'))
    p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--optimizer',default='ram',choices=['ram','paged'])
    args=p.parse_args()
    env=enter()
    from .fit import session,Policy,load_student,export_student
    from .workload import fixture,tensors,stress
    from experiments.v9b_r3.cpu_inference_bench import bench_tokenizer
    import torch
    root=args.directory.resolve()
    require(not root.is_relative_to(Path(__file__).resolve().parents[2]),'use private scratch')
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    out=root/(args.stage+'.json')
    require(not out.exists(),'do not overwrite verified evidence')
    t=time.perf_counter()
    doc=dict(stage=args.stage,scale=args.scale,env=env,source='synthetic VincentNativeLM',
             optimizer=args.optimizer)
    if args.stage=='verify':
        before=json.loads((root/'export.json').read_text())
        m,tok,_,_=load_student(root/'native',before['manifest'])
        doc['state']=tensors(m.state_dict().items())
        doc['tokenizer']=tok.sha256()
        require(doc['state']==before['state'] and doc['tokenizer']==before['tokenizer'],
                'native round trip failed')
    else:
        m,_=fixture(args.scale)
        tok=bench_tokenizer()
        require(tok.vocab_size==m.vocab_size,'tokenizer')
        x,y=stress(6,32)
        goal=dict(first=1,interrupt=2).get(args.stage,3)
        def crash(where):
            if where=='before_publish':
                # Disposable harness only. No cleanup handlers run on this intentional exit.
                os._exit(73)
        journal=root/('reference' if args.stage=='continuous' else 'resume')
        with torch.no_grad():
            doc['frozen_before']=tensors(m.named_buffers())
        doc['run']=session(m,x,y,policy=Policy('workspace',micro=1,optimizer=args.optimizer),
                       journal=journal,total_steps=goal,batch_size=1,tokenizer_hash=tok.sha256(),
                       interval=3 if args.stage=='continuous' else 1,
                       fault=crash if args.stage=='interrupt' else None)
        require(tensors(m.named_buffers())==doc['frozen_before'],'frozen buffer change')
        if args.stage in ('resume','export'):
            reference=json.loads((root/'continuous.json').read_text())['run']
            for key in ('completed','metadata','counts','weights','moments','identity'):
                require(reference[key]==doc['run'][key],f'restart mismatch: {key}')
            require(doc['run']['resumed']==(1 if args.stage=='resume' else 3),'wrong resume step')
        if args.stage=='export':
            doc['state']=tensors(m.state_dict().items())
            doc['tokenizer']=tok.sha256()
            doc['manifest'],_=export_student(m,tok,root/'native',doc['run']['identity'])
    if args.stage!='first':
        # Synthetic continuation, deliberately unrelated to any score panel.
        generated=m.generate(tok,'resume check',max_new_tokens=4,temperature=0.)
        doc['greedy_ids']=generated['generated_ids']
        if args.stage!='continuous':
            uninterrupted=json.loads((root/'continuous.json').read_text())
            require(doc['greedy_ids']==uninterrupted['greedy_ids'],'continuation changed')
    doc.update(seconds=time.perf_counter()-t,memory=memory())
    with out.open('x') as f:
        json.dump(doc,f,indent=1,sort_keys=True,allow_nan=False)
    print(args.stage,doc['seconds'],doc['memory']['peak_rss'],flush=True)


if __name__=='__main__':
    main()
