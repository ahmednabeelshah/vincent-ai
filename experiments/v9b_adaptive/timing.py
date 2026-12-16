"""One fresh process per fixture and route. No market access or calls to any provider."""
import json
from pathlib import Path
import sys
import time


def cold(root,seed,mode):
    import resource
    t = time.perf_counter()
    from experiments.v9b_next.common import cpu, catalog, check, digest
    from .worlds import subset, panel
    from . import cooperate, refine, feedback
    from .fusion import run, Route
    from .measure import grade
    cpu()
    catalog()
    rows = tuple(r for r in subset('joint',0,6) if r.domain=='finance')
    check(len(rows)==96 and seed in (401,409,419), 'timing scope')
    start = time.perf_counter()
    if mode=='direct':
        model = cooperate.load(root,seed,'direct')
        cfg,forward = Route(),run
    else:
        model = refine.load(root,seed,'decorrelate')
        cfg,forward = feedback.Memory(sparse=int(mode)),feedback.recurrent
    loaded = time.perf_counter()
    first = grade(model,rows,cfg,forward)
    end = time.perf_counter()
    warm = [grade(model,rows,cfg,forward) for _ in range(5)]
    check(all(g['raw']==first['raw'] for g in warm),'nondeterministic')
    print(json.dumps(dict(seed=seed,mode=mode,first=first,import_setup=start-t,
                          restore=loaded-start,loaded_first=end-start,through_first=end-t,
                          prompts=digest([r.prompt for r in rows]),rss_kib=resource.getrusage(
                              resource.RUSAGE_SELF).ru_maxrss,warm=[g['seconds'] for g in warm]),
                     allow_nan=False),flush=True)
    if mode!='direct':
        old = grade(model,panel('old',0),cfg,forward)
        print(json.dumps(old),flush=True)


def timing(root):
    import subprocess
    from statistics import median
    modes = ['direct','0','8','6','3']
    results = []
    for i,seed in enumerate((401,409,419)):
        arms = {}
        for mode in modes[i:]+modes[:i]:
            cmd = [sys.executable,'-m','experiments.v9b_adaptive.timing',str(root),str(seed),mode]
            start = time.perf_counter()
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as p:
                line = p.stdout.readline()
                elapsed = time.perf_counter()-start
                data = json.loads(line)
                if mode!='direct':
                    data['old'] = json.loads(p.stdout.readline())
                if p.wait():
                    raise RuntimeError('cold process failed')
            data['process_first'] = elapsed
            data['median'] = median(data['warm'])
            arms[mode] = data
        for k,v in arms.items():
            if k!='direct':
                v['same_answers'] = all(v[b]['raw']==arms['0'][b]['raw'] for b in ('old','first'))
        results.append(arms)
        print(seed,[(k,round(v['median'],4),v['first']['correct'],
                     v.get('same_answers')) for k,v in arms.items()],flush=True)
    with (root/'timing.json').open('x') as file:
        json.dump(results,file,allow_nan=False,indent=2)


if __name__ == '__main__':
    if len(sys.argv)==2:
        timing(Path(sys.argv[1]))
    else:
        cold(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
