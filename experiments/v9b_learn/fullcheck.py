"""Check every local old answer after checkpoint reload. Never inspect private questions."""
import json,sys
from pathlib import Path
from experiments.v9b_next.common import cpu,check,digest
from .binding import restore,source
from .native import fixture,score,generate,fingerprint,TOK
from .tasks import SEEDS,panel
from .compare import delta
from . import stability,compose,trace

def assess(m):
    return {key:score(m,panel(key)) for key in ('names','single')}

def run(root,seed):
    parent=stability.reference(root,seed,16)
    initial=assess(parent)
    # Native unbatched generation checks on varying lengths after actual learning.
    for key in ('names','single'):
        rows=panel(key)[::len(panel(key))//8]
        for r,g in zip(rows,generate(parent,rows)):
            ref=parent.generate(TOK,r.prompt,max_new_tokens=2)['generated_ids']
            check(ref==g[:len(ref)],'native generation drift')
    output={'before':initial,'parent':fingerprint(parent),'unbatched':16}
    for stage,modes in [('compose-0',compose.MODES),('trace',trace.MODES)]:
        data=json.loads((root/f'{stage}-{seed}.json').read_text())
        check(data['start']==output['parent'],'parent drift')
        for mode in modes:
            identity=[stability.key(seed,16)]
            if stage=='trace':
                identity.extend([mode,source(('trace.py','curriculum.py'))])
            else:
                identity.extend([0,mode,source(('compose.py','curriculum.py'))])
            receipt=data[mode]['checkpoint']
            m=restore(root/f'{stage}-{seed}-{mode}.pt',fixture(seed),receipt,digest(identity))
            report=assess(m)
            changes={k:delta(initial[k],report[k]) for k in initial}
            check(report['names']['mask']==data[mode]['retained']['mask'],'reload loss')
            output[mode]=dict(heldout=report,change=changes,
                              retained=all(d['lost']==0 for d in changes.values()))
            print(seed,mode,changes['names']['lost'],changes['single']['lost'],flush=True)
    with (root/f'full-{seed}.json').open('x') as f:
        json.dump(output,f,sort_keys=True,allow_nan=False)

if __name__=='__main__':
    cpu()
    for seed in SEEDS:
        run(Path(sys.argv[1]),seed)
