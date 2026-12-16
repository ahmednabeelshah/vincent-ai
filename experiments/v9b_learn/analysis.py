"""Read-only stage comparisons. Only writes a new development summary."""
import json,sys
from pathlib import Path
from experiments.v9b_next.common import check,cpu,digest,sha
from .tasks import SEEDS,panel,sample,manifest
from .compare import summarize,delta,bits
from .rollout import test_rows
from .skills import eligible
from .compose import panels
from . import binding,match,skills,stability

def read(root,name):
    return {s:json.loads((root/f'{name}-{s}.json').read_text()) for s in SEEDS}

def summarize_runs(root):
    metadata=json.loads((root/'screen.json').read_text())
    check(all(metadata['development'][f]['split']==manifest(f) for f in [0,1]),'data drift')
    studies={k:read(root,k) for k in ('lookup','ground','match','skills','anchor','protect',
                                      'stable','compose-0','trace','rollout','audit','full')}
    results={}
    linkage={}
    base={}
    joined={}
    for seed in SEEDS:
        def get(k):
            return studies[k][seed]
        base[seed]=get('skills')
        lookup=get('lookup')
        check(lookup['source']==binding.source() and not lookup['negative']['passed'],'negative control')
        clean=lookup['clean']['curve'][-1]
        group=get('match')
        check(group['cross']['passed'] and group['cross']['checkpoint']['identity']==match.key(seed,'cross')
              and group['cross']['checkpoint']['state']==get('skills')['before']['initial'],'parent')
        check(get('audit')['trained']['updated']==83 and get('audit')['padding']['fixed_gradient_l2']<1e-5,
              'audit mismatch')
        joined[seed]={k:dict(v,retained=v['fit']) for k,v in group.items()}
        joined[seed].update(before=dict(retained=clean['fit'],novel=clean['novel']),
                            aligned=get('ground')['aligned'])
        for mode in skills.MODES:
            check(get('skills')[mode]['checkpoint']['identity']==skills.identity(seed,mode),'skill identity')
        final=get('stable')['16']
        check(eligible(final) and final['checkpoint']['identity']==stability.key(seed,16),'competence')
        state=final['checkpoint']['state']
        check(state==get('compose-0')['start']==get('trace')['start']==get('rollout')['initial'],'unmatched')
        for stage in [get('compose-0'),get('trace'),*get('rollout')['folds']]:
            for k,v in [('retained','retained'),('single','novel')]:
                check(stage['before'][k]['mask']==final[v]['mask'],'baseline mismatch')
        linkage[seed]=dict(lookup=group['cross']['checkpoint']['state'],stable=state)
    results['binding']=summarize(panel('names'),joined,'cross',['before','aligned','shuffle','within'],
                                 'novel',['retained'])
    rows=sample('single',groups=4)
    for label,stage,arm,controls in [
        ('placement','skills','replay',['all4','all1','gold']),
        ('freeze','protect','last',['first','replay']),
        ('anchor','anchor','cross',['rate','shuffle','replay']),
        ('consolidation','stable','16',['24','cross'])]:
        trials={s:{**base[s],**studies['anchor'][s],**studies[stage][s]} for s in SEEDS}
        results[label]=summarize(rows,trials,arm,controls,'novel',['retained'])
    old=['retained','single']
    for arm,controls in [('credit',['direct','miscredit']),('mine',['credit','direct','miscredit'])]:
        results[arm]=summarize(panels(0)['joint'],studies['compose-0'],arm,controls,'joint',old)
    results['trace']=summarize(panels(0)['joint'],studies['trace'],'state',['copy','shuffle'],'joint',old)
    for fold in range(2):
        runs={s:v['folds'][fold] for s,v in studies['rollout'].items()}
        for name,items in test_rows(fold).items():
            results[f'carry_{fold}_{name}']=summarize(items,runs,'carry',
                                        ['detached','other','reverse','direct'],name,old)
    for label,mode in [('credit','credit'),('mine','mine'),('trace','state')]:
        for seed in SEEDS:
            old=studies['full'][seed]
            check(old['parent']==linkage[seed]['stable'],'mismatched old reference')
            candidate=old[mode]
            changes={k:delta(v,candidate['heldout'][k]) for k,v in old['before'].items()}
            check(changes==candidate['change'],'loss audit')
            results[label]['seeds'][seed]['all_old']=changes
            if any(v['lost'] for v in changes.values()):
                results[label]['seeds'][seed]['passed']=False
                results[label]['screen_pass']=False
    return dict(source_files={p.name:sha(p.read_bytes()) for p in sorted(root.glob('*.json'))
                              if p.name not in ('summary.json','tests.json')},
                linkage=linkage,comparisons=results,promotion=False,private_evaluation=False)

if __name__=='__main__':
    cpu()
    root=Path(sys.argv[1])
    data=summarize_runs(root)
    for name,r in data['comparisons'].items():
        print(name,r['screen_pass'],{k:round(v['mean'],3) for k,v in r['contrasts'].items()})
    with (root/'summary.json').open('x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
