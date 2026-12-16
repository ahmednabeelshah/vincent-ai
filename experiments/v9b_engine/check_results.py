"""Rebuild derived results and enforce comparisons from local fixture receipts."""
from pathlib import Path
import json
import math
import statistics
import sys

from .resources import LIMIT,MIB,require

ROOT=Path(__file__).resolve().parent/'results'


def read(name):
    with (ROOT/(name+'.json')).open() as f:
        return json.load(f)


def signature(r):
    return ([(v['loss'],v['norm']) for v in r['steps']],
            [r['audit'][k] for k in ('loss','norm','gradient','weights','moments')])


def pair(a,b):
    require(a['args']['seed']==b['args']['seed'] and
            a['input']==b['input'] and a['inventory']==b['inventory'] and
            a['args']['threads']==b['args']['threads'] and a['env']==b['env'] and
            a['args']['steps']==b['args']['steps'],'unmatched controls')
    if a['status']!='complete' or b['status']!='complete':
        return {'comparable':False}
    return dict(comparable=True,exact=signature(a)==signature(b),
                speed=a['median']['seconds']/b['median']['seconds'],
                including_import=a['seconds_with_setup_and_import']/b['seconds_with_setup_and_import'],
                rss_saving_mib=(a['end']['peak_rss']-b['end']['peak_rss'])/MIB)


def numbers(r):
    require(0<r['env']['cpu_count']<=4 and r['env']['address_limit']<=LIMIT and
            r['end']['peak_rss']<=LIMIT and r['end']['peak_virtual']<=LIMIT,'resource budget')
    require(r['inventory']['peers']==27 and r['inventory']['blocks']==56 and
            r['tensors']==395 and r['source']=='synthetic VincentNativeLM','source inventory')
    if r['args']['scale']==1:
        require(r['parameters']==72230283 and r['inventory']['int8_elements']==518578176,
                'full scale drift')
    basic=dict(status=r['status'],completed=len(r['steps']),
               rss_mib=r['end']['peak_rss']/MIB,virtual_mib=r['end']['peak_virtual']/MIB)
    if r['status']=='budget_blocked':
        require(r['failure']['reason']=='memory limit','unexplained failure')
        return basic
    require(r['status']=='complete' and len(r['steps'])==r['args']['steps'] and
            all(math.isfinite(t['loss']) and math.isfinite(t['norm']) for t in r['steps']),
            'failed measurement')
    warm=r['steps'][1:]
    require(warm and r['median']['seconds']==statistics.median(t['seconds'] for t in warm),
            'missing warm updates')
    if r['args']['audit'] and r['args']['backend']!='torch':
        audit=r['audit']
        for kind in ('changed','nonzero'):
            require(audit[kind]==395 and audit[kind+'_groups']=={'banks':27,'expansions':56},
                    'incomplete audited coverage')
    return dict(**basic,**r['median'],cold=r['steps'][0]['seconds'],
                tokens_per_s=r['supervised_per_sec'],startup_and_fit=r['seconds_with_setup_and_import'])


def summary():
    runs=read('benchmarks')
    diag=read('diagnostics')
    recover=read('recovery')
    repeat=read('repeat')
    require(set(repeat)=={'ref_cut','slab'},'repeat missing')
    for key,r in repeat.items():
        numbers(r)
        require(pair(runs[key],r).get('exact'),'replication drift')
    measures={k:numbers(v) for k,v in runs.items()}
    pairs={}
    families={}
    def compare(ref,name,*,exact=True):
        info=pair(runs[ref],runs[name])
        if exact and info['comparable']:
            require(info['exact'],'numerical drift: '+name+' vs '+ref)
        pairs[ref+'__'+name]=info
        return info
    for group,controls,candidates in [
        ('three_cut',[f'ref_cut{s}' for s in ('','_b','_c')],[f'slab{s}' for s in ('','_b','_c')]),
        ('one_cut',['lower0','lower0b','lower0c'],['slab','slab_b','slab_c']),
        ('large_batch',['whole9','whole9_b','whole9_c'],['gate9','gate9_b','gate9_c'])]:
        matched=[[a,b] for a,b in zip(controls,candidates) if compare(a,b)['comparable']]
        require(matched,'no matched measurements')
        vals={}
        for key in ('seconds','rss_mib','optimizer','tokens_per_s','startup_and_fit','backward','forward'):
            vals[key]=[statistics.median(measures[item[i]][key] for item in matched) for i in range(2)]
        families[group]=dict(pairs=matched,medians=vals,
                             ratio=vals['seconds'][0]/vals['seconds'][1],
                             pooled_update_ratio=sum(sum(r['seconds'] for r in runs[a]['steps'][1:])
                                                     for a,b in matched)/
                                sum(sum(r['seconds'] for r in runs[b]['steps'][1:]) for a,b in matched))
    for a,others in [
        ('ref_cut','slab disk remat fused cuts select allcuts gate32 lower01'),
        ('ref_m','workspace_m native_m'),('ref128','work128 start128'),
        ('context','gate512 cut512'),('whole9','gate9cut'),('pre9','tail9'),
        ('tram2','wram2'),('split32','tail32')]:
        for b in others.split():
            compare(a,b)
    for a,b in [('ref128','thin128'),('whole9','pre9'),('whole9','compcut9'),
                ('context','compose512'),('work128','compose128'),('slab','compose32')]:
        compare(a,b,exact=False)
    for key,case in runs.items():
        if key=='accum9' or case['status']!='complete':
            continue
        require(len({s['micro'] for s in case['steps']+[case['audit']]})==1,'microplan changed')
    for name,d in diag.items():
        require(d['memory']['peak_virtual']<=LIMIT and d['env']['cpu_count']<=4,name)
        if name.startswith('coverage_'):
            require(d['frozen_unchanged'] and len(d['coverage'])==27 and d['tensors']==395
                    and sum(len(p['blocks']) for p in d['coverage'])==56 and
                    all(p['base'] and all(p['blocks']) for p in d['coverage']) and d['min_updates']>=1,
                    'staged coverage')
    studies=diag['schedules']['trials']
    require(len(studies)==15 and len({r['seed'] for r in studies})==3,'study missing')
    for seed in {r['seed'] for r in studies}:
        trial=[r for r in studies if r['seed']==seed]
        require(len({(r['start'],r['stream']) for r in trial})==1 and
                len({r['case'] for r in trial})==5 and
                all(r['first_cycle_nonzero']==r['first_cycle_changed']==r['tensors']==395 for r in trial),
                'matched schedule check')
    schedules={}
    for case in sorted({r['case'] for r in studies}):
        rows=[r for r in studies if r['case']==case]
        schedules[case]=dict(initial=statistics.mean(r['initial']['ce'] for r in rows),
                held_ce=statistics.mean(r['heldout']['ce'] for r in rows),
                hits=sum(r['heldout']['hits'] for r in rows),
                supervised=sum(r['heldout']['supervised'] for r in rows),
                updates=[rows[0]['min_updates'],rows[0]['max_updates']],
                stale_relative=[r['stale_if_reused'][-1]['relative'] for r in rows if r['stale_if_reused']])
    for stage,r in recover.items():
        require(r['memory']['peak_virtual']<=LIMIT and r['scale']==1 and r['stage']==stage,'recovery')
    require(recover['resume']['run']['resumed']==1 and recover['export']['run']['resumed']==3
            and recover['first']['run']['completed']==1,'resume boundary')
    require(recover['continuous']['greedy_ids'] and all(
        recover[stage]['greedy_ids']==recover['continuous']['greedy_ids']
        for stage in ('resume','export','verify')),'greedy continuation changed')
    for name in ('resume','export'):
        for key in ('weights','moments','metadata','identity','counts','completed'):
            require(recover[name]['run'][key]==recover['continuous']['run'][key],key+' changed')
    for key in ('state','tokenizer'):
        require(recover['verify'][key]==recover['export'][key],'native export drift')
    return dict(scope='synthetic CPU systems only',measurements=measures,comparisons=pairs,
                matched=families,schedules=schedules,recovery_verified=True)


if __name__=='__main__':
    result=summary()
    if sys.argv[1:]==['--write']:
        with (ROOT/'summary.json').open('x') as f:
            json.dump(result,f,allow_nan=False,indent=1,sort_keys=True)
            f.write('\n')
    else:
        require(not sys.argv[1:] and read('summary')==result,'summary drift')
    print(len(result['measurements']),'cases verified')
