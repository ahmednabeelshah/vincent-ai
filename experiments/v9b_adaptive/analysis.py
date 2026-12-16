"""Replay paired response, provenance and retention checks. No model or private data required."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys
import numpy as np
from experiments.v9b_next.common import check, digest
from experiments.v9b_learn.compare import bits, delta, summarize, verify
from . import cooperate, feedback, matched, parents, refine, skills
from .worlds import SEEDS, panel
from .mixed import mixed


def read(root, stem):
    return json.loads((root/f'{stem}.json').read_text())


def totals(items):
    for r in items:
        bits(r)
    return {k:sum(r[k] for r in items) for k in ('correct','n','pairs')}


def benchmark(root):
    timing = read(root,'timing')
    check(len(timing)==3 and {t['0']['seed'] for t in timing}==set(SEEDS[0]), 'latency seeds')
    out = {}
    for mode in ('direct','0','8','6','3'):
        t = [v[mode] for v in timing]
        check(all(len(v['warm'])==5 and v['median']==median(v['warm']) and
                  v['first']['n']==96 for v in t) and len({v['prompts'] for v in t})==1, 'cost')
        out[mode] = {k:median(v[k] for v in t) for k in
                     ('process_first','restore','loaded_first','median','rss_kib')}
        out[mode]['batch_correct'] = sum(v['first']['correct'] for v in t)
        if mode in ('0','direct'):
            continue
        lost, wins = Counter(),Counter()
        for f,seeds in enumerate(SEEDS):
            for seed in seeds:
                sparse = read(root,f'sparse-{seed}-{mode}')
                reference = read(root,f'transfer-{seed}-decorrelate')
                reference.update(read(root,f'mixed-{seed}-decorrelate'))
                for key in ('old','single','joint','deep','2','4'):
                    d = sparse[key]
                    ref,trial = reference[key],d['measured']
                    metrics = delta(ref,trial)
                    check(metrics['lost']==d['lost'] and metrics['gained']==d['wins']
                          and trial['bank_tokens']*9==ref['bank_tokens']*int(mode)
                          and d['exact']==(ref['raw']==trial['raw']), 'sparse drift')
                    lost[key]+=d['lost']
                    wins[key]+=d['wins']
        out[mode].update(lost=dict(lost),wins=dict(wins),lost_total=sum(lost.values()),
                         batch_exact=all(v['first']['raw']==r['0']['first']['raw']
                                         for v,r in zip(t,timing)))
    return out


def analyze(root):
    fits = []
    def family(seed,prefix,arms,identity,initial=None):
        candidates = {}
        for arm in arms:
            v = read(root,f'{prefix}-{seed}-{arm}')
            check(v['arm']==arm and v['seed']==seed and
                  v['checkpoint']['identity']==identity(seed,arm),'mislinked checkpoint')
            check(initial is None or initial==v['initial'],'wrong initial')
            fits.append(v)
            candidates[arm] = v
        check(len({(v['initial'], v.get('stream'), v['steps']) for v in candidates.values()})==1,
              'unmatched training')
        return candidates

    stages, contrasts = {}, {}
    for f,seeds in enumerate(SEEDS):
        bind, table, single, coop = {}, {}, {}, {}
        for s in seeds:
            b = family(s,'bind',('cross','shuffle','within'),parents.identity)
            bind[s] = b
            origin = b['cross']['checkpoint']['state']
            before = b['cross']['old']
            table[s] = {'before':dict(old=before)}
            if f==0:
                skill = family(s,'skill',skills.POLICIES,skills.key,origin)
                single[s] = {'before':dict(old=before)}
                for a,r in skill.items():
                    g = read(root,f'grade-{s}-{a}')
                    check(r['checkpoint']['state']==g['state'],'skill grade')
                    single[s][a] = g
                ref = skill['selective']['checkpoint']['state']
                aligned = family(s,'coop',cooperate.ARMS,cooperate.identity,ref)
                coop[s] = {'before':single[s]['selective']}
                for a,r in aligned.items():
                    g = read(root,f'result-{s}-{a}')
                    check(r['checkpoint']['state']==g['state'],'coop grade')
                    for key in ('old','single'):
                        check(delta(coop[s]['before'][key],g[key])['lost']==g['lost'][key],
                              'retention mismatch')
                    coop[s][a] = g
            reports = family(s,'memory',feedback.ARMS,feedback.identity,origin)
            reports.update(family(s,'refine',refine.ARMS,refine.identity,origin))
            controls = family(s,'matched',matched.ARMS,matched.identity,origin)
            check(len({(v['stream'],v['steps']) for v in [*reports.values(),*controls.values()]})
                  ==1,'unmatched feedback')
            for a,r in reports.items():
                g = read(root,f'transfer-{s}-{a}')
                check(r['checkpoint']['state']==g['state'] and
                      g['controls']['intact']['raw']==g['controls']['sham']['raw'],'feedback grade')
                g.update(read(root,f'mixed-{s}-{a}'))
                for d in (2,4):
                    verify(mixed(f,d),g[str(d)])
                if a not in ('off','shuffled'):
                    site = read(root,f'exchange-{s}-{a}')
                    check(site['state']==g['state'],'exchange identity')
                    g['site'] = site
                table[s][a] = g
            for a,g in controls.items():
                table[s]['matched_'+a] = g
            for a,g in table[s].items():
                if a=='before':
                    continue
                for key in ('old','single','joint','deep'):
                    verify(panel(key,f),g[key])
                check(delta(before,g['old'])['lost']==g['original_lost'],'binding losses')
        def screen(trials,arm,controls,task,old):
            return summarize(panel(task,f),trials,arm,controls,task,old,seeds)
        if f==0:
            stages['supervision'] = {a:dict(
                single=totals([single[s][a]['single'] for s in seeds]),
                lost=[delta(single[s]['before']['old'],single[s][a]['old'])['lost'] for s in seeds],
                seconds=median(single[s][a]['single']['seconds'] for s in seeds))
                for a in skills.POLICIES}
            stages['cooperation'] = {a:dict(
                joint=totals([coop[s][a]['joint'] for s in seeds]),
                deep=totals([coop[s][a]['deep'] for s in seeds]),
                lost=[sum(coop[s][a]['lost'].values()) for s in seeds],
                training_seconds=median(read(root,f'coop-{s}-{a}')['seconds'] for s in seeds))
                for a in cooperate.ARMS}
            contrasts['supervision'] = screen(single,'selective',['all','none','replay'],'single',['old'])
            for a in cooperate.ARMS[1:]:
                controls = ['direct'] if a!='staged' else ['direct','joint','mismatch']
                contrasts['coop_'+a] = screen(coop,a,controls,'joint',['old','single'])
        fb = {}
        for a in table[seeds[0]]:
            if a=='before':
                continue
            data = [table[s][a] for s in seeds]
            fb[a] = {k:totals([g[k] for g in data]) for k in
                     ('old','single','joint','deep','2','4') if k in data[0]}
            fb[a]['lost'] = [g['original_lost'] for g in data]
            if 'site' in data[0]:
                fb[a]['donor'] = [g['site']['query']['donor'] for g in data]
                fb[a]['earlier_own'] = [g['site']['earlier']['own'] for g in data]
        stages[f'feedback_{f}'] = fb
        for label,arm,controls in [
            ('feedback','native',['off','shuffled']),
            ('focus','focus',['native','flat']),
            ('decorrelation','decorrelate',['native']),
            ('drop','drop',['native']),
            ('feedback_matched','decorrelate',['matched_off','matched_shuffled']),
            ('router_matched','decorrelate',['matched_flat'])]:
            contrast = screen(table,arm,controls,'joint',['old'])
            probes = [table[s][arm]['controls'] for s in seeds]
            contrast['causal_cut'] = all(x['intact']['pairs']>x['cut']['pairs'] for x in probes)
            contrasts[f'{label}_{f}'] = contrast
    check(len(fits)==117 and sum(x['steps'] for x in fits)==49920,'coverage')
    return dict(fits=len(fits),steps=sum(x['steps'] for x in fits),
                training_seconds_sum=sum(x['seconds'] for x in fits),
                timing=benchmark(root),stages=stages,contrasts=contrasts,
                native_improvement=False,promotion=False)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    obj = analyze(root)
    with (root/'summary.json').open('x') as stream:
        json.dump(obj,stream,sort_keys=True,indent=2,allow_nan=False)
