"""Offline arithmetic and consistency checks over synthetic receipts. No ML runtime."""
from pathlib import Path
from statistics import median
import json

ROOT = Path(__file__).parent


def read(name):
    row = json.loads((ROOT/(name+'.json')).read_text())
    if row.get('synthetic') is not True or row.get('promoted', False):
        raise ValueError('engineering scope only')
    return row


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def main():
    trials = read('compare')['trials']
    check([t['seed'] for t in trials] == [13,29,47], 'seed set')
    for arm in ('control','rank','banks','protect','joint'):
        dev = retained = 0
        for trial in trials:
            item = trial['arms'][arm]
            check(item['steps']==24,'budget')
            for split,n in [('dev',16),('retention',4)]:
                metrics = item['scores'][split]
                bits = metrics['bits']
                reference = trial['arms']['control']['scores'][split]['bits']
                check(len(bits)==n and sum(bits)==metrics['correct'],'counts')
                delta = item['vs_control'][split]
                check(sum(a and not b for a,b in zip(bits,reference,strict=True))==delta['wins']
                      and sum(b and not a for a,b in zip(bits,reference,strict=True))==delta['losses'],
                      'paired discrepancy')
            dev += item['scores']['dev']['correct']
            retained += item['scores']['retention']['correct']
        print(f'{arm:9} {dev}/48 development, {retained}/12 retention')
    a,b = read('sustain')['passes']
    check(a['identity']==b['identity'] and a['completed']==b['resumed']==500 and b['completed']==1000
          and b['status']=='completed' and a['frozen']==b['frozen'],'sustained replay')
    a,b = [read('size_'+k) for k in ('native','workspace')]
    check(a['step']==b['step'] and a['buffers_equal'] and b['buffers_equal']
          and a['inventory']==b['inventory'] and a['step']['changed']==395,'large parity')
    print('RSS reduction %.2f%%' % (100*(1-b['memory']['peak_rss']/a['memory']['peak_rss'])))
    for n in (1,2,4):
        screen = read('r4speed'+str(n))['screen']
        for kind in ('train','generate'):
            records = screen[kind]
            winner = next(r for r in records if r['name']==screen['selected'][kind])
            check(winner['proof']==records[0]['proof'] and winner['verified'],'numerical mismatch')
            check(all(median(r['warm'])==r['median'] for r in records if r.get('verified')),'timing')
            print(n,kind,winner['name'],'warm %.2fx, measured %.2fx' % (
                records[0]['median']/winner['median'],records[0]['measured']/winner['measured']))
    results = read('integration')['cases']
    ref = results['final-reference']
    for run in results.values():
        check(run['completed']==4 and all(run[k]==ref[k] for k in ('weights','frozen','scores')),
              'restart or workstation discrepancy')
    print('Synthetic receipt checks passed')


if __name__=='__main__':
    main()
