"""Re-run named local bench cases in separate, serial CPU processes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from .resources import require


def arguments(case):
    args=dict(case['args'])
    words=[args.pop('backend')]
    if args.pop('replan_probe',False):
        words.append('--replan-probe')
    if args.pop('prepass',True):
        # Original measurements before deferred statistics had a complete prepass.
        words.append('--prepass')
    if not args.pop('audit'):
        words.append('--no-audit')
    for key,value in args.items():
        require(key in {'head','batch','micro','width','optimizer','cuts','steps','threads',
                        'scale','seed'},'unknown option')
        words.extend(['--'+key,str(value)])
    return words


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('names',nargs='+',help='case names in results/benchmarks.json, or all')
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    path=args.directory.resolve()
    require(not path.is_relative_to(root.parents[1]),'use dedicated private scratch')
    path.mkdir(parents=True,mode=0o700,exist_ok=True)
    cases=json.loads((root/'results'/'benchmarks.json').read_text())
    names=list(cases) if args.names==['all'] else args.names
    require(len(set(names))==len(names) and set(names)<=set(cases),'duplicate or unknown case')
    for name in names:
        require(name.isidentifier() and not (path/(name+'.json')).exists(),'invalid name or existing file')
    for name in names:
        dest=path/(name+'.json')
        command=[sys.executable,'-m','experiments.v9b_engine.bench',str(dest),*arguments(cases[name])]
        if name=='accum9' and '--replan-probe' not in command:
            command.append('--replan-probe')
        print(name,flush=True)
        subprocess.run(command,check=True,cwd=root.parents[1])
        got=json.loads(dest.read_text())
        expected=cases[name]
        if got['status']!=expected['status']:
            print('Different memory outcome',name,got['status'])
        if got['status']=='complete':
            for key in ('input','inventory','parameters'):
                require(got[key]==expected[key],key+' drift')
            if 'audit' in expected:
                for key in ('gradient','weights','moments','loss','norm'):
                    require(got['audit'][key]==expected['audit'][key],name+' changed '+key)
                require([(r['loss'],r['norm']) for r in got['steps']]==
                        [(r['loss'],r['norm']) for r in expected['steps']],name+' trajectory drift')
