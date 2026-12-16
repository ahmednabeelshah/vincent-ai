"""Serial, fresh-process CPU tuner. Never import PyTorch before worker admission."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .hardware import machine, require
from .scope import require_fixture_scope
from experiments.v9b_engine.workload import digest


def choose_host(screens, interval):
    """One stable thread count per training trajectory. First host is the oracle."""
    require(screens and interval > 0, 'empty sweep')
    eligible = []
    for record in screens:
        require(record['workload']==screens[0]['workload'], 'mixed workloads')
        durations = []
        for key in ('train','generate'):
            oracle = screens[0][key][0]['proof']
            winner = next(r for r in record[key] if r['name']==record['selected'][key])
            if not winner['verified'] or winner['proof']!=oracle:
                break
            sec = winner['seconds']
            require(0 < sec and math.isfinite(sec), 'invalid timing')
            durations.append(sec)
        if len(durations)==2:
            eligible.append((durations[0]+2*durations[1]/interval,record['threads']))
    require(eligible,'no exact candidate')
    return min(eligible)[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    src=parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--fixture',action='store_true')
    src.add_argument('--volume',type=Path)
    parser.add_argument('--plan',required=True,type=Path)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--seconds',type=int,default=240)
    parser.add_argument('--workstation-gib',type=int,default=0)
    parser.add_argument('--candidates',type=int,nargs='+')
    parser.add_argument('--until',type=int)
    args=parser.parse_args()
    require_fixture_scope(args.fixture, workstation_gib=args.workstation_gib)
    os.umask(0o077)
    start=time.monotonic()
    maximum=min(machine()['cores'],32 if args.workstation_gib else 4)
    candidates=args.candidates or sorted({1,max(1,maximum//2),maximum})
    require(1<=args.seconds<=604800 and len(set(candidates))==len(candidates)
            and all(1<=n<=maximum for n in candidates),'sweep bounds')
    plan=json.loads(args.plan.read_text())
    require_fixture_scope(args.fixture, plan=plan, workstation_gib=args.workstation_gib)
    root=args.run.resolve()
    require(not args.run.is_symlink() and not root.is_relative_to(Path(__file__).resolve().parents[2]),
            'private output required')
    if args.volume:
        p=args.volume.resolve()
        require(not root.is_relative_to(p) and not p.is_relative_to(root),'parent overlap')
    root.mkdir(parents=True,mode=0o700,exist_ok=True)
    require(root.stat().st_uid==os.getuid() and root.stat().st_mode & 0o077 == 0,'owner-only root')
    signature=digest([candidates,plan,args.workstation_gib,args.fixture])
    command=[sys.executable,'-m','experiments.v9b_round5.run','--auto','--plan',str(args.plan),
             '--workstation-gib',str(args.workstation_gib)]
    command+=['--fixture'] if args.fixture else ['--volume',str(args.volume)]

    def launch(n,screen):
        remaining=int(args.seconds-(time.monotonic()-start))
        require(remaining>0,'sweep time limit')
        cmd=command+['--run',str(root/f'cpu-{n}'),'--threads',str(n),'--seconds',str(remaining)]
        if screen:
            cmd+=['--calibrate-only']
        elif args.until is not None:
            cmd+=['--until',str(args.until)]
        subprocess.run(cmd,check=True,timeout=remaining+5)

    with (root/'.sweep-lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        choice=root/'selection.json'
        if choice.exists():
            saved=json.loads(choice.read_text())
            require(saved['binding']==signature and saved['threads'] in candidates,'sweep changed')
            winner=saved['threads']
        else:
            screens=[]
            for n in candidates:
                launch(n,True)
                screens.append(json.loads((root/f'cpu-{n}'/'calibration.json').read_text()))
            winner=choose_host(screens,plan['interval'])
            with tempfile.NamedTemporaryFile('w',dir=root,delete=False) as f:
                json.dump(dict(binding=signature,threads=winner),f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name,choice)
        launch(winner,False)


if __name__=='__main__':
    main()
