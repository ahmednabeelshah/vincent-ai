"""Rebuild in an empty scratch path. No job submission, downloads or external weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
    from experiments.v9b_next.common import cpu, catalog, check
    limit = cpu()
    catalog()
    from .worlds import SEEDS
    from . import skills, feedback, cooperate, refine, matched
    check(1 <= args.workers <= min(4,limit),'worker limit')
    root = args.root.resolve()
    check(not root.is_relative_to(Path(__file__).resolve().parents[2]),'outside checkout only')
    root.mkdir(parents=True,exist_ok=False)
    def call(name, *parts):
        subprocess.run([sys.executable,'-m','experiments.v9b_adaptive.'+name,
                        *map(str,parts)],check=True)
    def many(name,seeds,arms=None):
        jobs = itertools.product(seeds,arms) if arms else ((s,) for s in seeds)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda p:call(name,root,*p),jobs))
    first = SEEDS[0]
    seeds = sum(SEEDS,())
    call('worlds',root/'screen.json')
    call('mixed',root)
    many('parents',seeds,('cross','within','shuffle'))
    many('skills',first,skills.POLICIES)
    many('measure',first,('parent',*skills.POLICIES))
    many('audit',first)
    many('cooperate',first,cooperate.ARMS)
    many('validate',first,cooperate.ARMS)
    many('feedback',seeds,feedback.ARMS)
    many('refine',seeds,refine.ARMS)
    many('transfer',seeds,feedback.ARMS+refine.ARMS)
    many('intervene',seeds,('native','flat','focus',*refine.ARMS))
    many('mixed',seeds)
    many('matched',seeds,matched.ARMS)
    call('timing',root)
    many('sparse',seeds,(3,6,8))
    call('analysis',root)


if __name__=='__main__':
    main()
