"""Local-only experiment driver. One bounded group of seeds at a time, no network or private paths."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,os,subprocess,sys

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path,help='New local scratch directory for toy state')
    parser.add_argument('--workers',type=int,choices=(1,2,3),default=1)
    args=parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    from experiments.v9b_next.common import cpu,check,ROOT
    limit=cpu()
    check(1<=args.workers<=limit and Path.cwd()==ROOT,'check CPU affinity and repository root')
    root=args.destination.resolve()
    check(not root.is_relative_to(ROOT),'temporary output outside checkout required')
    root.mkdir(parents=True,exist_ok=False)
    (root/'repeat').mkdir()
    def call(name,*params):
        subprocess.run([sys.executable,'-m',f'experiments.v9b_learn.{name}',*map(str,params)],check=True)
    def stage(name,*extra,seeds=(211,223,227),folder=root):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda s:call(name,s,folder,*extra),seeds))
    call('screen',root/'screen.json')
    for name in ('binding','ground','match'):
        stage(name)
    call('audit',root,'cross')
    for name in ('skills','preserve','anchor','stability'):
        stage(name)
    stage('compose',16,0)
    call('rollout',root)
    stage('trace')
    call('fullcheck',root)
    call('analysis',root)
    stage('replicate',seeds=(307,311,313),folder=root/'repeat')
    call('replication_check',root/'repeat')

if __name__=='__main__':
    main()
