"""Run all checked-out local suites, report actual discovery and hash reviewed sources."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUITES = {
    'adaptive':['experiments.v9b_adaptive.test_adaptive'],
    'learning':['discover','-t','.','-s','experiments/v9b_learn'],
    'previous':['discover','-t','.','-s','experiments/v9b_next'],
    'tokenizer':['discover','-s','experiments/v9b_programs','-p','test_cpu_tokenizer_contract.py'],
    'diagnostic':['experiments.v9b_r3.test_cpu_head_research','experiments.v9b_r3.test_cpu_accuracy_gate',
                  'experiments.v9b_r3.test_frozen_parent_diagnostic'],
}


def main(out):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMBA_NUM_THREADS='2', VINCENT_CPU_KERNEL_TESTS='1')
    tests = {}
    for name,args in SUITES.items():
        p = subprocess.run([sys.executable,'-m','unittest',*args,'-v'],cwd=ROOT,env=env,
                           capture_output=True,text=True)
        log = p.stderr
        count = re.search(r'Ran (\d+) tests in (\S+)s',log)
        names = re.findall(r'^(test_\w+) \(([^)]+)\)',log,re.M)
        if (p.returncode or not count or not log.rstrip().endswith('OK')
                or int(count[1])!=len(names) or not names):
            raise RuntimeError(log[-3000:])
        tests[name] = dict(count=len(names),seconds=float(count[2]),cases=[x[1] for x in names])
        print(name,len(names),flush=True)
    import torch
    from experiments.v9b_next.common import cpu, catalog
    cpu()
    payload = dict(python=platform.python_version(),torch=torch.__version__,
                   inventory=catalog(),total=sum(v['count'] for v in tests.values()),
                   suites=tests,failures=0,skipped=0,
                   sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(HERE.glob('*.py'))})
    with out.open('x') as f:
        json.dump(payload,f,indent=2,sort_keys=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
