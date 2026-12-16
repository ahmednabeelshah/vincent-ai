"""Linux process limits. Call enter() at the start of a dedicated Python process."""
import os
import resource
import sys
from pathlib import Path

MIB = 1 << 20
LIMIT = 4096 * MIB
MAX_CORES = 4


def require(ok, message):
    if not ok:
        raise ValueError(message)


def memory():
    with open('/proc/self/status') as f:
        fields = {line.split(':')[0]: int(line.split()[1]) * 1024
                  for line in f if line.startswith(('VmSize:', 'VmRSS:', 'VmPeak:', 'VmHWM:'))}
    return dict(virtual=fields['VmSize'], rss=fields['VmRSS'],
                peak_virtual=fields['VmPeak'], peak_rss=max(fields['VmHWM'],
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))


def enter(threads=4, limit=LIMIT):
    require(sys.platform=='linux' and isinstance(threads,int) and 1<=threads<=MAX_CORES,
            'one to four Linux CPU cores required')
    require(768*MIB<=limit<=LIMIT, 'invalid address-space limit')
    require('torch' not in sys.modules and 'numba' not in sys.modules and 'numpy' not in sys.modules,
            'run in a new process before importing numerical packages')
    current, hard = resource.getrlimit(resource.RLIMIT_AS)
    for bound in (current,hard):
        if bound != resource.RLIM_INFINITY:
            limit=min(limit,bound)
    cap=Path('/sys/fs/cgroup/memory.max')
    if cap.exists() and cap.read_text().strip()!='max':
        limit=min(limit,int(cap.read_text()))
    require(limit>memory()['virtual']+256*MIB,'insufficient headroom')
    resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
    allowed=sorted(os.sched_getaffinity(0))
    quota=Path('/sys/fs/cgroup/cpu.max')
    if quota.exists():
        q,p=quota.read_text().split()
        if q!='max':
            require(threads<=max(1,int(q)//int(p)), 'thread count exceeds quota')
    require(len(allowed)>=threads,'insufficient CPU affinity')
    os.sched_setaffinity(0,allowed[:threads])
    os.environ.update(CUDA_VISIBLE_DEVICES='', NUMBA_THREADING_LAYER='workqueue',
                      NUMBA_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
                      MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1',
                      OMP_MAX_ACTIVE_LEVELS='1', OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE',
                      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    from importlib.metadata import version
    lock=Path(__file__).resolve().parents[1]/'v9b_next/requirements.lock'
    for row in lock.read_text().splitlines():
        name,pin=row.split('==')
        require(version(name)==pin, f'wrong CPU package: {name}')
    import torch
    require(torch.version.cuda is None and torch.version.hip is None, 'CPU build required')
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return dict(cpu_count=threads, address_limit=limit, torch=str(torch.__version__),
                python=sys.version.split()[0])


def ensure():
    import torch
    bound=resource.getrlimit(resource.RLIMIT_AS)[0]
    require(os.environ.get('NUMBA_THREADING_LAYER')=='workqueue'
            and torch.get_num_threads()==len(os.sched_getaffinity(0))
            and torch.get_num_threads()==int(os.environ.get('NUMBA_NUM_THREADS','0')),
            'worker limits changed')
    require(0<bound<=LIMIT and 1<=len(os.sched_getaffinity(0))<=MAX_CORES
            and 1<=torch.get_num_threads()<=MAX_CORES and torch.get_num_interop_threads()==1
            and torch.version.cuda is None and torch.version.hip is None
            and torch.are_deterministic_algorithms_enabled(), 'CPU preflight required')
    return bound


def room():
    return ensure()-memory()['virtual']
