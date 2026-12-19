"""Public fixture-only CPU admission adapted from Round 5 resources.py (aaa5a4787d5a80e222296c9be4973e85b35de8ea). Same resource and hosted-runner controls; only fixture dependency lock and entrypoint differ."""
import os
import resource
import sys
from pathlib import Path

MIB = 1 << 20
LIMIT = 4096 * MIB
MAX_CORES = 4
GIB = 1024 * MIB
GITHUB_MAX_LIMIT = 13 * GIB
GITHUB_RESERVE = 2 * GIB
_admitted_limit = LIMIT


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


def cpu_profile():
    profile = os.environ.get('VINCENT_CPU_PROFILE', 'bounded')
    require(profile in ('bounded', 'github-public'), 'unknown CPU profile')
    if profile == 'github-public':
        require(os.environ.get('GITHUB_ACTIONS') == 'true'
                and os.environ.get('RUNNER_ENVIRONMENT') == 'github-hosted'
                and os.environ.get('GITHUB_REPOSITORY') == 'ahmednabeelshah/vincent-ai',
                'GitHub public CPU profile requires hosted Vincent Actions')
    return profile


def available_memory():
    available = next(int(row.split()[1]) * 1024
                     for row in Path('/proc/meminfo').read_text().splitlines()
                     if row.startswith('MemAvailable:'))
    cap = Path('/sys/fs/cgroup/memory.max')
    if cap.exists() and cap.read_text().strip() != 'max':
        used = int(Path('/sys/fs/cgroup/memory.current').read_text())
        available = min(available, max(0, int(cap.read_text()) - used))
    return available


def budget(profile, available):
    require(profile in ('bounded', 'github-public') and available >= 0, 'invalid CPU budget input')
    if profile == 'bounded':
        return LIMIT
    # Conservative address-space limit, not a promise of physical allocation.
    return max(0, min(GITHUB_MAX_LIMIT, available * 85 // 100, available - GITHUB_RESERVE))


def enter(threads=4, limit=None):
    global _admitted_limit
    require(sys.platform=='linux' and isinstance(threads,int) and 1<=threads<=MAX_CORES,
            'one to four Linux CPU cores required')
    profile = cpu_profile()
    available = available_memory()
    ceiling = budget(profile, available)
    requested = (GITHUB_MAX_LIMIT if profile == 'github-public' else LIMIT) if limit is None else limit
    require(isinstance(requested, int) and 768*MIB <= requested <= (GITHUB_MAX_LIMIT if profile == 'github-public' else LIMIT), 'invalid address-space limit')
    limit = min(requested, ceiling)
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
    _admitted_limit = limit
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
    for row in Path(__file__).with_name('independent_integration_requirements.lock').read_text().splitlines():
        name,pin=row.split('==')
        require(version(name)==pin, f'wrong CPU package: {name}')
    require(version('torch')=='2.5.1+cpu', 'wrong CPU torch package')
    import torch
    require(torch.version.cuda is None and torch.version.hip is None, 'CPU build required')
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return dict(cpu_count=threads, address_limit=limit, torch=str(torch.__version__),
                python=sys.version.split()[0], profile=profile, available_bytes=available,
                budget_ceiling=ceiling)


def ensure():
    import torch
    bound=resource.getrlimit(resource.RLIMIT_AS)[0]
    require(os.environ.get('NUMBA_THREADING_LAYER')=='workqueue'
            and torch.get_num_threads()==len(os.sched_getaffinity(0))
            and torch.get_num_threads()==int(os.environ.get('NUMBA_NUM_THREADS','0')),
            'worker limits changed')
    require(0<bound<=_admitted_limit and 1<=len(os.sched_getaffinity(0))<=MAX_CORES
            and 1<=torch.get_num_threads()<=MAX_CORES and torch.get_num_interop_threads()==1
            and torch.version.cuda is None and torch.version.hip is None
            and torch.are_deterministic_algorithms_enabled(), 'CPU preflight required')
    return bound


def room():
    return ensure()-memory()['virtual']


if __name__ == '__main__':
    import json
    import runpy
    import glob
    require(cpu_profile() == 'github-public', 'fixture runner is GitHub-only')
    mode = sys.argv[1] if len(sys.argv)==2 else None
    require(mode in ('tests', 'screen'), 'expected tests or screen')
    print('CPU_ADMISSION=' + json.dumps(enter(1)), flush=True)
    assert ensure() > 0
    if mode == 'tests':
        sys.argv = ['pytest', '-q'] + sorted(glob.glob('tests/test_codex_adaptive_*.py'))
        runpy.run_module('pytest', run_name='__main__')
    else:
        sys.argv = ['codex_adaptive_screen', '--out', 'artifacts/codex-adaptive-screen.json']
        runpy.run_module('experiments.codex_adaptive_screen', run_name='__main__')
if __name__ == "__main__":
    import json
    require(cpu_profile() == 'github-public', 'regression runner is GitHub-only')
    print('CPU_ADMISSION=' + json.dumps(enter(1)), flush=True)
    assert ensure() > 0
    import pytest
    import xml.etree.ElementTree as ET
    target = Path("artifacts/independent-integration-tests.xml")
    target.parent.mkdir(exist_ok=True)
    rc = pytest.main(["-q", "-p", "no:cacheprovider", "--junitxml=" + str(target),
                      "tests/test_independent_integration_audit.py",
                      "tests/test_cross_system_real_modules.py",
                      "tests/test_cross_system_phase2.py",
                      "tests/test_cross_system_integration.py"])
    require(target.is_file(), "missing regression receipt")
    suites = ET.parse(target).getroot()
    cases = list(suites.iter("testcase"))
    require(len(cases) >= 20 and not list(suites.iter("skipped")),
            "incomplete regression collection or silent skip")
    raise SystemExit(rc)
