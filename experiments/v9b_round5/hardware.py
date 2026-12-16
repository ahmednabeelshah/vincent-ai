"""Process admission. No accelerator discovery calls on the CPU-only path."""
import os
from pathlib import Path
import resource
import sys
from contextlib import contextmanager
from importlib.metadata import version

from experiments.v9b_engine.resources import MIB, require, memory, enter, ensure, cpu_profile

GIB = 1024 * MIB


def machine():
    def read(key):
        path = Path('/sys/fs/cgroup') / key
        return path.read_text().strip() if path.exists() else 'max'

    available = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    capacity = read('memory.max')
    if capacity != 'max':
        available = min(available, int(capacity) - int(read('memory.current')))
    cores = len(os.sched_getaffinity(0))
    quota = read('cpu.max').split()
    if quota[0] != 'max':
        cores = min(cores, max(1, int(quota[0]) // int(quota[1])))
    return dict(cores=cores, available_bytes=available)


def start(threads=0, *, workstation_gib=0):
    """Dedicated Linux / WSL2 CPU process. Default preserves the 4 GiB engine."""
    require(sys.platform == 'linux' and not {'torch','numpy','numba'}.intersection(sys.modules),
            'start in a clean Linux process')
    info = machine()
    ceiling = 32 if workstation_gib else 4
    count = threads or min(info['cores'], ceiling)
    require(1 <= count <= min(info['cores'], ceiling), 'CPU quota')
    bridge = version('torch') == '2.10.0+cpu'
    require(cpu_profile() != 'github-public' or (not workstation_gib and not bridge),
            'GitHub hosted CPU uses the admitted native profile only')
    if not workstation_gib and not bridge:
        return {**info, **enter(count)}
    if bridge:
        import hashlib
        import platform
        require(not workstation_gib and sys.version_info[:3] == (3,13,5)
                and platform.machine() == 'x86_64', 'bridge CPU platform')
        lock = Path(__file__).resolve().parents[2]/'bridge/local-cpu.lock'
        require(hashlib.sha256(lock.read_bytes()).hexdigest() ==
                'd9901f64a3d335c8ff8a7c011a672d5ffced22cc5d4d5324960594ec8cf848bb',
                'bridge lock drift')
        workstation_gib = 4
    # Separate, explicit profile. Never change the existing engine's limits.
    require(bridge or 4 < workstation_gib <= 64, 'workstation cap')
    bounds = [b for b in resource.getrlimit(resource.RLIMIT_AS) if b > 0]
    physical_cap = 4*GIB if bridge else int(info['available_bytes'] * .85)
    limit = min(workstation_gib * GIB, physical_cap, *bounds)
    require(limit >= 4 * GIB, 'workstation headroom')
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:count])
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    os.environ.update(CUDA_VISIBLE_DEVICES='', NUMBA_THREADING_LAYER='workqueue',
                      NUMBA_NUM_THREADS=str(count), OMP_NUM_THREADS=str(count),
                      MKL_NUM_THREADS=str(count), OPENBLAS_NUM_THREADS='1',
                      OMP_MAX_ACTIVE_LEVELS='1', OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if not bridge:
        lock = Path(__file__).parents[1] / 'v9b_next/requirements.lock'
    for line in lock.read_text().splitlines():
        name, pin = line.split('==')
        require(version(name) == pin, 'workstation dependency mismatch: ' + name)
    import torch
    torch.set_num_threads(count)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    check_host()
    return dict(**info, cpu_count=count, address_limit=limit,
                torch=str(torch.__version__), profile='bridge' if bridge else 'workstation')


def check_host():
    import torch
    n = torch.get_num_threads()
    bound = resource.getrlimit(resource.RLIMIT_AS)[0]
    require(0 < bound <= 64 * GIB and 1 <= n <= 32 and n == len(os.sched_getaffinity(0))
            and n == int(os.environ.get('NUMBA_NUM_THREADS', 0))
            and os.environ.get('NUMBA_THREADING_LAYER') == 'workqueue'
            and torch.are_deterministic_algorithms_enabled() and torch.get_num_interop_threads() == 1
            and torch.version.cuda is None and torch.version.hip is None, 'CPU host guard')
    return bound


def placement(device, parameter_bytes, frozen_bytes, activation_bytes, free_vram=0):
    """Capacity plan only. Includes temporary dequantization, gradients and slack."""
    require(device in ('cpu','cuda','hybrid','auto') and min(parameter_bytes, frozen_bytes,
            activation_bytes, free_vram) >= 0, 'placement inputs')
    working = 2 * parameter_bytes + activation_bytes + 512 * MIB
    sizes = dict(cpu=0, cuda=working + 5*frozen_bytes, hybrid=working + 4*frozen_bytes)
    if device == 'auto':
        device = next(d for d in ('cuda','hybrid','cpu') if sizes[d] <= .8 * free_vram)
    require(sizes[device] <= .8 * free_vram, 'VRAM admission refused')
    return dict(device=device, required_vram=sizes[device], optimizer='cpu',
                frozen='cpu' if device != 'cuda' else 'cuda', estimated=True)


@contextmanager
def mirror(master, device, activation_bytes, *, authorized=False):
    """Future opt-in single-GPU worker. Keep checkpoint, moments and clipping on host.

    This low-level hook has no CLI authorization switch. The CPU launchers never
    call CUDA, even for detection. Caller supplies an independently admitted host.
    """
    if device == 'cpu':
        yield master
        return
    require(authorized is True and device in ('cuda','hybrid','auto'), 'GPU execution disabled')
    import copy
    import torch
    from contextlib import ExitStack
    from experiments.v9b_engine.remat import replace
    require(torch.cuda.is_available(), 'CUDA unavailable')
    plan = placement(device, sum(p.nbytes for p in master.parameters()),
                     sum(b.nbytes for b in master.buffers()), activation_bytes,
                     torch.cuda.mem_get_info()[0])
    if plan['device'] == 'cpu':
        yield master
        return
    # Use the same native structure. Keep q/scale pairs host-resident in hybrid
    # mode, fetching their decoded values on demand. No checkpoint conversion.
    memo = {id(p): torch.nn.Parameter(p.detach().to('cuda')) for p in master.parameters()}
    for name, buf in master.named_buffers():
        host = plan['device'] == 'hybrid' and name.endswith(('_q','_scale'))
        memo[id(buf)] = buf if host else buf.to('cuda')
    worker = copy.deepcopy(master, memo)
    with ExitStack() as stack:
        if plan['device'] == 'hybrid':
            for module in worker.modules():
                if hasattr(module, '_get_weight'):
                    def fetch(name, dtype, getter=module._get_weight):
                        return getter(name, dtype).to('cuda')
                    stack.enter_context(replace(module, '_get_weight', fetch))
            stack.enter_context(torch.autograd.graph.save_on_cpu())
        yield worker


@contextmanager
def session(m, policy, root, workstation=False, *, device='cpu', authorized=False, activation_bytes=0):
    import threading
    from experiments.v9b_engine.train import Trainer, graph, _EXCLUSIVE
    from experiments.v9b_engine.optimizer import Adam
    from types import SimpleNamespace
    require(policy.schedule == 'full' and policy.backend in ('native','workspace','selective')
            and policy.micro == 1 and policy.pad_id is None and policy.head == 'all'
            and all(p.requires_grad for p in m.parameters()), 'dense FP32 session required')
    if device != 'cpu':
        require(authorized is True and device in ('cuda','hybrid','auto') and activation_bytes > 0,
                'separate accelerator admission required')
    if not workstation and device == 'cpu':
        with Trainer(m, policy, scratch=root) as tr:
            tr.check = ensure
            yield tr
        return
    def check_accelerator():
        import torch
        bound = resource.getrlimit(resource.RLIMIT_AS)[0]
        require(authorized and torch.version.cuda and torch.cuda.is_available()
                and torch.are_deterministic_algorithms_enabled()
                and not torch.backends.cuda.matmul.allow_tf32
                and not torch.is_autocast_enabled('cuda')
                and 0 < bound and torch.get_num_threads() <= len(os.sched_getaffinity(0)),
                'separate deterministic accelerator host required')
        return bound
    check = check_host if device=='cpu' else check_accelerator
    check()
    graph(m)
    require(policy.backend == 'native', 'workstation uses native kernels and layer cuts')
    require(_EXCLUSIVE.acquire(blocking=False), 'concurrent training')
    try:
        params = dict(m.named_parameters())
        def frozen():
            return tuple((k, id(t), t._version) for k,t in m.named_buffers())
        opt = Adam(m, policy.lr, storage=policy.optimizer, scratch=root)
        try:
            with mirror(m, device, activation_bytes, authorized=authorized) as worker:
                yield SimpleNamespace(m=m, worker=worker, policy=policy, params=params,
                                      groups=[list(params)], opt=opt, check=check,
                                      owner=threading.get_ident(), ready=True, bad=False,
                                      completed=0, frozen=frozen, buffer_versions=frozen())
        finally:
            opt.close()
            m.zero_grad(set_to_none=True)
    finally:
        _EXCLUSIVE.release()


def admit(tr, width, directory, *, reserve=128*MIB):
    from experiments.v9b_engine.train import activation_bytes
    import shutil
    limit = tr.check()
    sizes = activation_bytes(tr.m)
    cuts = tr.policy.cuts
    active = sum(v for i,v in enumerate(sizes) if i not in cuts)
    active += max((sizes[i] for i in cuts), default=0)
    weights = sum(p.nbytes for p in tr.params.values())
    moments = tr.opt.max_state
    largest = max(p.nbytes for p in tr.params.values())
    runtime = (2 * weights + (moments if tr.opt.storage=='ram' else 0)
               + width * active + 4 * largest + reserve)
    if tr.policy.backend == 'native':
        import torch
        bank = [sum(b.numel()*4 for b in layer.buffers() if b.dtype == torch.int8)
                for layer in tr.m.layers]
        runtime += sum(v for i,v in enumerate(bank) if i not in cuts)
        runtime += max((bank[i] for i in cuts), default=0)
    room = min(limit-memory()['virtual'], machine()['available_bytes'])
    require(runtime < room, 'insufficient training headroom')
    disk = 3 * (weights + moments + 4*MIB) + (moments if tr.opt.storage=='paged' else 0)
    require(shutil.disk_usage(directory).free >= disk, 'insufficient recovery space')
    return dict(estimated_extra_bytes=runtime, free_bytes=room, reserved_disk_bytes=disk)
