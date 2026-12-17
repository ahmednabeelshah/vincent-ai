"""Conservative CPU admission for one pinned worker. Never change reduction width on resume."""
from pathlib import Path
import os
import resource
from experiments.v9b_engine.resources import MIB, memory, require, available_memory


def limits():
    """Apply the narrowest visible v2 ancestor, affinity and current soft/hard limits."""
    root = Path('/sys/fs/cgroup')
    folders = [root]
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::/'):
            rel = Path(line[4:])
            if rel.is_absolute() or '..' in rel.parts:
                continue
            current = root/rel
            while current != root:
                if current.is_dir():
                    folders.append(current)
                current = current.parent
    cores = min(4,len(os.sched_getaffinity(0)))
    room = available_memory()
    for folder in folders:
        cpu = folder/'cpu.max'
        if cpu.exists():
            q,p = cpu.read_text().split()
            if q!='max':
                cores = min(cores,max(1,int(q)//int(p)))
        for key in ('memory.high','memory.max'):
            path = folder/key
            if path.exists():
                value = path.read_text().strip()
                if value!='max':
                    room = min(room,int(value)-int((folder/'memory.current').read_text()))
    for b in resource.getrlimit(resource.RLIMIT_AS):
        if b>0:
            room = min(room,b-memory()['virtual'])
    return dict(cores=cores,headroom=max(room,0))


def plan(model, *, ceiling, reserve, expected_threads=None):
    import torch
    require(type(ceiling) is int and 0<=ceiling<=2048*MIB and type(reserve) is int
            and reserve>=512*MIB,'cache admission bounds')
    bound = limits()
    threads = torch.get_num_threads()
    require(threads<=bound['cores'] and (expected_threads is None or expected_threads==threads),
            'CPU quota or continuation changed')
    needed = sum(4*q.numel() for q in model.buffers() if q.ndim==2 and q.dtype==torch.int8)
    room = bound['headroom']
    # Reserve working space for native operators, moments, Python and checkpoint serialization.
    cap = max(0,min(ceiling,needed,room-reserve,room//2))
    return dict(**bound,threads=threads,requested=ceiling,required=needed,
                cache_bytes=cap,full=needed>0 and cap==needed,reserve=reserve)
