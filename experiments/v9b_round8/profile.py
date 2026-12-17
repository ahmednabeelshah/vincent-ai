"""Optional disjoint wall timers. Operator traces are collected separately."""
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import median, pstdev
import platform
import resource
import time

from experiments.v9b_engine.resources import memory
from experiments.v9b_round5.hardware import machine


def hardware():
    import torch
    lines = Path('/proc/cpuinfo').read_text().splitlines()
    features = [set(x.split(':')[1].split()) for x in lines if x.startswith('flags')]
    common = set.intersection(*features) if features else set()
    return dict(machine(), cpu=platform.machine(), model=next(
        (x.split(':')[-1].strip() for x in lines if x.startswith('model name')), 'unknown'),
        features=sorted(common & {'avx2', 'avx512f', 'avx512bw', 'avx512_bf16', 'amx_tile', 'amx_int8'}),
        torch=str(torch.__version__), threads=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(), capability=torch.backends.cpu.get_cpu_capability(),
        mkl=torch.backends.mkl.is_available(), onednn=torch.backends.mkldnn.is_available(),
        address_limit=resource.getrlimit(resource.RLIMIT_AS)[0])


def summary(values):
    return dict(n=len(values), median_s=median(values), sd_s=pstdev(values),
                min_s=min(values), max_s=max(values))


class Timeline:
    def __init__(self):
        self.begin = time.perf_counter()
        self.cpu = time.process_time()
        self.events = defaultdict(list)
        self.stack = []

    @contextmanager
    def span(self, name):
        start = time.perf_counter()
        self.stack.append(0.)
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.events[name].append(elapsed - self.stack.pop())
            if self.stack:
                self.stack[-1] += elapsed

    def report(self):
        dt = time.perf_counter() - self.begin
        totals = {k: sum(v) for k, v in self.events.items()}
        return dict(wall_s=dt, cpu_cores=(time.process_time()-self.cpu)/dt,
                    stages=sorted([dict(stage=k, seconds=v, share=v/dt, **summary(self.events[k]))
                                   for k, v in totals.items()], key=lambda r: -r['seconds']),
                    unassigned_s=dt-sum(totals.values()), **memory())


def operators(fn):
    import torch
    with torch.autograd.profiler.profile(use_cpu=True, profile_memory=True) as trace:
        fn()
    rows = sorted(trace.key_averages(), key=lambda e: -e.self_cpu_time_total)
    return [dict(op=e.key, calls=e.count, self_us=e.self_cpu_time_total,
                 self_bytes=e.self_cpu_memory_usage) for e in rows[:15]]
