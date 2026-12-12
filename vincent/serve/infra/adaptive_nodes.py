"""Roadmap 01: in-process admission for trusted, same-checkpoint workers.

No network, provisioning, billing verification or neural inference here. Node
registration and cost eligibility must be supplied by a trusted operator.
One coordinator owns leases; an expired heartbeat never releases a busy slot.
"""
from dataclasses import dataclass
from math import isfinite
from threading import RLock
from time import monotonic


@dataclass(frozen=True)
class Node:
    node_id: str
    accelerator: str  # cpu or gpu
    memory_bytes: int  # usable capacity, not advertised total memory
    revision: str
    slots: int = 1
    cost_covered: bool = False

    def __post_init__(self):
        if (not self.node_id or not self.revision or self.accelerator not in ('cpu', 'gpu')
                or type(self.memory_bytes) is not int or self.memory_bytes <= 0
                or type(self.slots) is not int or self.slots <= 0
                or type(self.cost_covered) is not bool):
            raise ValueError('invalid node')


@dataclass(frozen=True)
class Job:
    job_id: str
    revision: str
    memory_bytes: int  # conservative per-job reservation
    cpu_allowed: bool = True

    def __post_init__(self):
        if (not self.job_id or not self.revision or type(self.memory_bytes) is not int
                or self.memory_bytes <= 0 or type(self.cpu_allowed) is not bool):
            raise ValueError('invalid job')


class Admission:
    """Bounded local admission; no automatic retries of uncertain execution."""

    def __init__(self, ttl=30.0, clock=monotonic, max_jobs=10000):
        if not isfinite(ttl) or ttl <= 0 or type(max_jobs) is not int or max_jobs <= 0:
            raise ValueError('invalid limits')
        self.ttl, self.clock, self.max_jobs = ttl, clock, max_jobs
        self.nodes, self.seen, self.jobs = {}, {}, {}
        self.lock = RLock()

    def register(self, node):
        with self.lock:
            if node.node_id in self.nodes:
                raise ValueError('duplicate node')
            self.nodes[node.node_id] = node
            self.seen[node.node_id] = self.clock()

    def heartbeat(self, node_id):
        with self.lock:
            if node_id not in self.nodes:
                raise KeyError(node_id)
            self.seen[node_id] = self.clock()

    def admit(self, job):
        """Return node ID or None (backpressure); repeat IDs never dispatch twice.

        Only a first successful admission authorizes dispatch. A repeated ID
        raises, including after completion; caller must query its own ledger.
        """
        with self.lock:
            if job.job_id in self.jobs:
                raise ValueError('job ID already admitted')
            if len(self.jobs) >= self.max_jobs:
                raise RuntimeError('job ledger full')
            now = self.clock()
            options = []
            for node in self.nodes.values():
                if (not node.cost_covered or node.revision != job.revision
                        or not 0 <= now - self.seen[node.node_id] <= self.ttl
                        or (node.accelerator == 'cpu' and not job.cpu_allowed)):
                    continue
                active = [j for j, nid, done in self.jobs.values() if nid == node.node_id and not done]
                used = sum(j.memory_bytes for j in active)
                if len(active) < node.slots and used + job.memory_bytes <= node.memory_bytes:
                    options.append((node.accelerator != 'cpu', len(active), used, node.node_id))
            if not options:
                return None
            node_id = min(options)[-1]
            self.jobs[job.job_id] = (job, node_id, False)
            return node_id

    def complete(self, job_id, node_id):
        """Trusted confirmation only; never free capacity on a lost heartbeat."""
        with self.lock:
            job, assigned, done = self.jobs[job_id]
            if assigned != node_id:
                raise ValueError('wrong worker')
            self.jobs[job_id] = (job, assigned, True)
            return not done
