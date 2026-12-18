"""Bounded, ordered CPU overlap for new FP32 Adam moments only.

Published tensors are fresh, contiguous chunks. Neither the optimizer nor
the worker mutates their data after submission. An outstanding pair owns
its two buffers through memoryviews. All writes use independent offsets.
"""
from concurrent.futures import ThreadPoolExecutor
import os

from experiments.v9b_engine.resources import room
from experiments.vincent_b.stream import check, view


def _commit(fd, offset, stride, mean, variance, hashes, write):
    if hashes is not None:
        hashes[0].update(mean)
        hashes[1].update(variance)
    if write:
        check(os.pwrite(fd, mean, offset) == len(mean), "short mean write")
        check(os.pwrite(fd, variance, offset+stride) == len(variance), "short variance write")


class MomentPipeline:
    def __init__(self, file, chunk, policy):
        check(policy in ("sync", "hash", "write", "both", "deferred"), "moment policy")
        check(room() > (256 << 20) + 8*chunk, "moment headroom")
        self.fd = file.fileno()
        self.chunk = chunk
        self.policy = policy
        self.pool = None
        self.pending = None
        self.submitted = 0
        self.publication = None

    def publish(self, opt, name, clock, hashes):
        # At most one tensor awaits publication. The next tensor owns
        # disjoint weights, moment offsets, hashes and an independent clock.
        check(self.publication is None, "overlapping moment publications")
        self.publication = opt, name, clock, hashes
        if self.policy != "deferred" or self.pending is None:
            self.drain()

    def drain(self):
        # Detach first. If result() raises, final cleanup must not publish
        # a digest or advance the failed tensor's clock on a second drain.
        publication, self.publication = self.publication, None
        if self.pending is not None:
            future, self.pending = self.pending, None
            future.result()
        if publication is not None:
            opt, name, clock, (mean, variance) = publication
            opt.hashes[name] = mean.hexdigest(), variance.hexdigest()
            opt.count[name] = clock

    def put(self, offset, stride, mean, variance, hashes):
        self.drain()
        args = self.fd, offset, stride, view(mean), view(variance)
        # Synchronize small tensors. A final partial chunk of a large
        # tensor still follows the earlier hashes in strict byte order.
        single = stride <= 4*self.chunk
        if self.policy == "sync" or (single and (self.policy != "deferred" or stride < 65536)):
            _commit(*args, hashes, True)
            return
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="adam-commit")
        offload_hash = self.policy in ("hash", "both", "deferred")
        offload_write = self.policy in ("write", "both", "deferred")
        self.pending = self.pool.submit(_commit, *args, hashes if offload_hash else None, offload_write)
        self.submitted += 1
        if not (offload_hash and offload_write):
            _commit(*args, None if offload_hash else hashes, not offload_write)

    def close(self):
        try:
            self.drain()
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True)
