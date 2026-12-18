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
        check(policy in ("sync", "hash", "write", "both"), "moment policy")
        check(room() > (256 << 20) + 8*chunk, "moment headroom")
        self.fd = file.fileno()
        self.chunk = chunk
        self.policy = policy
        self.pool = None
        self.pending = None
        self.submitted = 0

    def drain(self):
        if self.pending is not None:
            future, self.pending = self.pending, None
            future.result()

    def put(self, offset, stride, mean, variance, hashes):
        self.drain()
        args = self.fd, offset, stride, view(mean), view(variance)
        # Synchronize small tensors. A final partial chunk of a large
        # tensor still follows the earlier hashes in strict byte order.
        if self.policy == "sync" or stride <= 4*self.chunk:
            _commit(*args, hashes, True)
            return
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="adam-commit")
        offload_hash = self.policy in ("hash", "both")
        offload_write = self.policy in ("write", "both")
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
