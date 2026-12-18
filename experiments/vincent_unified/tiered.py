"""Experimental bounded FP32 gradient storage for a disposable CPU update."""
import torch

from experiments.v9b_engine.resources import available_memory, room
from experiments.vincent_b.stream import GradientSpool, check, view


class _SplitFile:
    """Logical gradient offsets are unchanged. Only the suffix occupies scratch.

    The spool and optimizer use absolute seek followed by one synchronous I/O.
    Preserve short counts so both existing callers still reject partial data.
    fileno is only for syncing and dropping the disk suffix from page cache.
    """
    def __init__(self, disk, total, capacity):
        self.disk = disk
        self.total = total
        self.pos = 0
        self.prefix = view(torch.empty(capacity // 4, dtype=torch.float32))
        self.disk.truncate(total - capacity)

    def fileno(self):
        return self.disk.fileno()

    def seek(self, offset):
        check(0 <= offset <= self.total, "gradient offset")
        self.pos = offset
        return offset

    def _transfer(self, buf, writing):
        check(self.pos + len(buf) <= self.total, "gradient extent")
        split = len(self.prefix)
        n = min(len(buf), max(0, split - self.pos))
        if n:
            part = self.prefix[self.pos:self.pos+n]
            if writing:
                part[:] = buf[:n]
            else:
                buf[:n] = part
        if n < len(buf):
            self.disk.seek(self.pos + n - split)
            tail = buf[n:]
            n += self.disk.write(tail) if writing else self.disk.readinto(tail)
        self.pos += n
        return n

    def write(self, buf):
        return self._transfer(buf, True)

    def readinto(self, buf):
        return self._transfer(buf, False)

    def close(self):
        self.disk.close()
        self.prefix.release()


class TieredSpool(GradientSpool):
    """Reuse all gradient checks, clipping, sync and leaf hook cleanup."""
    def __init__(self, model, scratch, capacity):
        check(type(capacity) is int and 0 < capacity <= 512 << 20 and capacity % 4 == 0,
              "aligned partial gradient budget")
        check(capacity + (256 << 20) < min(room(), available_memory()), "gradient headroom")
        super().__init__(model, scratch)
        try:
            check(capacity < self.size, "partial residency only")
            self.file = _SplitFile(self.file, self.size, capacity)
            self.resident_bytes = capacity
        except BaseException:
            self.close()
            raise
