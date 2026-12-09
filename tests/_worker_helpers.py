"""Backends built INSIDE worker subprocesses by tests (imported by module path; spawn keeps sys.path)."""
import os
import time

from vincent.serve.backends import BackendBase


class Busy(BackendBase):
    """One blocking call that burns CPU for `seconds` (from the prompt) and records progress in a file."""
    name = "busy"

    def __init__(self, progress: str):
        self.progress = progress

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        try:
            seconds = float(messages[-1]["content"])
        except ValueError:
            seconds = 0.0
        end, n = time.monotonic() + seconds, 0
        while time.monotonic() < end:           # pure CPU, never yields: only a kill can stop it
            n += 1
            if n % 50_000 == 0:
                with open(self.progress + ".tmp", "w") as f:
                    f.write(f"{os.getpid()} {n}")
                os.replace(self.progress + ".tmp", self.progress)     # atomic: readers never see a torn file
        yield "done"


class Ticker(BackendBase):
    """Yields `pieces` words with a delay: stoppable cooperatively between pieces."""
    name = "ticker"

    def __init__(self, pieces: int = 100, delay: float = 0.02):
        self.pieces, self.delay = pieces, delay

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        for i in range(self.pieces):
            time.sleep(self.delay)
            yield f"w{i} "


class Crash(BackendBase):
    name = "crash"

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        if messages[-1]["content"] == "crash":
            os._exit(3)
        yield "alive"


def busy(progress):
    return Busy(progress)


def ticker(pieces=100, delay=0.02):
    return Ticker(pieces, delay)


def crash():
    return Crash()


def broken():
    raise RuntimeError("cannot load /secret/path")
