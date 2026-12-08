"""Killable generation: run a backend in a pool of worker SUBPROCESSES so a timed-out or cancelled request frees CPU.

A Python thread blocked inside one long backend call (e.g. a whole `model.generate`) cannot be interrupted, so the
in-process path (governor.pieces) can only abandon it while it keeps burning compute. `ProcessBackend` instead:

  * spawns `workers` processes (spawn context: no inherited locks/threads); each builds the real backend once
    from an importable `module:callable` target and serves one generation at a time over a Pipe
  * streams pieces back; the parent polls the pipe and the request's cancel flag every 20 ms
  * on cancel / deadline / consumer close: 1) cooperative stop - a "cancel" message the worker checks between
    pieces, then waits `grace_s` for its acknowledgement; 2) hard kill fallback - SIGKILL the worker (its CPU work
    stops immediately) and respawn a replacement in the background, so capacity recovers
  * a worker that dies mid-request (OOM, crash) answers as a backend failure and is replaced
  * `close()` (called by the registry when a version is unloaded) stops every worker

Registry: `{backend: tinylm, path: ..., manifest_sha256: ..., workers: 2}` serves that version through this pool.
Token counting stays in the parent (`counter`), so accounting never waits on a busy worker.
"""
from __future__ import annotations

import importlib
import logging
import multiprocessing as mp
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from .backends import BackendBase

log = logging.getLogger("vincent.serve")


def _resolve(target: str) -> Callable[..., BackendBase]:
    mod, _, fn = target.partition(":")
    return getattr(importlib.import_module(mod), fn)


def _worker_main(conn, target: str, args: tuple) -> None:  # pragma: no cover - runs in the child process
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        backend = _resolve(target)(*args)
    except BaseException as e:  # noqa: BLE001
        conn.send(("fatal", type(e).__name__))
        return
    conn.send(("ready", os.getpid()))
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg[0] == "exit":
            return
        if msg[0] != "gen":
            continue                                   # stale cancel from a request that already ended
        _, messages, max_tokens, temperature, stop = msg
        try:
            for piece in backend.stream(messages, max_tokens, temperature, stop):
                if conn.poll():
                    m = conn.recv()
                    if m[0] == "cancel":
                        break
                    if m[0] == "exit":
                        return
                conn.send(("piece", piece))
            conn.send(("end", None))
        except BaseException as e:  # noqa: BLE001 - only the type crosses the boundary (no paths/credentials)
            conn.send(("error", type(e).__name__))


class _Worker:
    def __init__(self, proc, conn, pid: int):
        self.proc, self.conn, self.pid = proc, conn, pid
        self.dead = False


class WorkerFailure(RuntimeError):
    pass


class ProcessBackend(BackendBase):
    def __init__(self, target: str, args: tuple = (), workers: int = 1, name: str = "process",
                 counter: Optional[Callable[[str], int]] = None, grace_s: float = 0.5, start_timeout_s: float = 300.0):
        self.target, self.args, self.name = target, tuple(args), name
        self.grace_s, self.start_timeout_s = grace_s, start_timeout_s
        self._counter = counter
        self._ctx = mp.get_context("spawn")
        self._idle: "queue.Queue[_Worker]" = queue.Queue()
        self._lock = threading.Lock()
        self._all: List[_Worker] = []
        self.closed = False
        self.stats: Dict[str, int] = {"spawned": 0, "killed": 0, "cooperative_stops": 0, "crashed": 0, "requests": 0}
        self.size = max(1, int(workers))
        for _ in range(self.size):                     # warm load: every worker must come up, else the load fails
            try:
                self._idle.put(self._spawn())
            except BaseException:
                self.close()
                raise

    # -------------------------------------------------------------------------------------------- lifecycle
    def _spawn(self) -> _Worker:
        parent, child = self._ctx.Pipe()
        proc = self._ctx.Process(target=_worker_main, args=(child, self.target, self.args), daemon=True,
                                 name=f"vincent-worker-{self.name}")
        proc.start()
        child.close()
        if not parent.poll(self.start_timeout_s):
            proc.kill()
            raise WorkerFailure("worker did not start in time")
        try:
            kind, val = parent.recv()
        except EOFError:
            kind, val = "fatal", "EOFError"
        if kind != "ready":
            proc.kill()
            proc.join(5)
            raise WorkerFailure(f"worker failed to load the backend: {val}")
        w = _Worker(proc, parent, int(val))
        with self._lock:
            self._all.append(w)
            self.stats["spawned"] += 1
        return w

    def _replace(self, w: _Worker) -> None:
        """Kill `w` (if alive) and start a replacement in the background."""
        w.dead = True
        if w.proc.is_alive():
            w.proc.kill()
        w.proc.join(5)
        try:
            w.conn.close()
        except OSError:
            pass
        with self._lock:
            if w in self._all:
                self._all.remove(w)
            closed = self.closed

        def respawn():
            try:
                self._idle.put(self._spawn())
            except Exception as e:  # noqa: BLE001
                log.error("worker respawn for %s failed: %s", self.name, type(e).__name__)
        if not closed:
            threading.Thread(target=respawn, daemon=True, name="vincent-worker-respawn").start()

    def close(self) -> None:
        with self._lock:
            self.closed = True
            workers = list(self._all)
        for w in workers:
            try:
                w.conn.send(("exit",))
            except (OSError, ValueError):
                pass
        for w in workers:
            w.proc.join(self.grace_s)
            if w.proc.is_alive():
                w.proc.kill()
                w.proc.join(5)

    def pids(self) -> List[int]:
        with self._lock:
            return [w.pid for w in self._all if not w.dead]

    # -------------------------------------------------------------------------------------------- serving
    def count_tokens(self, text: str) -> int:
        return self._counter(text) if self._counter is not None else super().count_tokens(text)

    def _checkout(self, cancel) -> _Worker:
        while True:
            if self.closed:
                raise WorkerFailure("backend is unloaded")
            if cancel is not None and cancel.is_set():
                raise WorkerFailure("cancelled while waiting for a worker")
            try:
                return self._idle.get(timeout=0.02)
            except queue.Empty:
                continue

    def _stop(self, w: _Worker) -> None:
        """Cooperative stop, then hard kill if the worker does not acknowledge within grace_s."""
        try:
            w.conn.send(("cancel",))
            deadline = time.monotonic() + self.grace_s
            while time.monotonic() < deadline:
                if w.conn.poll(0.01):
                    kind, _ = w.conn.recv()
                    if kind in ("end", "error"):
                        with self._lock:
                            self.stats["cooperative_stops"] += 1
                        return
        except (EOFError, OSError):
            pass
        with self._lock:
            self.stats["killed"] += 1
        log.warning("worker %s did not stop cooperatively; killed", self.name)
        self._replace(w)

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None, cancel: Optional[threading.Event] = None):
        w = self._checkout(cancel)
        with self._lock:
            self.stats["requests"] += 1
        finished = False
        try:
            try:
                w.conn.send(("gen", list(messages), int(max_tokens), float(temperature), list(stop or [])))
            except (OSError, ValueError):
                finished = True
                with self._lock:
                    self.stats["crashed"] += 1
                self._replace(w)
                raise WorkerFailure("worker pipe closed")
            while True:
                if cancel is not None and cancel.is_set():
                    return
                try:
                    ready = w.conn.poll(0.02)
                except (EOFError, OSError):
                    ready = False
                if not ready:
                    if not w.proc.is_alive():
                        finished = True
                        with self._lock:
                            self.stats["crashed"] += 1
                        self._replace(w)
                        raise WorkerFailure("worker process died")
                    continue
                try:
                    kind, val = w.conn.recv()
                except (EOFError, OSError):
                    finished = True
                    with self._lock:
                        self.stats["crashed"] += 1
                    self._replace(w)
                    raise WorkerFailure("worker process died") from None
                if kind == "piece":
                    yield val
                elif kind == "end":
                    finished = True
                    return
                elif kind == "error":
                    finished = True
                    raise WorkerFailure(f"backend error in worker: {val}")
        finally:
            if not w.dead:
                if not finished:
                    self._stop(w)                   # consumer closed early / cancelled / deadline
                if not w.dead:
                    self._idle.put(w)
