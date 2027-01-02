"""BackendBase adapter that serves a TinyLM through the continuous-batching engine on a background thread.

Concurrent API requests (FastAPI runs sync endpoints in a thread pool) each submit a `Request` to an inbox and block on
their own token queue; one engine thread runs iteration-level batching over everything in flight, so N concurrent
requests share each forward pass instead of running N separate per-request decode loops (`TinyLMBackend`).
"""
from __future__ import annotations

import queue
import threading
from typing import Iterator, Optional

import torch

from ...training.tinylm import BOS, TOK
from ..backends import BackendBase
from .scheduler import ContinuousBatchingEngine, EngineConfig, Request

_DONE = object()


class BatchingTinyLMBackend(BackendBase):
    name = "tinylm-batched"

    def __init__(self, model, cfg: EngineConfig = EngineConfig(), max_new: int = 16, seed: int = 0):
        self.engine = ContinuousBatchingEngine(model, cfg, gen=torch.Generator().manual_seed(seed))
        self.max_new = max_new
        self._inbox: "queue.Queue" = queue.Queue()
        self._stop = threading.Event()
        self._sinks = {}
        self._thread = threading.Thread(target=self._loop, name="vincent-engine", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        eng = self.engine
        while not self._stop.is_set():
            try:
                item = self._inbox.get(timeout=0.05) if not eng.has_work() else self._inbox.get_nowait()
            except queue.Empty:
                item = None
            while item is not None:
                req, sink = item
                try:
                    eng.add(req)
                    self._sinks[req.rid] = sink
                except ValueError as e:
                    sink.put(e)
                try:
                    item = self._inbox.get_nowait()
                except queue.Empty:
                    item = None
            if eng.has_work():
                try:
                    for s in eng.step():
                        self._sinks.pop(s.req.rid).put(_DONE)
                except Exception as e:                       # fail all in-flight requests rather than hang them
                    for rid, sink in list(self._sinks.items()):
                        sink.put(e)
                    self._sinks.clear()
                    eng.waiting.clear()
                    for s in list(eng.running):
                        eng.bm.free_seq(s.req.rid)
                    eng.running.clear()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def stream(self, messages, max_tokens=256, temperature=0.0, stop=None) -> Iterator[str]:
        cap = self.engine.max_len
        prompt = ([BOS] + TOK.encode(messages[-1]["content"]))[-(cap - 1):]
        n = max(1, min(max_tokens, self.max_new, cap - len(prompt)))
        sink: "queue.Queue" = queue.Queue()
        req = Request(prompt=prompt, max_new=n, temperature=float(temperature or 0.0), on_token=sink.put)
        self._inbox.put((req, sink))
        while True:
            item = sink.get()
            if item is _DONE:
                return
            if isinstance(item, Exception):
                raise item
            yield TOK.decode([item])
