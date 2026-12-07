"""Model hot-swapping and automatic canary promotion / rollback around `vincent.serve.registry.ModelRegistry`.

HotSwapBackend   holds a pointer to the live backend.  Each request pins the backend it started on (ref-counted), so
                 `swap()` - warm-up first, then one pointer assignment under a lock - never interrupts in-flight
                 requests: they finish on the old version, whose `drained` event fires when its last request ends.
CanaryBackend    per-request weighted split between stable and candidate (seeded RNG), recording errors and latency
                 per arm; optional failover re-serves a failed canary request on stable.
RolloutController staged ramp (default 5% -> 25% -> 50% -> 100%).  At each `evaluate()` with >= min_requests canary
                 samples it checks the SLOs:
                   error_rate(canary) <= max_error_rate
                   p95(canary) <= max_p95_ratio * p95(stable)   (and <= max_p95_s if set)
                   eval(canary) >= eval(stable) + min_eval_delta (offline eval_fn, e.g. the evalab suite)
                 any breach -> automatic rollback (weight 0, candidate marked rolled_back); all stages passed ->
                 record eval + promoted=True, call the registry's promotion gate, hot-swap the live backend.
ManagedRegistry  ModelRegistry subclass wiring both into `create_app` unchanged: requests for a bare model name (no
                 '@version') go through the hot-swap / canary path; pinned versions bypass it.
"""
from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ..backends import BackendBase
from ..registry import ModelRegistry, RegistryError


class _Slot:
    def __init__(self, backend: BackendBase, version: str):
        self.backend, self.version = backend, version
        self.inflight = 0
        self.retired = False
        self.drained = threading.Event()
        self.served = 0


class HotSwapBackend(BackendBase):
    name = "hotswap"

    def __init__(self, backend: BackendBase, version: str):
        self._lock = threading.Lock()
        self.current = _Slot(backend, version)
        self.history: List[str] = [version]

    @property
    def version(self) -> str:
        return self.current.version

    def _acquire(self) -> _Slot:
        with self._lock:
            s = self.current
            s.inflight += 1
            s.served += 1
            return s

    def _release(self, s: _Slot) -> None:
        with self._lock:
            s.inflight -= 1
            if s.retired and s.inflight == 0:
                s.drained.set()

    def count_tokens(self, text: str) -> int:
        return self.current.backend.count_tokens(text)

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None) -> Iterator[str]:
        s = self._acquire()
        try:
            yield from s.backend.stream(messages, max_tokens, temperature, stop)
        finally:
            self._release(s)

    def generate(self, messages, max_tokens=256, temperature=0.7, stop=None) -> Dict[str, Any]:
        s = self._acquire()
        try:
            return s.backend.generate(messages, max_tokens, temperature, stop)
        finally:
            self._release(s)

    def swap(self, backend: BackendBase, version: str, warmup: Sequence[List[Dict[str, str]]] = (),
             check: Optional[Callable[[Dict[str, Any]], bool]] = None) -> _Slot:
        """Warm up `backend` (any exception or failed `check` aborts the swap), then switch atomically.
        Returns the retired slot; wait on `slot.drained` before releasing its weights."""
        for msgs in warmup:
            out = backend.generate(msgs, 8, 0.0)
            if check is not None and not check(out):
                raise RuntimeError(f"warm-up check failed for {version}")
        with self._lock:
            old, self.current = self.current, _Slot(backend, version)
            old.retired = True
            if old.inflight == 0:
                old.drained.set()
        self.history.append(version)
        return old


@dataclass
class ArmStats:
    n: int = 0
    errors: int = 0
    latencies: List[float] = field(default_factory=list)

    def p95(self) -> float:
        xs = sorted(self.latencies)
        return xs[min(len(xs) - 1, int(0.95 * len(xs)))] if xs else 0.0

    def error_rate(self) -> float:
        return self.errors / self.n if self.n else 0.0


class CanaryBackend(BackendBase):
    name = "canary"

    def __init__(self, stable: BackendBase, canary: BackendBase, weight: float = 0.05, seed: int = 0, failover: bool = True):
        self.stable, self.canary, self.weight, self.failover = stable, canary, weight, failover
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self.stats = {"stable": ArmStats(), "canary": ArmStats()}

    def count_tokens(self, text: str) -> int:
        return self.stable.count_tokens(text)

    def _pick(self) -> str:
        with self._lock:
            return "canary" if self._rng.random() < self.weight else "stable"

    def _record(self, arm: str, dt: float, err: bool) -> None:
        with self._lock:
            st = self.stats[arm]
            st.n += 1
            st.errors += int(err)
            if not err:
                st.latencies.append(dt)

    def generate(self, messages, max_tokens=256, temperature=0.7, stop=None) -> Dict[str, Any]:
        arm = self._pick()
        b = self.canary if arm == "canary" else self.stable
        t0 = time.perf_counter()
        try:
            out = b.generate(messages, max_tokens, temperature, stop)
        except Exception:
            self._record(arm, time.perf_counter() - t0, True)
            if arm == "canary" and self.failover:
                return self.generate_on_stable(messages, max_tokens, temperature, stop)
            raise
        self._record(arm, time.perf_counter() - t0, False)
        return out

    def generate_on_stable(self, messages, max_tokens, temperature, stop) -> Dict[str, Any]:
        t0 = time.perf_counter()
        out = self.stable.generate(messages, max_tokens, temperature, stop)
        self._record("stable", time.perf_counter() - t0, False)
        return out

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None) -> Iterator[str]:
        arm = self._pick()
        b = self.canary if arm == "canary" else self.stable
        t0 = time.perf_counter()
        emitted = False
        try:
            for piece in b.stream(messages, max_tokens, temperature, stop):
                emitted = True
                yield piece
        except Exception:
            self._record(arm, time.perf_counter() - t0, True)
            if arm == "canary" and self.failover and not emitted:
                yield from self.stable.stream(messages, max_tokens, temperature, stop)
                return
            raise
        self._record(arm, time.perf_counter() - t0, False)


@dataclass
class SLO:
    max_error_rate: float = 0.02
    max_p95_ratio: float = 1.5
    max_p95_s: Optional[float] = None
    min_eval_delta: float = -0.01
    min_requests: int = 20


class ManagedRegistry(ModelRegistry):
    """ModelRegistry whose bare-name lookups are served through a HotSwapBackend (and a CanaryBackend during rollout)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._live: Dict[str, HotSwapBackend] = {}
        self._canary: Dict[str, CanaryBackend] = {}

    def live(self, name: str) -> HotSwapBackend:
        with self._lock:
            hs = self._live.get(name)
        if hs is None:
            _, ver = self.resolve(name)
            _, b, _ = super().get(f"{name}@{ver}")
            with self._lock:
                hs = self._live.setdefault(name, HotSwapBackend(b, ver))
        return hs

    def get(self, model_id: str) -> Tuple[str, BackendBase, Dict[str, Any]]:
        name, _, ver = model_id.partition("@")
        if ver or name not in self.spec["models"]:
            return super().get(model_id)
        hs = self.live(name)
        meta = self.spec["models"][name]["versions"][hs.version]
        can = self._canary.get(name)
        return f"{name}@{hs.version}", (can if can is not None else hs), meta

    def hot_swap(self, name: str, version: str, warmup: Sequence[List[Dict[str, str]]] = (({"role": "user", "content": "ping"},),),
                 check: Optional[Callable[[Dict[str, Any]], bool]] = None) -> _Slot:
        """Load `version`, warm it up, atomically make it the live backend and point the `stable` alias at it.
        Non-test versions must already carry an accepted promotion (promote() with evidence + approval), or be a
        rollback to a version that previously did; hot_swap is not a way around the promotion gate."""
        meta = self.spec["models"][name]["versions"][version]
        is_stable = self.spec["models"][name].get("aliases", {}).get("stable") == version     # rollback to current stable
        if self.requires_evidence(name, version) and not meta.get("promotion_evidence_digest") and not is_stable:
            raise RegistryError(f"hot_swap refused: {name}@{version} has no accepted promotion evidence")
        _, b, _ = super().get(f"{name}@{version}")
        old = self.live(name).swap(b, version, [list(w) for w in warmup], check)
        self.spec["models"][name].setdefault("aliases", {})["stable"] = version
        return old


class RolloutController:
    def __init__(self, registry: ManagedRegistry, name: str, candidate: str, slo: SLO = SLO(),
                 stages: Sequence[float] = (0.05, 0.25, 0.5, 1.0), eval_fn: Optional[Callable[[BackendBase], float]] = None,
                 seed: int = 0, failover: bool = True, evidence=None, approval=None):
        if candidate not in registry.spec["models"][name]["versions"]:
            raise RegistryError(f"unknown candidate {candidate}")
        # Verify evidence + approval BEFORE any canary traffic reaches a non-test candidate (nonce consumed at promotion).
        registry.check_evidence(name, candidate, evidence, approval, consume=False)
        self.evidence, self.approval = evidence, approval
        self.reg, self.name, self.cand, self.slo, self.stages, self.eval_fn = registry, name, candidate, slo, list(stages), eval_fn
        self.stage = 0
        self.state = "pending"
        self.events: List[Dict[str, Any]] = []
        hs = registry.live(name)
        self.stable_version = hs.version
        _, cb, _ = ModelRegistry.get(registry, f"{name}@{candidate}")
        self.router = CanaryBackend(hs, cb, self.stages[0], seed, failover)

    def start(self) -> None:
        self.reg._canary[self.name] = self.router
        self.state = "running"
        self._log("start", weight=self.router.weight)

    def _log(self, ev: str, **kw) -> None:
        self.events.append({"event": ev, "stage": self.stage, **kw})

    def _breach(self) -> Optional[str]:
        c, s, slo = self.router.stats["canary"], self.router.stats["stable"], self.slo
        if c.error_rate() > slo.max_error_rate:
            return f"error_rate {c.error_rate():.3f} > {slo.max_error_rate}"
        if s.latencies and c.latencies and c.p95() > slo.max_p95_ratio * s.p95():
            return f"p95 {c.p95() * 1e3:.1f}ms > {slo.max_p95_ratio}x stable {s.p95() * 1e3:.1f}ms"
        if slo.max_p95_s is not None and c.p95() > slo.max_p95_s:
            return f"p95 {c.p95():.3f}s > {slo.max_p95_s}s"
        return None

    def rollback(self, reason: str) -> None:
        self.reg._canary.pop(self.name, None)
        self.router.weight = 0.0
        self.reg.spec["models"][self.name]["versions"][self.cand]["rolled_back"] = reason
        self.state = "rolled_back"
        self._log("rollback", reason=reason)

    def evaluate(self) -> str:
        """Check SLOs on the current window; returns the new state: running | rolled_back | promoted."""
        if self.state != "running":
            return self.state
        if self.router.stats["canary"].n < self.slo.min_requests:
            return self.state
        reason = self._breach()
        if reason:
            self.rollback(reason)
            return self.state
        if self.stage + 1 < len(self.stages):
            self.stage += 1
            self.router.weight = self.stages[self.stage]
            self.router.stats = {"stable": ArmStats(), "canary": ArmStats()}      # fresh window per stage
            self._log("advance", weight=self.router.weight)
            return self.state
        return self._promote()

    def _promote(self) -> str:
        versions = self.reg.spec["models"][self.name]["versions"]
        if self.eval_fn is not None:
            ce = self.eval_fn(self.router.canary)
            se = versions[self.stable_version].get("eval", {}).get("macro_acc")
            if se is None:
                se = self.eval_fn(self.router.stable)
            if ce - se < self.slo.min_eval_delta:
                self.rollback(f"eval {ce:.3f} < stable {se:.3f} + {self.slo.min_eval_delta}")
                return self.state
            versions[self.cand]["eval"] = {"macro_acc": ce}
        versions[self.cand]["promoted"] = True
        try:
            self.reg.promote(self.name, self.cand, self.slo.min_eval_delta, evidence=self.evidence, approval=self.approval)
        except RegistryError as e:
            versions[self.cand]["promoted"] = False
            self.rollback(f"registry gate: {e}")
            return self.state
        self.reg._canary.pop(self.name, None)
        self.reg.hot_swap(self.name, self.cand, warmup=())
        self.state = "promoted"
        self._log("promote")
        return self.state
