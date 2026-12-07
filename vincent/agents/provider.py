"""Provider adapter: run the repository editors against a model served by Vincent's own `ModelRegistry`.

`registry_provider` returns a callable with the editors' `Provider` signature `(messages, max_tokens, timeout) -> str`.
Any registry backend works (MockBackend, TinyLMBackend, TransformersBackend, UpstreamBackend for vLLM/SGLang or any
OpenAI-compatible server). Local backends make no external calls; this path is opt-in (`--vincent-models`) and the hosted
orchestrator path remains the default.

Each call has a hard end-to-end deadline: generation runs in a worker thread and the caller is released with
`ProviderTimeout` at min(timeout, step_seconds, run deadline) even if the backend keeps running. Usage (tokens/bytes) is
charged to an optional `UsageLedger` key, and quota is checked before every call.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..serve.registry import ModelRegistry
from ..serve.usage import UsageLedger

Messages = List[Dict[str, str]]


class ProviderTimeout(TimeoutError):
    pass


def call_with_deadline(fn: Callable[[], dict], seconds: float) -> dict:
    if seconds <= 0:
        raise ProviderTimeout("provider deadline already expired")
    box: dict = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as exc:  # surfaced to caller
            box["error"] = exc
    worker = threading.Thread(target=run, daemon=True, name="vincent-provider")
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise ProviderTimeout(f"provider call exceeded {seconds:.1f}s deadline")
    if "error" in box:
        raise box["error"]
    return box["value"]


def registry_provider(registry: ModelRegistry, model_id: str, *, temperature: float = 0.1,
                      step_seconds: float = 60.0, run_deadline: Optional[float] = None,
                      ledger: Optional[UsageLedger] = None, key: str = "local",
                      on_call: Optional[Callable[[dict], None]] = None):
    """`run_deadline` is an absolute time.monotonic() value bounding all calls of one run."""
    resolved, backend, _ = registry.get(model_id)

    def provider(messages: Messages, max_tokens: int, timeout: float) -> str:
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        prompt_bytes = sum(len(m["content"].encode()) for m in msgs)
        # Worst case: a token is at least one byte of prompt; completion up to max_tokens
        # tokens of up to 4 UTF-8 bytes each. Held until the call finishes (kept on failure).
        reserved = (prompt_bytes + max_tokens, prompt_bytes + 4 * max_tokens)
        if ledger is not None:
            ledger.reserve(key, *reserved)
        limit = min(timeout, step_seconds)
        if run_deadline is not None:
            limit = min(limit, run_deadline - time.monotonic())
        started = time.monotonic()
        out = call_with_deadline(lambda: backend.generate(msgs, max_tokens, temperature, None), limit)
        text = out["text"]
        row = {"model": resolved, "prompt_tokens": int(out.get("prompt_tokens", 0)),
               "completion_tokens": int(out.get("completion_tokens", 0)),
               "prompt_bytes": sum(len(m["content"].encode()) for m in msgs),
               "completion_bytes": len(text.encode()), "seconds": round(time.monotonic() - started, 4)}
        if ledger is not None:
            ledger.settle(key, *reserved, **{k: row[k] for k in ("prompt_tokens", "completion_tokens", "prompt_bytes", "completion_bytes")})
        if on_call is not None:
            on_call(row)
        return text

    provider.model = resolved  # type: ignore[attr-defined]
    return provider


def registry_provider_from_file(models_file: Path, model_id: str, **kw):
    return registry_provider(ModelRegistry.from_file(models_file), model_id, **kw)
