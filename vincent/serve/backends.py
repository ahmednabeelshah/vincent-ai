"""Inference backends. Interface: `stream(messages, max_tokens, temperature, stop) -> Iterator[str]` of text deltas and
`generate(...) -> dict(text, prompt_tokens, completion_tokens)` (the shape vincent.engine expects).

  MockBackend          deterministic echo (tests, dry-runs)
  TinyLMBackend        local torch TinyLM weights (CPU tests; proves the no-external-API path end to end)
  TransformersBackend  local HF causal LM weights (Qwen3 etc.), TextIteratorStreamer streaming; lazy imports
  UpstreamBackend      any OpenAI-compatible endpoint (vLLM / SGLang / Databricks serving) incl. SSE streaming.
                       Use this on Databricks: run vLLM on the GPU node, point Vincent at http://localhost:8000/v1.
"""
from __future__ import annotations

import json
import threading
import urllib.request
from typing import Any, Dict, Iterator, List, Optional


class BackendBase:
    name = "base"

    def stream(self, messages: List[Dict[str, str]], max_tokens: int = 256, temperature: float = 0.7, stop: Optional[List[str]] = None) -> Iterator[str]:
        raise NotImplementedError

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def generate(self, messages, max_tokens: int = 256, temperature: float = 0.7, stop=None) -> Dict[str, Any]:
        text = "".join(self.stream(messages, max_tokens, temperature, stop))
        text, _ = apply_stop(text, stop)
        return {"text": text, "prompt_tokens": sum(self.count_tokens(m["content"]) for m in messages), "completion_tokens": self.count_tokens(text)}


def apply_stop(text: str, stop: Optional[List[str]]):
    if stop:
        cut = min((i for i in (text.find(s) for s in stop if s) if i >= 0), default=-1)
        if cut >= 0:
            return text[:cut], True
    return text, False


class MockBackend(BackendBase):
    name = "mock"

    def __init__(self, reply: str = "Mock reply to: {last}"):
        self.reply = reply

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        text = self.reply.format(last=messages[-1]["content"][:200])
        for w in text.split(" "):
            yield w + " "


class TinyLMBackend(BackendBase):
    """Serves a TinyLM checkpoint: prompt = last user message (byte-level toy model)."""
    name = "tinylm"

    def __init__(self, model, max_new: int = 16):
        self.model, self.max_new = model, max_new

    @classmethod
    def from_checkpoint(cls, path: str, **cfg):
        import torch
        from ..training.tinylm import TinyConfig, TinyLM
        m = TinyLM(TinyConfig(**cfg))
        sd = torch.load(path, map_location="cpu", weights_only=True)   # untrusted file: no pickle code execution
        m.load_state_dict(sd["model"] if "model" in sd else sd, strict=False)
        return cls(m.eval())

    def count_tokens(self, text):
        from ..training.tinylm import TOK
        return len(TOK.encode(text))          # byte-level tokenizer: exact

    def stream(self, messages, max_tokens=256, temperature=0.0, stop=None):
        from ..training.tinylm import generate
        out = generate(self.model, [messages[-1]["content"]], min(max_tokens, self.max_new), temperature, 1)[0][0]
        for ch in out:
            yield ch


class MicroBatchingTinyLMBackend(TinyLMBackend):
    """Dynamic batching hook for TinyLM: greedy requests arriving while a batch is forming (window `window_s`) or
    running are decoded together in ONE batched forward per step (`tinylm.generate` over many prompts; right padding
    under a causal mask leaves each row's logits unchanged, so outputs equal unbatched decoding). One batch runs at a
    time; requests that arrive meanwhile form the next batch. Sampled requests (temperature > 0) bypass batching.
    (Request-level micro-batching; vincent/serve/infra/batching_backend.py has the iteration-level paged engine.)"""
    name = "tinylm"

    def __init__(self, model, max_new: int = 16, max_batch: int = 16, window_s: float = 0.003):
        super().__init__(model, max_new)
        self.max_batch, self.window_s = max(1, int(max_batch)), float(window_s)
        self._cv = threading.Condition()
        self._pending: List[Dict[str, Any]] = []
        self._running = False
        self.batches: List[int] = []                 # sizes of executed batches (diagnostics)

    def _run_batch(self) -> None:
        from ..training.tinylm import generate
        while True:
            with self._cv:
                if self.window_s:
                    self._cv.wait(self.window_s)
                batch, self._pending = self._pending[:self.max_batch], self._pending[self.max_batch:]
                if not batch:
                    self._running = False
                    return
            try:
                n_new = max(b["max_new"] for b in batch)
                outs = generate(self.model, [b["prompt"] for b in batch], n_new, 0.0, 1)
                for b, o in zip(batch, outs):
                    b["out"] = o[0][:b["max_new"]]
            except BaseException as e:  # noqa: BLE001
                for b in batch:
                    b["err"] = e
            self.batches.append(len(batch))
            for b in batch:
                b["done"].set()

    def stream(self, messages, max_tokens=256, temperature=0.0, stop=None):
        if temperature > 0:
            yield from super().stream(messages, max_tokens, temperature, stop)
            return
        item = {"prompt": messages[-1]["content"], "max_new": min(max_tokens, self.max_new), "done": threading.Event()}
        with self._cv:
            self._pending.append(item)
            leader = not self._running
            self._running = True
            self._cv.notify_all()
        if leader:                                   # a short-lived driver thread runs batches until the queue drains
            threading.Thread(target=self._run_batch, daemon=True, name="vincent-batcher").start()
        item["done"].wait()
        if "err" in item:
            raise item["err"]
        yield from item["out"]


class TransformersBackend(BackendBase):
    name = "transformers"

    def __init__(self, path: str, dtype: str = "bfloat16", device: str = "auto", trust_remote_code: bool = False,
                 secure: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        extra = {}
        if secure:                       # own weights: safetensors only, no hub access, no remote code
            trust_remote_code = False
            extra = {"use_safetensors": True, "local_files_only": True}
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code,
                                                 **({"local_files_only": True} if secure else {}))
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, dtype) if device != "cpu" else torch.float32,
                                                          device_map=None if device == "cpu" else device,
                                                          trust_remote_code=trust_remote_code, **extra)
        self.model.eval()

    def count_tokens(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _inputs(self, messages):
        p = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(p, return_tensors="pt", add_special_tokens=False,
                        return_token_type_ids=False).to(self.model.device)

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None, cancel=None):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
        inp = self._inputs(messages)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        halt = threading.Event()                 # ours; `cancel` is the caller's flag (never set it here)

        class _Halt(StoppingCriteria):          # client gone / deadline / consumer closed: stop decoding
            def __call__(self, input_ids, scores, **_):
                stop_now = halt.is_set() or (cancel is not None and cancel.is_set())
                return torch.full((input_ids.shape[0],), stop_now, dtype=torch.bool, device=input_ids.device)
        kw = dict(**inp, max_new_tokens=max_tokens, streamer=streamer, do_sample=temperature > 0,
                  pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
                  stopping_criteria=StoppingCriteriaList([_Halt()]))
        if temperature > 0:
            kw["temperature"] = temperature

        errors = []

        def run():
            try:
                with torch.no_grad():
                    self.model.generate(**kw)
            except Exception as exc:
                errors.append(exc)
                streamer.on_finalized_text("", stream_end=True)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        try:
            yield from streamer
        finally:
            halt.set()              # GeneratorExit included: never leave model.generate running
            t.join()
        if errors:
            raise errors[0]


class UpstreamBackend(BackendBase):
    name = "upstream"

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 120.0):
        self.base, self.model, self.key, self.timeout = base_url.rstrip("/"), model, api_key, timeout

    def _req(self, payload):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        return urllib.request.Request(self.base + "/chat/completions", json.dumps(payload).encode(), h, method="POST")

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": True}
        if stop:
            payload["stop"] = stop
        with urllib.request.urlopen(self._req(payload), timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                d = json.loads(line[5:])["choices"][0].get("delta", {}).get("content")
                if d:
                    yield d
