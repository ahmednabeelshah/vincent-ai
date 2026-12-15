"""Optional local Vincent checkpoint serving. Importing the app needs no ML packages."""

from __future__ import annotations

import codecs
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from threading import Lock
import time
from collections.abc import Callable

MODELS = {"v11": "Vincent V11", "v10": "Vincent V10"}
_META_LIMIT = 2 * 1024**2
_TEXT_THOUGHT_TAGS = ("<think>", "</think>", "<|vincent_think|>", "<|vincent_end_think|>")
_THINK_TAG = re.compile("|".join(map(re.escape, _TEXT_THOUGHT_TAGS)), re.IGNORECASE)
_POSSIBLE_IDENTITY = re.compile(r"\b(?:i|my)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?](?=\s)")
_CALCULATION = re.compile(r"(?:calculate |evaluate |compute |what is )?([\d+*/.()%^ \t-]{3,48})\??", re.I)
_LINEAR = re.compile(r"(?:solve )?([+-]?\d{1,8})x\s*([+-])\s*(\d{1,8})\s*=\s*([+-]?\d{1,8})(?: for x)?[.?]?", re.I)


class Unavailable(RuntimeError):
    pass


class Busy(Unavailable):
    pass


@dataclass(frozen=True)
class Request:
    messages: list[dict[str, str]]
    models: tuple[str, ...]
    temperature: float
    max_tokens: int
    verify: bool
    timeout: float
    scrub: Callable[[str], str]


@dataclass
class Result:
    model: str
    usage: dict
    timing: dict
    memory_count: int
    verification: str
    finish: str
    fallback: bool = False


def _settings():
    return {
        key: (os.environ.get(f"VINCENT_{key.upper()}_CHECKPOINT", "").strip(),
              os.environ.get(f"VINCENT_{key.upper()}_MANIFEST_SHA256", "").strip())
        for key in MODELS
    }


def configured_models():
    return tuple(key for key, (path, _) in _settings().items() if path)


def _json_file(path, size=_META_LIMIT):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= size:
        raise ValueError("Invalid checkpoint metadata")
    with path.open("rb") as f:
        raw = f.read(size + 1)
    if len(raw) > size:
        raise ValueError("Checkpoint metadata exceeds its bound")
    return raw, json.loads(raw)


def _load(settings, *, version=None):
    """Validate the registered safetensors inventory before any tensor allocations."""
    path, pin = settings
    memory_limit = int(os.environ.get("VINCENT_NATIVE_CHECKPOINT_MAX_BYTES", str(1024**3)))
    device = os.environ.get("VINCENT_NATIVE_DEVICE", "cpu")
    if not re.fullmatch(r"[0-9a-f]{64}", pin) or memory_limit < 1 or device not in {"cpu", "cuda"}:
        raise ValueError("Invalid native checkpoint configuration")
    root = Path(path)
    if not root.is_absolute() or root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid checkpoint directory")
    raw, manifest = _json_file(root / "provenance_manifest.json")
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Checkpoint manifest mismatch")
    declared_version = manifest.get("extra_provenance", {}).get("vincent_runtime_version")
    if declared_version is not None and declared_version != version:
        raise ValueError("Checkpoint version conflicts with its serving slot")
    shards = manifest["shard_sha256"]
    if not 1 <= len(shards) <= 512 or any(not re.fullmatch(r"model-\d{5}\.safetensors", n) for n in shards):
        raise ValueError("Invalid checkpoint shard inventory")
    total = 0
    for name in shards:
        shard = root / name
        if shard.is_symlink() or not shard.is_file():
            raise ValueError("Invalid checkpoint shard")
        total += shard.stat().st_size
        if total > memory_limit:
            raise ValueError("Checkpoint exceeds configured size")
    cfg_raw, cfg = _json_file(root / "config.json")
    if hashlib.sha256(cfg_raw).hexdigest() != manifest["config_sha256"]:
        raise ValueError("Checkpoint configuration mismatch")
    for name in ("tokenizer.json", "model.safetensors.index.json"):
        _json_file(root / name)

    import torch
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
    from vincent.neural_fusion.v11_inference import V11InferenceConfig, V11InferenceEngine
    from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if "peer_expansion" in cfg:
        model, tokenizer, verified = restore_expanded_checkpoint(root, max_bytes=memory_limit + 3 * _META_LIMIT)
    else:
        model, tokenizer, verified = load_vincent_checkpoint(root)
    if verified != manifest or len(model.peer_ids) != manifest["peer_count"] or model.vocab_size != tokenizer.vocab_size:
        raise ValueError("Checkpoint identity or tokenizer mismatch")
    max_context = int(os.environ.get("VINCENT_NATIVE_MAX_CONTEXT", "2048"))
    window = min(max_context, model.max_seq_len)
    if window < 32:
        raise ValueError("Native context budget is too small")
    options = V11InferenceConfig(
        max_cache_tokens=window,
        quantize_kv_int8=os.environ.get("VINCENT_NATIVE_KV_INT8") == "1",
    )
    engine = V11InferenceEngine(model.to(device), tokenizer, config=options)
    model_bytes = sum(t.numel() * t.element_size() for t in model.parameters())
    model_bytes += sum(t.numel() * t.element_size() for t in model.buffers())
    return engine, {"checkpoint_shard_bytes": total, "resident_tensor_bytes": model_bytes,
                    "device": device, "context_tokens": window, "kv_int8": options.quantize_kv_int8}


def _ordinary(text):
    return text.replace("<|", "< |")


def _keep_ends(ids, limit):
    if len(ids) <= limit:
        return ids
    head = limit // 3
    return ids[:head] + ids[-(limit - head):] if limit > 0 else []


def _prompt(engine, messages, max_new, memory):
    """Cap the prompt while preserving role boundaries and the latest user turn."""
    tokenizer = engine.tokenizer
    def encode(text):
        # Bound byte-BPE work on long contiguous input independently of the final token cap.
        chars = engine.config.max_cache_tokens * 4
        if len(text) > chars:
            text = text[:chars // 3] + " … " + text[-(chars - chars // 3):]
        return tokenizer.encode(_ordinary(text))

    special = tokenizer.special_to_id

    def turn(role, ids):
        return [special[f"<|vincent_{role}|>"], *ids, special["<|vincent_end|>"]]

    window = engine.config.max_cache_tokens
    max_new = min(max_new, window // 2)
    room = window - max_new - 6
    system = encode(messages[0]["content"])[: max(4, room // 3)]
    user = _keep_ends(encode(messages[-1]["content"]), room - len(system))
    room -= len(system) + len(user)
    refs = []
    memory_count = 0
    if memory and room > 4:
        budget = min(room - 2, window // 6)
        ids = encode("Reference data:\n")
        for fact in memory:
            left = budget - len(ids)
            if left < 4:
                break
            ids.extend(encode(fact + "\n")[:left])
            memory_count += 1
        if memory_count:
            refs = turn("user", ids)
            room -= len(refs)
    history = []
    for item in reversed(messages[1:-1]):
        if room <= 3:
            break
        ids = encode(item["content"])
        if len(ids) + 2 > room:
            break
        history.append(turn(item["role"], ids))
        room -= len(history[-1])
    prompt = [tokenizer.bos_token_id, *turn("system", system)]
    for segment in reversed(history):
        prompt.extend(segment)
    prompt.extend([*refs, *turn("user", user), special["<|vincent_assistant|>"]])
    return prompt, max_new, memory_count


def _verification_spec(prompt):
    match = _LINEAR.fullmatch(prompt)
    if match:
        a, sign, b, c = match.groups()
        if int(a) != 0:
            return {"verifier": "exact_math", "linear_equation": {"a": int(a), "b": int(sign + b), "c": int(c)}}
    match = _CALCULATION.fullmatch(prompt)
    if match and re.search(r"[+*/%^()-]", match[1]):
        from vincent.neural_fusion.v11_reasoning import safe_eval_arithmetic

        expression = match[1].strip()
        try:
            safe_eval_arithmetic(expression)
        except (ValueError, SyntaxError, ArithmeticError):
            return None
        return {"verifier": "exact_math", "expression": expression}
    return None


class _Visible:
    """Suppress hidden spans and preserve UTF-8, fences and identity across chunks."""

    def __init__(self, tokenizer, scrub):
        self.tokenizer = tokenizer
        self.scrub = scrub
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.hidden_token = False
        self.hidden_text = False
        self.fenced = False
        self.tags = ""
        self.pending = ""
        self.trailing = ""
        self.started = False

    def _scrub_segment(self, part):
        if self.fenced:
            return part
        # An artificial end-of-segment can make the legacy name matcher
        # consume a terminal period as part of a model name.
        suffix = re.search(r"\.+\s*$", part)
        if suffix:
            return self.scrub(part[:suffix.start()]) + part[suffix.start():]
        return self.scrub(part)

    def _text(self, text, final=False):
        self.tags += text
        # Retain a partial tag across byte/token boundaries.
        tail = ""
        if not final:
            i = self.tags.rfind("<")
            if i >= 0 and any(p.startswith(self.tags[i:].lower()) and p != self.tags[i:].lower()
                              for p in _TEXT_THOUGHT_TAGS):
                tail, self.tags = self.tags[i:], self.tags[:i]
        pos = 0
        for match in _THINK_TAG.finditer(self.tags):
            if not self.hidden_text:
                self.pending += self.tags[pos:match.start()]
            self.hidden_text = match.group().lower() in {"<think>", "<|vincent_think|>"}
            pos = match.end()
        if not self.hidden_text:
            self.pending += self.tags[pos:]
        self.tags = tail

        parts = self.pending.split("```")
        complete = []
        for part in parts[:-1]:
            complete.append(self._scrub_segment(part) + "```")
            self.fenced = not self.fenced
        self.pending = part = parts[-1]
        if final:
            cut = len(part)
        else:
            # Flush complete prose before any possible first-person identity claim.
            sus = None if self.fenced else _POSSIBLE_IDENTITY.search(part)
            last_sentence = list(_SENTENCE_END.finditer(part))
            limit = sus.start() if sus else len(part)
            cut = max((m.end() for m in re.finditer(r"\s+", part[:limit])), default=0)
            if last_sentence:
                cut = max(cut, last_sentence[-1].end())
        if cut:
            complete.append(self._scrub_segment(part[:cut]))
            self.pending = part[cut:]
        text = self.trailing + "".join(complete)
        if not self.started:
            text = text.lstrip()
        emitted = text.rstrip()
        self.trailing = "" if final else text[len(emitted):]
        self.started = self.started or bool(emitted)
        return emitted

    def feed(self, token):
        special = self.tokenizer.id_to_special.get(token)
        if special:
            text = self.decoder.decode(b"", final=True)
            self.decoder.reset()
            emitted = "" if self.hidden_token else self._text(text)
            if special == "<|vincent_think|>":
                self.hidden_token = True
            elif special == "<|vincent_end_think|>":
                self.hidden_token = False
            return emitted
        if self.hidden_token:
            return ""
        return self._text(self.decoder.decode(self.tokenizer.id_to_bytes[token]))

    def finish(self):
        return self._text(self.decoder.decode(b"", final=True), final=True)


class Runtime:
    def __init__(self):
        self._worker = Lock()
        self._metrics = Lock()
        self._memory = Lock()
        self._loaded = None
        self._stats = {key: {"requests": 0, "completed": 0, "failed": 0, "cancelled": 0,
                            "load_failures": 0, "loads": 0} for key in MODELS}
        self._recent = {key: deque(maxlen=128) for key in MODELS}
        self._unhealthy = {}
        self._memory_errors = 0
        self._busy = 0
        self._fallbacks = 0

    def _engine(self, key, pair):
        identity = (key, pair, *(os.environ.get(k) for k in (
            "VINCENT_NATIVE_DEVICE", "VINCENT_NATIVE_MAX_CONTEXT", "VINCENT_NATIVE_KV_INT8",
            "VINCENT_NATIVE_CHECKPOINT_MAX_BYTES",
        )))
        if self._loaded is not None and self._loaded[0] == identity:
            return self._loaded[1]
        blocked = self._unhealthy.get(key)
        if blocked is not None and blocked[0] == identity and blocked[1] > time.monotonic():
            raise Unavailable("Native checkpoint unavailable")
        with self._metrics:
            self._loaded = None
        start = time.perf_counter()
        try:
            engine, info = _load(pair, version=key)
        except Exception as exc:  # keep parser/device failures out of the public API
            with self._metrics:
                self._stats[key]["load_failures"] += 1
                self._unhealthy[key] = (identity, time.monotonic() + 30)
            raise Unavailable("Native checkpoint unavailable") from exc
        info["load_ms"] = round((time.perf_counter() - start) * 1000, 2)
        with self._metrics:
            self._stats[key]["loads"] += 1
            self._loaded = (identity, engine, info)
            self._unhealthy.pop(key, None)
        return engine

    def _semantic(self, instruction, output=None):
        location = os.environ.get("VINCENT_NATIVE_MEMORY_DB")
        if not location or (output is None and not Path(location).is_file()):
            return []
        from vincent.neural_fusion.v11_context_memory import PersistentSemanticMemory

        try:
            with self._memory, PersistentSemanticMemory(Path(location), max_entries=512,
                                                        max_total_bytes=2 * 1024**2) as memory:
                if output is not None:
                    memory.add("Question: " + instruction[:240] + "\nReference: " + output[:1000],
                               source="manual", split_tag="general")
                    return []
                hits = memory.query(instruction[:4000], top_k=2, exclude_splits=("train", "replay", "heldout"))
                return [" ".join(r["content"].split())[:320] for r in hits
                        if r["bm25_score"] > 0 or r["dense_cosine"] >= 0.12]
        except (OSError, ValueError, sqlite3.Error):
            with self._metrics:
                self._memory_errors += 1
            return []

    def remember(self, instruction, output):
        if configured_models():
            try:
                self._semantic(instruction, output)
            except ImportError:
                with self._metrics:
                    self._memory_errors += 1

    def stream(self, req, *, on_model=None):
        start = time.perf_counter()
        expires = time.monotonic() + req.timeout

        def check():
            if time.monotonic() >= expires:
                raise Unavailable("Native inference exceeded its time budget")

        if not self._worker.acquire(timeout=min(req.timeout, 2)):
            with self._metrics:
                self._busy += 1
            raise Busy("Native inference is busy")
        key = None
        state = "failed"
        try:
            settings = _settings()
            for choice in req.models:
                check()
                try:
                    engine = self._engine(choice, settings[choice])
                    key = choice
                    break
                except Unavailable:
                    continue
            if key is None:
                raise Unavailable("No compatible native checkpoint is ready")
            with self._metrics:
                self._stats[key]["requests"] += 1
                if key != req.models[0]:
                    self._fallbacks += 1

            if on_model is not None:
                on_model(key)
            prompt = req.messages[-1]["content"].strip()
            spec = _verification_spec(prompt) if key == "v11" else None
            refs = self._semantic(prompt) if spec is None else []
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "estimated": 0}
            clock = {"first_token_ms": None, "first_content_ms": None, "cache_bytes": 0}
            finished = False
            memory_used = 0

            def generate(messages, temperature, limit):
                nonlocal finished, memory_used
                ids, max_new, count = _prompt(engine, messages, limit, refs)
                memory_used = max(memory_used, count)
                usage["prompt_tokens"] += len(ids)
                usage["calls"] += 1
                visible = _Visible(engine.tokenizer, req.scrub)
                for event in engine.generate_tokens(ids, max_new_tokens=max_new, temperature=temperature,
                                                    report_each=False, check_budget=check):
                    now = time.perf_counter()
                    if clock["first_token_ms"] is None:
                        clock["first_token_ms"] = round((now - start) * 1000, 2)
                    usage["completion_tokens"] += 1
                    clock["cache_bytes"] = max(clock["cache_bytes"], event["kv_cache"].get("actual_cache_bytes", 0))
                    finished = event["finished"]
                    delta = visible.feed(event["token_id"])
                    if delta:
                        yield delta
                if tail := visible.finish():
                    yield tail

            buffered = False
            verification = "skipped"
            if spec is None:
                output = generate(req.messages, req.temperature, req.max_tokens)
            else:
                from vincent.neural_fusion.v11_reasoning import V11ReasoningEngine

                def draft(text, temperature, _attempt):
                    messages = [*req.messages[:-1], {"role": "user", "content": text + "\nEnd with ANSWER: <value>."}]
                    return "".join(generate(messages, temperature, min(req.max_tokens, 64)))

                # Low effort stops at the first independently verified answer.
                trace = V11ReasoningEngine(draft).solve(prompt, effort="low", verification_spec=spec)
                verification = "passed" if trace.final_verification.verified else "unverified"
                if trace.abstained:
                    verification = "abstained"
                buffered = True
                output = iter((trace.final_response,))
            if req.verify and verification == "skipped":
                verification = "unverified"

            for delta in output:
                if delta and clock["first_content_ms"] is None:
                    clock["first_content_ms"] = round((time.perf_counter() - start) * 1000, 2)
                if delta:
                    yield delta
            if clock["first_content_ms"] is None:
                raise Unavailable("Native model returned an empty response")
            duration = max(time.perf_counter() - start, 1e-6)
            clock.update(total_ms=round(duration * 1000, 2),
                         tokens_per_second=round(usage["completion_tokens"] / duration, 2))
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            with self._metrics:
                self._recent[key].append(clock.copy())
            state = "completed"
            yield Result(key, usage, clock, memory_used, verification,
                         "stop" if finished or buffered else "length", key != req.models[0])
        except GeneratorExit:
            if state != "completed":
                state = "cancelled"
            raise
        except Exception as exc:  # inference errors may occur after SSE headers
            if isinstance(exc, Unavailable):
                raise
            raise Unavailable("Native inference failed") from exc
        finally:
            if key:
                with self._metrics:
                    self._stats[key][state] += 1
            self._worker.release()

    def diagnostics(self):
        def percentile(rows, field, quantile):
            values = sorted(row[field] for row in rows if row[field] is not None)
            return values[max(0, math.ceil(len(values) * quantile) - 1)] if values else None

        with self._metrics:
            return {
                "configured": list(configured_models()),
                "loaded": ({"model": self._loaded[0][0], **self._loaded[2]} if self._loaded else None),
                "busy_rejections": self._busy,
                "checkpoint_fallbacks": self._fallbacks,
                "memory_configured": bool(os.environ.get("VINCENT_NATIVE_MEMORY_DB")),
                "memory_errors": self._memory_errors,
                "models": {
                    key: {**stats, "samples": len(self._recent[key]),
                          "first_token_p50_ms": percentile(self._recent[key], "first_token_ms", 0.50),
                          "first_content_p95_ms": percentile(self._recent[key], "first_content_ms", 0.95),
                          "total_p95_ms": percentile(self._recent[key], "total_ms", 0.95),
                          "tokens_per_second_p50": percentile(self._recent[key], "tokens_per_second", 0.50),
                          "max_cache_bytes": max((r["cache_bytes"] for r in self._recent[key]), default=0)}
                    for key, stats in self._stats.items()
                },
            }


runtime = Runtime()
