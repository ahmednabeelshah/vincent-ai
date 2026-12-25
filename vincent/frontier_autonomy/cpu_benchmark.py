"""Matched 50-prompt CPU benchmark primitives; no model loading, I/O or GPU fallback."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from array import array
import re
import statistics
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

SCHEMA = "vincent-cpu-benchmark-v1"
PROMPT_COUNT = 50


@dataclass(frozen=True)
class BenchmarkResult:
    """Sanitized receipt plus ephemeral token/distribution data for in-memory parity comparison."""
    receipt: Mapping[str, Any]
    token_sequences: tuple[tuple[int, ...], ...] = field(repr=False, compare=False)
    distribution_vectors: tuple[bytes, ...] = field(default=(), repr=False, compare=False)

    def to_receipt(self) -> dict[str, Any]:
        return json.loads(json.dumps(dict(self.receipt), sort_keys=True))


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _token_ids(tokenizer: Any, text: str) -> tuple[int, ...]:
    encoder = getattr(tokenizer, "encode", None)
    if not callable(encoder):
        raise ValueError("tokenizer_encode_unavailable")
    try:
        values = encoder(text, add_special_tokens=False)
    except TypeError:
        values = encoder(text)
    if hasattr(values, "tolist"):
        values = values.tolist()
    if not isinstance(values, (list, tuple)):
        raise ValueError("tokenizer_output_invalid")
    if values and isinstance(values[0], (list, tuple)):
        if len(values) != 1:
            raise ValueError("tokenizer_batch_output_invalid")
        values = values[0]
    if any(not isinstance(x, int) or isinstance(x, bool) for x in values):
        raise ValueError("tokenizer_token_id_invalid")
    return tuple(int(x) for x in values)


def _assert_cpu_model(model: Any) -> str:
    devices: list[str] = []
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            for parameter in parameters():
                device = getattr(parameter, "device", None)
                if device is not None:
                    devices.append(str(device).lower())
        except Exception:
            raise ValueError("model_device_unverified") from None
    device = getattr(model, "device", None)
    if device is not None:
        devices.append(str(device).lower())
    if not devices:
        raise ValueError("model_device_unverified")
    if any(not value.startswith("cpu") for value in devices):
        raise ValueError("cpu_only_required")
    return "cpu"


def _default_generate(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int) -> Any:
    stream = getattr(model, "stream_generate", None)
    if callable(stream):
        return stream(tokenizer, prompt, max_new_tokens=max_new_tokens)
    generate = getattr(model, "generate", None)
    if callable(generate):
        return generate(tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=0.0)
    raise ValueError("model_generate_unavailable")


def _collect_output(result: Any, tokenizer: Any, start: float, clock: Callable[[], float]):
    """Return token IDs and timings; TTFT is None for non-streaming APIs."""
    if isinstance(result, Mapping):
        if "generated_ids" in result or "token_ids" in result:
            raw = result.get("generated_ids", result.get("token_ids"))
            if hasattr(raw, "tolist"):
                raw = raw.tolist()
            if not isinstance(raw, (list, tuple)) or any(not isinstance(x, int) or isinstance(x, bool) for x in raw):
                raise ValueError("generation_token_ids_invalid")
            ids = tuple(int(x) for x in raw)
            end = clock()
            return ids, None, max(end - start, 1e-9), None
        if isinstance(result.get("text"), str):
            ids = _token_ids(tokenizer, result["text"])
            end = clock()
            return ids, None, max(end - start, 1e-9), None
        raise ValueError("generation_result_invalid")
    if isinstance(result, str):
        ids = _token_ids(tokenizer, result)
        end = clock()
        return ids, None, max(end - start, 1e-9), None
    if isinstance(result, (list, tuple)):
        if any(not isinstance(x, int) or isinstance(x, bool) for x in result):
            raise ValueError("generation_token_ids_invalid")
        ids = tuple(int(x) for x in result)
        end = clock()
        return ids, None, max(end - start, 1e-9), None
    if isinstance(result, Iterator) or hasattr(result, "__next__"):
        iterator = iter(result)
        try:
            first = next(iterator)
        except StopIteration:
            end = clock()
            return (), 0.0, max(end - start, 1e-9), None
        first_at = clock()
        chunks = [first]
        chunks.extend(iterator)
        end = clock()
        if all(isinstance(x, int) and not isinstance(x, bool) for x in chunks):
            ids = tuple(int(x) for x in chunks)
        elif all(isinstance(x, str) for x in chunks):
            ids = _token_ids(tokenizer, "".join(chunks))
        else:
            raise ValueError("stream_token_type_invalid")
        ttft_ms = max(0.0, (first_at - start) * 1000.0)
        decode_seconds = end - first_at
        decode_tps = (max(len(ids) - 1, 0) / decode_seconds) if decode_seconds > 0 else None
        return ids, ttft_ms, max(end - start, 1e-9), decode_tps
    raise ValueError("generation_result_invalid")


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(x) for x in values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return round(ordered[index], 3)




def _probability_vector(logits: Any) -> tuple[bytes, str, int]:
    if hasattr(logits, "detach"):
        logits = logits.detach().cpu().float()
    if hasattr(logits, "tolist"):
        logits = logits.tolist()
    if isinstance(logits, (list, tuple)) and logits and isinstance(logits[0], (list, tuple)):
        if len(logits) != 1:
            raise ValueError("distribution_batch_invalid")
        logits = logits[0]
    if not isinstance(logits, (list, tuple)) or len(logits) < 2:
        raise ValueError("distribution_logits_invalid")
    try:
        values = [float(x) for x in logits]
    except (TypeError, ValueError):
        raise ValueError("distribution_logits_invalid") from None
    if any(isinstance(raw, bool) or not math.isfinite(value) for raw, value in zip(logits, values)):
        raise ValueError("distribution_logits_non_finite")
    peak = max(values)
    exponentials = [math.exp(x - peak) for x in values]
    denominator = math.fsum(exponentials)
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("distribution_softmax_invalid")
    probabilities = [x / denominator for x in exponentials]
    packed = array("f", probabilities)
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes(), _sha(_json_bytes([round(x, 8) for x in values])), len(values)


def _kl_tv(left_blob: bytes, right_blob: bytes) -> tuple[float, float, float]:
    left, right = array("f"), array("f")
    left.frombytes(left_blob)
    right.frombytes(right_blob)
    if sys.byteorder != "little":
        left.byteswap()
        right.byteswap()
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("unmatched_distribution_vocab")
    epsilon = 1e-12
    kl_lr = math.fsum(p * math.log(max(p, epsilon) / max(q, epsilon)) for p, q in zip(left, right) if p > 0)
    kl_rl = math.fsum(q * math.log(max(q, epsilon) / max(p, epsilon)) for p, q in zip(left, right) if q > 0)
    total_variation = 0.5 * math.fsum(abs(p - q) for p, q in zip(left, right))
    return max(0.0, kl_lr), max(0.0, kl_rl), total_variation


def run_cpu_benchmark(
    model: Any,
    tokenizer: Any,
    prompt_records: Sequence[Mapping[str, Any]],
    *,
    tokenizer_fingerprint: str,
    model_fingerprint: str,
    model_label: str,
    generation_config: Mapping[str, Any] | None = None,
    max_new_tokens: int = 64,
    warmup_count: int = 2,
    prompt_renderer: Callable[[Any, str], str] | None = None,
    generate_fn: Callable[[Any, Any, str, int], Any] | None = None,
    quality_fn: Callable[[Mapping[str, Any], tuple[int, ...]], bool | None] | None = None,
    distribution_fn: Callable[[Any, Any, str], Any] | None = None,
    rss_reader: Callable[[], int] | None = None,
    rss_scope: str | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> BenchmarkResult:
    """Run exactly 50 matched prompts on an already-loaded CPU model; persist only hashes/metrics."""
    if not isinstance(prompt_records, Sequence) or len(prompt_records) != PROMPT_COUNT:
        raise ValueError("benchmark_requires_exactly_50_prompts")
    if not re.fullmatch(r"[0-9a-f]{64}", str(tokenizer_fingerprint)):
        raise ValueError("tokenizer_fingerprint_required")
    if not re.fullmatch(r"[0-9a-f]{64}", str(model_fingerprint)):
        raise ValueError("model_fingerprint_required")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,48}", str(model_label)):
        raise ValueError("invalid_model_label")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= 4096:
        raise ValueError("invalid_max_new_tokens")
    if not isinstance(warmup_count, int) or isinstance(warmup_count, bool) or not 0 <= warmup_count <= 10:
        raise ValueError("invalid_warmup_count")
    if (rss_reader is None) != (rss_scope is None) or (rss_reader is not None and rss_scope != "ISOLATED_ARM"):
        raise ValueError("isolated_rss_scope_required")
    device = _assert_cpu_model(model)
    config = dict(generation_config or {"sampling": "greedy", "temperature": 0.0})
    try:
        config_hash = _sha(_json_bytes(config))
    except (TypeError, ValueError):
        raise ValueError("generation_config_invalid") from None
    render = prompt_renderer or (lambda _tokenizer, prompt: prompt)
    generate = generate_fn or _default_generate

    prepared: list[tuple[Mapping[str, Any], str, str, tuple[int, ...], str | None]] = []
    seen: set[str] = set()
    for record in prompt_records:
        if not isinstance(record, Mapping):
            raise ValueError("invalid_prompt_record")
        prompt_id, prompt = record.get("id"), record.get("prompt")
        if not isinstance(prompt_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", prompt_id) or prompt_id in seen:
            raise ValueError("invalid_or_duplicate_prompt_id")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8192:
            raise ValueError("invalid_prompt_text")
        seen.add(prompt_id)
        try:
            rendered = render(tokenizer, prompt)
            if not isinstance(rendered, str) or not rendered:
                raise ValueError
            input_ids = _token_ids(tokenizer, rendered)
        except Exception:
            raise ValueError("prompt_render_or_tokenize_failed") from None
        if len(input_ids) > 8192:
            raise ValueError("prompt_token_budget_exceeded")
        expected = record.get("expected")
        expected_hash = None if expected is None else _sha(_json_bytes(expected))
        prepared.append((record, rendered, _sha(rendered.encode("utf-8")), input_ids, expected_hash))

    prompt_set_sha256 = _sha(_json_bytes([
        {"id": row[0]["id"], "prompt_sha256": row[2], "expected_sha256": row[4]} for row in prepared
    ]))
    def run_one(raw_prompt: str):
        started = clock()
        try:
            output = generate(model, tokenizer, raw_prompt, max_new_tokens)
            ids, ttft_ms, elapsed, decode_tps = _collect_output(output, tokenizer, started, clock)
        except Exception:
            raise RuntimeError("generation_failed") from None
        if len(ids) > max_new_tokens:
            raise RuntimeError("generation_token_budget_exceeded")
        return ids, ttft_ms, elapsed, decode_tps

    for record, _, _, _, _ in prepared[:warmup_count]:
        run_one(record["prompt"])

    rss_values: list[int] = []
    if rss_reader is not None:
        try:
            rss_values.append(int(rss_reader()))
        except Exception:
            raise RuntimeError("rss_reader_failed") from None

    records: list[dict[str, Any]] = []
    token_sequences: list[tuple[int, ...]] = []
    distribution_vectors: list[bytes] = []
    latencies: list[float] = []
    ttfts: list[float] = []
    throughputs: list[float] = []
    decode_rates: list[float] = []
    input_total = output_total = quality_count = quality_pass_count = 0

    for record, rendered, prompt_hash, input_ids, expected_hash in prepared:
        ids, ttft_ms, elapsed, decode_tps = run_one(record["prompt"])
        latency_ms = elapsed * 1000.0
        output_hash = _sha(_json_bytes(list(ids)))
        tps = len(ids) / elapsed
        logits_hash = None
        distribution_vocab_size = None
        distribution_probe_ms = None
        if distribution_fn is not None:
            distribution_started = clock()
            try:
                logits = distribution_fn(model, tokenizer, rendered)
                probability_blob, logits_hash, distribution_vocab_size = _probability_vector(logits)
            except Exception:
                raise RuntimeError("distribution_probe_failed") from None
            distribution_probe_ms = round(max(0.0, (clock() - distribution_started) * 1000.0), 3)
            distribution_vectors.append(probability_blob)
        quality_pass = None
        if quality_fn is not None:
            try:
                quality_pass = quality_fn(record, ids)
            except Exception:
                raise RuntimeError("quality_evaluation_failed") from None
            if quality_pass is not None and not isinstance(quality_pass, bool):
                raise ValueError("quality_result_must_be_boolean")
            if quality_pass is not None:
                quality_count += 1
                quality_pass_count += int(quality_pass)
        records.append({
            "id": record["id"],
            "prompt_sha256": prompt_hash,
            "expected_sha256": expected_hash,
            "output_token_sha256": output_hash,
            "input_tokens": len(input_ids),
            "output_tokens": len(ids),
            "latency_ms": round(latency_ms, 3),
            "ttft_ms": None if ttft_ms is None else round(ttft_ms, 3),
            "output_tokens_per_second": round(tps, 3),
            "decode_tokens_per_second": None if decode_tps is None else round(decode_tps, 3),
            "logits_sha256": logits_hash,
            "distribution_vocab_size": distribution_vocab_size,
            "distribution_probe_ms": distribution_probe_ms,
            "quality_pass": quality_pass,
        })
        token_sequences.append(ids)
        latencies.append(latency_ms)
        throughputs.append(tps)
        if ttft_ms is not None:
            ttfts.append(ttft_ms)
        if decode_tps is not None:
            decode_rates.append(decode_tps)
        input_total += len(input_ids)
        output_total += len(ids)
        if rss_reader is not None:
            try:
                rss_values.append(int(rss_reader()))
            except Exception:
                raise RuntimeError("rss_reader_failed") from None

    mean_latency = statistics.fmean(latencies)
    total_latency_seconds = sum(latencies) / 1000.0
    receipt = {
        "schema": SCHEMA,
        "status": "COMPLETED",
        "mode": "cpu_only",
        "device": device,
        "model_label": model_label,
        "model_fingerprint": model_fingerprint,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "generation_config_sha256": config_hash,
        "prompt_count": PROMPT_COUNT,
        "prompt_set_sha256": prompt_set_sha256,
        "max_new_tokens": max_new_tokens,
        "warmup_count": warmup_count,
        "metrics": {
            "mean_latency_ms": round(mean_latency, 3),
            "p50_latency_ms": _percentile(latencies, 0.50),
            "p95_latency_ms": _percentile(latencies, 0.95),
            "mean_output_tokens_per_second": round(statistics.fmean(throughputs), 3),
            "aggregate_output_tokens_per_second": round(output_total / max(total_latency_seconds, 1e-9), 3),
            "p50_ttft_ms": _percentile(ttfts, 0.50),
            "p95_ttft_ms": _percentile(ttfts, 0.95),
            "mean_decode_tokens_per_second": None if not decode_rates else round(statistics.fmean(decode_rates), 3),
            "peak_rss_bytes": None if not rss_values else max(rss_values),
            "rss_scope": rss_scope,
            "input_tokens_total": input_total,
            "output_tokens_total": output_total,
            "quality_count": quality_count,
            "quality_pass_count": quality_pass_count,
        },
        "prompts": records,
        "distribution_metrics_available": distribution_fn is not None,
    }
    return BenchmarkResult(
        receipt=receipt,
        token_sequences=tuple(token_sequences),
        distribution_vectors=tuple(distribution_vectors),
    )


def _edit_similarity(left: Sequence[int], right: Sequence[int]) -> float:
    if not left and not right:
        return 1.0
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return 1.0 - previous[-1] / max(len(left), len(right), 1)


def compare_cpu_benchmarks(reference: BenchmarkResult, candidate: BenchmarkResult) -> dict[str, Any]:
    """Compare matched receipts and ephemeral tokens; never serialize prompt/output text or IDs."""
    if not isinstance(reference, BenchmarkResult) or not isinstance(candidate, BenchmarkResult):
        raise ValueError("benchmark_result_required")
    a, b = reference.receipt, candidate.receipt
    for key in ("schema", "prompt_count", "prompt_set_sha256", "tokenizer_fingerprint", "generation_config_sha256", "max_new_tokens", "warmup_count"):
        if a.get(key) != b.get(key):
            raise ValueError("unmatched_benchmark_" + key)
    if a.get("schema") != SCHEMA or a.get("prompt_count") != PROMPT_COUNT or a.get("device") != "cpu" or b.get("device") != "cpu":
        raise ValueError("unsupported_benchmark_schema")
    if len(reference.token_sequences) != PROMPT_COUNT or len(candidate.token_sequences) != PROMPT_COUNT:
        raise ValueError("benchmark_token_sequences_missing")
    exact = sum(x == y for x, y in zip(reference.token_sequences, candidate.token_sequences))
    similarities = [_edit_similarity(x, y) for x, y in zip(reference.token_sequences, candidate.token_sequences)]
    ref_metrics, cand_metrics = a["metrics"], b["metrics"]
    ref_latency, cand_latency = ref_metrics["mean_latency_ms"], cand_metrics["mean_latency_ms"]
    ref_tps, cand_tps = ref_metrics["mean_output_tokens_per_second"], cand_metrics["mean_output_tokens_per_second"]
    has_ref_distribution = bool(reference.distribution_vectors)
    has_cand_distribution = bool(candidate.distribution_vectors)
    if bool(a.get("distribution_metrics_available")) != has_ref_distribution or bool(b.get("distribution_metrics_available")) != has_cand_distribution:
        raise ValueError("distribution_receipt_mismatch")
    if has_ref_distribution != has_cand_distribution:
        raise ValueError("unmatched_distribution_metrics")
    kl_lr_values: list[float] = []
    kl_rl_values: list[float] = []
    tv_values: list[float] = []
    if has_ref_distribution:
        if len(reference.distribution_vectors) != PROMPT_COUNT or len(candidate.distribution_vectors) != PROMPT_COUNT:
            raise ValueError("distribution_vectors_missing")
        for left, right in zip(reference.distribution_vectors, candidate.distribution_vectors):
            kl_lr, kl_rl, tv = _kl_tv(left, right)
            kl_lr_values.append(kl_lr)
            kl_rl_values.append(kl_rl)
            tv_values.append(tv)
    return {
        "schema": "vincent-cpu-benchmark-comparison-v1",
        "prompt_count": PROMPT_COUNT,
        "prompt_set_sha256": a["prompt_set_sha256"],
        "reference_label": a.get("model_label"),
        "candidate_label": b.get("model_label"),
        "exact_output_matches": exact,
        "exact_output_match_rate": round(exact / PROMPT_COUNT, 4),
        "mean_token_edit_similarity": round(statistics.fmean(similarities), 4),
        "mean_latency_speedup": None if not cand_latency else round(ref_latency / cand_latency, 4),
        "mean_throughput_ratio": None if not ref_tps else round(cand_tps / ref_tps, 4),
        "quality_pass_delta": cand_metrics["quality_pass_count"] - ref_metrics["quality_pass_count"],
        "distribution_metrics_available": has_ref_distribution,
        "mean_kl_reference_to_candidate": None if not kl_lr_values else round(statistics.fmean(kl_lr_values), 8),
        "mean_kl_candidate_to_reference": None if not kl_rl_values else round(statistics.fmean(kl_rl_values), 8),
        "mean_symmetric_kl": None if not kl_lr_values else round(statistics.fmean((x + y) / 2 for x, y in zip(kl_lr_values, kl_rl_values)), 8),
        "mean_total_variation": None if not tv_values else round(statistics.fmean(tv_values), 8),
    }
