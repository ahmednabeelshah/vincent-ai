"""DeepSeek (Inferaft) teacher lane for the 15-minute 1B cycle.

Owner relaxed the no-external-API rule for speed (2026-12-27): while native
full-network training runs on CPU, DeepSeek V4.1 Flash via Inferaft
(5M tokens/day free allowance) generates candidate experiments and short
training texts in parallel. Output is validated, bounded, recorded with
token usage, and consumed by the NEXT cycle. The native zero-forgetting
gate remains the acceptance authority; teacher output never promotes
anything by itself. Fail-open: any teacher error leaves native training
unaffected.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

INFERAFT_BASE_URL = "https://inferaft.com/v1"
DEEPSEEK_MODEL = "deepseek-v4.1-flash"
TEACHER_SCHEMA = "vincent-deepseek-teacher-v1"

# Hard bounds for teacher-suggested hyperparameters (native gate still applies).
LR_BOUNDS = (2e-7, 2e-5)
KL_BOUNDS = (1.0, 64.0)
MARGIN_BOUNDS = (1.0, 128.0)
CLIP_BOUNDS = (0.05, 1.0)
MAX_CANDIDATES = 128
MAX_TEXTS = 256
MAX_TEXT_CHARS = 320
MAX_TOKENS = 24576  # hourly budget for 128/256 dense texts; fits cycle timeout
TEACHER_PERIOD_CYCLES = 4


def _clamp(value: Any, bounds: tuple, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(bounds[0], min(bounds[1], v))


def validate_teacher_payload(raw: Any) -> Dict[str, Any]:
    """Validate/bound teacher JSON into safe candidates + training texts."""
    if not isinstance(raw, dict):
        raise ValueError("Teacher payload must be a JSON object")
    candidates: List[Dict[str, Any]] = []
    for item in list(raw.get("candidates") or [])[:MAX_CANDIDATES]:
        if not isinstance(item, dict):
            continue
        candidates.append(
            {
                "lr": _clamp(item.get("lr"), LR_BOUNDS, 1e-6),
                "kl_weight": _clamp(item.get("kl_weight"), KL_BOUNDS, 8.0),
                "margin_weight": _clamp(item.get("margin_weight"), MARGIN_BOUNDS, 16.0),
                "max_grad_norm": _clamp(item.get("max_grad_norm"), CLIP_BOUNDS, 0.25),
                "micro_steps": 4,
                "rationale_text": str(item.get("rationale") or "deepseek_teacher")[:200],
                "source": "deepseek_teacher",
            }
        )
    texts: List[str] = []
    for text in list(raw.get("training_texts") or [])[:MAX_TEXTS]:
        cleaned = " ".join(str(text).split())[:MAX_TEXT_CHARS]
        if len(cleaned) >= 8:
            texts.append(cleaned)
    return {"candidates": candidates, "training_texts": texts}


def build_teacher_prompt(context_summary: str, recent_outcomes: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    system = (
        "You design bounded training experiments for a 1.02B-parameter CPU language model "
        "with a strict zero-forgetting gate. Reply with JSON only: "
        '{"candidates":[{"lr":1e-6,"kl_weight":8,"margin_weight":16,"max_grad_norm":0.25,'
        '"rationale":"short"}],"training_texts":["hardest frontier reasoning/coding/research problem + dense solution"]}. '
        "Give 128 diverse candidates within lr 2e-7..2e-5, kl 1..64, margin 1..128, "
        "clip 0.05..1, and 256 distillation training texts at the hardest frontier level: "
        "multi-step reasoning/coding/research problems only (olympiad maths, proofs, algorithms, debugging, systems, experimental design, paper critique) with dense step-by-step solution and verified final answer; no trivial or easy items, under 320 chars each; keep rationale under 12 words."
    )
    user = f"Context: {context_summary[:2000]}\nRecent outcomes: {json.dumps(recent_outcomes[-4:], default=str)[:2000]}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _default_transport(url: str, payload: Dict[str, Any], api_key: str, timeout: float) -> Dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def generate_teacher_batch(
    context_summary: str,
    recent_outcomes: List[Dict[str, Any]],
    *,
    api_key: Optional[str] = None,
    max_tokens: int = MAX_TOKENS,
    timeout_seconds: float = 420.0,
    transport: Optional[Callable[[str, Dict[str, Any], str, float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """One bounded DeepSeek call. Fail-open receipt on any error/missing key."""
    key = api_key if api_key is not None else os.environ.get("INFERAFT_API_KEY", "")
    base: Dict[str, Any] = {
        "schema": TEACHER_SCHEMA,
        "model": DEEPSEEK_MODEL,
        "provider": "inferaft",
        "candidates": [],
        "training_texts": [],
        "tokens_used": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "teacher_batch_age": 0,
        "cycles_remaining": TEACHER_PERIOD_CYCLES,
        "teacher_batch_candidates": MAX_CANDIDATES,
        "teacher_batch_texts": MAX_TEXTS,
        "teacher_max_tokens": MAX_TOKENS,
    }
    if not key:
        return {**base, "status": "skipped_no_api_key"}
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": build_teacher_prompt(context_summary, recent_outcomes),
        "temperature": 0.3,
        "max_tokens": max(256, min(int(max_tokens), MAX_TOKENS)),
        "response_format": {"type": "json_object"},
    }
    t0 = time.perf_counter()
    attempts = 0
    last_exc: Optional[Exception] = None
    result = None
    # Retry transient HTTP/network failures with backoff; final attempt falls
    # back to a smaller output budget. Fail-open after all attempts.
    for attempt in range(3):
        attempts += 1
        try:
            attempt_payload = dict(payload)
            if attempt == 2:
                attempt_payload["max_tokens"] = min(int(payload["max_tokens"]), 24576)
            result = (transport or _default_transport)(
                f"{INFERAFT_BASE_URL}/chat/completions", attempt_payload, key, float(timeout_seconds)
            )
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(min((20.0 if getattr(exc, "code", None) == 429 else 2.0) * (2**attempt), 60.0))  # 429 backoff
    try:
        if result is None:
            raise last_exc or RuntimeError("teacher transport failed")
        content = result["choices"][0]["message"]["content"]
        validated = validate_teacher_payload(json.loads(content))
        usage = result.get("usage") or {}
        return {
            **base,
            **validated,
            "status": "ok",
            "tokens_used": int(usage.get("total_tokens") or 0),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "attempts": attempts,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:  # fail-open: native training must not depend on teacher
        return {
            **base,
            "status": "error",
            "attempts": attempts,
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
