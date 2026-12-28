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
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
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
DEFAULT_AUTONOMOUS_CODING_RESERVE = 500_000


def _clamp(value: Any, bounds: tuple, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(bounds[0], min(bounds[1], v))


def _extract_text_item(item: Any) -> str:
    """Normalize string or structured dict training_texts entries into clean text."""
    if isinstance(item, str):
        return " ".join(item.split())[:MAX_TEXT_CHARS]
    if isinstance(item, dict):
        parts: List[str] = []
        prompt = item.get("prompt") or item.get("problem") or item.get("question")
        solution = (
            item.get("solution")
            or item.get("response")
            or item.get("worked_solution")
            or item.get("reasoning")
            or item.get("text")
            or item.get("content")
        )
        answer = item.get("answer") if item.get("answer") is not None else item.get("final_answer")
        if prompt:
            parts.append("Problem: " + str(prompt).strip())
        if solution:
            parts.append("Solution: " + str(solution).strip())
        if answer is not None and str(answer).strip():
            parts.append(f"Final answer: {str(answer).strip()}")
        if not parts:
            return ""
        return " ".join(" ".join(parts).split())[:MAX_TEXT_CHARS]
    return ""


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_json_array_items(text: str, key: str) -> List[Any]:
    """Salvage complete JSON elements from a possibly-truncated array for `key`."""
    m = re.search(rf'"{re.escape(key)}"\s*:\s*\[', text)
    if not m:
        return []
    decoder = json.JSONDecoder()
    idx = m.end()
    n = len(text)
    items: List[Any] = []
    while idx < n:
        while idx < n and text[idx] in " \t\r\n,":
            idx += 1
        if idx >= n or text[idx] == "]":
            break
        try:
            val, next_idx = decoder.raw_decode(text, idx)
            items.append(val)
            idx = next_idx
        except json.JSONDecodeError:
            break
    return items


def _parse_or_salvage_json(content: str) -> tuple[Dict[str, Any], bool]:
    """Parse JSON or salvage complete candidates/training_texts from truncated JSON."""
    cleaned = _strip_code_fences(content)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, False
    except json.JSONDecodeError:
        pass

    candidates = _extract_json_array_items(cleaned, "candidates")
    texts: List[Any] = []
    for key in ("training_texts", "texts", "examples", "training_examples"):
        texts = _extract_json_array_items(cleaned, key)
        if texts:
            break
    if candidates or texts:
        return {"candidates": candidates, "training_texts": texts}, True
    raise ValueError("Unable to parse or salvage teacher JSON payload")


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
    raw_texts = (
        raw.get("training_texts")
        or raw.get("texts")
        or raw.get("examples")
        or raw.get("training_examples")
        or []
    )
    texts: List[str] = []
    seen_texts: set[str] = set()
    for item in list(raw_texts)[:MAX_TEXTS]:
        cleaned = _extract_text_item(item)
        if len(cleaned) >= 8 and cleaned not in seen_texts:
            seen_texts.add(cleaned)
            texts.append(cleaned)
    return {"candidates": candidates, "training_texts": texts}


def build_teacher_prompt(context_summary: str, recent_outcomes: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    system = (
        "You design bounded training experiments for a 1.02B-parameter CPU language model "
        "with a strict zero-forgetting gate. Reply with JSON only: "
        '{"training_texts":["Problem: hard frontier question. Solution: dense derivation. Final answer: value"],'
        '"candidates":[{"lr":1e-6,"kl_weight":8,"margin_weight":16,"max_grad_norm":0.25,'
        '"rationale":"short"}]}. '
        "Emit training_texts FIRST (up to 256 distillation texts at the hardest frontier level: "
        "multi-step reasoning/coding/research/neural-architecture/debugging problems with dense step-by-step solution and verified final answer; no trivial items, under 320 chars each), "
        "then up to 128 diverse candidates within lr 2e-7..2e-5, kl 1..64, margin 1..128, "
        "clip 0.05..1; keep rationale under 12 words."
    )
    user = f"Context: {context_summary[:2000]}\nRecent outcomes: {json.dumps(recent_outcomes[-4:], default=str)[:2000]}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_text_only_prompt(context_summary: str, count: int = 64) -> List[Dict[str, str]]:
    """Focused fallback prompt when primary call yields zero training_texts."""
    system = (
        "Reply with JSON only: "
        '{"training_texts":["Problem: hard question. Solution: step-by-step derivation. Final answer: value"]}. '
        f"Generate {count} diverse, non-trivial frontier problems across mathematics, coding, "
        "scientific research, neural architecture, debugging, and logical reasoning, each under 320 chars."
    )
    user = f"Context: {context_summary[:1500]}"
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


def _resolve_ledger(
    quota_ledger: Optional[Any],
    quota_state_dir: Optional[Path | str],
) -> Optional[Any]:
    if quota_ledger is not None:
        return quota_ledger
    env_dir = quota_state_dir or os.environ.get("VINCENT_QUOTA_STATE_DIR", ".quota-state")
    if not env_dir:
        return None
    from vincent.external_coding.quota import DailyTokenLedger

    return DailyTokenLedger(Path(env_dir))


def _call_with_quota(
    url: str,
    payload: Dict[str, Any],
    api_key: str,
    timeout: float,
    transport_fn: Callable[[str, Dict[str, Any], str, float], Dict[str, Any]],
    ledger: Optional[Any],
    autonomous_coding_reserve: int,
    run_id: str,
) -> tuple[Optional[Dict[str, Any]], Optional[Exception], Optional[str]]:
    from vincent.datafactory.shared_runtime import enabled, SharedQuota, AdmissionError
    if enabled():
        try:
            res = SharedQuota().invoke("teacher", payload, lambda: transport_fn(url, payload, api_key, timeout))
            return res, None, None
        except AdmissionError as exc:
            return None, exc, "skipped_shared_quota"
        except Exception as exc:
            return None, exc, "skipped_shared_transport_uncertain"
    reservation = None
    if ledger is not None:
        try:
            snap = ledger.snapshot()
            safe_rem = int(snap.get("safe_remaining_tokens", 0))
            rolling_cap = int(snap.get("rolling_5h_cap", 2_000_000))
            rolling_used = int(snap.get("rolling_5h_used_tokens", 0))
            rolling_rem = max(0, rolling_cap - rolling_used)
            est_tokens = min(int(payload.get("max_tokens", 4096)) + 2048, 32768)
            available = min(safe_rem, rolling_rem) - max(0, int(autonomous_coding_reserve))
            if available < est_tokens:
                return None, None, "skipped_quota_reserve"
            reservation = ledger.reserve(est_tokens, run_id=str(run_id), task_id="deepseek-teacher")
        except Exception as exc:
            return None, exc, "skipped_quota_error"

    try:
        res = transport_fn(url, payload, api_key, timeout)
    except Exception as exc:
        if ledger is not None and reservation is not None:
            code = getattr(exc, "code", None)
            ledger.reconcile(
                reservation,
                prompt_tokens=0,
                completion_tokens=0,
                failed_before_send=(code in (400, 401, 403, 429)),
                uncertain_consumption=(code not in (400, 401, 403, 429)),
                billing_blocked=(code == 402),
            )
        return None, exc, None

    if ledger is not None and reservation is not None:
        usage = res.get("usage") or {}
        ledger.reconcile(
            reservation,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )
    return res, None, None


def generate_teacher_batch(
    context_summary: str,
    recent_outcomes: List[Dict[str, Any]],
    *,
    api_key: Optional[str] = None,
    max_tokens: int = MAX_TOKENS,
    timeout_seconds: float = 420.0,
    transport: Optional[Callable[[str, Dict[str, Any], str, float], Dict[str, Any]]] = None,
    quota_ledger: Optional[Any] = None,
    quota_state_dir: Optional[Path | str] = None,
    autonomous_coding_reserve: int = DEFAULT_AUTONOMOUS_CODING_RESERVE,
    run_id: str = "deepseek-teacher",
) -> Dict[str, Any]:
    """One bounded DeepSeek call with partial-JSON salvage and zero-text fallback."""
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
        "salvaged_from_truncated_json": False,
        "text_fallback_used": False,
    }
    if not key:
        return {**base, "status": "skipped_no_api_key"}

    from vincent.datafactory.shared_runtime import enabled, Novelty
    novelty = None
    if enabled():
        try:
            novelty = Novelty(os.environ["VINCENT_FRONTIER_DIR"])
        except Exception:
            return {**base, "status": "skipped_dedupe_unavailable"}
    ledger = _resolve_ledger(quota_ledger, quota_state_dir)
    transport_fn = transport or _default_transport
    url = f"{INFERAFT_BASE_URL}/chat/completions"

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
    quota_skip_status: Optional[str] = None
    for attempt in range(3):
        attempts += 1
        attempt_payload = dict(payload)
        if attempt == 2:
            attempt_payload["max_tokens"] = min(int(payload["max_tokens"]), 16384)
        result, exc, skip_status = _call_with_quota(
            url,
            attempt_payload,
            key,
            float(timeout_seconds),
            transport_fn,
            ledger,
            autonomous_coding_reserve,
            run_id,
        )
        if skip_status:
            quota_skip_status = skip_status
            last_exc = exc
            break
        if result is not None:
            break
        last_exc = exc
        if attempt < 2:
            time.sleep(min((20.0 if getattr(exc, "code", None) == 429 else 2.0) * (2**attempt), 60.0))

    if quota_skip_status:
        return {
            **base,
            "status": quota_skip_status,
            "attempts": attempts,
            "error": f"{type(last_exc).__name__}: {str(last_exc)[:200]}" if last_exc else None,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }

    try:
        if result is None:
            raise last_exc or RuntimeError("teacher transport failed")
        content = result["choices"][0]["message"]["content"]
        parsed, salvaged = _parse_or_salvage_json(content)
        validated = validate_teacher_payload(parsed)
        usage = result.get("usage") or {}
        total_tok = int(usage.get("total_tokens") or 0)
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        comp_tok = int(usage.get("completion_tokens") or 0)

        text_fallback_used = False
        if not validated["training_texts"]:
            fb_payload = {
                "model": DEEPSEEK_MODEL,
                "messages": build_text_only_prompt(context_summary, count=64),
                "temperature": 0.35,
                "max_tokens": min(8192, max(1024, int(max_tokens) // 2)),
                "response_format": {"type": "json_object"},
            }
            fb_res, _fb_exc, _fb_skip = _call_with_quota(
                url,
                fb_payload,
                key,
                min(120.0, float(timeout_seconds)),
                transport_fn,
                ledger,
                autonomous_coding_reserve,
                f"{run_id}-text-fallback",
            )
            if fb_res is not None:
                text_fallback_used = True
                fb_content = fb_res["choices"][0]["message"]["content"]
                fb_parsed, fb_salvaged = _parse_or_salvage_json(fb_content)
                fb_val = validate_teacher_payload(fb_parsed)
                validated["training_texts"] = fb_val["training_texts"]
                salvaged = salvaged or fb_salvaged
                fb_usage = fb_res.get("usage") or {}
                total_tok += int(fb_usage.get("total_tokens") or 0)
                prompt_tok += int(fb_usage.get("prompt_tokens") or 0)
                comp_tok += int(fb_usage.get("completion_tokens") or 0)

        dedupe_rejected = 0
        if novelty is not None:
            before = len(validated["training_texts"])
            validated["training_texts"] = novelty.filter_teacher(validated["training_texts"])
            dedupe_rejected = before - len(validated["training_texts"])
        return {
            **base,
            **validated,
            "dedupe_rejected": dedupe_rejected,
            "status": "ok",
            "tokens_used": total_tok,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "attempts": attempts,
            "total_requests": attempts + (1 if text_fallback_used else 0),
            "salvaged_from_truncated_json": salvaged,
            "text_fallback_used": text_fallback_used,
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
