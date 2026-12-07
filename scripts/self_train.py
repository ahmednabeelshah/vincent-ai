#!/usr/bin/env python3
"""Vincent self-training loop: generate hard problems, solve them with the multi-agent
pipeline, keep only strictly verified solutions, and learn from them.

    python scripts/self_train.py --topic "async orderbook engines" --count 5

Passing (prompt, answer) pairs are saved to
  * the experience memory (Upstash Redis when UPSTASH_REDIS_REST_URL/TOKEN are set,
    otherwise in-memory + data/verified_experiences.jsonl), and
  * data/self_train_dataset.jsonl in ShareGPT format (override with --dataset).

Environment: DATABRICKS_HOST/DATABRICKS_TOKEN and/or GEMINI_API_KEY / OPENROUTER_API_KEY.
Exit code: 0 on a completed run (even if everything was rejected), 2 if generation was impossible.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import memory_store  # noqa: E402
import orchestrator  # noqa: E402

orchestrator.load_env(ROOT / ".env")  # load_dotenv(override=False) semantics: real env vars always win

DEFAULT_TOPIC = ("Python quant trading architectures built on NumPy, Numba JIT, parallel workers, and "
                 "CPU/GPU throttled execution: crypto trading bots, async WebSocket orderbook engines, "
                 "vectorized backtesting engines, Web3 wallet security, and FastAPI microservices")
TIME_BUDGET_S = 150.0  # offline job: no Vercel 60s limit, so slow stages get room to finish
SOLVE_MAX_TOKENS = 3072   # Coder-stage output cap (shorter generations finish faster)
DEFAULT_WORKERS = 2
DEFAULT_DELAY = 12.0  # seconds between problems: lets Databricks Free Edition's tokens-per-minute quota reset
DEFAULT_DATASET = ROOT / "data" / "self_train_dataset.jsonl"
GENERATOR_CHAIN = ["gpt_120b", "gemini_pro", "or_r1"]  # gpt_120b first: Gemini free tier is ~20 requests/day
BATCH = 8  # prompts requested per generator call


# ------------------------------------------------------------------ 1. curriculum
def _parse_prompts(text: str) -> List[str]:
    text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text.strip(), flags=re.I)
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        try:
            arr = json.loads(text[start:end + 1])
            return [a.strip() for a in arr if isinstance(a, str) and a.strip()]
        except ValueError:
            pass
    # fallback: numbered / bulleted lines
    lines = [re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", ln).strip() for ln in text.splitlines()]
    return [ln for ln in lines if len(ln) > 40]


def generate_prompts(topic: str, count: int, log=print) -> List[str]:
    return list(iter_prompts(topic, count, log))


def iter_prompts(topic: str, count: int, log=print) -> Iterator[str]:
    """Ask gpt_120b (fallbacks gemini_pro, or_r1) for diverse, high-difficulty engineering prompts.
    Yields each prompt as soon as its batch is parsed, so solving can start while later batches generate."""
    if not any(orchestrator.is_available(k) for k in GENERATOR_CHAIN):
        return
    out: List[str] = []
    seen: set = set()
    rounds = 0
    while len(out) < count and rounds < max(3, count // BATCH + 3):
        rounds += 1
        want = min(BATCH, count - len(out))
        avoid = ("\nAlready generated (do NOT repeat or paraphrase):\n- " + "\n- ".join(p[:100] for p in out[-12:])) if out else ""
        ask = (
            f"Generate a curriculum of {want} diverse, realistic, HIGH-DIFFICULTY software engineering tasks "
            f"on this topic: {topic}.\n"
            "Each task is a self-contained prompt a senior engineer would give an AI to implement in full: "
            "specify the language/framework, concrete requirements, performance or security constraints and "
            "edge cases. Vary the sub-domain, scale and failure modes. Each prompt 2-5 sentences.\n"
            "For every computational task (trading, backtesting, orderbook, signal or risk maths) the prompt must "
            "explicitly require NumPy arrays, Numba JIT (@njit(parallel=True, fastmath=True) with prange), "
            "parallel workers with a CPU core cap, and CPU/GPU throttling with an automatic CPU fallback.\n"
            f"Return ONLY a JSON array of {want} strings, no commentary.{avoid}"
        )
        msgs = [{"role": "system", "content": orchestrator.SYSTEM_PROMPT}, {"role": "user", "content": ask}]
        got = None
        for key in GENERATOR_CHAIN:
            if not orchestrator.is_available(key):  # not configured, or provider tripped its daily-quota cooldown
                continue
            try:
                got = orchestrator.call_model(key, msgs, max_tokens=4096, temperature=0.9, timeout=60.0)
                break
            except orchestrator.ModelError as e:
                log(f"  generator {key} failed: {e}")
        if got is None:
            break
        for p in _parse_prompts(got):
            k = re.sub(r"\W+", " ", p.lower())[:80]
            if k not in seen and len(out) < count:
                seen.add(k)
                out.append(p)
                yield p


# ------------------------------------------------------------------ 2. strict quality filter
def evaluate(result: Dict[str, Any]) -> Optional[str]:
    """Return None if the solution is accepted, else the rejection reason."""
    if not result.get("frontier") or not result.get("pipeline"):
        return "no_pipeline"
    if result.get("degraded"):
        return "degraded"
    ver = result.get("verification") or {}
    source = {"source": "execution:" + str(ver.get("suite"))}
    if (result.get("verified") is not True or ver.get("status") != "passed"
            or not memory_store.has_execution_proof(source)):
        return "not_verified"
    if ver.get("stubs") or orchestrator.find_stubs(result.get("reply", "")):
        return "stubs"
    return None


def append_dataset(path: Path, rec: Dict[str, Any]) -> bool:
    """Append a ShareGPT row (skips ids already present). Returns True if written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = memory_store.to_sharegpt(rec, orchestrator.SYSTEM_PROMPT)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                if json.loads(line).get("metadata", {}).get("id") == rec["id"]:
                    return False
            except ValueError:
                continue
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return True


def learn(prompt: str, result: Dict[str, Any], dataset: Path) -> str:
    """Persist an accepted pair to memory (Upstash if configured) and the ShareGPT dataset.
    The record source binds the result to its independent test contract."""
    if reason := evaluate(result):
        raise ValueError(f"Cannot learn from result: {reason}")
    contract = orchestrator.load_contract(prompt)
    suite = result["verification"]["suite"]
    if contract is None or suite != contract[2]:
        raise ValueError("Execution proof does not match the configured contract")
    answer = result["reply"]
    status = "passed"
    source = f"execution:{suite}"
    models = result.get("models_used", [])
    orchestrator.save_experience(prompt, answer, "self_train", models, source, budget=0)
    append_dataset(dataset, memory_store.make_record(prompt, answer, "self_train", models, None, source))
    return status


# ------------------------------------------------------------------ 3. run + summary
def _solve(engine, prompt: str, fast_audit: bool):
    """Worker-thread body: returns ('ok', result) or ('error', exception). Never raises."""
    try:
        return "ok", engine.chat(prompt, frontier_mode=True, autosave=False, max_tokens=SOLVE_MAX_TOKENS,
                                 time_budget_s=TIME_BUDGET_S, fast_audit=fast_audit)  # only this script decides what is learned
    except (orchestrator.ModelError, ValueError) as e:
        return "error", e


def run(topic: str, count: int, dataset: Path = DEFAULT_DATASET, engine=None, log=print,
        delay: float = 0.0, sleep=time.sleep, workers: int = DEFAULT_WORKERS, fast_audit: bool = False,
        prompts: Optional[List[str]] = None) -> Dict[str, Any]:
    """Generate prompts and solve them concurrently: a ThreadPoolExecutor(max_workers=workers) solves
    problems while the main thread keeps generating batches and later learns the results (in prompt order)."""
    engine = engine or orchestrator.VincentEngine()
    t0 = time.time()
    summary: Dict[str, Any] = {"generated": 0, "passed_and_learned": 0, "passed": 0, "fixed": 0, "rejected": 0,
                               "rejections": Counter(), "models_used": Counter(), "seconds": 0.0,
                               "memory_backend": memory_store.get_store().name, "workers": max(1, workers),
                               "fast_audit": fast_audit}
    queue: List[Any] = []   # (index, prompt, future) in submission order

    def settle(item) -> None:
        i, prompt, fut = item
        kind, payload = fut.result()
        if kind == "error":
            summary["rejected"] += 1
            summary["rejections"]["error"] += 1
            log(f"[{i}] rejected: error ({payload})")
            return
        summary["models_used"].update(payload.get("models_used", []))
        reason = evaluate(payload)
        if reason:
            summary["rejected"] += 1
            summary["rejections"][reason] += 1
            why = payload.get("pipeline_failure") or "; ".join(payload.get("degraded_reasons") or [])
            log(f"[{i}] rejected: {reason}" + (f" ({why[:300]})" if why else ""))
        else:
            status = learn(prompt, payload, dataset)
            summary["passed_and_learned"] += 1
            summary[status] += 1
            log(f"[{i}] accepted and learned ({status})")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        source_prompts = prompts[:count] if prompts is not None else iter_prompts(topic, count, log)
        for i, prompt in enumerate(source_prompts, 1):
            if i > 1 and delay > 0:
                log(f"    waiting {delay:g}s (rate-limit cooldown)")
                sleep(delay)
            summary["generated"] += 1
            log(f"[{i}] solving: {prompt[:90]}...")
            queue.append((i, prompt, pool.submit(_solve, engine, prompt, fast_audit)))
            while queue and queue[0][2].done():   # learn finished results as we go, always in prompt order
                settle(queue.pop(0))
        for item in queue:
            settle(item)
    summary["seconds"] = round(time.time() - t0, 1)
    return summary


def print_summary(s: Dict[str, Any], dataset: Path, out=print) -> None:
    rej = ", ".join(f"{k}={v}" for k, v in sorted(s["rejections"].items())) or "-"
    models = ", ".join(f"{k}x{v}" for k, v in s["models_used"].most_common()) or "-"
    rows = [("generated", s["generated"]), ("passed_and_learned", f"{s['passed_and_learned']} (passed={s.get('passed', 0)}, fixed={s.get('fixed', 0)})"),
            ("rejected", f"{s['rejected']} ({rej})"), ("models_used", models),
            ("workers / audit", f"{s.get('workers', 1)} / {'fast (llama_70b/llama4, 1024 tok)' if s.get('fast_audit') else 'full'}"),
            ("memory_backend", s["memory_backend"]), ("dataset", dataset), ("elapsed", f"{s['seconds']}s")]
    w = max(len(k) for k, _ in rows)
    out("\n" + "=" * (w + 40))
    out("Vincent self-training summary")
    out("=" * (w + 40))
    for k, v in rows:
        out(f"{k.ljust(w)} | {v}")
    out("=" * (w + 40))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Vincent self-training: generate, solve, audit, learn.")
    ap.add_argument("--topic", default=DEFAULT_TOPIC)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--fast-audit", action="store_true",
                    help="concise Auditor: llama_70b/llama4, 1024 tokens, VERDICT: PASS or VERDICT: FIXED + patch blocks")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="parallel solver threads (default 2)")
    ap.add_argument("--delay", type=float, default=DEFAULT_DELAY,
                    help="seconds to wait between problems (default 12; avoids HTTP 429 on Databricks Free Edition)")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="ShareGPT JSONL output path")
    ap.add_argument("--contract-prompts", type=Path, required=True, help="JSON list of exact registered requests")
    ap.add_argument("--allow-provider-calls", action="store_true")
    args = ap.parse_args(argv)
    if args.count < 1:
        ap.error("--count must be >= 1")
    if not args.allow_provider_calls:
        ap.error("--allow-provider-calls is required to run model inference")
    try:
        prompts = json.loads(args.contract_prompts.read_text(encoding="utf-8"))
        if (not isinstance(prompts, list) or not prompts or
                any(not isinstance(prompt, str) or orchestrator.load_contract(prompt) is None for prompt in prompts)):
            raise ValueError("each request must have a registered execution contract")
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    problem = orchestrator.databricks_config_problem()
    if problem:
        print(f"Configuration error: {problem}", file=sys.stderr)
        return 2
    if not orchestrator.available_models():
        print("No model backend configured (DATABRICKS_HOST/TOKEN, GEMINI_API_KEY or OPENROUTER_API_KEY).", file=sys.stderr)
        return 2
    summary = run(args.topic, args.count, args.dataset, delay=max(args.delay, 0.0),
                  workers=max(args.workers, 1), fast_audit=args.fast_audit, prompts=prompts)
    print_summary(summary, args.dataset)
    if summary["generated"] == 0:
        print("Curriculum generation failed (need gpt_120b, gemini_pro or or_r1).", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
