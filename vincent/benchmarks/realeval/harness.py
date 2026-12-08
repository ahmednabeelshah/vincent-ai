"""Budgeted, resumable evaluation of real models behind OpenAI-compatible endpoints.

Safety contract
  * Without ``allow_calls`` nothing is sent: the caller gets the plan and its worst-case cost estimate only.
  * Every call is authorised against the hard budget (requests, tokens, USD) BEFORE it is sent, using a worst case:
    a conservative prompt-token estimate (UTF-8 bytes / 3, plus per-message overhead) + the request's ``max_tokens``.
    After the call the budget is charged the provider's reported usage (worst case if usage is missing or the call
    failed). Caps are cumulative over the whole run, including earlier interrupted attempts (restored from the journal).
  * API keys are read from the environment variable the models file names; they are never stored or logged.

Reproducibility: the plan (model specs minus secrets, suites, item hashes, seeds, sampling) has a SHA-256 ``plan_hash``;
the journal (``<out>/journal.jsonl``) is bound to it, so a resumed run cannot silently mix plans. Every result row and
the resultsdb records carry suite hashes, prompt hashes, model ids, temperatures and per-request seeds.
"""
from __future__ import annotations

import json
import math
import os
import platform
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import suites as S

HARNESS_VERSION = 1
MODEL_KEYS = {"id", "base_url", "model", "api_key_env", "temperature", "max_tokens", "price_per_mtok", "timeout", "label",
              "context_tokens"}


class BudgetExceeded(RuntimeError):
    pass


class ConfigError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------ models file
@dataclass(frozen=True)
class ModelSpec:
    id: str
    base_url: str
    model: str
    price_in: float                 # USD per 1M prompt tokens
    price_out: float                # USD per 1M completion tokens
    api_key_env: str = ""
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: float = 120.0
    label: str = ""                 # e.g. "harness-test": recorded as such, never as a model result
    context_tokens: int = 0         # 0 = unknown; items whose worst case exceeds it are recorded as skipped

    def public(self) -> Dict[str, Any]:
        u = urllib.parse.urlsplit(self.base_url)
        return {**asdict(self), "base_url": urllib.parse.urlunsplit((u.scheme, u.hostname + (f":{u.port}" if u.port else ""),
                                                                      u.path, "", ""))}

    def usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return prompt_tokens * self.price_in / 1e6 + completion_tokens * self.price_out / 1e6


def load_models(path: Path) -> List[ModelSpec]:
    import yaml
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rows = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ConfigError("models file needs a non-empty 'models:' list")
    out, seen = [], set()
    for r in rows:
        if not isinstance(r, dict):
            raise ConfigError("each model must be a mapping")
        if "api_key" in r:
            raise ConfigError(f"{r.get('id')}: put the key in an environment variable and name it in api_key_env")
        unknown = set(r) - MODEL_KEYS
        if unknown or not {"id", "base_url", "model", "price_per_mtok"} <= set(r):
            raise ConfigError(f"{r.get('id')}: needs id, base_url, model, price_per_mtok (unknown keys: {sorted(unknown)})")
        u = urllib.parse.urlsplit(str(r["base_url"]))
        if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or u.query:
            raise ConfigError(f"{r['id']}: base_url must be http(s)://host[:port]/path without credentials or query")
        price = r["price_per_mtok"]
        if not isinstance(price, dict) or set(price) != {"input", "output"} or min(price.values()) < 0:
            raise ConfigError(f"{r['id']}: price_per_mtok must be {{input: USD, output: USD}} (0 for local endpoints)")
        if r["id"] in seen:
            raise ConfigError(f"duplicate model id {r['id']}")
        seen.add(r["id"])
        out.append(ModelSpec(id=str(r["id"]), base_url=str(r["base_url"]).rstrip("/"), model=str(r["model"]),
                             price_in=float(price["input"]), price_out=float(price["output"]),
                             api_key_env=str(r.get("api_key_env", "")), temperature=float(r.get("temperature", 0.0)),
                             max_tokens=int(r.get("max_tokens", 1024)), timeout=float(r.get("timeout", 120.0)),
                             label=str(r.get("label", "")), context_tokens=int(r.get("context_tokens", 0))))
    return out


# ------------------------------------------------------------------------------------------------ token estimates
def estimate_tokens(messages: Sequence[Dict[str, str]]) -> int:
    """Conservative (over-)estimate: ~3 UTF-8 bytes/token is below what BPE tokenizers achieve on English/code."""
    return 3 + sum(4 + math.ceil(len(m["content"].encode()) / 3) for m in messages)


OBS_TOKENS = 120                    # worst-case environment observation / feedback size per turn (estimate only)


def item_worst_case(item: S.Item, spec: ModelSpec) -> Dict[str, int]:
    first = estimate_tokens(_initial_messages(item))
    if item.kind == "single":
        calls, prompts = 1, [first]
    elif item.kind == "selfcorrect":
        calls, prompts = 2, [first, first + spec.max_tokens + OBS_TOKENS]
    else:
        calls = int(item.meta["max_steps"])
        prompts = [first + t * (spec.max_tokens + OBS_TOKENS) for t in range(calls)]
    tokens = sum(prompts) + calls * spec.max_tokens
    return {"requests": calls, "prompt_tokens": sum(prompts), "completion_tokens": calls * spec.max_tokens,
            "tokens": tokens, "max_prompt": max(prompts)}


def _initial_messages(item: S.Item) -> List[Dict[str, str]]:
    return ([{"role": "system", "content": item.system}] if item.system else []) + [{"role": "user", "content": item.prompt}]


# ------------------------------------------------------------------------------------------------ plan
@dataclass
class Plan:
    models: List[ModelSpec]
    items: Dict[str, List[S.Item]]          # suite -> selected items (deterministic)
    samples: int
    seed: int
    suite_hashes: Dict[str, str]
    prompts_hash: str
    plan_hash: str

    def units(self):
        for spec in self.models:
            for suite, items in self.items.items():
                for item in items:
                    for k in range(self.samples):
                        yield spec, item, k

    def request_seed(self, spec: ModelSpec, item: S.Item, k: int) -> int:
        return int(S.sha256_json([self.seed, spec.id, item.suite, item.id, k])[:8], 16)

    def estimate(self) -> Dict[str, Any]:
        per: Dict[str, Any] = {}
        tot = {"requests": 0, "tokens": 0, "usd": 0.0}
        for spec, item, _ in self.units():
            w = item_worst_case(item, spec)
            row = per.setdefault(spec.id, {}).setdefault(item.suite, {"units": 0, "requests": 0, "tokens": 0, "usd": 0.0})
            usd = spec.usd(w["prompt_tokens"], w["completion_tokens"])
            row["units"] += 1
            for d in (row, tot):
                d["requests"] += w["requests"]
                d["tokens"] += w["tokens"]
                d["usd"] += usd
        for m in per.values():
            for r in m.values():
                r["usd"] = round(r["usd"], 4)
        tot["usd"] = round(tot["usd"], 4)
        return {"worst_case_total": tot, "by_model_suite": per,
                "note": "worst case: every call uses max_tokens, agent tasks run to max_steps, every self-correction retries"}

    def describe(self) -> Dict[str, Any]:
        return {"plan_hash": self.plan_hash, "harness_version": HARNESS_VERSION, "seed": self.seed, "samples": self.samples,
                "models": [m.public() for m in self.models],
                "suites": {s: {"n": len(v), "sha256": self.suite_hashes[s], "ids": [i.id for i in v]} for s, v in self.items.items()},
                "prompts_sha256": self.prompts_hash, "cost_estimate": self.estimate()}


def build_plan(models: List[ModelSpec], suites: Sequence[str], *, n_per_suite: int = 8, samples: int = 1, seed: int = 0,
               custom: Optional[Path] = None) -> Plan:
    if samples < 1:
        raise ConfigError("samples must be >= 1")
    items: Dict[str, List[S.Item]] = {}
    for suite in suites:
        pool = S.build(suite, seed, custom)
        if n_per_suite and n_per_suite < len(pool):            # deterministic sample, then stable order by id
            pool = sorted(random.Random(f"realeval-sample-{seed}-{suite}").sample(pool, n_per_suite), key=lambda i: i.id)
        items[suite] = pool
    suite_hashes = {s: S.sha256_json([S.SUITE_VERSION, [i.canonical() for i in v]]) for s, v in items.items()}
    prompts_hash = S.sha256_json([_initial_messages(i) for v in items.values() for i in v])
    plan_hash = S.sha256_json({"v": HARNESS_VERSION, "models": [m.public() for m in models], "suites": suite_hashes,
                               "samples": samples, "seed": seed})
    return Plan(models, items, samples, seed, suite_hashes, prompts_hash, plan_hash)


# ------------------------------------------------------------------------------------------------ budget + journal
@dataclass
class Budget:
    max_requests: int
    max_tokens: int
    max_usd: float
    requests: int = 0
    tokens: int = 0
    usd: float = 0.0

    def authorize(self, spec: ModelSpec, prompt_est: int) -> Dict[str, Any]:
        worst_tokens = prompt_est + spec.max_tokens
        worst_usd = spec.usd(prompt_est, spec.max_tokens)
        if self.requests + 1 > self.max_requests:
            raise BudgetExceeded(f"request cap {self.max_requests} reached")
        if self.tokens + worst_tokens > self.max_tokens:
            raise BudgetExceeded(f"token cap {self.max_tokens}: spent {self.tokens}, next call may use {worst_tokens}")
        if self.usd + worst_usd > self.max_usd + 1e-12:
            raise BudgetExceeded(f"USD cap {self.max_usd}: spent {self.usd:.6f}, next call may cost {worst_usd:.6f}")
        return {"prompt_est": prompt_est, "worst_tokens": worst_tokens, "worst_usd": worst_usd}

    def charge(self, tokens: int, usd: float) -> None:
        self.requests += 1
        self.tokens += tokens
        self.usd += usd

    def as_dict(self) -> Dict[str, Any]:
        return {"requests": self.requests, "tokens": self.tokens, "usd": round(self.usd, 6),
                "caps": {"requests": self.max_requests, "tokens": self.max_tokens, "usd": self.max_usd}}


class Journal:
    """Append-only JSONL bound to one plan hash; fsync per line so an interruption loses at most the call in flight."""

    def __init__(self, path: Path, plan_hash: str):
        self.path = Path(path)
        self.done: Dict[str, Dict[str, Any]] = {}
        self.charges: List[Dict[str, Any]] = []
        if self.path.exists():
            lines = [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]
            if not lines or lines[0].get("type") != "header" or lines[0].get("plan_hash") != plan_hash:
                raise ConfigError(f"{self.path} belongs to a different plan; use a new --out directory")
            for r in lines[1:]:
                if r["type"] == "charge":
                    self.charges.append(r)
                elif r["type"] == "result":
                    self.done[r["key"]] = r
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._append({"type": "header", "plan_hash": plan_hash, "harness_version": HARNESS_VERSION, "created": time.time()})

    def _append(self, row: Dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def charge(self, row: Dict[str, Any]) -> None:
        self.charges.append(row)
        self._append({"type": "charge", **row})

    def result(self, row: Dict[str, Any]) -> None:
        self.done[row["key"]] = row
        self._append({"type": "result", **row})


# ------------------------------------------------------------------------------------------------ transport
def http_chat(spec: ModelSpec, messages: List[Dict[str, str]], seed: int) -> Dict[str, Any]:
    """One non-streaming OpenAI-compatible chat completion. Returns text + usage (None if not reported)."""
    headers = {"Content-Type": "application/json"}
    if spec.api_key_env:
        headers["Authorization"] = "Bearer " + os.environ[spec.api_key_env]
    body = {"model": spec.model, "messages": messages, "max_tokens": spec.max_tokens, "temperature": spec.temperature,
            "seed": seed, "stream": False}
    req = urllib.request.Request(spec.base_url + "/chat/completions", json.dumps(body).encode(), headers, method="POST")
    with urllib.request.urlopen(req, timeout=spec.timeout) as r:
        data = json.loads(r.read().decode())
    usage = data.get("usage") or {}
    return {"text": data["choices"][0]["message"].get("content") or "",
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}


Transport = Callable[[ModelSpec, List[Dict[str, str]], int], Dict[str, Any]]


class Caller:
    """Budget check BEFORE each call, journaled charge AFTER (worst case when usage is unknown or the call failed)."""

    def __init__(self, budget: Budget, journal: Journal, transport: Transport):
        self.budget, self.journal, self.transport = budget, journal, transport

    def __call__(self, spec: ModelSpec, messages: List[Dict[str, str]], seed: int, key: str) -> Dict[str, Any]:
        auth = self.budget.authorize(spec, estimate_tokens(messages))          # raises BudgetExceeded: nothing sent
        started = time.monotonic()
        err = None
        try:
            out = self.transport(spec, messages, seed)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError, IndexError) as e:
            out, err = {"text": "", "prompt_tokens": None, "completion_tokens": None}, type(e).__name__
        latency = time.monotonic() - started
        reported = out["prompt_tokens"] is not None and out["completion_tokens"] is not None
        pt = int(out["prompt_tokens"]) if reported else auth["prompt_est"]
        ct = int(out["completion_tokens"]) if reported else spec.max_tokens
        usd = spec.usd(pt, ct)
        self.budget.charge(pt + ct, usd)
        self.journal.charge({"key": key, "model": spec.id, "tokens": pt + ct, "usd": usd})
        return {"text": out["text"], "prompt_tokens": pt, "completion_tokens": ct, "usage_reported": reported,
                "latency": round(latency, 4), "error": err}


# ------------------------------------------------------------------------------------------------ running one unit
def _row(plan: Plan, spec: ModelSpec, item: S.Item, k: int) -> Dict[str, Any]:
    return {"key": unit_key(spec, item, k), "model": spec.id, "suite": item.suite, "item": item.id, "sample": k,
            "seed": plan.request_seed(spec, item, k), "temperature": spec.temperature, "max_tokens": spec.max_tokens,
            "prompt_sha256": S.sha256_json(_initial_messages(item)), "calls": []}


def unit_key(spec: ModelSpec, item: S.Item, k: int) -> str:
    return f"{spec.id}|{item.suite}|{item.id}|{k}"


def _call(caller: Caller, row: Dict[str, Any], spec, messages, seed) -> str:
    c = caller(spec, messages, seed, row["key"])
    row["calls"].append({k: c[k] for k in ("latency", "prompt_tokens", "completion_tokens", "usage_reported", "error")})
    if c["error"]:
        row["errors"] = row.get("errors", 0) + 1
    return c["text"]


def run_unit(plan: Plan, caller: Caller, spec: ModelSpec, item: S.Item, k: int, *, code_seconds: float = 20.0) -> Dict[str, Any]:
    row = _row(plan, spec, item, k)
    seed = row["seed"]
    msgs = _initial_messages(item)
    if spec.context_tokens and item_worst_case(item, spec)["max_prompt"] + spec.max_tokens > spec.context_tokens:
        row.update(ok=False, status="skipped", detail="exceeds declared context window")
        return row
    if item.kind == "agent":
        env = S.PlanningEnv(item.meta["env"])
        for _ in range(int(item.meta["max_steps"])):
            reply = _call(caller, row, spec, msgs, seed)
            action = S.parse_action(reply)
            obs = "Invalid reply: answer with exactly one line 'ACTION: <command>'." if action is None else env.step(action)
            if action is None:
                env.steps += 1
            msgs = msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": obs}]
            if env.opened:
                break
        row.update(ok=env.opened, status="passed" if env.opened else "failed", steps=env.steps,
                   optimal_steps=item.meta["optimal_steps"], detail="chest opened" if env.opened else "goal not reached")
        return row
    reply = _call(caller, row, spec, msgs, seed)
    v = S.score(item, reply, seconds=code_seconds)
    if item.kind == "selfcorrect":
        row["first_ok"] = v.ok
        if not v.ok and v.status != "skipped":
            msgs = msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": S.FEEDBACK}]
            reply = _call(caller, row, spec, msgs, seed + 1)
            v = S.score(item, reply, seconds=code_seconds)
    row.update(ok=v.ok, status=v.status, detail=v.detail)
    return row


# ------------------------------------------------------------------------------------------------ run + summarise
def run(plan: Plan, out_dir: Path, budget: Budget, *, transport: Transport = http_chat, code_seconds: float = 20.0,
        on_unit: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    journal = Journal(Path(out_dir) / "journal.jsonl", plan.plan_hash)
    for c in journal.charges:                                   # caps are cumulative across resumed attempts
        budget.requests += 1
        budget.tokens += int(c["tokens"])
        budget.usd += float(c["usd"])
    for spec in plan.models:
        if spec.api_key_env and spec.api_key_env not in os.environ:
            raise ConfigError(f"{spec.id}: environment variable {spec.api_key_env} is not set")
    caller = Caller(budget, journal, transport)
    stopped = None
    resumed = len(journal.done)
    for spec, item, k in plan.units():
        if unit_key(spec, item, k) in journal.done:
            continue
        try:
            row = run_unit(plan, caller, spec, item, k, code_seconds=code_seconds)
        except BudgetExceeded as e:
            stopped = str(e)
            break
        journal.result(row)
        if on_unit:
            on_unit(row)
    rows = list(journal.done.values())
    total = sum(1 for _ in plan.units())
    return {"plan": plan.describe(), "complete": len(rows) == total and stopped is None, "units_done": len(rows),
            "units_total": total, "resumed_units": resumed, "stopped": stopped, "budget": budget.as_dict(),
            "summary": summarize(plan, rows)}


def _pct(xs: List[float], q: float) -> Optional[float]:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))], 4)       # nearest-rank


def summarize(plan: Plan, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from ...improve.stats import wilson
    out: Dict[str, Any] = {}
    for spec in plan.models:
        for suite, items in plan.items.items():
            sel = [r for r in rows if r["model"] == spec.id and r["suite"] == suite]
            n, k = len(sel), sum(bool(r.get("ok")) for r in sel)
            calls = [c for r in sel for c in r["calls"]]
            pt, ct = sum(c["prompt_tokens"] for c in calls), sum(c["completion_tokens"] for c in calls)
            lat = [c["latency"] for c in calls if not c["error"]]
            block = {"n": n, "planned": len(items) * plan.samples, "correct": k, "accuracy": round(k / n, 4) if n else None,
                     "wilson95": [round(v, 4) for v in wilson(k, n)], "skipped": sum(r.get("status") == "skipped" for r in sel),
                     "errors": sum(r.get("errors", 0) for r in sel), "requests": len(calls),
                     "latency_p50_s": _pct(lat, 0.5), "latency_p95_s": _pct(lat, 0.95),
                     "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
                     "accuracy_per_1k_tokens": round(k / ((pt + ct) / 1000), 6) if pt + ct else None,
                     "usd": round(spec.usd(pt, ct), 6),
                     "usage_reported_fraction": round(sum(c["usage_reported"] for c in calls) / len(calls), 4) if calls else None}
            if suite == "selfcorrect":
                first = sum(bool(r.get("first_ok")) for r in sel)
                block.update(first_attempt_correct=first, first_attempt_wilson95=[round(v, 4) for v in wilson(first, n)],
                             fixed_after_feedback=k - first)
            if suite == "planning" and sel:
                won = [r for r in sel if r.get("ok")]
                block["mean_steps_over_optimal"] = (round(sum(r["steps"] / r["optimal_steps"] for r in won) / len(won), 4)
                                                    if won else None)
            out.setdefault(spec.id, {})[suite] = block
    return out


def record(report: Dict[str, Any], plan: Plan, db_path: Path) -> List[int]:
    """One resultsdb experiment per (model, suite) with full reproducibility metadata."""
    from ...improve.resultsdb import ResultsDB
    ids = []
    with ResultsDB(db_path) as db:
        for spec in plan.models:
            for suite in plan.items:
                block = report["summary"][spec.id][suite]
                harness = spec.label == "harness-test"
                status = "harness_test" if harness else ("ok" if block["n"] == block["planned"] else "incomplete")
                config = {"plan_hash": plan.plan_hash, "harness_version": HARNESS_VERSION, "model": spec.public(),
                          "suite": suite, "suite_sha256": plan.suite_hashes[suite], "suite_version": S.SUITE_VERSION,
                          "item_ids": [i.id for i in plan.items[suite]], "prompts_sha256": plan.prompts_hash,
                          "samples": plan.samples, "seed": plan.seed, "temperature": spec.temperature,
                          "max_tokens": spec.max_tokens, "python": platform.python_version(),
                          "label": spec.label or None}
                ids.append(db.insert("realeval", block, name=f"{spec.id}:{suite}", config=config, seed=plan.seed, status=status,
                                     hypothesis="HARNESS TEST - not a model result" if harness else None,
                                     raw={"summary": block, "budget": report["budget"], "complete": report["complete"]}))
    return ids
