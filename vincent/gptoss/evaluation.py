"""Common evaluation for original, adapted and fused models (G13).

One scoring path for every model: replies are graded by executed checks (quantlab
verifier, frozen-test checker), never by a model judge. Reports keep four axes apart:

  engineering_correctness   test-suite results (CPU)
  gpu_readiness             receipts verified for the exact training configuration
  learned_intelligence      paired comparisons on held-out verified tasks (this module)
  trading_performance       NOT MEASURED here; task accuracy is not profitability

Promotion of a candidate over a baseline (all must hold; nothing is relaxed per run):
  * the frozen-test gate of ``vincent.quant.evaluation`` passed (supplied by the caller,
    since it also checks contamination and the selection log);
  * on quantlab OOD: candidate accuracy gain with exact McNemar p < alpha;
  * no family regresses significantly (net loss > family_tolerance of its items with
    McNemar p < alpha) and guarded families lose no items;
  * false-abstention rate on computable items does not rise by more than
    abstain_tolerance, and abstention recall does not fall by more than it.
"""
from __future__ import annotations

import fnmatch
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from vincent.quant.evaluation.stats import mcnemar_exact

Generate = Callable[[List[Dict[str, str]]], str]
NOT_MEASURED = "NOT MEASURED: no backtest or live-trading evidence; quantitative task accuracy is not profitability"


# ------------------------------------------------------------------ generation
def harmony_generate(model, tokenizer, *, max_new_tokens: int = 1024, special_ids: Optional[Dict[str, int]] = None,
                     reasoning_effort: str = "medium", batch_size: int = 1,
                     context: Optional[Callable[[], Any]] = None) -> Generate:
    """Greedy harmony generation; returns analysis text + final text so ANSWER lines in either are visible.

    The returned callable answers one conversation at a time. ``gen.prefetch(conversations)`` generates many in
    left-padded batches of ``batch_size`` (longest first) and caches the replies, so later per-item calls (e.g. from
    ``score_quantlab`` or ``record_replies``) return without generating. Batched and one-at-a-time decoding give the
    same tokens in FP32 on CPU (tested); in BF16 on GPU, different matmul shapes can flip a greedy choice at a
    near-tie, so compare models only through the same path. ``context`` wraps every generate call (e.g. adapters
    disabled for the base model)."""
    import contextlib
    import json as _json

    import torch
    from vincent.gptoss import harmony as HM
    sp = special_ids or HM.SPECIAL_TOKENS
    stop = {sp["<|return|>"], sp["<|call|>"]}
    pad = sp["<|endoftext|>"]
    inv = {v: k for k, v in sp.items()}
    cache: Dict[str, str] = {}

    def key(messages) -> str:
        return _json.dumps(messages, sort_keys=True, ensure_ascii=False)

    def encode(messages) -> List[int]:
        return HM.encode(HM.segments(messages, add_generation_prompt=True, reasoning_effort=reasoning_effort),
                         tokenizer, sp)[0]

    @torch.no_grad()
    def run(id_lists: List[List[int]]) -> List[List[int]]:
        dev = next(model.parameters()).device
        width = max(map(len, id_lists))
        ids = torch.tensor([[pad] * (width - len(e)) + e for e in id_lists], device=dev)
        mask = torch.tensor([[0] * (width - len(e)) + [1] * len(e) for e in id_lists], device=dev)
        # after training the model is left in train mode: generate in eval mode with the KV cache requested
        # explicitly, then restore the caller's mode
        was = model.training
        model.eval()
        try:
            with (context() if context is not None else contextlib.nullcontext()):
                out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                     do_sample=False, eos_token_id=sorted(stop), pad_token_id=pad, use_cache=True)
        finally:
            model.train(was)
        res = []
        for row in out[:, width:].tolist():
            cut = next((j + 1 for j, t in enumerate(row) if t in stop), len(row))
            res.append(row[:cut])
        return res

    def gen(messages: List[Dict[str, str]]) -> str:
        k = key(messages)
        if k in cache:
            return cache[k]
        return parse_channels(run([encode(messages)])[0], tokenizer, inv)

    def prefetch(conversations: Sequence[List[Dict[str, str]]]) -> Dict[str, int]:
        todo: Dict[str, List[Dict[str, str]]] = {}
        for msgs in conversations:
            k = key(msgs)
            if k not in cache:
                todo.setdefault(k, msgs)
        enc = sorted(((k, encode(m)) for k, m in todo.items()), key=lambda kv: -len(kv[1]))
        bs = max(1, int(batch_size))
        for i in range(0, len(enc), bs):
            chunk = enc[i:i + bs]
            for (k, _), new in zip(chunk, run([e for _, e in chunk])):
                cache[k] = parse_channels(new, tokenizer, inv)
        return {"generated": len(enc), "cached": len(cache), "batches": -(-len(enc) // bs)}

    gen.prefetch = prefetch
    gen.cache = cache
    return gen


def parse_channels(new_ids: Sequence[int], tokenizer, inv_special: Mapping[int, str]) -> str:
    """Split generated ids at special tokens; keep message bodies of the analysis and final channels."""
    parts: List[tuple] = []
    buf: List[int] = []
    for t in new_ids:
        if t in inv_special:
            if buf:
                parts.append(("text", tokenizer.decode(buf)))
                buf = []
            parts.append(("special", inv_special[t]))
        else:
            buf.append(t)
    if buf:
        parts.append(("text", tokenizer.decode(buf)))
    bodies = {"analysis": [], "final": []}
    channel, expect_body = None, False
    for i, (kind, val) in enumerate(parts):
        if kind == "special" and val == "<|channel|>" and i + 1 < len(parts) and parts[i + 1][0] == "text":
            channel = parts[i + 1][1].strip().split()[0] if parts[i + 1][1].strip() else None
        elif kind == "special" and val == "<|message|>":
            expect_body = True
        elif kind == "text" and expect_body:
            if channel in bodies:
                bodies[channel].append(val)
            expect_body = False
    if not bodies["analysis"] and not bodies["final"]:
        return "".join(v for k, v in parts if k == "text")          # untrained models may not emit channels
    return "\n".join(bodies["analysis"] + bodies["final"]).strip()


# ------------------------------------------------------------------ scoring
def score_quantlab(generate: Generate, rows: Sequence[Dict[str, Any]], *, model: str) -> List[Dict[str, Any]]:
    from vincent.quantlab.verifier import item_from_row, verify_reply
    out = []
    for r in rows:
        item = item_from_row(r)
        prompt_msgs = [m for m in r["messages"] if m["role"] != "assistant"]
        reply = generate(prompt_msgs)
        v = verify_reply(item, reply)
        meta = r["meta"]
        out.append({"model": model, "id": meta["id"], "family": meta["family"], "kind": meta.get("kind", "base"),
                    "difficulty": meta.get("difficulty"), "holdout": bool(meta.get("holdout_variant")),
                    "correct": bool(v.correct), "status": v.error_class,
                    "abstained": v.error_class == "abstain" or (meta.get("kind") == "abstain" and v.correct)})
    return out


def _acc(rows):
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    return k / n if n else float("nan")


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def bootstrap_delta(a: Sequence[bool], b: Sequence[bool], iters: int = 2000, seed: int = 0) -> List[float]:
    rng = random.Random(seed)
    n = len(a)
    ds = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        ds.append(sum(b[i] for i in idx) / n - sum(a[i] for i in idx) / n)
    ds.sort()
    return [ds[int(0.025 * iters)], ds[int(0.975 * iters) - 1]]


def paired(base: Sequence[Dict], cand: Sequence[Dict], seed: int = 0) -> Dict[str, Any]:
    bm = {r["id"]: r for r in base}
    cm = {r["id"]: r for r in cand}
    if set(bm) != set(cm):
        raise ValueError("paired comparison needs identical items")
    ids = sorted(bm)
    a = [bm[i]["correct"] for i in ids]
    b = [cm[i]["correct"] for i in ids]
    gained = sum(1 for x, y in zip(a, b) if y and not x)
    lost = sum(1 for x, y in zip(a, b) if x and not y)
    return {"n": len(ids), "base_acc": sum(a) / len(a), "cand_acc": sum(b) / len(b),
            "delta": (sum(b) - sum(a)) / len(a), "gained": gained, "lost": lost,
            "mcnemar_p": mcnemar_exact(gained, lost), "delta_ci95": bootstrap_delta(a, b, seed=seed),
            "base_ci95": wilson(sum(a), len(a)), "cand_ci95": wilson(sum(b), len(b))}


def abstention_metrics(rows: Sequence[Dict]) -> Dict[str, float]:
    abst = [r for r in rows if r["kind"] == "abstain"]
    comp = [r for r in rows if r["kind"] != "abstain"]
    return {"abstain_items": len(abst), "abstention_recall": _acc(abst) if abst else float("nan"),
            "false_abstention_rate": (sum(r["status"] == "abstain" for r in comp) / len(comp)) if comp else float("nan")}


def breakdown(rows: Sequence[Dict]) -> Dict[str, Any]:
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by["family"][r["family"]].append(r)
        by["kind"][r["kind"]].append(r)
        by["difficulty"][str(r["difficulty"])].append(r)
        by["ood_holdout_variant"][str(r["holdout"])].append(r)
    return {axis: {k: {"n": len(v), "acc": _acc(v)} for k, v in sorted(groups.items())} for axis, groups in by.items()}


def compare_models(results: Mapping[str, Sequence[Dict]], reference: str) -> Dict[str, Any]:
    """Score summary for every model and paired comparisons of each against ``reference``."""
    if reference not in results:
        raise KeyError(reference)
    out = {"models": {}, "paired_vs_reference": {}, "reference": reference}
    for name, rows in results.items():
        out["models"][name] = {"n": len(rows), "acc": _acc(rows), "ci95": wilson(sum(r["correct"] for r in rows), len(rows)),
                               "breakdown": breakdown(rows), "abstention": abstention_metrics(rows)}
        if name != reference:
            out["paired_vs_reference"][name] = paired(results[reference], rows)
    return out


# ------------------------------------------------------------------ promotion
@dataclass
class PromotionConfig:
    alpha: float = 0.05
    min_items: int = 200
    family_tolerance: float = 0.05
    guarded_families: List[str] = field(default_factory=lambda: ["*deriv*", "*sizing*"])
    guarded_max_lost: int = 0
    abstain_tolerance: float = 0.02

    def to_json(self):
        return asdict(self)


def promotion_decision(base: Sequence[Dict], cand: Sequence[Dict], *, frozen_gate: Optional[Mapping[str, Any]],
                       config: PromotionConfig = PromotionConfig(), engineering: Optional[Mapping] = None,
                       readiness: Optional[Mapping] = None) -> Dict[str, Any]:
    checks: Dict[str, Dict[str, Any]] = {}
    checks["frozen_test_gate"] = {"ok": bool(frozen_gate and frozen_gate.get("promote") is True),
                                  "detail": "vincent.quant.evaluation gate result required" if not frozen_gate else
                                  {k: frozen_gate.get(k) for k in ("promote", "reasons") if k in frozen_gate}}
    pr = paired(base, cand)
    checks["coverage"] = {"ok": pr["n"] >= config.min_items, "n": pr["n"], "min": config.min_items}
    checks["ood_gain"] = {"ok": pr["delta"] > 0 and pr["mcnemar_p"] < config.alpha, **pr}
    fam_bad, guarded_bad = [], []
    bf, cf = defaultdict(list), defaultdict(list)
    for r in base:
        bf[r["family"]].append(r)
    for r in cand:
        cf[r["family"]].append(r)
    for fam in sorted(bf):
        p = paired(bf[fam], cf[fam])
        net = p["lost"] - p["gained"]
        if net > config.family_tolerance * p["n"] and p["mcnemar_p"] < config.alpha:
            fam_bad.append({"family": fam, **p})
        if any(fnmatch.fnmatch(fam, g) for g in config.guarded_families) and p["lost"] - p["gained"] > config.guarded_max_lost:
            guarded_bad.append({"family": fam, "net_lost": net})
    checks["no_family_regression"] = {"ok": not fam_bad, "regressed": fam_bad}
    checks["guarded_families"] = {"ok": not guarded_bad, "violations": guarded_bad}
    ab, ac = abstention_metrics(base), abstention_metrics(cand)
    ok_ab = True
    if not math.isnan(ab["false_abstention_rate"]) and not math.isnan(ac["false_abstention_rate"]):
        ok_ab &= ac["false_abstention_rate"] <= ab["false_abstention_rate"] + config.abstain_tolerance
    if not math.isnan(ab["abstention_recall"]) and not math.isnan(ac["abstention_recall"]):
        ok_ab &= ac["abstention_recall"] >= ab["abstention_recall"] - config.abstain_tolerance
    checks["abstention"] = {"ok": ok_ab, "base": ab, "candidate": ac}
    promote = all(c["ok"] for c in checks.values())
    return {"promote": promote, "checks": checks, "config": config.to_json(),
            "axes": {"engineering_correctness": engineering or "not supplied",
                     "gpu_readiness": readiness or "not supplied",
                     "learned_intelligence": {"ood_paired": pr},
                     "trading_performance": NOT_MEASURED}}


# ------------------------------------------------------------------ selection log for the frozen-test gate
def selection_log_from_jsonl(validation_jsonl, decisions: Sequence[Dict[str, Any]], *, run_id: str = "") -> Dict[str, Any]:
    """Selection log (``vincent.quant.selection_log/v1``) for decisions made on a quantlab validation
    file: the gate then proves the frozen test set was not used for selection (no id or overlap)."""
    import hashlib
    import json as _json
    from pathlib import Path as _P
    from vincent.datafactory.corpus.guard import prompt_hash
    from vincent.quant.evaluation.gates import SELECTION_SCHEMA
    from vincent.quant.evaluation.protocol import sha256_json
    data = _P(validation_jsonl).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rows = [_json.loads(l) for l in data.decode().splitlines() if l.strip()]
    users = [next(m["content"] for m in r["messages"] if m["role"] == "user") for r in rows]
    log = {"schema": SELECTION_SCHEMA, "run_id": run_id, "validation_set_id": sha,
           "validation_item_hashes": [sha256_json(r) for r in rows],
           "validation_prompt_hashes": [prompt_hash(u) for u in users],
           "decisions": [{"dataset_sha256": sha, **d} for d in decisions]}
    log["log_sha256"] = sha256_json({k: v for k, v in log.items() if k != "log_sha256"})
    return log
