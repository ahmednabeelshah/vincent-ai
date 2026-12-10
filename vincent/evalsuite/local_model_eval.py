"""Real local-model evaluation on the eight frontier families: direct vs adaptive vs verified, with attribution.

Arms (identical instances, identical generation function):
  direct     one greedy reply. This is the model's LEARNED single-sample accuracy.
  adaptive   up to `k` sampled replies with early stopping once `stop_agree` replies share a final answer
             (self-consistency vote). Uses only the model: an ORCHESTRATION gain, not new learned intelligence.
  verified   the adaptive vote plus a gold-free acceptance check: replies must be well-formed (a final answer; for
             code, a compilable whitelisted function) and the vote share must reach `accept_share`, else the arm
             ABSTAINS. It never sees the checker payload; the gold checker scores every arm only afterwards.

Reported per arm: accuracy (all items), coverage, selective accuracy (answered items), abstention, latency,
generated tokens, tokens per correct answer, and calibration (ECE/Brier) from the vote share.

Model access: `HFLocalChat` loads a model from a local path or the HF cache with `local_files_only=True`. It never
downloads. Missing weights raise :class:`ModelUnavailable`, which the CLI records as BLOCKED. Every report carries
`model_kind`; a test double is labelled `test_double` and :func:`assert_real` refuses to present it as a real model.

    python -m vincent.evalsuite.local_model_eval --model Qwen/Qwen2.5-0.5B-Instruct --n 2 --out report.json
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import frontier as F

GEN = Callable[[List[Dict[str, str]], float, int, int], Tuple[str, int]]   # (messages, temperature, seed, max_new)


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class ModelHandle:
    model_id: str
    kind: str                     # "real_local" | "test_double"
    generate: GEN
    provenance: Dict[str, Any]


class HFLocalChat:
    """Chat generation from locally available weights only (offline). CPU by default."""

    def __init__(self, model: str, device: str = "cpu", dtype: str = "float32", max_ctx: int = 4096):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:                                    # pragma: no cover
            raise ModelUnavailable(f"transformers/torch not installed: {e}")
        try:
            self.tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(model, local_files_only=True,
                                                              dtype=getattr(torch, dtype)).to(device).eval()
        except (OSError, ValueError) as e:
            raise ModelUnavailable(f"{model}: weights not available locally ({type(e).__name__}: {str(e)[:200]})")
        self.torch, self.device, self.max_ctx, self.name = torch, device, max_ctx, model

    def __call__(self, messages, temperature, seed, max_new):
        torch = self.torch
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True)
        x = ids["input_ids"][:, -self.max_ctx:].to(self.device)
        torch.manual_seed(seed)
        with torch.no_grad():
            out = self.model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new,
                                      do_sample=temperature > 0, temperature=temperature if temperature > 0 else None,
                                      top_p=0.95 if temperature > 0 else None, pad_token_id=self.tok.eos_token_id)
        new = out[0, x.shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True), int(new.numel())


def load_local(model: str, **kw) -> ModelHandle:
    gen = HFLocalChat(model, **kw)
    cfg = gen.model.config
    return ModelHandle(model, "real_local", gen, {"model": model, "device": gen.device,
                                                  "parameters": sum(p.numel() for p in gen.model.parameters()),
                                                  "architecture": getattr(cfg, "architectures", None),
                                                  "offline": True})


def test_double(acc: Dict[str, float], seed: int = 0) -> ModelHandle:
    """Scripted stand-in for runner tests: answers with the oracle with probability acc[family], else a wrong answer.
    Its scores measure the RUNNER, never a model."""
    import random
    insts: Dict[str, F.Instance] = {}

    def register(instances):
        for i in instances:
            insts[i.messages[-1]["content"]] = i

    def gen(messages, temperature, s, max_new):
        inst = insts[messages[-1]["content"]]
        rng = random.Random(f"{seed}|{inst.id}|{s}|{temperature}")
        p = acc.get(inst.family, 0.5)
        good = rng.random() < p
        text = inst.oracle if good else F.RandomBackend()._reply(inst, rng)
        return text, max(1, len(text) // 4)
    h = ModelHandle("test-double", "test_double", gen, {"acc": acc})
    h.register = register                                           # type: ignore[attr-defined]
    return h


def well_formed(inst: F.Instance, reply: str) -> bool:
    """Gold-free acceptance: a final answer exists; for code, the block parses and passes the AST whitelist."""
    if inst.check == "code":
        from .comprehensive import _ast_violation, _extract_code
        code = _extract_code(reply or "")
        if not code:
            return False
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        return _ast_violation(tree) is None and any(isinstance(n, ast.FunctionDef) and n.name == inst.payload["fn"]
                                                    for n in ast.walk(tree))
    return F.final_answer(reply or "") is not None


def _key(inst: F.Instance, reply: str) -> Optional[str]:
    if inst.check == "code":
        from .comprehensive import _extract_code
        c = _extract_code(reply or "")
        return " ".join(c.split()) if c else None
    a = F.final_answer(reply or "")
    return a.strip().lower() if a else None


def run_item(m: ModelHandle, inst: F.Instance, *, k: int, stop_agree: int, accept_share: float, max_new: int,
             temperature: float, seed: int) -> Dict[str, Any]:
    row: Dict[str, Any] = {"id": inst.id, "family": inst.family, "level": inst.meta["level"]}
    t = time.perf_counter()
    text, ntok = m.generate(inst.messages, 0.0, seed, max_new)
    v = F.score(inst, text)
    row["direct"] = {"ok": v.ok, "tokens": ntok, "seconds": time.perf_counter() - t, "answered": True,
                     "confidence": None}
    # adaptive: the greedy reply counts as sample 1; sampled replies until stop_agree agree or k used
    t = time.perf_counter()
    replies, tokens = [text], ntok
    votes = collections.Counter([_key(inst, text)])
    for j in range(1, k):
        top = max((c for key, c in votes.items() if key is not None), default=0)
        if top >= stop_agree:
            break
        r, n = m.generate(inst.messages, temperature, seed * 1000 + j, max_new)
        replies.append(r)
        tokens += n
        votes[_key(inst, r)] += 1
    valid = [(key, c) for key, c in votes.items() if key is not None]
    best = max(valid, key=lambda kv: kv[1])[0] if valid else None
    chosen = next((r for r in replies if _key(inst, r) == best), replies[0])
    share = (votes[best] / len(replies)) if best is not None else 0.0
    secs = time.perf_counter() - t + row["direct"]["seconds"]
    row["adaptive"] = {"ok": F.score(inst, chosen).ok, "tokens": tokens, "seconds": secs, "answered": True,
                       "confidence": share, "samples": len(replies)}
    accept = best is not None and well_formed(inst, chosen) and share >= accept_share
    row["verified"] = {"ok": accept and row["adaptive"]["ok"], "tokens": tokens, "seconds": secs,
                       "answered": accept, "confidence": share if accept else None, "samples": len(replies)}
    return row


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    from ..reasoning.calibration import brier, ece
    out: Dict[str, Any] = {}
    for arm in ("direct", "adaptive", "verified"):
        rs = [r[arm] for r in rows]
        n, ok = len(rs), sum(x["ok"] for x in rs)
        ans = [x for x in rs if x["answered"]]
        conf = [x for x in rs if x["confidence"] is not None]
        out[arm] = {"n": n, "accuracy": ok / n if n else 0.0, "wilson95": F.wilson(ok, n),
                    "coverage": len(ans) / n if n else 0.0,
                    "selective_accuracy": (sum(x["ok"] for x in ans) / len(ans)) if ans else None,
                    "abstention": 1 - len(ans) / n if n else 0.0,
                    "seconds_total": sum(x["seconds"] for x in rs), "generated_tokens": sum(x["tokens"] for x in rs),
                    "tokens_per_correct": (sum(x["tokens"] for x in rs) / ok) if ok else None}
        if conf:
            out[arm]["calibration"] = {"n": len(conf), "ece": ece([x["confidence"] for x in conf],
                                                                  [x["ok"] for x in conf]),
                                       "brier": brier([x["confidence"] for x in conf], [x["ok"] for x in conf])}
        out[arm]["by_family"] = {f: sum(r[arm]["ok"] for r in rows if r["family"] == f) /
                                 max(1, sum(1 for r in rows if r["family"] == f)) for f in sorted({r["family"] for r in rows})}
    out["attribution"] = {"learned_single_sample": out["direct"]["accuracy"],
                          "orchestration_gain_self_consistency": out["adaptive"]["accuracy"] - out["direct"]["accuracy"],
                          "tool_assisted": 0.0,
                          "note": "self-consistency and abstention use only the model's own samples; no tools, no "
                                  "gold information at inference"}
    return out


def evaluate(m: ModelHandle, seed: int = 0, n_per_family: int = 2, levels: Sequence[int] = (1,), k: int = 5,
             stop_agree: int = 3, accept_share: float = 0.6, max_new: int = 384, temperature: float = 0.7
             ) -> Dict[str, Any]:
    insts = F.build(seed, n_per_family, levels=levels)
    if hasattr(m, "register"):
        m.register(insts)                                           # type: ignore[attr-defined]
    rows = [run_item(m, i, k=k, stop_agree=stop_agree, accept_share=accept_share, max_new=max_new,
                     temperature=temperature, seed=seed + 1) for i in insts]
    return {"schema": "vincent.local_model_eval/v1", "model_id": m.model_id, "model_kind": m.kind,
            "provenance": m.provenance, "seed": seed, "n_per_family": n_per_family, "levels": list(levels),
            "families": sorted({i.family for i in insts}),
            "settings": {"k": k, "stop_agree": stop_agree, "accept_share": accept_share, "max_new": max_new,
                         "temperature": temperature},
            "summary": summarize(rows), "rows": rows}


def assert_real(report: Dict[str, Any]) -> None:
    if report.get("model_kind") != "real_local":
        raise ValueError(f"report is from a {report.get('model_kind')!r}, not a real model: never cite it as "
                         "model intelligence")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        m = load_local(a.model)
    except ModelUnavailable as e:
        rep = {"schema": "vincent.local_model_eval/v1", "status": "BLOCKED", "model_id": a.model, "reason": str(e)}
        print(json.dumps(rep, indent=1))
        if a.out:
            open(a.out, "w").write(json.dumps(rep, indent=1) + "\n")
        return 3
    rep = evaluate(m, seed=a.seed, n_per_family=a.n, k=a.k, max_new=a.max_new)
    rep["status"] = "MEASURED"
    if a.out:
        open(a.out, "w").write(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
