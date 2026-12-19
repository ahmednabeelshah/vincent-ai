"""Free-only public research advice. No source, credentials, private data or tool execution in prompts."""
import json
import math
import os
import re
import time
from decimal import Decimal, InvalidOperation
from urllib.error import HTTPError
from urllib.request import Request, build_opener, HTTPRedirectHandler

PRIMARY = "qwen/qwen4-max:free"
FALLBACK = "qwen/qwen3.8-27b:free"
ROUTER = "openrouter/free"
# Provider documents this route as free-only, even if omitted from /models.
# https://openrouter.ai/openrouter/free/
MODELS = (PRIMARY, FALLBACK, ROUTER)
BASE = "https://openrouter.ai/api/v1"
OPS = ("continue", "rank", "rate", "widen", "deepen", "activation", "features", "curriculum")
MAX_RESPONSE = 8_000_000

class RefuseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def request(path, key, payload, timeout):
    # Fixed host/paths only; never forward credentials on redirects.
    if path not in ("/models", "/chat/completions"):
        raise ValueError("invalid endpoint")
    headers = {"Accept": "application/json"}
    if payload is not None:
        headers.update({"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    req = Request(BASE + path, headers=headers,
                  data=None if payload is None else json.dumps(payload).encode())
    with build_opener(RefuseRedirect()).open(req, timeout=timeout) as res:
        raw = res.read(MAX_RESPONSE + 1)
    if len(raw) > MAX_RESPONSE:
        raise ValueError("response too large")
    return json.loads(raw)

def zero(value):
    if isinstance(value, bool) or value is None:
        return False
    try:
        return Decimal(str(value)).is_finite() and Decimal(str(value)) == 0
    except (InvalidOperation, ValueError):
        return False

def catalog_status(catalog, model):
    rows = [x for x in catalog["data"] if x.get("id") == model]
    if not rows:
        return "ABSENT"
    if len(rows) != 1:
        return "AMBIGUOUS"
    p = rows[0].get("pricing")
    if not isinstance(p, dict) or not {"prompt", "completion"} <= p.keys():
        return "PRICING_MISSING"
    if not all(zero(v) for v in p.values()):
        return "NONZERO_OR_UNKNOWN_PRICING"
    return "FREE"

def admitted(catalog, model):
    if model not in MODELS:
        return False
    status = catalog_status(catalog, model)
    if model == ROUTER:
        # Special documented free-only route; reject contradictory catalog pricing.
        return status in ("ABSENT", "FREE")
    return model.endswith(":free") and status == "FREE"

def public_metrics(stats):
    # Numeric development-only aggregate evidence; never test/retention, code, or weights.
    out = {}
    for op in OPS:
        row = stats.get(op, {})
        n = row.get("n", 0)
        gain = row.get("dev_sum" if op == "continue" else "mechanism_dev_sum", 0)
        if type(n) is int and n >= 0 and type(gain) in (int, float) and math.isfinite(gain):
            out[op] = {"n": n, "mean_dev_gain": round(gain / max(n, 1), 5)}
    return out

def advise(stats, *, key=None, deadline=None, transport=request, primary_only=False):
    """Return a sanitized receipt; network failures never stop deterministic research."""
    key = os.getenv("OPENROUTER_API_KEY") if key is None else key
    deadline = time.monotonic() + 35 if deadline is None else deadline
    if not key:
        return {"status": "NO_SECRET"}
    def left(cap):
        remaining = deadline - time.monotonic()
        if remaining < 2:
            raise TimeoutError()
        return min(cap, remaining)
    try:
        catalog = transport("/models", "", None, left(8))
        candidates = [m for m in (MODELS[:1] if primary_only else MODELS) if admitted(catalog, m)]
    except Exception:
        return {"status": "CATALOG_UNVERIFIED"}
    if not candidates:
        return {"status": "NO_VERIFIED_FREE_MODEL", "catalog": {m: catalog_status(catalog, m) for m in MODELS}}
    for model in candidates:
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": "Choose exactly one reviewed public synthetic research mutation. Return only its lowercase name, no explanation or code. Never propose commands."},
                         {"role": "user", "content": json.dumps(public_metrics(stats), sort_keys=True)}],
            "max_tokens": 256, "temperature": 0, "stream": False,
            "plugins": [], "modalities": ["text"],
            "reasoning": {"enabled": False},
            "provider": {"allow_fallbacks": False, "max_price": {"prompt": 0, "completion": 0}},
            "usage": {"include": True}
        }
        try:
            data = transport("/chat/completions", key, payload, left(22))
        except HTTPError as exc:
            if exc.code in (404, 502, 503, 504):
                continue
            return {"status": "PROVIDER_REFUSED", "http": exc.code}
        except Exception:
            return {"status": "REQUEST_UNCERTAIN"}
        try:
            usage = data["usage"]
            if not zero(usage["cost"]) or usage.get("is_byok") is True:
                return {"status": "COST_UNVERIFIED"}
            served = data["model"]
            if model == ROUTER:
                if not isinstance(served, str) or not re.fullmatch(r"[a-zA-Z0-9._-]+/[a-zA-Z0-9._:-]+", served) or len(served) > 180:
                    return {"status": "MODEL_MISMATCH"}
            elif served not in (model, model.removesuffix(":free")):
                return {"status": "MODEL_MISMATCH"}
            op = data["choices"][0]["message"]["content"].strip()
            if op not in OPS:
                return {"status": "INVALID_ADVICE", "model": model, "cost_usd": 0}
            return {"status": "OK", "model": model, "served_model": served, "cost_usd": 0, "mutation": op}
        except (KeyError, TypeError, IndexError, AttributeError):
            return {"status": "RESPONSE_UNVERIFIED"}
    return {"status": "FREE_ENDPOINT_UNAVAILABLE"}

def reviewed_choice(stats, baseline, prior):
    """Use only a persisted, verified recommendation, after baseline exploration."""
    if any(stats.get(op, {}).get("n", 0) < 2 for op in OPS):
        return baseline
    if not isinstance(prior, dict):
        return baseline
    if (prior.get("status") == "OK" and prior.get("model") in MODELS
            and zero(prior.get("cost_usd")) and prior.get("mutation") in OPS):
        return prior["mutation"]
    return baseline

if __name__ == "__main__":
    receipt = advise({})
    print(json.dumps(receipt, sort_keys=True))
    raise SystemExit(0 if receipt["status"] == "OK" else 1)
