"""Free-only discovery for the installed OpenCode Zen provider."""
import json
import re
import urllib.request

PRIMARY = "opencode/deepseek-v4.1-flash-free"
CANDIDATES = (PRIMARY, "opencode/mimo-v2.6-flash-free", "opencode/nemotron-3.5-lightning-free")
CATALOG = "https://opencode.ai/zen/v1/models"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def discover():
    opener = urllib.request.build_opener(NoRedirect)
    request = urllib.request.Request(CATALOG, headers={
        "Accept": "application/json", "User-Agent": "Vincent-OpenCode/2.6.7",
    })
    with opener.open(request, timeout=12) as response:
        payload = response.read(2_000_001)
    if len(payload) > 2_000_000:
        raise ValueError("OpenCode catalog exceeds size budget")
    doc = json.loads(payload)
    entries = {row["id"]: row for row in doc["data"]}
    result = []
    for model in CANDIDATES:
        row = entries.get(model.split("/", 1)[1], {})
        cost = row.get("cost", {}).get("text", {})
        if (row.get("owned_by") == "opencode" and row.get("type") == "chat"
                and row.get("capabilities", {}).get("tools", {}).get("supported") is True
                and cost.get("input", {}).get("price") == 0
                and cost.get("output", {}).get("price") == 0
                and all(price == 0 for price in cost.get("input", {}).get("cache", {}).values())
                and (model != PRIMARY or row.get("canonical_id") == "deepseek/deepseek-v4.1-flash-1214")):
            result.append(model)
    return result

# Unknown 429 scope is shared across Zen. Rotate only after its cooldown.
MIN_RATE_LIMIT_SECONDS = 120
MODEL_COOLDOWN_SECONDS = 900
QUOTA_HOLD_SECONDS = 86400
QUOTA_CODES = re.compile(r"FreeLimit[A-Za-z]*Error|insufficient_quota|billing_hard_limit|free_limit_reached", re.I)


def retry_delay(metrics):
    return max(MIN_RATE_LIMIT_SECONDS, metrics.get("retry_after_s") or 0)
