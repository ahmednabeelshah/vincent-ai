"""Pinned CPU context. Do not import study code before setting thread environment."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R3 = HERE.parent / "v9b_r3"
R2 = R3 / "r2/experiments/v9b_r2"
BASE = "26f39372915d46656550e86443de00e6ba9481a6"
RUN = 1079540832992874
SEEDS = (127, 131, 137)
INV = json.loads((R3 / "r2/evidence/inventory.json").read_text())
DOMAINS = ("reasoning", "mathematics", "coding", "finance")
sys.path[:0] = [str(R3), str(R2)]  # R3 still uses script-relative imports.

def check(condition, reason):
    if not condition:
        raise ValueError(reason)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())

def cpu():
    from importlib.metadata import version
    import torch
    for line in (HERE / "requirements.lock").read_text().splitlines():
        name, pin = line.split("==")
        check(version(name) == pin, f"dependency mismatch: {name}")
    from experiments.v9b_r3.cpu_runtime import preflight
    limit = preflight()
    check(torch.version.cuda is None and torch.version.hip is None, "CPU build required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return min(limit, 4)

def frozen(model):
    from native_screen import fingerprint
    import torch
    check(not model.training and all(not p.requires_grad and p.grad is None and p.device.type == "cpu"
          for p in model.parameters()) and all(b.device.type == "cpu" for b in model.buffers()), "unfrozen")
    return fingerprint(torch, model, lambda: None)

def catalog():
    from collections import Counter
    hashes = json.loads((R3 / "r2/evidence/history.json").read_text())["sha256"]
    receipts = {}
    for key, expected in hashes.items():
        b = (ROOT / "vincent/neural_fusion" / key).read_bytes()
        check(sha(b) == expected, "receipt changed")
        receipts[key] = json.loads(b)
    recovery = receipts["V9B_RECOVERY_LIVE_RECEIPT.json"]["provider"]["report"]
    check(recovery["checkpoint"]["manifest_sha256"] == INV["parent"] and
          recovery["post_training_blocks"] == 56 and recovery["post_training_peers"] == 27
          and recovery["retained_datasets"] == 29, "inventory drift")
    rows = INV["blocks"]
    count = Counter(r["peer"] for r in rows)
    check(len(rows) == len({r["id"] for r in rows}) == 56 and
          len(count) == len({x["repo"] for x in INV["sources"]}) == 27 and
          all(count[p["id"]] == p["blocks"] for p in INV["sources"]) and
          len(set(INV["datasets"])) == 29, "missing peers, blocks or datasets")
    values = [r["initial_cpu_logit_l2"] for r in rows if "initial_cpu_logit_l2" in r]
    return dict(parent=INV["parent"], inventory=digest(INV), datasets=29, peers=27, blocks=56,
                unresolved_private_ids=sum(not b["block_id"] for b in rows),
                blocks_per_bank=dict(sorted(Counter(count.values()).items())),
                archived_initial_graph_only=dict(n=len(values), nonzero=sum(v>0 for v in values),
                    smallest=min(values), largest=max(values)),
                receipt_score=recovery["quality"]["overall"]["v9b_correct"])

def save(filename, obj):
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    check(Path(filename).name == filename and filename.endswith(".json"), "output name")
    (dest / filename).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n")
