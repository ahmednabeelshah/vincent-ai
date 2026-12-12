# Databricks notebook source
# Owner maintenance: defer only the 16 pending smaller models in the existing queue.
import json, os, hashlib, tempfile
from pathlib import Path
p = Path("/Volumes/workspace/default/vincent_checkpoints/neural_fusion/_sequential_v1/plan.json")
defer = set(["mistral.magistral-small-2509","qwen.qwen3-32b","qwen.qwen3-coder-next","qwen.qwen3-coder-30b-a3b-instruct","google.gemma-3-27b-it","qwen.qwen3-next-80b-a3b-instruct","openai.gpt-oss-20b","zai.glm-4.7-flash","mistral.ministral-3-14b-instruct","google.gemma-3-12b-it","nvidia.nemotron-nano-3-30b","nvidia.nemotron-nano-12b-v2","mistral.ministral-3-8b-instruct","nvidia.nemotron-nano-9b-v2","google.gemma-3-4b-it","writer.palmyra-vision-7b"])
raw = p.read_bytes()
plan = json.loads(raw)
rows = plan["rows_source"]
items = plan["items"]
assert len(rows) == len(items) == 45
assert all(a["id"] == b["id"] and a["repo"] == b["repo"] and a["kind"] == b["kind"] for a,b in zip(rows,items))
assert rows[0]["id"] == "mistral.ministral-3-3b-instruct" and rows[1]["id"] == "zai.glm-5"
selected = [(i,r) for i,r in enumerate(items) if r["id"] in defer]
assert len(selected) == 16 and {r["id"] for _,r in selected} == defer
assert all(i > 1 and r["kind"] == "model" for i,r in selected)
assert not any((p.parent / f"{i:03d}.json").exists() for i,_ in selected), "A targeted task already has a receipt; review before editing."
for _, r in selected:
    r.setdefault("status_before_deferral", r["status"])
    r["status"] = "DEFERRED_BY_OWNER"
plan["total_bytes"] = sum(r.get("bytes",0) for r in items if r["status"] == "READY")
backup = p.with_name("plan.before_frontier_only." + hashlib.sha256(raw).hexdigest() + ".json")
if not backup.exists():
    with backup.open("xb") as f: f.write(raw)
assert backup.read_bytes() == raw
with tempfile.NamedTemporaryFile(mode="w", dir=p.parent, prefix="plan.frontier.", delete=False) as f:
    tmp = Path(f.name)
    json.dump(plan,f,indent=2,sort_keys=True)
try:
    assert p.read_bytes() == raw, "Plan changed concurrently"
    assert not any((p.parent / f"{i:03d}.json").exists() for i,_ in selected)
    os.replace(tmp,p)
finally:
    if tmp.exists(): tmp.unlink()
saved = json.loads(p.read_text())
assert saved == plan
print(json.dumps({"deferred": [r["id"] for _,r in selected], "count": len(selected), "glm5_unchanged": saved["items"][1] == json.loads(raw)["items"][1], "remaining_ready_bytes": saved["total_bytes"]},indent=2))
