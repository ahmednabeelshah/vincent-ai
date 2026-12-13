"""Cloud-only frontier evaluation planning. No job submission or bulk mirroring."""
import json
import re
from pathlib import Path

CATALOG = Path(__file__).with_name("frontier_first_priority.json")
GLM_REVISION = "c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2"

def frontier_queue():
    rows = json.loads(CATALOG.read_text())["phase1"]["existing_queue_major_models"]
    if len(rows) != 21 or len({r["repo"] for r in rows}) != 21:
        raise ValueError("Frontier inventory drift")
    return [dict(r, **({"revision": GLM_REVISION} if r["repo"] == "zai-org/GLM-5" else {})) for r in rows]

def runtime_plan(row, metadata, capacity):
    """Evidence supplied by trusted runtime adapters; not a credit attestation mechanism."""
    if row not in frontier_queue():
        raise ValueError("Unregistered frontier model")
    holds = []
    revision = metadata.get("revision", "")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision) or (row.get("revision") and row["revision"] != revision):
        holds.append("REVISION_UNVERIFIED")
    if metadata.get("repo") != row["repo"] or metadata.get("license_reviewed") is not True or metadata.get("access_verified") is not True:
        holds.append("SOURCE_UNVERIFIED")
    if capacity.get("zero_cost_verified") is not True and capacity.get("bounded_cost_authorized") is not True:
        holds.append("COST_AUTHORIZATION_UNVERIFIED")
    for key in ("databricks_egress_verified", "runtime_storage_verified", "compute_available", "shared_checkpoint_verified"):
        if capacity.get(key) is not True:
            holds.append(key.upper())
    if capacity.get("active_count") != 0:
        holds.append("ACTIVE_OR_UNKNOWN_RUN")
    # Estimates must include all model experts, not merely active parameters.
    for need, available in (("required_ram_bytes", "ram_bytes"), ("required_vram_bytes", "vram_bytes"), ("required_scratch_bytes", "scratch_bytes")):
        a,b = metadata.get(need),capacity.get(available)
        if type(a) is not int or type(b) is not int or a <= 0 or b < a:
            holds.append("INSUFFICIENT_OR_UNKNOWN_" + available.upper())
    return {"repo":row["repo"],"revision":revision,"ready":not holds,"holds":holds,
            "mode":"cloud_only","source_mirror":False,"zero_cost_required":False,
            "cost_mode":"VERIFIED_ZERO_COST" if capacity.get("zero_cost_verified") is True else "POSSIBLE_CHARGES","stage":"inference_smoke_test",
            "trust_remote_code":False,"local_export":"final_vincent_only"}

def fusion_route(*, same_lineage, tensor_schema_match, tokenizer_match, license_compatible):
    if license_compatible is not True:
        return "HOLD_LICENSE"
    if all(x is True for x in (same_lineage,tensor_schema_match,tokenizer_match)):
        return "SAME_LINEAGE_FUSION_CANDIDATE"
    return "DISTILLATION_CANDIDATE"

def smoke_test(model_path, prompt, *, max_new_tokens=16):
    """Execute a pre-staged compatible cloud model. No implicit downloads or remote code.
    Must only be invoked within an independently preflighted bounded job.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 64:
        raise ValueError("Bounded generation required")
    root = Path(model_path)
    if not root.is_dir() or not (root / "config.json").is_file():
        raise ValueError("Verified cloud checkpoint required")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(root, local_files_only=True, trust_remote_code=False, use_safetensors=True, device_map="auto", torch_dtype="auto")
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.get_input_embeddings().weight.device)
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    tokens = result[0, inputs["input_ids"].shape[1]:]
    if not tokens.numel():
        raise RuntimeError("No generated tokens")
    return {"status":"INFERENCE_EXECUTED","generated_tokens":int(tokens.numel()),"response":tokenizer.decode(tokens, skip_special_tokens=True)}
