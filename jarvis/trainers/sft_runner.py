"""Baseline starter and fail-closed experimental dispatch; no automatic GPU use."""
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

from jarvis.benchmarks.profiler import measure_step, write_receipt

VERSIONS = ("v0", "v1", "v2", "v3", "v4", "v5")
BLOCKERS = {
    "v1": "Liger fused CE and model-specific text-only vision bypass need verified integration and dispatch parity",
    "v2": "FA2 and DeltaNet fused backend need verified dispatch on all 16/48 respective blocks",
    "v3": "Fused varlen recurrent/conv reset backend and gradient parity not implemented; reference available",
    "v4": "rsLoRA/J-FGPR/Q-GaLore rank sweep not implemented; projected full-weight optimizers require separate scope",
    "v5": "MAAE INT8 SwiGLU checkpoint implementation and gradient parity pending",
}


def load_config(path):
    import yaml
    with open(path) as f:
        config = yaml.safe_load(f)
    validate(config)
    return config


def validate(c):
    h, m, t = c["hardware"], c["model"], c["training"]
    if h["name"] != "NVIDIA A10G" or h["compute_capability"] != [8, 6] or h["vram_gib"] != 24 or h["precision"] != "bf16" or h["fp8"] is not False:
        raise ValueError("A10G BF16 only, FP8 forbidden")
    if (m["quantization"], m["lora_rank"], m["lora_alpha"], m["vision_bypass"], m["local_files_only"]) != ("nf4", 32, 64, False, True):
        raise ValueError("Baseline quantization and vision isolation changed")
    if (t["optimizer"], t["micro_batch"], t["grad_accum"], t["max_seq_length"], t["gradient_checkpointing"]) != ("paged_adamw_8bit", 1, 16, 1024, True):
        raise ValueError("Baseline contract changed")
    if not 1 <= t["steps"] <= 20 or not 1 <= t["max_minutes"] <= 45 or not math.isfinite(t["learning_rate"]) or t["learning_rate"] <= 0:
        raise ValueError("Invalid screen bounds")
    if set(c["versions"]) != set(VERSIONS):
        raise ValueError("Unexpected versions")
    for p in (m["path"], t["dataset_path"], t["retention_path"], t["output_root"]):
        if not p.startswith("/Volumes/") or ".." in Path(p).parts:
            raise ValueError("Unity Catalog Volume paths only")


def preflight(c, version):
    validate(c)
    if version not in VERSIONS:
        raise ValueError("Unknown version")
    if not c["versions"][version]["enabled"]:
        return {"status": "DISABLED", "version": version}
    if version in BLOCKERS:
        return {"status": "UNIMPLEMENTED", "version": version, "reason": BLOCKERS[version]}
    if c["training"]["gpu_authorized"] is not True:
        return {"status": "AUTHORIZATION_REQUIRED", "version": version}
    return {"status": "READY_FOR_LOCAL_CHECKS", "version": version}


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _rows(path, length, vocab):
    results, seen = [], set()
    with open(path) as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            x, y = r["input_ids"], r["labels"]
            if not 2 <= len(x) <= length or len(x) != len(y):
                raise ValueError("Invalid tokenized record length")
            if any(type(i) is not int or not 0 <= i < vocab for i in x):
                raise ValueError("Invalid input token")
            if any(type(j) is not int or (j != -100 and j != i) for i, j in zip(x, y)):
                raise ValueError("Labels must be matching token IDs or -100")
            if not any(j != -100 for j in y[1:]):
                raise ValueError("No supervised next-token labels")
            key = tuple(x)
            if key not in seen:
                results.append((x, y))
                seen.add(key)
    return results


def run(c, version, run_id):
    gate = preflight(c, version)
    if gate["status"] != "READY_FOR_LOCAL_CHECKS":
        return gate
    if not run_id or not all(ch.isascii() and (ch.isalnum() or ch in "-_") for ch in run_id):
        raise ValueError("Explicit safe run_id required")
    t, m = c["training"], c["model"]
    paths = [Path(p).resolve() for p in (m["path"], t["dataset_path"], t["retention_path"], t["output_root"])]
    snapshot, dataset, retention, output = paths
    if any("<" in str(p) or not str(p).startswith("/Volumes/") for p in paths):
        raise ValueError("Resolve real Unity Catalog paths first")
    if not snapshot.is_dir() or not dataset.is_file() or not retention.is_file():
        raise ValueError("Existing local snapshot and tokenized data required")
    if dataset == retention or any(output == p or p in output.parents or output in p.parents for p in paths[:3]):
        raise ValueError("Inputs and output must be isolated")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import peft
    import transformers
    import bitsandbytes as bnb
    from transformers import AutoConfig, AutoModelForImageTextToText, BitsAndBytesConfig
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("One existing GPU required")
    prop = torch.cuda.get_device_properties(0)
    if "A10G" not in prop.name.upper() or (prop.major, prop.minor) != (8, 6) or not 21*2**30 <= prop.total_memory <= 25*2**30:
        raise RuntimeError("Unexpected GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 required")
    cfg = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    text_cfg = getattr(cfg, "text_config", cfg)
    layers = list(getattr(text_cfg, "layer_types", []))
    if m["expected_class"] not in (getattr(cfg, "architectures", None) or []) or len(layers) != 64 or layers.count("full_attention") != 16 or layers.count("linear_attention") != 48:
        raise ValueError("Unverified model architecture")
    if not list(snapshot.glob("*.safetensors")):
        raise ValueError("Local safetensors required")
    rows = _rows(dataset, t["max_seq_length"], text_cfg.vocab_size)
    anchors = _rows(retention, t["max_seq_length"], text_cfg.vocab_size)
    if {tuple(x) for x, _ in rows} & {tuple(x) for x, _ in anchors} or len(anchors) < 4:
        raise ValueError("Retention overlap or insufficient records")
    random.Random(t["seed"]).shuffle(rows)
    needed = t["steps"] * t["grad_accum"]
    if len(rows) < needed + 4:
        raise ValueError("Insufficient distinct training and held-out examples")
    heldout, rows = rows[needed:needed+16], rows[:needed]
    dest = output / run_id / version
    dest.mkdir(parents=True, exist_ok=False)
    receipt = {"version": version, "status": "RUNNING", "actual_model": False,
               "config": c, "dataset_sha256": _digest(dataset), "retention_sha256": _digest(retention),
               "gpu": prop.name, "runtime_versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__, "bitsandbytes": bnb.__version__},
               "steps": [], "gradient_cosine_similarity": None, "promotion_allowed": False}
    target = dest / "receipt.json"
    write_receipt(target, receipt)
    deadline = time.monotonic() + 60*t["max_minutes"]

    def guard():
        if time.monotonic() >= deadline:
            raise TimeoutError("Cooperative time budget reached")

    try:
        torch.manual_seed(t["seed"])
        torch.cuda.manual_seed_all(t["seed"])
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["lm_head"])
        model = AutoModelForImageTextToText.from_pretrained(snapshot, local_files_only=True,
            trust_remote_code=False, use_safetensors=True, quantization_config=q,
            torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
        if model.__class__.__name__ != m["expected_class"]:
            raise ValueError("Unexpected loaded class")
        guard()
        model.config.use_cache = False
        model.config.text_config.use_cache = False
        # Baseline leaves architecture intact and supplies text inputs only.
        # Vision modules are excluded from adapter targeting, never monkey-patched.
        targets = [n for n, _ in model.named_modules()
                   if any(n.endswith("." + s) for s in m["target_modules"])
                   and not any(w in n.lower() for w in ("vision", "visual", "mtp"))]
        if not targets or any(not any(n.endswith("."+s) for n in targets) for s in m["target_modules"]):
            raise ValueError("Missing text LoRA targets")
        model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False})
        model = peft.get_peft_model(model, peft.LoraConfig(r=32, lora_alpha=64,
                    lora_dropout=m["lora_dropout"], target_modules=targets, bias="none", task_type="CAUSAL_LM"))
        params = [p for n,p in model.named_parameters() if p.requires_grad]
        if not params or any("lora_" not in n for n,p in model.named_parameters() if p.requires_grad):
            raise ValueError("Only LoRA trainable parameters allowed")
        opt = bnb.optim.PagedAdamW8bit(params, lr=t["learning_rate"])
        receipt["actual_model"] = True
        receipt["trainable_parameters"] = sum(p.numel() for p in params)

        def loss_sum(row):
            x, y = row
            n = t["max_seq_length"] - len(x)
            pad_id = text_cfg.pad_token_id
            if pad_id is None:
                pad_id = 0
            ids = torch.tensor([x + [pad_id]*n], device="cuda")
            mask = torch.tensor([[1]*len(x)+[0]*n], device="cuda")
            labels = torch.tensor([y+[-100]*n], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            count = sum(j != -100 for j in y[1:])
            return result.loss.float() * count

        def evaluate(panel):
            model.eval()
            with torch.no_grad():
                total = 0.0
                for row in panel:
                    guard()
                    total += float(loss_sum(row))
            value = total / sum(sum(j != -100 for j in y[1:]) for _, y in panel)
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite held-out loss")
            return value

        receipt["heldout_before"] = evaluate(heldout)
        receipt["retention_before"] = evaluate(anchors)
        model.train()
        for step in range(t["steps"]):
            guard()
            group = rows[step*16:(step+1)*16]
            n = sum(sum(j != -100 for j in y[1:]) for _,y in group)
            def work():
                opt.zero_grad(set_to_none=True)
                total = 0.0
                for row in group:
                    guard()
                    value = loss_sum(row) / n
                    if not torch.isfinite(value):
                        raise FloatingPointError("Nonfinite training loss")
                    total += float(value.detach())
                    value.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                return total
            receipt["steps"].append(measure_step(work, sum(len(x) for x,_ in group), n))
            write_receipt(target, receipt)
        receipt["heldout_after"] = evaluate(heldout)
        receipt["retention_after"] = evaluate(anchors)
        receipt["status"] = "SCREEN_COMPLETE"
    except TimeoutError:
        receipt["status"] = "BUDGET_STOP"
    except torch.cuda.OutOfMemoryError:
        receipt["status"] = "OOM"
    except Exception as error:
        receipt.update(status="ERROR", error_type=type(error).__name__)
        raise
    finally:
        write_receipt(target, receipt)
    return receipt
