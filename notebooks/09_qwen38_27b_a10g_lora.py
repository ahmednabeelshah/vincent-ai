# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 09 - Qwen3.8-27B high-rank LoRA on A10G (Jarvis brain)
# MAGIC Extreme GPU optimization, no quality compromise: 4-bit NF4 base + BF16 compute,
# MAGIC flash-attention-2, gradient checkpointing, packing, fused AdamW, TF32, r=128 LoRA.
# MAGIC Ends with merge_and_unload -> standalone merged model on Volume (local-use ready).
# MAGIC Safety: DRY_RUN=true default (plan/preflight only). Set false only on GPU cluster.

# COMMAND ----------
# MAGIC %pip install -q torch transformers peft accelerate bitsandbytes datasets trl flash-attn --no-build-isolation

# COMMAND ----------
dbutils.library.restartPython()

# COMMAND ----------
import json, os
DRY_RUN = os.environ.get("DRY_RUN", "true").lower() == "true"
import torch
print("cuda:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU",
      "| DRY_RUN:", DRY_RUN)
assert DRY_RUN or torch.cuda.is_available(), "GPU cluster required (A10G)"

# COMMAND ----------
CFG = {
    "base": "Qwen/Qwen3.8-27B",  # verify exact HF id before download
    "data": "/Volumes/workspace/default/vincent_checkpoint_sync/jarvis_sft/accepted.jsonl",
    "out": "/Volumes/workspace/default/vincent_checkpoint_sync/jarvis_sft/runs/lora_v1",
    "merged": "/Volumes/workspace/default/vincent_checkpoint_sync/jarvis_sft/merged_v1",
    "r": 128, "alpha": 256, "max_len": 4096, "micro_batch": 2, "accum": 8,
    "lr": 1e-4, "steps": 3000,
}
print(json.dumps(CFG, indent=1))
if DRY_RUN:
    print("DRY_RUN: preflight only. Attach A10G, set DRY_RUN=false to train.")

# COMMAND ----------
if not DRY_RUN:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(CFG["base"])
    model = AutoModelForCausalLM.from_pretrained(
        CFG["base"], quantization_config=bnb, dtype=torch.bfloat16,
        attn_implementation="flash_attention_2", device_map="auto")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=CFG["r"], lora_alpha=CFG["alpha"], lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    ds = load_dataset("json", data_files=CFG["data"], split="train")
    trainer = SFTTrainer(model=model, train_dataset=ds, args=SFTConfig(
        output_dir=CFG["out"], max_steps=CFG["steps"],
        per_device_train_batch_size=CFG["micro_batch"],
        gradient_accumulation_steps=CFG["accum"],
        learning_rate=CFG["lr"], lr_scheduler_type="cosine", warmup_ratio=0.03,
        bf16=True, tf32=True, optim="adamw_torch_fused", max_grad_norm=1.0,
        logging_steps=10, save_steps=250, save_total_limit=3,
        packing=True, max_length=CFG["max_len"], group_by_length=True,
        dataloader_num_workers=4, report_to=[]))
    trainer.train()
    trainer.save_model(CFG["out"] + "/adapter")
    print("adapter saved:", CFG["out"] + "/adapter")

# COMMAND ----------
# Merge step (separate cell: reload base BF16 on GPU/CPU RAM, merge, save standalone)
# from peft import PeftModel
# base = AutoModelForCausalLM.from_pretrained(CFG["base"], dtype=torch.bfloat16, device_map="auto")
# merged = PeftModel.from_pretrained(base, CFG["out"] + "/adapter").merge_and_unload()
# merged.save_pretrained(CFG["merged"]); tok.save_pretrained(CFG["merged"])
