"""Hugging Face / PEFT adapters: run the SAME tested algorithms (algos.py) and Trainer on real causal LMs (Qwen3 etc.).

  HFLogits   nn.Module wrapper so `model(ids) -> logits` (what algos expect) for any HF causal LM.
  HFCodec    tokenizer-backed collate()/generate() (chat template optional, right-pad, completion-only loss mask).
  load_model load base weights (bf16 / 4-bit NF4 via bitsandbytes on GPU), gradient checkpointing, attach LoRA via peft.
  preflight  refuse to start if the memory estimator says the plan cannot fit the GPU (fail early, spend no credits).
The whole path is exercised on CPU in tests/test_hf_pipeline.py with a tiny random Qwen3 (no download).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .estimator import SPECS, TrainPlan, estimate_memory, estimate_time


class HFLogits(nn.Module):
    def __init__(self, hf_model):
        super().__init__()
        self.hf = hf_model
        self.aux_loss = torch.zeros(())

    def forward(self, ids):
        return self.hf(input_ids=ids, use_cache=False).logits


class SequenceTooLong(ValueError):
    pass


class HFCodec:
    def __init__(self, tokenizer, max_len: int = 2048, chat: bool = True, system: Optional[str] = None,
                 overflow: str = "error"):
        """overflow: what collate does when prompt + completion + EOS exceeds max_len.
          "error"           raise SequenceTooLong (default: never train on a silently cut answer; drop rows upstream
                            with filter_pairs)
          "truncate_prompt" keep the whole completion + EOS and LEFT-truncate the prompt; still raises if the
                            completion alone does not fit."""
        if overflow not in ("error", "truncate_prompt"):
            raise ValueError(f"overflow must be 'error' or 'truncate_prompt', not {overflow!r}")
        self.tok, self.max_len, self.chat, self.system, self.overflow = tokenizer, max_len, chat, system, overflow
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.collate = self._collate
        self.generate = self._generate

    def n_tokens(self, text: str) -> int:
        """Completion length in tokens (re-encoded; used by grpo_loss to detect rollouts truncated at max_new)."""
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _prompt_ids(self, prompt: str) -> List[int]:
        if self.chat and getattr(self.tok, "chat_template", None):
            msgs = ([{"role": "system", "content": self.system}] if self.system else []) + [{"role": "user", "content": prompt}]
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return self.tok(text, add_special_tokens=False)["input_ids"]
        return self.tok(prompt, add_special_tokens=True)["input_ids"]

    def _completion_ids(self, completion: str) -> List[int]:
        """Completion tokens + exactly ONE EOS (a completion that already ends in the EOS text is not doubled)."""
        ci = list(self.tok(completion, add_special_tokens=False)["input_ids"])
        while ci and ci[-1] == self.tok.eos_token_id:
            ci.pop()
        return ci + [self.tok.eos_token_id]

    def fits(self, prompt: str, completion: str) -> bool:
        return len(self._prompt_ids(prompt)) + len(self._completion_ids(completion)) <= self.max_len

    def filter_pairs(self, pairs: Sequence[Tuple[str, str]]) -> Tuple[List[Tuple[str, str]], List[int]]:
        """Explicitly drop rows whose prompt + completion + EOS exceed max_len. Returns (kept, dropped indices)."""
        kept, dropped = [], []
        for i, (p, c) in enumerate(pairs):
            if self.fits(p, c):
                kept.append((p, c))
            else:
                dropped.append(i)
        return kept, dropped

    def _collate(self, pairs: Sequence[Tuple[str, str]]):
        rows = []
        for n, (p, c) in enumerate(pairs):
            pi, ci = self._prompt_ids(p), self._completion_ids(c)
            if len(pi) + len(ci) > self.max_len:
                if self.overflow == "error" or len(ci) >= self.max_len:
                    raise SequenceTooLong(f"row {n}: prompt {len(pi)} + completion {len(ci)} tokens > max_len {self.max_len}; "
                                          "drop it with HFCodec.filter_pairs (a truncated answer would train on a cut label)")
                pi = pi[len(pi) + len(ci) - self.max_len:]
            rows.append((pi + ci, len(pi)))
        L = max(len(i) for i, _ in rows)
        ids = torch.full((len(rows), L), self.tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros(len(rows), L)
        for r, (i, pl) in enumerate(rows):
            ids[r, :len(i)] = torch.tensor(i)
            mask[r, pl:len(i)] = 1
        return ids, mask

    @torch.no_grad()
    def _generate(self, model, prompts: Sequence[str], max_new: int = 256, temperature: float = 0.0, n: int = 1, gen=None) -> List[List[str]]:
        hf = model.hf if isinstance(model, HFLogits) else model
        was = hf.training
        hf.eval()
        enc = [self._prompt_ids(p) for p in prompts]
        L = max(len(e) for e in enc)
        ids = torch.full((len(enc), L), self.tok.pad_token_id, dtype=torch.long)
        att = torch.zeros(len(enc), L, dtype=torch.long)
        for i, e in enumerate(enc):                               # left padding for batched generation
            ids[i, L - len(e):] = torch.tensor(e)
            att[i, L - len(e):] = 1
        dev = next(hf.parameters()).device
        kw = dict(max_new_tokens=max_new, num_return_sequences=n, pad_token_id=self.tok.pad_token_id, do_sample=temperature > 0)
        if temperature > 0:
            kw.update(temperature=temperature, top_k=0, top_p=1.0)
        out = hf.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), **kw)[:, L:]
        texts = [self.tok.decode(o, skip_special_tokens=True) for o in out]
        hf.train(was)
        return [texts[i * n:(i + 1) * n] for i in range(len(prompts))]


@dataclass
class HFTrainConfig:
    base_model: str = "Qwen/Qwen3-32B"
    spec: str = "Qwen3-32B"                  # key in estimator.SPECS for preflight
    method: str = "qlora"                    # full | lora | qlora
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_targets: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    max_len: int = 4096
    micro_batch: int = 1
    grad_ckpt: bool = True
    precision: str = "bf16"
    vram_gb: float = 96.0
    attn_impl: str = "sdpa"


def preflight(cfg: HFTrainConfig, tokens: float = 0.0) -> Dict[str, Any]:
    plan = TrainPlan(method=cfg.method, seq_len=cfg.max_len, micro_batch=cfg.micro_batch, grad_ckpt=cfg.grad_ckpt, lora_r=cfg.lora_r)
    mem = estimate_memory(SPECS[cfg.spec], plan, cfg.vram_gb)
    if not mem["fits"]:
        raise MemoryError(f"plan does not fit {cfg.vram_gb} GB: estimated {mem['gb']['total']} GB. Reduce max_len/micro_batch or use qlora.")
    return {"memory": mem, "time": estimate_time(SPECS[cfg.spec], plan, tokens) if tokens else None}


def load_model(cfg: HFTrainConfig, device_map: Any = "auto", trust_remote_code: bool = False):
    """Returns (HFLogits-wrapped model with trainable LoRA params, tokenizer). GPU path uses bitsandbytes for qlora."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=trust_remote_code)
    kw: Dict[str, Any] = dict(trust_remote_code=trust_remote_code, attn_implementation=cfg.attn_impl)
    if cfg.method == "qlora":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = device_map
    else:
        kw["torch_dtype"] = torch.bfloat16 if cfg.precision == "bf16" else torch.float32
        kw["device_map"] = device_map
    hf = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kw)
    return wrap(hf, cfg), tok


def wrap(hf, cfg: HFTrainConfig) -> HFLogits:
    if cfg.grad_ckpt:
        hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(hf, "enable_input_require_grads"):
            hf.enable_input_require_grads()
    if cfg.method in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if cfg.method == "qlora":
            hf = prepare_model_for_kbit_training(hf, use_gradient_checkpointing=cfg.grad_ckpt)
        hf = get_peft_model(hf, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                           target_modules=cfg.lora_targets, task_type="CAUSAL_LM"))
    return HFLogits(hf)
