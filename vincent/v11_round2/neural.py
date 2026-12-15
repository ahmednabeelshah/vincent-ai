"""Bounded on-policy RLOO and supervised updates on VincentNativeLM."""

from collections import Counter
from dataclasses import dataclass
import copy
import math
import re

import torch
from torch.nn import functional as F

from vincent.neural_fusion.v11_distillation import _collate_distilled_batch, v11_distillation_loss
from vincent.neural_fusion.v11_trainer import estimate_v11_training_memory, host_memory
from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM
from .benchmark import OUTPUT, verify


class WorkLimit(RuntimeError):
    """The neural pass would exceed the remaining invocation or work allowance."""


@dataclass
class WorkMeter:
    cap: int
    budget: object = None
    reserve: float = 5
    used: int = 0
    forward_calls: int = 0
    input_positions: int = 0
    backward_sequences: int = 0
    generated_tokens: int = 0
    verifications: int = 0

    def charge(self, length, *, gradient=False):
        # A proxy for dense and quadratic attention work on the same model.
        # One gradient forward/backward costs three forward-equivalent passes.
        cost = (128 * length + length**2) * (3 if gradient else 1)
        if self.budget is not None and self.budget.remaining() <= self.reserve:
            raise WorkLimit("invocation")
        if self.used + cost > self.cap:
            raise WorkLimit("work")
        self.used += cost
        self.input_positions += length
        self.forward_calls += 1
        self.backward_sequences += int(gradient)

    def counters(self):
        return {key: getattr(self, key) for key in (
            "used", "forward_calls", "input_positions", "backward_sequences",
            "generated_tokens", "verifications",
        )}


@dataclass(frozen=True)
class Settings:
    max_context: int = 256
    max_new_tokens: int = 16
    group: int = 4
    learning_rate: float = 0.002
    kl_beta: float = 0.05
    replay_weight: float = 0.20
    clip: float = 1.0
    temperature: float = 1.0
    train_head: bool = False

    def __post_init__(self):
        if (type(self.max_context) is not int or not 32 <= self.max_context <= 4096
                or type(self.max_new_tokens) is not int or not 1 <= self.max_new_tokens <= 128
                or type(self.group) is not int or not 2 <= self.group <= 8
                or type(self.train_head) is not bool):
            raise ValueError("invalid native research bounds")
        for value, lo, hi in ((self.learning_rate, 1e-7, .05), (self.kl_beta, 1e-4, 2),
                              (self.replay_weight, 0, 1), (self.clip, .01, 10),
                              (self.temperature, .25, 2)):
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError("invalid native optimizer setting")


def trainable_names(model, settings):
    last = len(model.layers) - 1
    names = {"final_norm.weight", f"layers.{last}.attn.o_proj.weight"}
    if settings.train_head:
        names.add("lm_head.weight")
    return names


def preflight(model, settings, device, memory_cap_gib):
    if (not isinstance(model, VincentNativeLM) or model.config.get("source_backbone") is not None
            or not 0 < memory_cap_gib <= 256 or settings.max_context > model.max_seq_len
            or device not in ("cpu", "cuda")):
        raise ValueError("invalid native model or hardware bounds")
    if not trainable_names(model, settings) <= dict(model.named_parameters()).keys():
        raise ValueError("native trainable tensor contract changed")
    frozen = tuple(name for name, _ in model.named_parameters() if name not in trainable_names(model, settings))
    estimate = estimate_v11_training_memory(
        model, batch_size=1, seq_len=settings.max_context, has_replay=True,
        frozen_substrings=frozen, safety_factor=1.30,
    )
    # Native peers can dequantize on each pass and retain dequantized weights for
    # backpropagation through the last attention projection.
    dequantized = sum(b.numel() * 4 for b in model.buffers() if b.dtype == torch.int8)
    # Account for allocator/workspace slack and separately cap host copies and
    # optimizer resume tensors even when computation is on CUDA.
    estimate["dequantization_workspace_bytes"] = dequantized
    estimate["estimated_total_bytes"] += dequantized + 64 * 1024**2
    cap = int(memory_cap_gib * 1024**3)
    host = host_memory()["visible_headroom_bytes"]
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("reviewed CUDA experiment requires one visible accelerator")
        free, total = torch.cuda.mem_get_info()
        cap = min(cap, int(.9 * free), int(.9 * total))
    elif host is not None:
        cap = min(cap, int(.9 * host))
    host_extra = estimate["parent_bytes"] + 2 * estimate["optimizer_and_grad_bytes"]
    if estimate["estimated_total_bytes"] > cap or (host is not None and host_extra > .9 * host):
        raise MemoryError("native research memory preflight exceeded visible headroom")
    return {**estimate, "effective_cap_bytes": cap, "host_extra_bytes": host_extra,
            "allocator_implementation": str(torch.__version__), "measured_peak": None}


@dataclass(frozen=True)
class Completion:
    tokens: tuple[int, ...]
    text: str
    confidence: float
    complete: bool


def rloo_advantages(rewards):
    if len(rewards) < 2:
        raise ValueError("RLOO requires at least two independent draws")
    total = sum(rewards)
    return tuple(r - (total - r) / (len(rewards) - 1) for r in rewards)


def rollout_loss(log_policy, log_parent, actions, advantage, beta):
    """Score-function reward loss plus exact local forward KL.

    A rollout is sampled once from the very distribution differentiated here.
    KL is evaluated at detached sampled prefixes, averaged across their tokens.
    No off-policy ratio or repeated policy epochs are used.
    """
    selected = log_policy.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    kl = (log_policy.exp() * (log_policy - log_parent.detach())).sum(-1).mean()
    return -float(advantage) * selected.sum() + beta * kl


class NativePolicy:
    def __init__(self, model, tokenizer, settings, device, memory_cap_gib):
        self.memory = preflight(model, settings, device, memory_cap_gib)
        if (tokenizer.vocab_size != model.vocab_size
                or any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters())):
            raise ValueError("expected a restored CPU FP32 model and matching tokenizer")
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.settings = settings
        self.device = torch.device(device)
        self.tokenizer = tokenizer
        self.parent = copy.deepcopy(model).to(self.device).eval().requires_grad_(False)
        self.student = copy.deepcopy(model).to(self.device).eval()
        names = trainable_names(model, settings)
        self.trainable = {}
        for name, p in self.student.named_parameters():
            p.requires_grad_(name in names)
            if name in names:
                self.trainable[name] = p
        self.optimizer = torch.optim.AdamW(self.trainable.values(), lr=settings.learning_rate,
                                           weight_decay=0.0, foreach=False)
        self.stop = tokenizer.special_to_id["<|vincent_end|>"]
        self.eos = tokenizer.eos_token_id
        self.binary = tuple((tokenizer.encode(i)[0]) for i in ("0", "1"))
        if any(tokenizer.encode(i) != [token] for i, token in zip(("0", "1"), self.binary)):
            raise ValueError("binary response requires one token per digit")

    def prefix(self, prompt):
        if (not isinstance(prompt, str) or not 0 < len(prompt) <= 1500
                or any(token in prompt for token in self.tokenizer.special_tokens)):
            raise ValueError("invalid or ambiguous model prompt")
        rendered = self.tokenizer.render_chat([{"role": "user", "content": prompt}], add_generation_prompt=True)
        prefix = self.tokenizer.encode(rendered)
        if len(prefix) + self.settings.max_new_tokens > self.settings.max_context:
            raise ValueError("prompt exceeds untruncated context")
        return prefix

    def _ids(self, tokens):
        return torch.tensor([tokens], dtype=torch.long, device=self.device)

    def _support(self, prompt):
        # These options are fixed by the public output grammar across all splits.
        return self.binary if prompt.endswith(OUTPUT[1]) else None

    def _log_probs(self, logits, support, temperature):
        if support is not None:
            logits = logits[..., list(support)]
        return F.log_softmax(logits.float() / temperature, dim=-1)

    @torch.no_grad()
    def generate(self, prompt, meter, rng, *, greedy=False, token_limit=None):
        prefix = self.prefix(prompt)
        support = self._support(prompt)
        limit = self.settings.max_new_tokens if token_limit is None else token_limit
        if not 1 <= limit <= self.settings.max_new_tokens:
            raise ValueError("invalid generation limit")
        tokens = []
        log_probs = []
        complete = False
        for _ in range(1 if support else limit):
            meter.charge(len(prefix) + len(tokens))
            logits = self.student(self._ids(prefix + tokens))["logits"][0, -1]
            log_prob = self._log_probs(logits, support, self.settings.temperature)
            if not torch.isfinite(log_prob).all().item():
                raise FloatingPointError("nonfinite policy distribution")
            j = int(log_prob.argmax() if greedy else torch.multinomial(log_prob.exp(), 1, generator=rng))
            token = support[j] if support is not None else j
            tokens.append(token)
            log_probs.append(float(log_prob[j]))
            meter.generated_tokens += 1
            if support is not None or token in (self.eos, self.stop):
                complete = True
                break
        # Preserve unexpected control markers. Strict verifiers will reject them.
        text = self.tokenizer.decode(tokens[:-1] if tokens[-1] in (self.eos, self.stop) else tokens)
        return Completion(tuple(tokens), text, math.exp(sum(log_probs) / len(log_probs)), complete)

    def reward(self, task, outcome, meter):
        meter.verifications += 1
        return outcome.complete and verify(task, outcome.text)

    def _sequence(self, prompt, tokens, meter, *, reference, temperature, constrained=True):
        prefix = self.prefix(prompt)
        support = self._support(prompt) if constrained else None
        seq = self._ids(prefix + list(tokens[:-1]))
        if seq.shape[1] > self.settings.max_context:
            raise ValueError("training sequence exceeds context")
        meter.charge(seq.shape[1], gradient=True)
        logits = self.student(seq)["logits"][0, len(prefix) - 1:]
        student = self._log_probs(logits, support, temperature)
        target = [support.index(t) for t in tokens] if support is not None else tokens
        actions = self._ids(target)[0]
        parent = None
        if reference:
            meter.charge(seq.shape[1])
            with torch.no_grad():
                logits = self.parent(seq)["logits"][0, len(prefix) - 1:]
                parent = self._log_probs(logits, support, temperature)
        return student, parent, actions

    def _tokens(self, prompt, answer):
        tokens = self.tokenizer.encode(answer.strip())
        tokens.extend((self.stop, self.eos))
        if not 1 <= len(tokens) <= self.settings.max_context - len(self.prefix(prompt)) + 1:
            raise ValueError("invalid supervised answer length")
        return tokens

    def _ce(self, task, answer, meter, *, anchor=False):
        p, parent, actions = self._sequence(task.prompt, self._tokens(task.prompt, answer), meter,
                                             reference=anchor, temperature=1.0, constrained=False)
        ce = F.nll_loss(p, actions)
        if anchor:
            ce = ce + self.settings.kl_beta * (parent.exp() * (parent - p)).sum(-1).mean()
        return ce

    def _backward(self, loss):
        if loss.ndim != 0 or not torch.isfinite(loss.detach()).item():
            raise FloatingPointError("nonfinite native learning objective")
        loss.backward()
        return float(loss.detach())

    def update(self, method, task, meter, rng, *, replay=None, distilled=None, cache=None):
        self.optimizer.zero_grad(set_to_none=True)
        stats = {"method": method, "updated": False, "rewards": [], "added": False}
        try:
            if method in ("rlvr", "self_train"):
                outcomes = [self.generate(task.prompt, meter, rng) for _ in range(self.settings.group)]
                rewards = [int(self.reward(task, out, meter)) for out in outcomes]
                stats["rewards"] = rewards
                if method == "rlvr":
                    stats["loss"] = 0.0
                    for out, adv in zip(outcomes, rloo_advantages(rewards)):
                        student, parent, actions = self._sequence(
                            task.prompt, out.tokens, meter, reference=True, temperature=self.settings.temperature,
                        )
                        loss = rollout_loss(student, parent, actions, adv, self.settings.kl_beta)
                        stats["loss"] += self._backward(loss / len(outcomes))
                else:
                    # Only the training allowlist can enter replay. Equivalent
                    # responses to the same task occupy one slot.
                    agreed = Counter(out.text.strip() for out, ok in zip(outcomes, rewards) if ok)
                    if cache is None:
                        raise ValueError("self-training requires a training-only evidence cache")
                    if agreed and task.task_id not in cache and len(cache) < 2048:
                        candidate = max(agreed, key=agreed.get)
                        if verify(task, candidate):
                            stats["candidate"] = candidate
                    answer = stats.get("candidate", cache.get(task.task_id))
                    if answer is None:
                        return stats
                    if not verify(task, answer):
                        raise ValueError("cached self-training response did not verify")
                    stats["loss"] = self._backward(self._ce(task, answer, meter))
            elif method == "distill":
                if distilled is None:
                    raise ValueError("distillation requires a verified multi-teacher row")
                row, cfg = distilled
                if (row.prompt != task.prompt or row.split != "train" or len(row.active_teachers) < 2
                        or not verify(task, row.target_response) or len(row.input_ids) > self.settings.max_context):
                    raise ValueError("invalid fused training row")
                batch = _collate_distilled_batch([row], self.tokenizer.pad_token_id, self.device, {})
                meter.charge(len(row.input_ids), gradient=True)
                logits = self.student(batch["input_ids"])
                loss, metrics = v11_distillation_loss(
                    logits, batch["labels"], batch["kd_ids"], batch["kd_probs"], batch["kd_weights"], config=cfg,
                )
                stats["loss"] = self._backward(loss)
                stats["kd_kl"] = metrics["kd_kl"]
            elif method == "sft":
                if not verify(task, task.gold):
                    raise ValueError("invalid supervised reference")
                stats["loss"] = self._backward(self._ce(task, task.gold, meter))
            else:
                raise ValueError("unknown training stage")
            if replay is not None and self.settings.replay_weight:
                loss = self._ce(replay, replay.gold, meter, anchor=True)
                stats["replay_loss"] = self._backward(self.settings.replay_weight * loss)
            stats["gradient_norm"] = float(torch.nn.utils.clip_grad_norm_(
                self.trainable.values(), self.settings.clip, error_if_nonfinite=True,
            ))
            self.optimizer.step()
            if not all(torch.isfinite(p).all().item() for p in self.trainable.values()):
                raise FloatingPointError("nonfinite candidate parameters")
            if "candidate" in stats:
                cache[task.task_id] = stats.pop("candidate")
                stats["added"] = True
            stats["updated"] = True
            return stats
        finally:
            self.optimizer.zero_grad(set_to_none=True)


def prompt_difficulty(prompt):
    """Reusable prompt-only complexity prior, independent of verifier metadata."""
    operators = len(re.findall(r"\b(?:then|after|before|square|cube|divide|discount|xor|if|divisible)\b", prompt.lower()))
    return min(4, 1 + operators // 2 + int(len(prompt) > 125))
