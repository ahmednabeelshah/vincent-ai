"""Experimental no-padding greedy batching for the V5/V7 offload runtime.

Not enabled by the locked training notebook. Compare to scalar decoding on
non-test validation prompts on the actual hardware before activating.
"""
from collections import defaultdict
import time

import torch


def generate_same_length_batches(runtime, model, tokenizer, message_batches,
                                 max_new_tokens=256, *, max_batch_size=2):
    """Greedy KV-cache generation; exact-length buckets avoid padding changes.

    Preserve input order and per-item EOS. Bound batch size, keep the existing
    runtime memory guards, and fail closed on timeout or missing KV cache.
    No automatic OOM retry, quantization change, or relaxed quality gate.
    """
    if type(max_batch_size) is not int or not 1 <= max_batch_size <= 4:
        raise ValueError("max_batch_size must be between 1 and 4")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    runtime._same_model(model)
    runtime.guard()
    runtime.host_check(2 * 1024**3)
    model.eval()
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    groups = defaultdict(list)
    for index, messages in enumerate(message_batches):
        prefix = tokenizer.apply_chat_template(list(messages), tokenize=True,
                                               add_generation_prompt=True,
                                               enable_thinking=False, return_dict=False)
        if not isinstance(prefix, list) or not prefix or not all(type(x) is int for x in prefix):
            raise RuntimeError("unexpected tokenizer output")
        if len(prefix) >= runtime.max_gen_seq:
            raise RuntimeError("prompt exceeds unchanged recipe limit")
        groups[len(prefix)].append((index, prefix))
    outputs = [None] * len(message_batches)
    with torch.no_grad():
        for length, entries in groups.items():
            limit = min(max_new_tokens, runtime.max_gen_seq - length)
            for start in range(0, len(entries), max_batch_size):
                batch = entries[start:start + max_batch_size]
                runtime.guard()
                runtime.host_check(2 * 1024**3)
                next_input = torch.tensor([p for _, p in batch], dtype=torch.long,
                                          device=runtime.device)
                past = None
                generated = [[] for _ in batch]
                finished = [False] * len(batch)
                begun = time.perf_counter()
                for _ in range(limit):
                    runtime.guard()
                    runtime.host_check()
                    if time.perf_counter() - begun > runtime.step_timeout_s:
                        raise RuntimeError("batched generation timeout; batch not recorded")
                    result = model(input_ids=next_input, past_key_values=past,
                                   use_cache=True, return_dict=True, logits_to_keep=1)
                    if result.past_key_values is None:
                        raise RuntimeError("generation cache missing")
                    past = result.past_key_values
                    tokens = result.logits[:, -1].argmax(dim=-1).tolist()
                    del result
                    for i, token in enumerate(tokens):
                        if not finished[i]:
                            generated[i].append(token)
                            finished[i] = token in eos_ids
                    runtime.guard()
                    runtime.host_check()
                    if time.perf_counter() - begun > runtime.step_timeout_s:
                        raise RuntimeError("batched generation timeout; batch not recorded")
                    if all(finished):
                        break
                    next_input = torch.tensor(tokens, dtype=torch.long,
                                              device=runtime.device).unsqueeze(1)
                del past, next_input
                for (index, _), tokens in zip(batch, generated):
                    outputs[index] = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    return outputs
