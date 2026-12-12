"""Experimental same-length batched reference loss, with existing scalar head math.

No changes to training, the frozen split, or promotion criteria. Requires
hardware parity and memory validation before integration in a production run.
"""
from collections import defaultdict
import math

import torch

from .v5_offload import supervised_head_loss


def eval_same_length_losses(runtime, model, encoded, *, max_batch_size=2):
    """encoded: iterable of (input_ids, labels), unpadded independent documents."""
    if type(max_batch_size) is not int or not 1 <= max_batch_size <= 4:
        raise ValueError("max_batch_size must be between 1 and 4")
    runtime._same_model(model)
    model.eval()
    groups = defaultdict(list)
    encoded = list(encoded)
    for index, (ids, labels) in enumerate(encoded):
        if not ids or len(ids) != len(labels) or len(ids) > runtime.max_gen_seq:
            raise RuntimeError("invalid sequence or unchanged recipe limit exceeded")
        if not any(int(t) != -100 for t in labels[1:]):
            raise RuntimeError("no supervised tokens")
        groups[len(ids)].append((index, ids, labels))
    outputs = [None] * len(encoded)
    with torch.no_grad():
        for entries in groups.values():
            for start in range(0, len(entries), max_batch_size):
                batch = entries[start:start+max_batch_size]
                runtime.guard()
                runtime.host_check(2 * 1024**3)
                x = torch.tensor([ids for _, ids, _ in batch], dtype=torch.long, device=runtime.device)
                y = torch.tensor([labels for _, _, labels in batch], dtype=torch.long, device=runtime.device)
                if runtime.loss_impl == "full":
                    # Full vocabulary logits are intentionally kept scalar to
                    # avoid multiplying the original host memory requirement.
                    for index, ids, labels in batch:
                        outputs[index] = runtime.v5_eval_loss(model, ids, labels)
                    del x, y
                    continue
                if runtime.loss_impl != "chunked":
                    raise RuntimeError("unknown loss implementation")
                base = model.get_base_model() if hasattr(model, "get_base_model") else model
                out = base.get_decoder()(input_ids=x, use_cache=False, return_dict=True)
                hidden = out.last_hidden_state
                del out
                for j, (index, _, _) in enumerate(batch):
                    runtime.guard()
                    runtime.host_check()
                    value = float(supervised_head_loss(hidden[j:j+1], y[j:j+1],
                                                       runtime.head.weight, runtime.loss_chunk_tokens))
                    if not math.isfinite(value):
                        raise RuntimeError("nonfinite validation loss")
                    outputs[index] = value
                del hidden, x, y
                runtime.guard()
    return outputs
