"""Opt-in native execution experiments. No global patches or frozen cache reuse."""
import torch
from torch.utils.checkpoint import checkpoint
from experiments.v9b_engine.resources import require


def rematerialized_loss(model, x, y):
    """Reference order, with a differentiable boundary for frozen embeddings.

    Reentrant checkpointing silently drops parameter gradients when all inputs
    are frozen. Skip checkpointing until a trainable path is reached. A leaf
    at this boundary does not reconnect any frozen predecessor.
    """
    require(model.training and x.shape == y.shape and x.ndim == 2 and
            1 < x.shape[1] <= model.max_seq_len, "sequence")
    h = model.embed(x)
    aux = h.new_zeros(())
    for layer in model.layers:
        def call(state, layer=layer):
            z, loss, _ = layer(state)
            return z, loss
        if not h.requires_grad and any(p.requires_grad for p in layer.parameters()):
            h = h.detach().requires_grad_()
        if h.requires_grad:
            h, loss = checkpoint(call, h, use_reentrant=True, preserve_rng_state=True)
        else:
            h, loss = call(h)
        aux = aux+loss
    logits = model.lm_head(model.final_norm(h))
    ce = torch.nn.functional.cross_entropy(logits[:, :-1].contiguous().view(-1,model.vocab_size),
                                            y[:,1:].contiguous().view(-1), ignore_index=-100)
    return ce + .01*(aux/max(len(model.layers),1))


@torch.inference_mode()
def tail_prefill(model, ids, rows=16):
    """Candidate for equal-length unpadded prefixes only. Never used for scoring."""
    require(not model.training and ids.ndim == 2 and 0 < ids.size(1) <= model.max_seq_len
            and type(rows) is int and rows >= 1, "prefill shape")
    h = model.embed(ids)
    for layer in model.layers:
        h, _, _ = layer(h)
    h = model.final_norm(h)
    return model.lm_head(h[:, -rows:].contiguous())[:, -1].clone()
