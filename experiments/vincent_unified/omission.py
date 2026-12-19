"""Exact suffix replay for leave-one-bank-out on the native eval graph.

Cache only for this prefix and forward. No training or persistent model hooks.
"""
from contextlib import ExitStack, contextmanager
import torch
from experiments.v9b_engine.resources import require


@contextmanager
def replay(peer, saved):
    require("forward" not in vars(peer), "pre-existing override")
    def call(x):
        require(torch.equal(x, saved[0]), "bank input drift")
        return saved[1]
    peer.forward = call
    try:
        yield
    finally:
        del peer.forward


@torch.inference_mode()
def omissions(model, ids, names, guard, *, fast):
    require(not model.training and len(set(names)) == len(names)
            and set(names) <= set(model.peer_ids), "native eval only")
    if not fast:
        for name in names:
            guard()
            yield model(ids, omit_peer=name)["logits"]
        return
    starts, cache = {}, {}
    with ExitStack() as hooks:
        for layer in model.layers:
            def save_input(mod, args):
                starts[mod] = args[0]
            hooks.callback(layer.register_forward_pre_hook(save_input).remove)
            for p in layer.peers:
                def save_bank(mod, args, out):
                    cache[mod] = (args[0], out)
                hooks.callback(p.register_forward_hook(save_bank).remove)
        guard()
        model(ids)
    require(len(cache) == len(model.peer_ids), "inactive bank")
    for name in names:
        guard()
        k, = [i for i, l in enumerate(model.layers) if name in l.peer_ids]
        layer = model.layers[k]
        # Before k the graph is unchanged. In k the attention, normalization
        # and gate order remain native. Only the other banks see identical x.
        with ExitStack() as stack:
            for p in layer.peers:
                stack.enter_context(replay(p, cache[p]))
            h, _, _ = layer(starts[layer], omit_peer=name)
        for i in range(k+1, len(model.layers)):
            h, _, _ = model.layers[i](h, omit_peer=name)
        yield model.lm_head(model.final_norm(h))
