"""Locked V9B state accounting; mirrored in standalone research notebooks."""
from __future__ import annotations

import math


def compute_semantic_counts(tensor_shapes: dict[str, tuple[list[int], str]]) -> tuple[dict[str, int], int, int]:
    """Count native coefficients and paired INT8 scales without changing locked totals.

    The native graph declares branch_scale as a scalar F32 Parameter. Quantization
    metadata is exclusively a validated F32 scale paired with an I8 weight_q
    buffer of the same member. Unrecognized suffixes/pairs fail closed.
    """
    trainable = frozen = scale_meta = 0
    for k, (sh, dt) in tensor_shapes.items():
        n = math.prod(sh)
        if k.endswith("_q"):
            pair = tensor_shapes.get(k[:-2] + "_scale")
            expected_scale = [sh[0]] if len(sh) == 2 else [1]
            if (dt != "I8" or len(sh) not in (1, 2) or any(d <= 0 for d in sh)
                    or pair is None or list(pair[0]) != expected_scale or pair[1] != "F32"):
                raise ValueError(f"Invalid or missing quantization pair: {k}")
            frozen += n
        elif k.endswith(".branch_scale"):
            if dt != "F32" or len(sh) != 0 or k[:-6] + "_q" in tensor_shapes:
                raise ValueError(f"Invalid native branch scale parameter: {k}")
            trainable += n
        elif k.endswith("_scale"):
            mate = tensor_shapes.get(k[:-6] + "_q")
            if mate is None or mate[1] != "I8":
                raise ValueError(f"Unpaired quantization scale: {k}")
            scale_meta += n
        else:
            trainable += n
    return {"total": trainable + frozen, "trainable": trainable, "frozen": frozen}, scale_meta, trainable + frozen + scale_meta
