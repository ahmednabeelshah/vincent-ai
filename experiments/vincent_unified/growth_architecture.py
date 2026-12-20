"""Pure architecture descriptors and conservative pre-allocation accounting.

An overlay never changes the base model's dimensions, peer ordering or
checkpoint schema. Width here is internal feed-forward width, not d_model.
"""
from __future__ import annotations

KINDS = {"readout", "width", "depth", "experts", "global_width"}
ARCH_FIELDS = {"width", "heads", "layers", "parameter_coefficients",
               "persistent_coefficients", "max_added_parameters"}
GLOBAL_ARCH_FIELDS = ARCH_FIELDS | {"head_dim", "kv_latent_dim", "vocab_size",
                                    "router_width_total", "peer_in_features",
                                    "peer_out_features", "peer_branch_norms"}
SPEC_FIELDS = {"kind", "layer", "size"}


def integer(x, low, high):
    return type(x) is int and low <= x <= high


def architecture(value):
    if type(value) is not dict or set(value) not in (ARCH_FIELDS, GLOBAL_ARCH_FIELDS):
        raise ValueError("INVALID_ARCHITECTURE")
    a = dict(value)
    if not (integer(a["width"], 1, 2**20) and
            integer(a["heads"], 1, a["width"]) and a["width"] % a["heads"] == 0 and
            integer(a["layers"], 1, 1024) and
            integer(a["parameter_coefficients"], 1, 2**53) and
            integer(a["persistent_coefficients"], 0, 2**53) and
            integer(a["max_added_parameters"], 1, 2**53)):
        raise ValueError("INVALID_ARCHITECTURE")
    if set(a) == GLOBAL_ARCH_FIELDS and not (
        integer(a["head_dim"],1,a["width"]) and a["width"]==a["heads"]*a["head_dim"] and
        integer(a["kv_latent_dim"],1,2**20) and integer(a["vocab_size"],1,2**24) and
        integer(a["router_width_total"],1,2**20) and integer(a["peer_in_features"],1,2**53) and
        integer(a["peer_out_features"],1,2**53) and integer(a["peer_branch_norms"],1,2**20)):
        raise ValueError("INVALID_GLOBAL_ARCHITECTURE_INVENTORY")
    return a


def spec(value, arch):
    a = architecture(arch)
    if type(value) is not dict or set(value) != SPEC_FIELDS or not isinstance(value["kind"],str) or value["kind"] not in KINDS:
        raise ValueError("INVALID_GROWTH_SPEC")
    g = dict(value)
    if g["kind"] == "readout":
        valid = type(g["layer"]) is int and g["layer"] == -1 and integer(g["size"], 1, a["width"])
    elif g["kind"] == "width":
        valid = integer(g["layer"], 0, a["layers"]-1) and integer(g["size"], 1, 4*a["width"])
    elif g["kind"] == "global_width":
        valid = type(g["layer"]) is int and g["layer"] == -1 and set(a) == GLOBAL_ARCH_FIELDS and integer(g["size"],1,2**16) and a["heads"]+g["size"]<=2**16
    else:
        valid = integer(g["layer"], 0, a["layers"]-1) and integer(g["size"], 1, 64)
    if not valid:
        raise ValueError("INVALID_GROWTH_SPEC")
    if parameter_count(g, a) > a["max_added_parameters"]:
        raise ValueError("PARAMETER_BUDGET_HOLD")
    return g


def parameter_count(g, a):
    d, n = a["width"], g["size"]
    if g["kind"] in ("readout", "width"):
        return 2*d*n
    if g["kind"] == "depth":
        return 8*d*d*n
    if g["kind"] == "experts":
        return (2*d*d+d)*n
    if g["kind"] == "global_width":
        if set(a) != GLOBAL_ARCH_FIELDS:
            raise ValueError("GLOBAL_WIDTH_INVENTORY_REQUIRED")
        delta = a["head_dim"]*n
        layers = a["layers"]
        return (2*a["vocab_size"]*delta + (2*layers+1)*delta
                + layers*2*(2*d*delta+delta*delta)
                + layers*3*a["kv_latent_dim"]*delta
                + a["router_width_total"]*delta
                + (a["peer_in_features"]+a["peer_out_features"]+a["peer_branch_norms"])*delta)
    raise ValueError("INVALID_GROWTH_SPEC")


def estimate(g, a):
    n = parameter_count(spec(g, a), a)
    # Lower bounds, not admission: FP32 weights, two Adam moments, gradients.
    # The existing resource guard must also cover activations, parent, journal
    # overhead, scratch, and measured process headroom.
    return dict(added_parameters=n, weight_bytes=4*n, adam_bytes=8*n,
                gradient_bytes=4*n, snapshot_tensor_bytes=12*n)


def increasing(control, candidate, arch):
    c,p = spec(control, arch), spec(candidate, arch)
    return (c["kind"],c["layer"]) == (p["kind"],p["layer"]) and p["size"] > c["size"]
