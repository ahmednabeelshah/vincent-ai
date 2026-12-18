"""Read-only capacity calculation. No limit changes or custody access.

Full-network weights alone exceed current v1 custody's global bundle limit.
Use BEFORE any private candidate save or DurableJournal publication.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Capacity:
    parameter_bytes: int
    moment_bytes: int
    state_bytes: int
    largest_tensor_bytes: int
    moment_pair_limit_ok: bool
    custody_total_limit_ok: bool
    capacity_admitted: bool


def bound(sizes, updated, *, remaining, custody_limit=2*1024**3, shard_limit=128*1024**2):
    if (not sizes or not set(updated)<=set(sizes) or any(type(v) is not int or v<=0 for v in sizes.values())
        or type(remaining) is not int or remaining<0 or type(custody_limit) is not int or custody_limit<=0
        or type(shard_limit) is not int or shard_limit<=0):
        raise ValueError("capacity inputs")
    weights=sum(sizes.values())
    moments=2*sum(sizes[k] for k in updated)
    largest=max(sizes.values())
    # Conservatively reserve headers and metadata. Never increase the existing cap.
    overhead=16*1024**2
    pair_ok=(largest+4096<shard_limit and
             all(2*sizes[k]+4096<shard_limit for k in updated))
    total_ok=weights+moments+overhead<=min(custody_limit,2*1024**3)
    return Capacity(weights,moments,weights+moments,largest,pair_ok,total_ok,
                    pair_ok and total_ok and weights+moments+overhead<=remaining)


def require_capacity(engine, future_scopes, remaining):
    engine.ready()
    updated=set(engine.opt.count)
    for scope in future_scopes:
        updated.update(scope)
    result=bound({n:p.nbytes for n,p in engine.opt.params.items()},updated,remaining=remaining)
    if not result.capacity_admitted:
        raise ValueError("HOLD_NATIVE_DURABLE_CAPACITY")
    return result
