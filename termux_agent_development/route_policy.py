"""Generated scheduling primitives; bounded integer inputs."""

def remaining(limit, used):
    'Return remaining nonnegative quota: zero when limit or used is negative; otherwise max(0, limit-used).'
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
    try:
        from termux_router_pilot import parse_expr, interpret
    finally:
        sys.path.pop(0)
    values = {'limit': limit, 'used': used}
    if any(type(v) is not int or abs(v)>1000000 for v in values.values()):
        raise ValueError('bounded integer inputs required')
    return interpret(parse_expr('0 if limit < 0 or used < 0 else max(0, limit - used)', set(values)), values)

def admissible(limit, used, requested, now, until):
    'Return a boolean. Reject if any argument is negative, requested exceeds remaining quota, or now is before until. Otherwise allow, including when requested is zero and used equals limit. Reject used greater than limit.'
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
    try:
        from termux_router_pilot import parse_expr, interpret
    finally:
        sys.path.pop(0)
    values = {'limit': limit, 'used': used, 'requested': requested, 'now': now, 'until': until}
    if any(type(v) is not int or abs(v)>1000000 for v in values.values()):
        raise ValueError('bounded integer inputs required')
    return interpret(parse_expr('limit >= 0 and used >= 0 and (requested >= 0) and (now >= 0) and (until >= 0) and (used <= limit) and (now >= until) and (requested <= limit - used)', set(values)), values)

def cooldown(failures, retry_after, base, cap):
    'Return a nonnegative cooldown. If any argument is negative return zero. Otherwise return the greater of retry_after and exponential base times 2 to the power of min(failures, 8), capped at cap.'
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
    try:
        from termux_router_pilot import parse_expr, interpret
    finally:
        sys.path.pop(0)
    values = {'failures': failures, 'retry_after': retry_after, 'base': base, 'cap': cap}
    if any(type(v) is not int or abs(v)>1000000 for v in values.values()):
        raise ValueError('bounded integer inputs required')
    return interpret(parse_expr('0 if failures < 0 or retry_after < 0 or base < 0 or (cap < 0) else min(max(retry_after, base * 2 ** min(failures, 8)), cap)', set(values)), values)

def priority(quality, latency, failures, remaining):
    'Return an integer routing score. Negative arguments return -1000000. Zero remaining also returns -1000000. Otherwise return 10 times quality minus latency minus 100 times failures.'
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
    try:
        from termux_router_pilot import parse_expr, interpret
    finally:
        sys.path.pop(0)
    values = {'quality': quality, 'latency': latency, 'failures': failures, 'remaining': remaining}
    if any(type(v) is not int or abs(v)>1000000 for v in values.values()):
        raise ValueError('bounded integer inputs required')
    return interpret(parse_expr('-1000000 if quality < 0 or latency < 0 or failures < 0 or (remaining <= 0) else 10 * quality - latency - 100 * failures', set(values)), values)

