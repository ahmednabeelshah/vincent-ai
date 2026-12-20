"""Stable lossless range planning across changing MoE route sets."""
import re

_EXPERT = re.compile(r"^(.*\.mlp\.experts\.\d+)\.")

def expert_key(name):
    match = _EXPERT.match(name)
    return match.group(1) if match else None

def stable_groups(items, shared_gap=1 << 20):
    """Group sorted tensor spans without mixing distinct experts.

    Even adjacent selected experts get separate immutable range keys so a
    later route containing only one of them can reuse its original bytes.
    Expert gaps are not transferred; shared spans retain bounded coalescing.
    Yields original items, unchanged and in original byte order.
    """
    if type(shared_gap) is not int or shared_gap < 0:
        raise ValueError("invalid shared gap")
    group = []
    previous_end = None
    key = None
    for item in items:
        name, start, length, _ = item
        if type(start) is not int or type(length) is not int or start < 0 or length <= 0:
            raise ValueError("invalid tensor span")
        if previous_end is not None and start < previous_end:
            raise ValueError("overlapping or unordered tensor spans")
        this_key = expert_key(name)
        gap = start - previous_end if previous_end is not None else 0
        if group and (this_key != key or (gap > 0 if key is not None else gap >= shared_gap and gap != 0)):
            yield group
            group = []
        if not group:
            key = this_key
        group.append(item)
        previous_end = start + length
    if group:
        yield group
