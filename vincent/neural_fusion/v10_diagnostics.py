"""Read-only V10 diagnostics for the pinned training and recovery snapshots."""

from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import math
import re

import torch
from torch.nn import functional as F

from .vincent_native.pilot_acceptance import numeric_answer
from .v10_fresh_eval import score as fresh_score
from .v10_fusion import _BRIDGE_KEYS, cosine_lr


def cached_outputs(store, name, tokenizer, tasks, check):
    """Reassemble the original sorted batches, keeping missing records explicit."""
    prompts = [tokenizer.render_chat([{"role": "user", "content": t["prompt"]}],
                                    add_generation_prompt=True) for t in tasks]
    ids = [tokenizer.encode(prompt) for prompt in prompts]
    order = sorted(range(len(tasks)), key=lambda i: (len(ids[i]), i))
    result = {}
    for start in range(0, len(order), 4):
        check(f"{name}-{start:04d}")
        rows = store.get_json(f"{name}-{start:04d}")
        if rows is None:
            continue
        indexes = order[start:start + 4]
        if len(rows) != len(indexes):
            raise ValueError("Cached batch size mismatch")
        for i, row in zip(indexes, rows):
            tokens = row["generated_ids"]
            stop = {tokenizer.eos_token_id, tokenizer.special_to_id["<|vincent_end|>"]}
            if (not 1 <= len(tokens) <= 64 or len(ids[i]) + 64 > 512
                    or any(type(t) is not int or not 0 <= t < tokenizer.vocab_size for t in tokens)
                    or stop.intersection(tokens[:-1])
                    or (len(tokens) < 64 and tokens[-1] not in stop)
                    or tokenizer.decode(tokens, skip_special_tokens=True) != row["generated_text"]):
                raise ValueError("Cached token/text or stopping mismatch")
            result[tasks[i]["id"]] = row
    return result


def score_outputs(tasks, outputs, *, prior=None):
    """Keep original metrics and report parser sensitivity separately."""
    tested = [task for task in tasks if task["id"] in outputs]
    pairs = {}
    totals = {}
    for task in tested:
        item = task["id"]
        reply = outputs[item]["generated_text"]
        lines = re.findall(r"(?mi)^[ \t]*answer:[ \t]*([^\r\n]*)", reply)
        if prior is None:
            original = fresh_score([task], [reply])["details"][0]
            correct, parsed = original["correct"], original["parsed"]
            normalize = lambda s: "".join(s.strip().rstrip(".").lower().split())
            single = len(lines) == 1 and normalize(lines[0]) == normalize(task["expected"])
        else:
            answer = numeric_answer(reply)
            expected = Decimal(task["expected"])
            correct, parsed = answer == expected, answer is not None
            single = (len(lines) == 1
                      and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", lines[0].strip()) is not None
                      and Decimal(lines[0].strip()) == expected)
        pairs[item] = correct
        for group in ("overall", task["family"]):
            counts = totals.setdefault(group, Counter(tested=0, candidate_correct=0,
                                                      candidate_parsed=0, single_line_correct=0,
                                                      answer_line_count_not_one=0,
                                                      stopped_before_limit=0))
            counts.update(tested=1, candidate_correct=int(correct), candidate_parsed=int(parsed),
                          single_line_correct=int(single), answer_line_count_not_one=int(len(lines) != 1),
                          stopped_before_limit=int(len(outputs[item]["generated_ids"]) < 64))
            if prior is not None:
                base = prior[item]
                if any(base[k] != task[k] for k in ("panel", "family", "expected")):
                    raise ValueError("Pinned V7 item metadata mismatch")
                counts.update(v7_correct=int(base["candidate_correct"]),
                              wins_vs_v7=int(correct and not base["candidate_correct"]),
                              regressions_vs_v7=int(not correct and base["candidate_correct"]))
    return {"planned": len(tasks), "missing": len(tasks) - len(tested),
            "complete": len(tasks) == len(tested), "counts": totals}, pairs


def paired_counts(candidate, baseline):
    if candidate.keys() != baseline.keys():
        raise ValueError("Intervention outcomes must be paired by exact item ID")
    wins = sum(candidate[i] and not baseline[i] for i in candidate)
    losses = sum(baseline[i] and not candidate[i] for i in candidate)
    total = wins + losses
    p = min(1.0, 2 * sum(math.comb(total, i) for i in range(min(wins, losses) + 1))
            / 2**total) if total else 1.0
    return {"wins": wins, "losses": losses, "n": len(candidate), "mcnemar_exact_p": p}


def training_draws(replay_size, curriculum_size, steps=1024):
    generator = torch.Generator(device="cpu").manual_seed(261232)
    for _ in range(steps):
        # Preserve the alternating RNG calls from the pinned run.
        yield (torch.randint(replay_size, (2,), generator=generator).tolist(),
               torch.randint(curriculum_size, (6,), generator=generator).tolist())


def replay_audit(replay, curriculum, encoded):
    if (len(curriculum) != 8192 or len(encoded) != len(curriculum)
            or not replay or any(len(row["input_ids"]) != len(row["labels"]) for row in replay + encoded)):
        raise ValueError("Training pool coverage mismatch")
    ri, ci, groups_per_step = Counter(), Counter(), Counter()
    for r, c in training_draws(len(replay), len(curriculum)):
        ri.update(r)
        ci.update(c)
        groups_per_step[len({replay[i]["source_kind"] for i in r})] += 1

    def exposure(rows, draws, key):
        aggregate = {}
        for i, row in enumerate(rows):
            group = aggregate.setdefault(row[key], Counter())
            count = draws[i]
            group.update(pool_rows=1, distinct_seen=int(count > 0), presentations=count,
                         supervised_tokens=count * sum(label != -100 for label in row["labels"][1:]))
        return dict(sorted(aggregate.items()))

    replay_stats = exposure(replay, ri, "source_kind")
    curriculum_stats = exposure([dict(row, op_name=task["op_name"])
                                 for row, task in zip(encoded, curriculum)], ci, "op_name")
    lrs = {}
    for step in (0, 31, 32, 256, 512, 768, 1023):
        scale = cosine_lr(step, 1024, warmup=32)
        lrs[step] = {"trunk": scale * 2e-5, "bridge_and_aux": scale * 3e-4}
    return {"replay_by_source": replay_stats, "curriculum_by_op": curriculum_stats,
            "replay_families": exposure(replay, ri, "family"),
            "steps_by_distinct_replay_source_count": groups_per_step,
            "learning_rates": lrs,
            "curriculum_rows_with_four_plus_operands": sum(len(r["operand_spans"]) > 3 for r in curriculum),
            "sampled_presentations_with_four_plus_operands": sum(
                ci[i] for i, r in enumerate(curriculum) if len(r["operand_spans"]) > 3)}



def curriculum_quality(curriculum):
    """Check arithmetic against exact rational formulas and summarize template concentration."""
    formulas = {
        "add": lambda a, b: a + b, "subtract": lambda a, b: a - b,
        "multiply": lambda a, b: a * b, "divide": lambda a, b: Fraction(a, b),
        "percent": lambda p, a: Fraction(a * p, 100),
        "pnl": lambda q, e, x, f: q * (x - e) - f,
        "sizing": lambda amount, rate, stop: Fraction(amount * rate, 100 * stop),
        "funding": lambda value, rate, periods: Fraction(value * rate * periods, 10000),
        "margin": lambda value, leverage: Fraction(value, leverage),
        "compose2": lambda a, b, c: a * b + c,
        "compose3": lambda a, b, c, d: (a + b) * c - d,
    }
    findings = {}
    for row in curriculum:
        op = row["op_name"]
        prompt, answer = [message["content"] for message in row["messages"]]
        entry = findings.setdefault(op, {"rows": 0, "arithmetic_mismatch": 0, "span_mismatch": 0,
                                         "invalid_answer_format": 0, "templates": Counter()})
        entry["rows"] += 1
        entry["templates"][re.sub(r"\b[A-Z][a-z]+ opens", "<name> opens", re.sub(r"\d+", "#", prompt))] += 1
        match = re.search(r"Operands: ([\d, ]+)\.", answer)
        parsed = numeric_answer(answer)
        if not match or parsed is None:
            entry["invalid_answer_format"] += 1
            continue
        operands = [int(v) for v in match.group(1).split(",")]
        expected = Fraction(formulas[op](*operands))
        # Permit the historical formatter's four decimal places.
        entry["arithmetic_mismatch"] += abs(Fraction(parsed) - expected) > Fraction(1, 20000)
        entry["span_mismatch"] += Counter(prompt[a:b] for a, b in row["operand_spans"]) != Counter(map(str, operands))
    for entry in findings.values():
        templates = entry.pop("templates")
        entry["template_count"] = len(templates)
        entry["largest_template_count"] = max(templates.values())
    return findings

def exact_ascii_operand_tags(tokenizer, task, row):
    """Independent offset oracle for the ASCII curriculum, using final BPE byte spans."""
    prompt = task["messages"][0]["content"]
    if not prompt.isascii():
        raise ValueError("ASCII curriculum expected")
    head = tokenizer.render_chat([{"role": "user", "content": prompt}],
                                 add_generation_prompt=True).split(prompt, 1)[0]
    start = len(tokenizer.encode(head))
    pos = 0
    result = [-100] * len(row["input_ids"])
    for i in range(start, len(result)):
        token = row["input_ids"][i]
        if token in tokenizer.id_to_special:
            break
        chunk = tokenizer.id_to_bytes[token]
        right = pos + len(chunk)
        if prompt[pos:right].encode("ascii") != chunk:
            raise ValueError("Final token bytes do not match curriculum prompt")
        result[i] = next((slot for slot, (a, b) in enumerate(task["operand_spans"][:3], 1)
                          if pos < b and right > a), 0)
        pos = right
    if pos != len(prompt):
        raise ValueError("Incomplete prompt byte coverage")
    return result


def parameter_group(name):
    if name.startswith(("embed.", "lm_head.", "final_norm.")):
        return name.split(".")[0]
    if ".router." in name:
        return "router"
    if any(key in name for key in _BRIDGE_KEYS):
        return "bridge" if not name.endswith(".gains") else "gain"
    if ".peers." in name:
        return "peer_other"
    return "layer_trunk"


def tensor_inventory(model, check):
    entries = {}
    for name, tensor in model.state_dict().items():
        check("tensor_inventory")
        flat = tensor.detach().contiguous().view(-1)
        # Hash raw bytes in bounded chunks, including bfloat16 tensors.
        h = sha256()
        for block in flat.split(2**20):
            if block.is_floating_point() and not torch.isfinite(block).all():
                raise ValueError("Nonfinite checkpoint tensor: " + name)
            h.update(block.view(torch.uint8).numpy().tobytes())
        entries[name] = (tuple(tensor.shape), str(tensor.dtype), h.hexdigest())
    return entries


def compare_models(candidate, parent, check):
    if candidate.config != parent.config:
        raise ValueError("Parent/candidate architecture differs; restoration refused")
    lhs, rhs = tensor_inventory(candidate, check), tensor_inventory(parent, check)
    if lhs.keys() != rhs.keys() or any(lhs[k][:2] != rhs[k][:2] for k in lhs):
        raise ValueError("Parent/candidate tensor schema differs")
    stats = {}
    named = dict(candidate.named_parameters())
    parent_named = dict(parent.named_parameters())
    for name in lhs:
        check("tensor_comparison")
        group = parameter_group(name) if name in named else "buffer"
        layer = name.split(".")[1] if name.startswith("layers.") else "global"
        record = stats.setdefault(f"{layer}:{group}", Counter(tensors=0, changed=0, elements=0,
                                                                 delta_sq=0.0, parent_sq=0.0))
        record.update(tensors=1, changed=int(lhs[name][2] != rhs[name][2]))
        if name in named:
            a, b = named[name].detach().float(), parent_named[name].detach().float()
            record.update(elements=a.numel(), delta_sq=float((a - b).square().sum()),
                          parent_sq=float(b.square().sum()))
    for record in stats.values():
        scale = math.sqrt(record.pop("parent_sq"))
        distance = math.sqrt(record.pop("delta_sq"))
        record["relative_l2"] = distance / scale if scale else None
        record["delta_l2"] = distance
    return {"groups": stats, "parameters": sum(t.numel() for t in named.values()),
            "tensors": len(lhs), "buffer_changes": sum(v["changed"] for k, v in stats.items() if k.endswith(":buffer"))}


@contextmanager
def edit_parameters(replacements):
    """Temporary copies only. Check compatibility before editing anything."""
    items = list(replacements)
    for key, (live, other) in items:
        if (live.device.type != "cpu" or (other is not None
                and (live.shape != other.shape or live.dtype != other.dtype or other.device.type != "cpu"))):
            raise ValueError("Incompatible intervention tensor: " + key)
    saved = [(live, live.detach().clone()) for _, (live, _) in items]
    try:
        with torch.no_grad():
            for _, (live, other) in items:
                if other is None:
                    live.zero_()
                else:
                    live.copy_(other)
        yield len(items)
    finally:
        with torch.no_grad():
            for live, original in saved:
                live.copy_(original)


@contextmanager
def uniform_routing(model, enabled):
    # Single-peer sigmoid gates have no softmax distribution to flatten.
    hooks = []
    try:
        if enabled:
            for layer in model.layers:
                if 1 < layer.num_peers and layer.top_k == layer.num_peers:
                    hooks.append(layer.router.register_forward_hook(
                        lambda _module, _args, logits: torch.zeros_like(logits)))
        yield
    finally:
        for hook in hooks:
            hook.remove()


@contextmanager
def measure_routing(model, mask):
    """Measure actual gate probabilities on answer-predicting positions."""
    stats, hooks = {}, []

    def capture(index, layer):
        def hook(_module, _args, logits):
            logits = logits[mask].float()
            if layer.num_peers == 1:
                stats[str(index)] = {"mean_sigmoid_gate": float(logits.sigmoid().mean())}
                return
            gates = logits.softmax(-1)
            if layer.top_k < layer.num_peers:
                values, indices = gates.topk(layer.top_k, dim=-1)
                gates = torch.zeros_like(gates).scatter(-1, indices, values)
                gates = gates / gates.sum(-1, keepdim=True)
            top = gates.argmax(-1)
            stats[str(index)] = {
                "normalized_entropy": float(-(gates * gates.clamp_min(1e-12).log()).sum(-1).mean()
                                            / math.log(layer.num_peers)),
                "mean_gates": dict(zip(layer.peer_ids, gates.mean(0).tolist())),
                "top1_share": dict(zip(layer.peer_ids, F.one_hot(top, layer.num_peers).float().mean(0).tolist())),
            }
        return hook

    try:
        for i, layer in enumerate(model.layers):
            hooks.append(layer.router.register_forward_hook(capture(i, layer)))
        yield stats
    finally:
        for hook in hooks:
            hook.remove()


def masked_router_balance(model, ids, mask):
    """Collect the native balance term with padded positions excluded."""
    if not mask.any():
        raise ValueError("Router balance requires real positions")
    terms, hooks = [], []

    def capture(layer):
        def hook(_module, _args, logits):
            if layer.num_peers == 1:
                terms.append(logits.new_zeros(()))
            else:
                probs = logits[mask].softmax(-1)
                top = F.one_hot(probs.argmax(-1), layer.num_peers).float().mean(0)
                terms.append(layer.num_peers * (probs.mean(0) * top).sum())
        return hook

    try:
        for layer in model.layers:
            hooks.append(layer.router.register_forward_hook(capture(layer)))
        output = model(ids)
    finally:
        for hook in hooks:
            hook.remove()
    return output, torch.stack(terms).mean()


def grouped_gradients(loss, parameters):
    grads = torch.autograd.grad(loss, tuple(parameters.values()), retain_graph=True, allow_unused=True)
    return {name: grad.detach() for name, grad in zip(parameters, grads) if grad is not None}


def gradient_summary(left, right):
    stats = {}
    for name in left.keys() | right.keys():
        a, b = left.get(name), right.get(name)
        group = parameter_group(name)
        row = stats.setdefault(group, Counter(left_sq=0.0, right_sq=0.0, dot=0.0,
                                             left_nonzero=0, right_nonzero=0))
        if a is not None:
            aa = float(a.float().square().sum())
            row.update(left_sq=aa, left_nonzero=int(aa > 0))
        if b is not None:
            bb = float(b.float().square().sum())
            row.update(right_sq=bb, right_nonzero=int(bb > 0))
        if a is not None and b is not None:
            row.update(dot=float((a.float() * b.float()).sum()))
    output = {}
    for group, v in stats.items():
        a, b = math.sqrt(v["left_sq"]), math.sqrt(v["right_sq"])
        output[group] = {"left_l2": a, "right_l2": b, "cosine": v["dot"] / (a * b) if a and b else None,
                         "left_nonzero": v["left_nonzero"], "right_nonzero": v["right_nonzero"]}
    return output
