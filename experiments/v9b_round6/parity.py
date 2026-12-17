"""Disposable, sequential V9B parity screen. No panel items or persistent weights."""
from contextlib import ExitStack
import copy
import gc
import resource
import shutil
from statistics import median
import tempfile
from time import perf_counter

import torch

from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_engine.resources import MIB, available_memory, memory, require
from experiments.v9b_engine.train import activation_bytes, graph
from experiments.v9b_engine.workload import tensors
from experiments.v9b_r3.cpu_inference_acceleration import exact_batch_greedy
from experiments.v9b_round5.curriculum import make_row
from experiments.v9b_round5.learning import ARMS, objective
from experiments.v9b_round5.run import check_inventory
from experiments.v9b_round5.scope import require_fixture_scope
from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy


# Disjoint from the nine-case parent cache experiment. Output quality is not scored.
_ECHO = ("plum", "fir", "cedar")
_PROMPTS = ["R6 echo: oak", "R6 echo: elm", "R6 echo: ash", "R6 echo: willow"]
_LR = 1e-5
_TOKENS = 6
_MODES = ("reference", "uncut", "paged", "fused")


def _rows(tok):
    return [make_row(tok, dict(
        id="r6-parity-" + word,
        provenance=dict(split="train", source_kind="synthetic_reference"),
        messages=[dict(role="user", content="R6 echo: " + word),
                  dict(role="assistant", content=word)]), 64) for word in _ECHO]


def _space(model, rows, mode):
    """Conservative dynamic precheck. No change to provider limits."""
    weights = sum(p.nbytes for p in model.parameters())
    largest = max(p.nbytes for p in model.parameters())
    per_layer = [sum(b.numel() * 4 for b in layer.buffers() if b.dtype == torch.int8)
                 for layer in model.layers]
    active = activation_bytes(model)
    retain = sum if mode == "uncut" else max
    # Student parameters + gradients + moments. The parent stays read-only.
    # Count paged moments as resident too to bound page cache pressure.
    needed = (4 * weights + 5 * largest + retain(per_layer)
              + max(len(row.ids) for row in rows) * retain(active) + 384 * MIB)
    available = available_memory()
    limit = resource.getrlimit(resource.RLIMIT_AS)[0]
    if limit != resource.RLIM_INFINITY:
        available = min(available, limit - memory()["virtual"])
    if mode == "paged" and shutil.disk_usage("/tmp").free < 2 * weights + 256 * MIB:
        return "disk"
    return "memory" if needed > available * .85 else None


def _proof(items):
    # Keep individual digests only in process memory to count disagreements.
    result = []
    for name, value in items:
        if value is None or not torch.isfinite(value).all():
            raise FloatingPointError("missing or nonfinite parity tensor")
        result.append(tensors([(name, value)]))
    return tuple(result)


def _moments(params, optimizer, index):
    if isinstance(optimizer, Adam):
        require(optimizer.count == dict.fromkeys(params, index), "paged progress drift")
        yield from optimizer.items()
    else:
        for name, parameter in params.items():
            state = optimizer.state[parameter]
            require(state["step"].item() == index, "AdamW progress drift")
            yield "mean." + name, state["exp_avg"]
            yield "variance." + name, state["exp_avg_sq"]


def _step(model, optimizer, row, index, uncut, guard):
    guard()
    params = dict(model.named_parameters())
    model.zero_grad(set_to_none=True)
    logits = []
    with model.lm_head.register_forward_hook(
            lambda module, args, out: logits.append(out.detach())):
        begin = perf_counter()
        loss, ce = objective(model, row, ARMS["control"], 0, reference=not uncut)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite parity objective")
        loss.backward()
        backward = perf_counter() - begin
    require(len(logits) == 1, "head call count")
    guard()
    proof = dict(logits=_proof([("head", logits.pop())]),
                 losses=_proof([("loss", loss), ("ce", ce)]),
                 raw_gradients=_proof((n, p.grad) for n, p in params.items()))
    clip = perf_counter()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=False,
                                         error_if_nonfinite=True)
    clipping = perf_counter() - clip
    proof["norm"] = _proof([("norm", norm)])
    proof["gradients"] = _proof((n, p.grad) for n, p in params.items())
    guard()
    start = perf_counter()
    if isinstance(optimizer, Adam):
        optimizer.step(list(params))
    else:
        optimizer.step()
    elapsed = perf_counter() - start
    model.zero_grad(set_to_none=True)
    proof["parameters"] = _proof(params.items())
    proof["moments"] = _proof(_moments(params, optimizer, index))
    return proof, (backward + clipping + elapsed, elapsed)


def _differences(oracle, candidate):
    require(oracle.keys() == candidate.keys() and oracle, "incomplete proof")
    return {key: sum(a != b for a, b in zip(oracle[key], candidate[key], strict=True))
            for key in oracle}


def _timing(times, tokens):
    return dict(cold_s=times[0], warm_median_s=median(times[1:]),
                warm_tokens_s=sum(tokens[1:]) / sum(times[1:]), total_s=sum(times))


@torch.inference_mode()
def _decode(student, tok, guard):
    """Time dynamic waves separately from a full reference-logit audit."""
    student.eval()
    opts = dict(max_new_tokens=_TOKENS, batch_size=2, progress_check=guard)
    fast = dict(decode_rows=4, prefill_rows=4)
    times = {"reference": [], "dynamic": []}
    expected = None
    exact = True
    counts = []
    for _ in range(3):
        guard()
        t = perf_counter()
        ref = batch_greedy(student, tok, _PROMPTS, **opts)
        times["reference"].append(perf_counter() - t)
        if expected is None:
            expected = ref
        require(ref == expected and len(ref) == len(_PROMPTS), "reference instability")
        counts.append(sum(len(r["generated_ids"]) for r in ref))
        report = {}
        t = perf_counter()
        got = exact_batch_greedy(student, tok, _PROMPTS,
                                 report=report, **fast, **opts)
        times["dynamic"].append(perf_counter() - t)
        exact &= got == ref and report.get("mode") == "incremental"
    audit = {}
    t = perf_counter()
    audited = exact_batch_greedy(student, tok, _PROMPTS, audit="all",
                                 report=audit, **fast, **opts)
    audit_time = perf_counter() - t
    covered = (audit.get("mode") == "incremental" and
               audit.get("audited_rows") == counts[0] and counts[0] > 0)
    return expected, dict(
        reference=_timing(times["reference"], counts),
        dynamic=_timing(times["dynamic"], counts),
        audit_s=audit_time, exact_generation=exact and audited == expected,
        audited_tokens=audit.get("audited_rows", 0),
        fallback_tokens=audit.get("fallback_count", 0),
        max_abs_logit_error=audit.get("max_abs_deviation"),
        strict_numerical_parity=covered and audit["max_abs_deviation"] == 0
        and audit["fallback_count"] == 0)


def _trial(parent, rows, mode, guard, oracle):
    from experiments.v9b_r3.cpu_inference_acceleration import fused_dequant
    require(mode in _MODES and len(rows) == 3, "parity design")
    shortage = _space(parent, rows, mode)
    if shortage:
        return None, [], dict(status="HOLD_" + shortage.upper(), updates=0)
    started = perf_counter()
    student = copy.deepcopy(parent, {id(b): b for b in parent.buffers()})
    student.train().requires_grad_(True)
    graph(student)
    times, moments, proofs, counts, diffs = [], [], [], [], []
    with ExitStack() as stack:
        if mode == "paged":
            opt = Adam(student, _LR, storage="paged", scratch="/tmp")
            stack.callback(opt.close)
        else:
            opt = torch.optim.AdamW(student.parameters(), lr=_LR, foreach=False, fused=False)
        if mode == "fused":
            info = stack.enter_context(fused_dequant(student, threads=torch.get_num_threads()))
            if not info["enabled"]:
                return None, [], dict(status="DISABLED", updates=0)
        setup_s = perf_counter() - started
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(261220)
            for index, row in enumerate(rows, 1):
                proof, (elapsed, optimizer_s) = _step(student, opt, row, index, mode == "uncut", guard)
                proof["rng"] = _proof([("rng", torch.get_rng_state())])
                proofs.append(proof)
                times.append(elapsed)
                moments.append(optimizer_s)
                counts.append(len(row.ids))
                if oracle:
                    diffs.append(_differences(oracle[index-1], proof))
                    if any(diffs[-1].values()):
                        break
    matched = len(times) == 3 and not any(any(d.values()) for d in diffs)
    summary = dict(status="EXACT" if matched else "MISMATCH", updates=len(times),
                   setup_s=setup_s, elapsed_s=perf_counter()-started,
                   optimizer_s=sum(moments), differences=diffs,
                   peak_process_rss=memory()["peak_rss"])
    if matched:
        summary["compute"] = _timing(times, counts)
    return student, proofs, summary


def evaluate(model, tok, guard):
    """Private engineering probe. Does not spend an update on a scientific candidate."""
    require_fixture_scope(False)
    require(not model.training and torch.are_deterministic_algorithms_enabled()
            and 1 <= torch.get_num_threads() <= 4, "deterministic CPU control")
    check_inventory(model, tok)
    original = tensors(model.state_dict().items())
    frozen = tensors(model.named_buffers())
    rows = _rows(tok)
    require(all(rows), "invalid diagnostic")
    reports, oracle, generated = {}, None, None
    for mode in _MODES:
        guard()
        student, proofs, reports[mode] = _trial(model, rows, mode, guard, oracle)
        if mode == "reference":
            if not student:
                return dict(status="HOLD_REFERENCE", arms=reports)
            oracle = proofs
            generated, reports[mode]["decoder"] = _decode(student.requires_grad_(False), tok, guard)
        elif reports[mode]["status"] == "EXACT":
            actual = batch_greedy(student, tok, _PROMPTS, max_new_tokens=_TOKENS,
                                  batch_size=2, progress_check=guard)
            reports[mode]["generation_exact"] = actual == generated
            if actual != generated:
                reports[mode]["status"] = "GENERATION_MISMATCH"
        require(tensors(model.named_buffers()) == frozen, "buffer mutation")
        del student, proofs
        gc.collect()
    require(tensors(model.state_dict().items()) == original, "parent mutation")
    return dict(status="PARITY_MEASURED", arms=reports, optimized_default=False,
                disposable_updates=sum(r["updates"] for r in reports.values()))


def remaining(model, tok, guard):
    """Only when the coordinator has confirmed the prior 27 are still outstanding."""
    require_fixture_scope(False)
    from experiments.v9b_r3.private_cpu_parity import paired_decode
    from vincent.neural_fusion.paired_checkpoint_eval import fresh_tasks
    seen, prompts = set(), []
    for row in fresh_tasks(seed=261219, per_family=4):
        if row["family"] in seen:
            prompts.append(row["prompt"])
        seen.add(row["family"])
    require(len(prompts) == 27, "partition drift")
    reports = []
    for start in range(0, 27, 9):
        report = {}
        with torch.inference_mode():
            paired_decode(model, tok, prompts[start:start+9], batch_greedy, exact_batch_greedy,
                          guard, report=report)
        reports.append(report)
    return dict(status="REMAINDER_MEASURED", batches=reports, optimized_default=False)
