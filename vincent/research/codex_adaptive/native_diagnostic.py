"""Read-only native bank dispatch and equal-k routing attribution.

No loader, private paths, data, training, scheduler, or production patch is
embedded here. Pass an independently admitted disposable CPU model and new
development-only causal prefixes. Native status requires exact full FP32
inventory plus independent parent-custody callback. This is not acceptance.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
import time
from typing import Callable, Iterable, Optional

import torch
from torch import nn


@dataclass(frozen=True)
class DiagnosticRow:
    """One unpadded causal prefix and its independently verified next token."""

    prompt_ids: torch.Tensor
    target_token: int


def _identity(model):
    """Hash bytes without retaining a second copy of a full CPU checkpoint."""
    h = hashlib.sha256()
    for category, values in (
        ("parameters", model.named_parameters()),
        ("buffers", model.named_buffers()),
    ):
        for name, value in values:
            x = value.detach()
            if x.device.type != "cpu":
                raise ValueError("CPU-only diagnostic")
            h.update(repr((category, name, x.dtype, tuple(x.shape))).encode())
            # Reshape scalars before the dtype reinterpretation; memoryview
            # exposes the contiguous byte buffer without another bytes copy.
            raw = x.contiguous().reshape(-1).view(torch.uint8).numpy()
            h.update(memoryview(raw))
    return h.hexdigest()


def _inventory(model):
    counts = []
    seen = set()
    for layer in model.layers:
        row = []
        if len(layer.peers) != len(layer.peer_ids) or len(layer.peers) == 0:
            raise ValueError("invalid bank topology")
        for peer in layer.peers:
            params = list(peer.parameters())
            ids = {id(p) for p in params}
            if seen.intersection(ids):
                raise ValueError("shared bank parameters require explicit accounting")
            seen.update(ids)
            row.append(sum(p.numel() for p in params))
        counts.append(row)
    all_params = list(model.parameters())
    total = sum(p.numel() for p in all_params)
    return counts, total, total - sum(map(sum, counts)), len(all_params)


def _probabilities(logits):
    if logits.ndim != 3 or not torch.isfinite(logits).all():
        raise ValueError("invalid router logits")
    return logits.sigmoid() if logits.shape[-1] == 1 else logits.softmax(dim=-1)


def _gates(probs, k, swap=None):
    n = probs.shape[-1]
    # Native constructor maps None to all banks, and accepts zero for a
    # multi-bank layer (native all-zero mask). Preserve both edge cases for
    # baseline reconstruction; the candidate k remains strictly positive.
    k = n if k is None else k
    if type(k) is not int or not 0 <= k <= n:
        raise ValueError("invalid k")
    if n == 1 or k == n:
        if swap is not None:
            return probs, 0
        return probs, 0
    if k == 0:
        return torch.zeros_like(probs), 0
    # Same selection and renormalization as native HeterogeneousPeerMoELayer.
    _, idx = probs.topk(k, dim=-1)
    changed = 0
    if swap is not None:
        if not 0 <= swap < n:
            raise ValueError("invalid counterfactual bank")
        member = idx == swap
        changed = int(member.any(dim=-1).sum())
        occupied = torch.zeros_like(probs, dtype=torch.bool).scatter_(-1, idx, True)
        replacement = probs.masked_fill(occupied, -torch.inf).argmax(dim=-1, keepdim=True)
        idx = torch.where(member, replacement, idx)
    weights = probs.gather(-1, idx)
    mask = torch.zeros_like(probs).scatter_(-1, idx, weights)
    return mask / mask.sum(dim=-1, keepdim=True).clamp_min(1e-8), changed


def _mix(peers, h, gates, sparse, guard):
    mixed = torch.zeros_like(h)
    flat = h.reshape(-1, h.shape[-1])
    for i, peer in enumerate(peers):
        guard()
        w = gates[..., i : i + 1]
        if not sparse:
            if not bool(w.any()):
                continue
            mixed = mixed + w * peer(h)
            continue
        active = torch.nonzero(w.reshape(-1) != 0, as_tuple=False).flatten()
        if not active.numel():
            continue
        # Peer branches with sequence dependencies are NOT assumed compatible:
        # the caller must establish parity against the full-sequence reference.
        values = peer(flat.index_select(0, active).unsqueeze(0)).squeeze(0)
        if values.shape != (active.numel(), flat.shape[-1]):
            raise ValueError("bank output shape")
        weighted = values * w.reshape(-1, 1).index_select(0, active)
        contribution = torch.zeros_like(flat).index_copy(0, active, weighted)
        mixed = mixed + contribution.reshape_as(h)
    return mixed


def _explicit_forward(model, ids, *, k=None, sparse=False, swap=None, guard):
    """Native attention/residual/normalization order; do not replace modules."""
    h = model.embed(ids)
    routing = []
    swapped = 0
    for i, layer in enumerate(model.layers):
        guard()
        h = h + layer.attn(layer.attn_norm(h))
        z = layer.moe_norm(h)
        probs = _probabilities(layer.router(z))
        chosen = layer.top_k if k is None else min(k, len(layer.peers))
        gates, changed = _gates(probs, chosen, swap[1] if swap and i == swap[0] else None)
        swapped += changed
        routing.append(gates.detach())
        h = h + _mix(layer.peers, z, gates, sparse, guard)
    return model.lm_head(model.final_norm(h)), routing, swapped


def _validate_row(row, model):
    x = row.prompt_ids
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype != torch.long
        or x.ndim != 2
        or x.shape[0] != 1
        or not 1 <= x.shape[1] <= model.max_seq_len
        or x.device.type != "cpu"
        or bool((x < 0).any())
        or bool((x >= model.vocab_size).any())
        or type(row.target_token) is not int
        or not 0 <= row.target_token < model.vocab_size
    ):
        raise ValueError("invalid causal development row")


def _score(logits, row):
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite native diagnostic logits")
    z = logits[0, -1].double()
    return float(z.log_softmax(dim=-1)[row.target_token]), int(z.argmax() == row.target_token)


def _measure(call):
    t, cpu = time.perf_counter(), time.process_time()
    out = call()
    return out, time.perf_counter() - t, time.process_time() - cpu


def _delta(a, b):
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite parity input")
    return float((a - b).abs().max())


@torch.inference_mode()
def diagnose_bank_dispatch(
    model: nn.Module,
    rows: Iterable[DiagnosticRow],
    *,
    k: int,
    counterfactual_slots: Iterable[tuple[int, int]] = (),
    atol: float = 1e-5,
    rtol: float = 1e-5,
    guard: Callable[[], None] = lambda: None,
):
    """Fixture-eligible read-only procedure (no actual-model attestation).

    Compare the original forward, native-equation reconstruction, learned top-k
    gate with materialized bank outputs, true token dispatch, and optional
    one-slot replacement with the highest-probability inactive bank. The
    replacement intervention holds selection count fixed, but bank sizes may
    differ; receipts therefore report coefficient exposure and CPU time.
    """
    if any(m.training for m in model.modules()) or type(k) is not int or k < 1:
        raise ValueError("eval mode and positive integer k required")
    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("invalid parity tolerance")
    counts, total, shared, tensors = _inventory(model)
    rows = tuple(rows)
    slots = tuple(counterfactual_slots)
    if not rows or not counts or len(set(slots)) != len(slots):
        raise ValueError("empty rows/topology or duplicate counterfactuals")
    for layer, bank in slots:
        if not 0 <= layer < len(counts) or not 0 <= bank < len(counts[layer]):
            raise ValueError("invalid counterfactual slot")
    for row in rows:
        _validate_row(row, model)
    guard()
    before = _identity(model)
    bank_rows = [
        [dict(layer=i, slot=j, coefficients=n, baseline_assignments=0,
              candidate_assignments=0, baseline_gate_mass=0.0, candidate_gate_mass=0.0)
         for j, n in enumerate(row)] for i, row in enumerate(counts)
    ]
    arms = {
        key: dict(next_token_correct=0, target_logprob_sum=0.0,
                  wall_seconds=0.0, cpu_seconds=0.0)
        for key in ("native", "masked_reference", "token_dispatch")
    }
    cf = {
        (layer, bank): dict(layer=layer, slot=bank, substitutions=0, evaluated_rows=0,
                            logprob_delta_sum=0.0, wins=0, losses=0,
                            active_bank_coefficient_tokens=0, reference_active_bank_coefficient_tokens=0,
                            cpu_seconds=0.0, reference_cpu_seconds=0.0)
        for layer, bank in slots
    }
    token_count = 0
    native_parity = True
    dispatch_parity = True
    native_delta = sparse_delta = 0.0
    max_population = 0

    def update(arm, logits, row, wall, cpu):
        lp, ok = _score(logits, row)
        record = arms[arm]
        record["next_token_correct"] += ok
        record["target_logprob_sum"] += lp
        record["wall_seconds"] += wall
        record["cpu_seconds"] += cpu
        return lp, ok

    try:
        for row in rows:
            guard()
            ids = row.prompt_ids
            token_count += ids.shape[1]
            baseline, wall, cpu = _measure(lambda: model(ids)["logits"])
            update("native", baseline, row, wall, cpu)
            rebuilt, old_gates, _ = _explicit_forward(model, ids, guard=guard)
            native_parity &= bool(torch.allclose(baseline, rebuilt, atol=atol, rtol=rtol))
            native_delta = max(native_delta, _delta(baseline, rebuilt))
            (masked, learned_gates, _), wall, cpu = _measure(
                lambda: _explicit_forward(model, ids, k=k, guard=guard)
            )
            masked_lp, masked_correct = update("masked_reference", masked, row, wall, cpu)
            masked_cpu = cpu
            (dispatch, _, _), wall, cpu = _measure(
                lambda: _explicit_forward(model, ids, k=k, sparse=True, guard=guard)
            )
            update("token_dispatch", dispatch, row, wall, cpu)
            dispatch_parity &= bool(torch.allclose(masked, dispatch, atol=atol, rtol=rtol))
            sparse_delta = max(sparse_delta, _delta(masked, dispatch))
            for i, (base_g, new_g) in enumerate(zip(old_gates, learned_gates, strict=True)):
                max_population = max(max_population, int((new_g != 0).sum(-1).max()))
                for j, bank_row in enumerate(bank_rows[i]):
                    bank_row["baseline_assignments"] += int((base_g[..., j] != 0).sum())
                    bank_row["candidate_assignments"] += int((new_g[..., j] != 0).sum())
                    bank_row["baseline_gate_mass"] += float(base_g[..., j].sum())
                    bank_row["candidate_gate_mass"] += float(new_g[..., j].sum())
            # Conditional intervention, not blanket leave-one-out: substitute
            # selected slots only, preserving the selected count at that layer.
            # Upstream is recomputed, and downstream remains native top-k.
            if native_parity and dispatch_parity:
                for key, receipt in cf.items():
                    guard()
                    # No intervention if the slot was not selected at this layer.
                    if not bool(learned_gates[key[0]][..., key[1]].any()):
                        continue
                    (alt, alt_gates, n), _, cpu = _measure(
                        lambda: _explicit_forward(model, ids, k=k, swap=key, guard=guard)
                    )
                    if n == 0:
                        continue
                    lp, ok = _score(alt, row)
                    receipt["substitutions"] += n
                    receipt["evaluated_rows"] += 1
                    receipt["logprob_delta_sum"] += lp - masked_lp
                    receipt["wins"] += int(ok > masked_correct)
                    receipt["losses"] += int(ok < masked_correct)
                    receipt["cpu_seconds"] += cpu
                    receipt["reference_cpu_seconds"] += masked_cpu
                    receipt["reference_active_bank_coefficient_tokens"] += sum(
                        count * int((g[..., j] != 0).sum())
                        for g, layer_counts in zip(learned_gates, counts, strict=True)
                        for j, count in enumerate(layer_counts)
                    )
                    receipt["active_bank_coefficient_tokens"] += sum(
                        count * int((g[..., j] != 0).sum())
                        for g, layer_counts in zip(alt_gates, counts, strict=True)
                        for j, count in enumerate(layer_counts)
                    )
    finally:
        if _identity(model) != before:
            raise RuntimeError("disposable native model changed")

    baseline_exposure = sum(r["coefficients"] * r["baseline_assignments"] for a in bank_rows for r in a)
    candidate_exposure = sum(r["coefficients"] * r["candidate_assignments"] for a in bank_rows for r in a)
    return dict(
        actual_model=False,
        diagnostic_only=True,
        optimizer_steps=0,
        promotion_allowed=False,
        rows=len(rows),
        tokens=token_count,
        total_parameter_coefficients=total,
        parameter_tensors=tensors,
        shared_parameter_coefficients=shared,
        bank_count=sum(map(len, counts)),
        expansion_blocks=sum(len(getattr(p, "blocks", ())) for l in model.layers for p in l.peers),
        native_forward_parity=native_parity,
        native_forward_max_abs_delta=native_delta,
        token_dispatch_parity=dispatch_parity,
        token_dispatch_max_abs_delta=sparse_delta,
        parity_atol=atol,
        parity_rtol=rtol,
        valid_dispatch_evidence=native_parity and dispatch_parity,
        active_coefficient_tokens_baseline=baseline_exposure + shared * token_count,
        active_coefficient_tokens_candidate=candidate_exposure + shared * token_count,
        exposure_definition="parameter coefficients per routed token, not measured FLOPs",
        max_candidate_banks_per_token_per_layer=max_population,
        banks=[r for group in bank_rows for r in group],
        arm_metrics=arms,
        counterfactuals=list(cf.values()),
        counterfactuals_valid=native_parity and dispatch_parity,
        parent_tensor_bytes_unchanged=True,
    )


def run_private_diagnostic(
    load_admitted_model: Callable[[], nn.Module],
    rows: Iterable[DiagnosticRow],
    *,
    verify_parent_custody: Callable[[], str],
    expected_parent_identity: str,
    **kwargs,
):
    """Private CPU caller adapter, not an authorization or credential grant.

    The existing broker must have reviewed the exact program and independently
    verified checkpoint custody, row provenance, and resource admission. The
    loader must restore and promote a disposable model, not an original file.
    No caller-controlled status can bypass provider review or admission.
    """
    if os.getenv("GITHUB_ACTIONS") == "true" or os.getenv("VINCENT_CPU_PROFILE") == "github-public":
        raise RuntimeError("private native diagnostics forbidden on public runners")
    if len(expected_parent_identity) != 64 or any(c not in "0123456789abcdef" for c in expected_parent_identity):
        raise ValueError("expected verified parent manifest SHA256")
    if verify_parent_custody() != expected_parent_identity:
        raise RuntimeError("parent custody identity mismatch")
    model = load_admitted_model()
    try:
        counts, total, _, tensors = _inventory(model)
        blocks = sum(len(getattr(p, "blocks", ())) for l in model.layers for p in l.peers)
        if sum(map(len, counts)) != 27 or blocks != 56 or total != 617426443 or tensors != 520:
            raise ValueError("unexpected full native inventory")
        result = diagnose_bank_dispatch(model, rows, **kwargs)
        result["actual_model"] = True
    finally:
        if verify_parent_custody() != expected_parent_identity:
            raise RuntimeError("immutable private parent changed")
    result["parent_custody_unchanged"] = True
    return result
