"""Representative V9B-shaped CPU workload for runtime acceleration benchmarks.

Builds the actual VincentNativeLM + PeerBlockBank graph (real classes, real
V9B block factory, real panel prompts) with random weights in the V9B
inventory shape: 3 layers, 27 peers, 56 blocks (10 swiglu_expert,
6 kimi_situ_expert, 40 linear_projection_slice), int8 peer weights, vocab
777, d_model 128, 4 heads, kv latent 64, max_seq_len 512. Decoded int8
elements are sized from committed V7/V8/V9 receipts (about 408M block
elements plus parent peers), so memory traffic and FLOPs are representative.

Weights are synthetic: timings, memory and exactness are meaningful here,
answer accuracy is not. No private checkpoint, Databricks, GPU or network.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import torch

KIMI = {
    "moonshotai/Kimi-K3": "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b",
    "moonshotai/Kimi-K3.1-Pro": "80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
}
SWIGLU_REPOS = ("MiniMaxAI/MiniMax-M2", "MiniMaxAI/MiniMax-M2.1", "MiniMaxAI/MiniMax-M2.5",
                "zai-org/GLM-4.6", "zai-org/GLM-4.7")
SLICE_REPOS = tuple(f"bench/slice-source-{i:02d}" for i in range(20))

# (in_dim, mid_dim) per expert family; slices use (width, rows<=128).
FULL_DIMS = {"kimi": (3584, 3072), "minimax": (3072, 1536), "glm": (5120, 1536)}
SLICE_WIDTHS = (6144, 7168, 4096, 6144, 7168, 12288, 7168, 6144, 4096, 2880,
                5120, 6144, 10240, 4096, 7168, 6144, 8192, 1280, 6144, 7168)
BASE_DIMS = {"swiglu_expert": (4096, 1024), "matrix_proj": (4096, 512), "norm_spectral": (4096, 4096)}


def _scaled(n: int, scale: float, floor: int = 32) -> int:
    return max(floor, int(round(n * scale / 32.0)) * 32)


def bench_tokenizer(num_merges: int = 512):
    """Train the native byte-level BPE on in-repo curriculum text (vocab 777 at 512 merges)."""
    from vincent.neural_fusion.arithmetic_continuation import curriculum
    from vincent.neural_fusion.structured_arithmetic import make_curriculum
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    train, _, _ = curriculum()
    structured, _ = make_curriculum()
    texts = []
    for row in [*train, *structured]:
        texts.extend(m["content"] for m in row["messages"])
    return VincentNeutralTokenizer.train(texts, num_merges=num_merges)


def bench_prompts() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Exact historical 176-task panel prompts and the 36 development prompts used on CPU."""
    from vincent.neural_fusion.arithmetic_continuation import curriculum
    from vincent.neural_fusion.structured_arithmetic import make_curriculum
    from vincent.neural_fusion.paired_checkpoint_eval import fresh_tasks
    _, old_eval, _ = curriculum()
    _, structured_eval = make_curriculum()

    def convert(row, panel):
        return dict(id=row["id"], panel=panel, family=row["provenance"]["family"],
                    prompt=row["messages"][0]["content"], expected=row["provenance"]["exact_answer"])
    historical = ([convert(r, "legacy_32") for r in old_eval]
                  + [convert(r, "structured_72") for r in structured_eval] + fresh_tasks())
    dev = fresh_tasks(seed=261219, per_family=4)
    if len(historical) != 176 or len(dev) != 36:
        raise ValueError("Panel size drift")
    return historical, dev


def _peer_layout(scale: float) -> Tuple[List[List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    repos: List[Tuple[str, str, str]] = []
    for repo, rev in KIMI.items():
        repos.append((repo, rev, "swiglu_expert"))
    for repo in SWIGLU_REPOS:
        repos.append((repo, "bench", "swiglu_expert"))
    for i, repo in enumerate(SLICE_REPOS):
        repos.append((repo, "bench", "matrix_proj" if i % 2 else "norm_spectral"))
    if len(repos) != 27:
        raise AssertionError("27 peers expected")
    base_specs = []
    for repo, rev, kind in repos:
        in_dim, mid = BASE_DIMS[kind]
        in_dim, mid = _scaled(in_dim, scale), _scaled(mid, scale)
        if kind == "swiglu_expert":
            dims = dict(in_dim=in_dim, mid_dim=mid, out_dim=in_dim)
        elif kind == "matrix_proj":
            dims = dict(in_dim=in_dim, mid_dim=mid, out_dim=mid)
        else:
            dims = dict(in_dim=in_dim, mid_dim=in_dim, out_dim=in_dim)
        base_specs.append(dict(repo=repo, revision=rev, kind=kind, quant_format="BENCH_RANDOM_INT8", **dims))
    # Same bucketing rule as build_vincent_native_model: sort by (kind, repo), idx % layers.
    ordered = sorted(base_specs, key=lambda s: (s["kind"], s["repo"]))
    layers: List[List[Dict[str, Any]]] = [[] for _ in range(3)]
    for idx, spec in enumerate(ordered):
        layers[idx % 3].append(spec)

    blocks: Dict[str, List[Dict[str, Any]]] = {}
    kd, km = (_scaled(x, scale) for x in FULL_DIMS["kimi"])
    for repo, rev in KIMI.items():
        blocks[repo] = [dict(repo=repo, revision=rev, kind="kimi_situ_expert", block_id=f"layer-{l}-expert-0",
                             in_dim=kd, mid_dim=km, out_dim=kd, activation="situ", beta=4.0, linear_beta=25.0)
                        for l in (1, 47, 92)]
    for repo in SWIGLU_REPOS:
        fam = "minimax" if repo.startswith("MiniMax") else "glm"
        d, m = (_scaled(x, scale) for x in FULL_DIMS[fam])
        blocks[repo] = [dict(repo=repo, revision="bench", kind="swiglu_expert", block_id=f"layer-{l}-expert-1",
                             in_dim=d, mid_dim=m, out_dim=d) for l in (3, 61)]
    for repo, width in zip(SLICE_REPOS, SLICE_WIDTHS):
        w = _scaled(width, scale)
        rows = min(128, _scaled(128, max(scale, 0.25)))
        blocks[repo] = [dict(repo=repo, revision="bench", kind="linear_projection_slice", block_id=f"rows:w:{s}:{rows}",
                             in_dim=w, mid_dim=rows, out_dim=rows,
                             projection_scope="source_linear_rows_not_full_layer") for s in (0, rows)]
    if sum(len(v) for v in blocks.values()) != 56:
        raise AssertionError("56 blocks expected")
    return layers, blocks


def _fill_quantized(module: torch.nn.Module, gen: torch.Generator) -> None:
    for name, buf in list(module.named_buffers(recurse=False)):
        if name.endswith("_q"):
            buf.copy_(torch.randint(-127, 128, buf.shape, generator=gen, dtype=torch.int16).to(torch.int8))
    for name, buf in list(module.named_buffers(recurse=False)):
        if name.endswith("_scale"):
            q = getattr(module, name[: -len("_scale")] + "_q")
            fan_in = q.shape[1] if q.ndim == 2 else 1
            base = 1.0 / (73.0 * math.sqrt(fan_in))
            buf.copy_(base * (0.5 + torch.rand(buf.shape, generator=gen)))


def _fill_branch(branch: torch.nn.Module, gen: torch.Generator) -> None:
    with torch.no_grad():
        _fill_quantized(branch, gen)
        in_w = branch.in_bridge.weight
        in_w.copy_(torch.randn(in_w.shape, generator=gen) / math.sqrt(in_w.shape[1]))
        out_w = branch.out_bridge.weight
        out_w.copy_(torch.randn(out_w.shape, generator=gen) / math.sqrt(out_w.shape[1]))
        branch.branch_scale.fill_(0.25)


def build_bench_model(*, scale: float = 1.0, seed: int = 261216, vocab_size: int = 777,
                      max_seq_len: int = 512):
    """Return (expanded_model, block_specs). scale=1.0 is the V9B-sized workload."""
    from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM, CHECKPOINT_SCHEMA
    from vincent.neural_fusion.expanded_fusion import install_blocks
    from vincent.neural_fusion.kimi_situ_expansion import branch_factory
    layers, blocks = _peer_layout(scale)
    config = {
        "schema": CHECKPOINT_SCHEMA, "architecture": "VincentNativeLM", "source_backbone": None,
        "external_model_routing": False, "vocab_size": vocab_size, "d_model": 128, "num_heads": 4,
        "kv_latent_dim": 64, "num_layers": 3, "max_seq_len": max_seq_len, "use_int8_peer_weights": True,
        "top_k": None, "peer_count": 27, "layer_peer_specs": layers,
    }
    torch.manual_seed(seed)
    parent = VincentNativeLM(config)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, peer in parent.iter_peers():
            _fill_branch(peer, gen)
        for layer in parent.layers:
            layer.router.weight.copy_(torch.randn(layer.router.weight.shape, generator=gen) * 0.5 / math.sqrt(128))
    model = install_blocks(parent, blocks, branch_factory)
    del parent
    with torch.no_grad():
        from vincent.neural_fusion.expanded_fusion import PeerBlockBank
        for _, peer in model.iter_peers():
            if isinstance(peer, PeerBlockBank):
                for block in peer.blocks:
                    _fill_branch(block, gen)
                peer.gains.copy_(0.05 + 0.15 * torch.rand(peer.gains.shape, generator=gen))
    model.eval().requires_grad_(False)
    return model, blocks


def inventory(model) -> Dict[str, Any]:
    from vincent.neural_fusion.expanded_fusion import PeerBlockBank
    banks = [p for _, p in model.iter_peers() if isinstance(p, PeerBlockBank)]
    int8 = sum(b.numel() for b in model.buffers() if b.dtype == torch.int8)
    fp32 = sum(p.numel() for p in model.parameters()) + sum(
        b.numel() for b in model.buffers() if b.dtype == torch.float32)
    kinds: Dict[str, int] = {}
    for bank in banks:
        for spec in model.config["peer_expansion"][bank.repo]:
            kinds[spec["kind"]] = kinds.get(spec["kind"], 0) + 1
    return {"peers": len(model.peer_ids), "blocks": sum(len(b.blocks) for b in banks), "block_kinds": kinds,
            "int8_elements": int(int8), "fp32_elements": int(fp32),
            "dequantized_fp32_bytes": int(int8) * 4, "resident_bytes": int(int8) + 4 * int(fp32)}


def probe_batch(tok, rows: Sequence[Dict[str, Any]], max_seq_len: int = 512):
    """Nine-row padded conditional probe, built exactly as frozen_parent_diagnostic does."""
    from experiments.v9b_r3.frozen_parent_diagnostic import answer_span
    small = list({r["family"]: r for r in reversed(rows)}.values())
    encoded = [answer_span(tok, r["prompt"], "ANSWER: " + str(r["expected"]), max_seq_len) for r in small]
    width = max(len(ids) - 1 for ids, _ in encoded)
    x = torch.tensor([ids[:-1] + [tok.pad_token_id] * (width - len(ids) + 1) for ids, _ in encoded])
    return x, encoded, small
