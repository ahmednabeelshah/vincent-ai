"""Model-neutral Vincent fusion: a single differentiable graph, no source backbone.

Coordinates the full 27-peer Vincent-native heterogeneous neural unification
pipeline (vincent.neural_fusion.vincent_native) while preserving the backwards-
compatible diagnostic block primitives.
"""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

from .fusion_architecture import blueprint

ROOT = Path(__file__).parent
LATENT = 128


def manifest():
    p = blueprint()
    if len(p["models"]) != 27 or len(p["datasets"]) != 29 or len(p["pair_screen"]) != 351:
        raise ValueError("Source scope drift")
    sources = [
        {
            "repo": m["repo"],
            "revision": m["revision"],
            "role": "peer_source",
            "full_contribution_verified": False,
        }
        for m in p["models"]
    ]
    if len({m["repo"] for m in sources}) != 27:
        raise ValueError("Duplicate source")
    return {
        "schema": "vincent-native-neutral-fusion-v1",
        "target": {
            "architecture": "Vincent-native heterogeneous neural graph",
            "source_backbone": None,
            "tokenizer_selected": True,
            "tokenizer_schema": "vincent-neutral-bpe-v1",
            "full_model_dimensions_selected": False,
        },
        "models": sources,
        "datasets": p["datasets"],
        "pair_count": 351,
        "individual_source_training": False,
        "external_model_routing": False,
        "full_model_integration_verified": False,
        "training_ready": False,
    }


def graph_class():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Peer(nn.Module):
        def __init__(self, weights, latent):
            super().__init__()
            if set(weights) != {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}:
                raise ValueError("Incomplete peer expert")
            gate, up, down = [
                weights[k] for k in ("gate_proj.weight", "up_proj.weight", "down_proj.weight")
            ]
            if (
                gate.ndim != 2
                or gate.shape != up.shape
                or down.shape != gate.T.shape
                or any(w.dtype != torch.float32 for w in (gate, up, down))
            ):
                raise ValueError("Peer tensor schema")
            self.register_buffer("gate", gate.contiguous())
            self.register_buffer("up", up.contiguous())
            self.register_buffer("down", down.contiguous())
            h = gate.shape[1]
            self.in_bridge = nn.Linear(latent, h, bias=False)
            self.out_bridge = nn.Linear(h, latent, bias=False)

        def forward(self, x):
            v = self.in_bridge(x)
            y = F.linear(F.silu(F.linear(v, self.gate)) * F.linear(v, self.up), self.down)
            return self.out_bridge(y)

    class Graph(nn.Module):
        def __init__(self, peers, latent=LATENT):
            super().__init__()
            if len(peers) < 2 or not isinstance(latent, int) or latent < 1:
                raise ValueError("Peer graph schema")
            self.ids = tuple(p[0] for p in peers)
            if len(set(self.ids)) != len(self.ids):
                raise ValueError("Duplicate peer")
            self.peers = nn.ModuleList(Peer(w, latent) for _, w in peers)
            self.latent = latent
            self.mix = nn.Linear(latent * len(peers), latent, bias=False)
            self.norm = nn.LayerNorm(latent)

        def forward(self, x, omit=None):
            if x.shape[-1] != self.latent:
                raise ValueError("Latent width mismatch")
            if omit is not None and omit not in self.ids:
                raise ValueError("Unknown ablation")
            branches = [
                p(x) if repo != omit else torch.zeros_like(x)
                for repo, p in zip(self.ids, self.peers)
            ]
            return self.norm(x + self.mix(torch.cat(branches, dim=-1)))

    return Graph


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_real(prior):
    from .minimax_expert_function import REPOS as MM
    from .minimax_expert_function import load
    from .native_expert_validation import REPOS as GLM
    from .native_expert_validation import source_record
    from .unified_preparation import inventory

    prior = Path(prior)
    known = json.loads((ROOT / "native_expert_validation_receipt_2026-12-13.json").read_text())
    if sha(prior) != known["prior_artifact_sha256"]:
        raise ValueError("Prior expert evidence changed")
    a = json.loads(prior.read_text())
    f = [
        x
        for x in a["families"]
        if x["layer"] == 3 and x["expert"] == 1 and tuple(s["repo"] for s in x["sources"]) == GLM
    ]
    if len(f) != 1:
        raise ValueError("Prior GLM identity")
    g = {s["repo"]: s for s in f[0]["sources"]}
    m = {
        s["repo"]: s
        for s in json.loads((ROOT / "minimax_fp8_scale_receipt_2026-12-13.json").read_text())["sources"]
    }
    sources = {s["repo"]: s for s in blueprint()["models"]}
    peers = []
    meta = []
    for repo in (*GLM, *MM):
        item = inventory(sources[repo])
        if repo in g:
            weights, info = source_record(item, g[repo])
        else:
            weights, other, info = load(item, m[repo])
            del other
        peers.append((repo, weights))
        meta.append(info)
    return peers, meta


def diagnostic(peers, meta):
    import torch
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(2)
    torch.manual_seed(261213)
    Graph = graph_class()
    g = Graph(peers)
    x = torch.randn(8, LATENT, requires_grad=True)
    v = torch.randn(8, LATENT)
    y = g(x)
    (y * v).sum().backward()
    if not torch.isfinite(y).all() or not torch.isfinite(x.grad).all():
        raise ValueError("Invalid joint computation")
    contributions = []
    with torch.no_grad():
        for repo, p in zip(g.ids, g.peers):
            grad = [p.in_bridge.weight.grad, p.out_bridge.weight.grad]
            norms = [
                float(t.norm()) if t is not None and torch.isfinite(t).all() else 0.0 for t in grad
            ]
            delta = float((y.detach() - g(x.detach(), omit=repo)).norm())
            if not all(math.isfinite(n) and n > 0 for n in (*norms, delta)):
                raise ValueError("Disconnected peer")
            contributions.append(
                {
                    "repo": repo,
                    "input_bridge_gradient_norm": norms[0],
                    "output_bridge_gradient_norm": norms[1],
                    "ablation_l2": delta,
                }
            )
        with tempfile.TemporaryDirectory(prefix="vincent-neutral-") as tmp:
            path = Path(tmp) / "fusion-block.safetensors"
            save_file({k: t.detach().contiguous() for k, t in g.state_dict().items()}, str(path))
            checkpoint_sha = sha(path)
            size = path.stat().st_size
            blank = [
                (repo, {k: torch.empty_like(w) for k, w in weights.items()})
                for repo, weights in peers
            ]
            restored = Graph(blank)
            restored.load_state_dict(load_file(str(path)), strict=True)
            if not torch.equal(y.detach(), restored(x.detach())):
                raise ValueError("Checkpoint reload parity failed")
    result = manifest()
    result.update(
        status="REAL_HETEROGENEOUS_FUSION_BLOCK_VERIFIED",
        integrated_sampled_experts=len(peers),
        full_models_integrated=0,
        peer_sources=meta,
        peer_contributions=contributions,
        diagnostic_latent_width=LATENT,
        checkpoint_reload_exact=True,
        temporary_block_checkpoint_sha256=checkpoint_sha,
        temporary_block_checkpoint_bytes=size,
        checkpoint_published=False,
        bridge_training_performed=False,
        semantic_alignment_verified=False,
        standalone_language_model=False,
    )
    return result


if __name__ == "__main__":
    from .vincent_native.unify_pipeline import run_unification

    p = argparse.ArgumentParser()
    p.add_argument("--prior", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--terms", default=None)
    p.add_argument("--corpus", default=None)
    p.add_argument("--validation-root", default=None)
    a = p.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt = run_unification(
        experts_path=Path(a.prior),
        out_dir=out.parent,
        terms_path=Path(a.terms) if a.terms else None,
        corpus_dir=Path(a.corpus) if a.corpus else None,
        validation_root=Path(a.validation_root) if a.validation_root else None,
        d_model=LATENT,
        num_merges=512,
        pilot_steps=64,
        pilot_batch_size=4,
        train_per_kind=128,
        validation_per_kind=32,
        expand_references=bool(a.corpus),
    )
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

# CI retrigger: corrected diagnostic length, corpus inputs, and device placement.
