"""Incremental multi-block fusion: preserve the trained parent and add peer-native blocks.
No source backbone, external inference, or claim of complete source-model fusion.
"""
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn


class PeerBlockBank(nn.Module):
    """Keep original peer and attach independently gated source blocks inside its route."""
    def __init__(self, base, blocks):
        super().__init__()
        self.base = base
        self.blocks = nn.ModuleList(blocks)
        self.gains = nn.Parameter(torch.zeros(len(blocks)))
        self.repo = base.repo
        self.slot_id = getattr(base, "slot_id", base.repo)
        self.revision = base.revision

    def forward(self, x):
        out = self.base(x)
        for gain, block in zip(self.gains, self.blocks):
            out = out + gain.to(out.dtype) * block(x)
        return out

    @property
    def in_bridge(self):
        return self.base.in_bridge

    @property
    def out_bridge(self):
        return self.base.out_bridge

    @property
    def branch_scale(self):
        return self.base.branch_scale


def _locations(model):
    return {layer.peer_ids[i]: (layer, i, p) for layer in model.layers
            for i, p in enumerate(layer.peers)}


def install_blocks(model, specs, factory, *, tensors=None):
    """Install on a copy, never overwrite the supplied parent. Specs bind each block
    to its original peer/revision; factory must construct a compatible neural module.
    No optimizer step and no implicit authorization for source use.
    """
    if model.config.get('source_backbone') is not None or model.config.get('peer_expansion'):
        raise ValueError('Expected unexpanded model-neutral parent')
    loc = _locations(model)
    if len(loc) != len(model.peer_ids) or not specs:
        raise ValueError('Invalid peer inventory or empty expansion')
    for repo, blocks in specs.items():
        if repo not in loc or not blocks:
            raise ValueError('Unknown peer or empty block list')
        seen = set()
        for spec in blocks:
            if spec['repo'] != loc[repo][2].repo or spec['revision'] != loc[repo][2].revision or spec.get('slot_id', spec['repo']) != repo:
                raise ValueError('Peer/revision mismatch')
            key = spec['block_id']
            if key in seen or spec['kind'] not in ('swiglu_expert', 'kimi_situ_expert', 'linear_projection_slice', 'clamped_swiglu_expert', 'mamba2_ssm_block', 'mla_latent_block'):
                raise ValueError('Duplicate or unsupported block')
            seen.add(key)
    result = copy.deepcopy(model)
    loc = _locations(result)
    for repo, blocks in specs.items():
        layer, i, base = loc[repo]
        new = []
        for spec in blocks:
            block = factory(spec, result.d_model, use_int8=result.use_int8)
            if tensors is not None:
                block.load_peer_tensors(tensors[(repo, spec['block_id'])])
            ref = next(base.parameters())
            new.append(block.to(device=ref.device, dtype=ref.dtype))
        layer.peers[i] = PeerBlockBank(base, new).to(next(base.parameters()).device)
    result.config['peer_expansion'] = copy.deepcopy(specs)
    return result


def kimi_specs(receipt):
    """Reuse the exact prior packed-weight receipts, including all three projections.
    Four complete expert candidates, two peers x two layers; no new source attestations.
    """
    expected = {'moonshotai/Kimi-K3', 'moonshotai/Kimi-K3.1-Pro'}
    if len(receipt['sources']) != 2 or {r['repo'] for r in receipt['sources']} != expected:
        raise ValueError('Unexpected Kimi scope')
    result = {}
    for row in receipt['sources']:
        blocks = []
        for layer in (1, 92):
            prefix = f'language_model.model.layers.{layer}.block_sparse_moe.experts.0.'
            evidence = {}
            shapes = {}
            for source, target in (('w1', 'gate_proj.weight'), ('w2', 'down_proj.weight'), ('w3', 'up_proj.weight')):
                key = prefix + source + '.weight_packed'
                scale = prefix + source + '.weight_scale'
                w, s = row['tensor_evidence'][key], row['tensor_evidence'][scale]
                m, n = w['shape']
                if n % 16 or s['shape'] != [m, n // 16] or w['dtype'] != 'U8' or s['dtype'] != 'U8':
                    raise ValueError('Packed expert schema drift')
                for name, rec in ((key, w), (scale, s)):
                    if rec['bytes'] != rec['shape'][0] * rec['shape'][1] or len(bytes.fromhex(rec['sha256'])) != 32:
                        raise ValueError('Invalid prior evidence')
                    evidence[name] = rec['sha256']
                shapes[target] = (m, n * 2)
            mid, hidden = shapes['gate_proj.weight']
            if shapes['up_proj.weight'] != (mid, hidden) or shapes['down_proj.weight'] != (hidden, mid):
                raise ValueError('Expert shape mismatch')
            blocks.append(dict(repo=row['repo'], revision=row['revision'], kind='kimi_situ_expert_candidate',
                               block_id=f'layer-{layer}-expert-0', in_dim=hidden, mid_dim=mid,
                               out_dim=hidden, source_hashes=evidence,
                               quant_format='MXFP4_REFERENCE_DECODED', rights_category='OWNER_RETAINED_RESEARCH_INVENTORY',
                               activation='situ', semantics_verified=False))
        result[row['repo']] = blocks
    return result


def load_kimi_blocks(receipt, recovery, *, review=None):
    """Load retained Kimi candidates using the actual SiTU latent expert core.
    Source revision, tensor hashes and pinned configuration are still verified.
    The old review argument is retained for compatibility; no duplicate license gate.
    """
    from .kimi_situ_expansion import load_blocks
    return load_blocks(receipt, recovery)


def verify_expansion(parent, expanded, ids, labels):
    """Test zero-gain compatibility then joint gradient and per-block ablation.
    Leaves candidate gains at zero after diagnostics; no training or promotion.
    """
    parent.eval(); expanded.eval()
    banks = [p for _, p in expanded.iter_peers() if isinstance(p, PeerBlockBank)]
    if not banks or tuple(parent.peer_ids) != tuple(expanded.peer_ids):
        raise ValueError('Peer coverage drift')
    with torch.no_grad():
        if any(torch.count_nonzero(p.gains).item() for p in banks):
            raise ValueError('Expected initial zero gates')
        baseline = parent(ids)['logits']
        if not torch.equal(baseline, expanded(ids)['logits']):
            raise ValueError('Parent parity failure')
        for p in banks:
            p.gains.fill_(0.125)
    try:
        expanded.zero_grad(set_to_none=True)
        output = expanded(ids, labels=labels)
        if not torch.isfinite(output['loss']):
            raise ValueError('Nonfinite joint loss')
        output['loss'].backward()
        base = output['logits'].detach()
        details = []
        for p in banks:
            for i, block in enumerate(p.blocks):
                grad = block.in_bridge.weight.grad
                if grad is None or not torch.isfinite(grad).all() or grad.norm().item() <= 0:
                    raise ValueError('Disconnected expansion block')
                with torch.no_grad():
                    p.gains[i] = 0
                    delta = (expanded(ids)['logits'] - base).norm().item()
                    p.gains[i] = 0.125
                if not delta > 0 or not torch.isfinite(torch.tensor(delta)):
                    raise ValueError('No functional expansion contribution')
                details.append(dict(repo=p.repo, block=i, gradient_norm=grad.norm().item(), logit_delta=delta))
        return dict(parent_parity=True, peers=len(expanded.peer_ids), blocks_verified=len(details), details=details,
                    full_fusion=False, trained=False)
    finally:
        with torch.no_grad():
            for p in banks:
                p.gains.zero_()
        expanded.zero_grad(set_to_none=True)


def restore_expanded_checkpoint(root, *, max_bytes=1024**3):
    """Load a standalone expanded checkpoint written by the existing sharded writer.
    No parent checkpoint or external model is required at inference time.
    """
    from safetensors.torch import load_file
    from .vincent_native.architecture import VincentNativeLM, HeterogeneousPeerBranch, CHECKPOINT_SCHEMA
    from .vincent_native.tokenizer import VincentNeutralTokenizer
    root = Path(root)
    manifest = json.loads((root / 'provenance_manifest.json').read_text())
    if manifest['schema'] != CHECKPOINT_SCHEMA or manifest['source_backbone'] is not None:
        raise ValueError('Invalid expanded checkpoint')
    expected = dict(manifest['shard_sha256'])
    expected.update({'config.json': manifest['config_sha256'],
                     'model.safetensors.index.json': manifest['index_sha256'],
                     'tokenizer.json': manifest['tokenizer_file_sha256']})
    total = 0
    for name, digest in expected.items():
        p = root / name
        if Path(name).name != name or p.is_symlink() or not p.is_file():
            raise ValueError('Invalid checkpoint member')
        total += p.stat().st_size
        if total > max_bytes:
            raise ValueError('Checkpoint size cap')
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(1024**2), b''):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError('Checkpoint checksum mismatch')
    config = json.loads((root / 'config.json').read_text())
    specs = config.pop('peer_expansion')
    from .kimi_situ_expansion import branch_factory
    if config.get('four_source_migration') or any(s['kind'] in ('clamped_swiglu_expert','mamba2_ssm_block','mla_latent_block') for ss in specs.values() for s in ss):
        from ..fusion_research.quant_adapters import unified_branch_factory
        factory = unified_branch_factory
    else:
        factory = branch_factory
    # Fresh graph, so no expensive deep copy of newly allocated tensors is necessary.
    model = VincentNativeLM(config)
    locations = _locations(model)
    if not specs or set(specs) - set(locations):
        raise ValueError("Invalid expansion inventory")
    supported = {"swiglu_expert", "kimi_situ_expert", "linear_projection_slice",
                 "clamped_swiglu_expert", "mamba2_ssm_block", "mla_latent_block"}
    for owner, blocks in specs.items():
        layer, i, base = locations[owner]
        if not blocks or len({b["block_id"] for b in blocks}) != len(blocks):
            raise ValueError("Empty or duplicate expansion")
        for b in blocks:
            if (b["repo"] != base.repo or b["revision"] != base.revision
                    or b.get("slot_id", b["repo"]) != owner or b["kind"] not in supported):
                raise ValueError("Expansion source/slot mismatch")
        ref = next(base.parameters())
        new_blocks = [factory(b, model.d_model, use_int8=model.use_int8).to(device=ref.device, dtype=ref.dtype) for b in blocks]
        layer.peers[i] = PeerBlockBank(base, new_blocks)
    model.config["peer_expansion"] = copy.deepcopy(specs)
    if list(model.peer_ids) != manifest['peer_ids'] or len(model.peer_ids) != manifest['peer_count']:
        raise ValueError('Checkpoint peer inventory mismatch')
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    from safetensors import safe_open
    target = model.state_dict()
    if set(target) != set(index) or len(index) != manifest["tensor_count"]:
        raise ValueError("Checkpoint graph inventory mismatch")
    seen = set()
    with torch.no_grad():
        for name in manifest["shard_sha256"]:
            with safe_open(str(root / name), framework="pt", device="cpu") as shard:
                for k in shard.keys():
                    if k in seen or index.get(k) != name:
                        raise ValueError("Shard/index mismatch")
                    v = shard.get_tensor(k)
                    if v.shape != target[k].shape or v.dtype != target[k].dtype:
                        raise ValueError("Checkpoint tensor schema mismatch")
                    target[k].copy_(v)
                    seen.add(k)
    if seen != set(index):
        raise ValueError("Incomplete checkpoint")
    return model, VincentNeutralTokenizer.load(root / 'tokenizer.json'), manifest


def build_private_candidate(parent_path, parent_manifest_sha, receipt, recovery, review, out, ids, labels):
    """Actual pretrained expansion entrypoint; requires verified parent and rights.
    Produces a new standalone private candidate, never overwrites or promotes.
    """
    from .vincent_native.architecture import load_vincent_checkpoint, HeterogeneousPeerBranch, save_vincent_checkpoint
    parent_path, out = Path(parent_path), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError('Preserve existing checkpoint')
    if hashlib.sha256((parent_path / 'provenance_manifest.json').read_bytes()).hexdigest() != parent_manifest_sha:
        raise ValueError('Parent manifest drift')
    parent, tokenizer, manifest = load_vincent_checkpoint(parent_path)
    if len(parent.peer_ids) != 27:
        raise ValueError('Expected all 27 parent peers')
    specs, weights = load_kimi_blocks(receipt, recovery, review=review)
    from .kimi_situ_expansion import branch_factory
    expanded = install_blocks(parent, specs, branch_factory, tensors=weights)
    del weights
    result = verify_expansion(parent, expanded, ids, labels)
    with torch.no_grad():
        for _, peer in expanded.iter_peers():
            if isinstance(peer, PeerBlockBank):
                peer.gains.fill_(0.125)
        before = parent(ids, labels=labels)['ce_loss'].item()
        after = expanded(ids, labels=labels)['ce_loss'].item()
        logits = expanded(ids)['logits']
        if not torch.isfinite(logits).all() or not torch.isfinite(torch.tensor([before, after])).all():
            raise ValueError('Nonfinite active candidate')
    save_vincent_checkpoint(expanded, tokenizer, out, extra_provenance={
        'parent_manifest_sha256': parent_manifest_sha, 'private_research_only': True,
        'full_fusion': False, 'promoted': False, 'native_kernel_parity': False})
    restored, _, _ = restore_expanded_checkpoint(out)
    restored.eval()
    with torch.no_grad():
        if not torch.equal(logits, restored(ids)['logits']):
            raise ValueError('Expanded checkpoint reload mismatch')
    return {**result, 'active_blocks': result['blocks_verified'], 'reload_exact': True,
            'parent_ce': before, 'candidate_ce': after, 'promoted': False}
