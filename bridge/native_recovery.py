"""Private read-only Files API transfer and bounded native restore (no compute API)."""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

VOLUME = '/Volumes/workspace/default/vincent_checkpoints/'
PARENT = 'native_sampled_recovery_v9b/'
INPUTS = 'native_unification_inputs_v2/'
LIMIT = 1024**3
CHUNK = 4*1024**2


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def member(name):
    p = PurePosixPath(name)
    if str(p) != name or not re.fullmatch(r'[A-Za-z0-9_./-]+', name) or '..' in p.parts:
        raise ValueError('Invalid relative asset path')
    if name.startswith(PARENT) and len(p.parts) == 2 and (p.name in ('provenance_manifest.json', 'VINCent_COMPLETE.json', 'config.json', 'tokenizer.json', 'model.safetensors.index.json') or re.fullmatch(r'model-\d+\.safetensors', p.name)):
        return p
    if name in {INPUTS+'corpus/reference-structured-clean.jsonl', INPUTS+'corpus/receipt.json', INPUTS+'validation/data/quant/corpus_v1/validation.jsonl', INPUTS+'validation/data/quant/real_v2/validation.jsonl'}:
        return p
    raise ValueError('Asset outside reviewed V9B inputs')


def download(session, host, name, root, digest, size, *, free_verified=False, chunk=CHUNK, seconds=600):
    """Resume only pinned files; all ranges are checked before committing bytes."""
    if not free_verified:
        raise PermissionError('Verified zero-cost transfer required')
    p = member(name)
    u = urlsplit(host)
    if u.scheme != 'https' or not u.hostname or u.username or u.password or u.path not in ('', '/') or u.query or u.fragment:
        raise ValueError('Require trusted HTTPS workspace origin')
    if not re.fullmatch(r'[0-9a-f]{64}', digest) or not 0 < size <= LIMIT or not 0 < chunk <= CHUNK or not 0 < seconds <= 7200:
        raise ValueError('Invalid pinned digest or transfer bounds')
    root = Path(root)
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_mode & 0o077:
        raise ValueError('Use a dedicated private 0700 directory')
    dest = root.joinpath(*p.parts)
    for directory in reversed(dest.parents):
        if directory == root or root in directory.parents:
            directory.mkdir(mode=0o700, exist_ok=True)
            if directory.is_symlink() or directory.stat().st_mode & 0o077:
                raise ValueError('Unsafe private destination')
    part = dest.with_name(dest.name+'.part')
    for f in (dest, part):
        if f.is_symlink() or (f.exists() and (not f.is_file() or f.stat().st_nlink != 1 or f.stat().st_mode & 0o077)):
            raise ValueError('Unsafe private file')
    if dest.exists():
        if dest.stat().st_size != size or sha(dest) != digest:
            raise ValueError('Existing destination mismatch')
        return size
    url = host.rstrip('/')+'/api/2.0/fs/files'+quote(VOLUME+name, safe='/')
    deadline = time.monotonic()+seconds
    opts = dict(allow_redirects=False, timeout=(10, 30), headers={'Accept-Encoding':'identity'})
    with session.head(url, **opts) as r:
        modified = r.headers.get('Last-Modified')
        if r.status_code != 200 or int(r.headers.get('Content-Length', '-1')) != size or not modified:
            raise PermissionError('File metadata denied or changed')
    fd = os.open(part, os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'r+b') as f:
        offset = f.seek(0, 2)
        if offset > size:
            raise ValueError('Partial file exceeds expected size')
        while offset < size:
            if time.monotonic() >= deadline:
                raise TimeoutError('Transfer budget exhausted; resume later')
            end = min(offset+chunk, size)-1
            headers = {**opts['headers'], 'Range':f'bytes={offset}-{end}', 'If-Unmodified-Since':modified}
            with session.get(url, **{**opts, 'headers':headers}, stream=True) as r:
                if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {offset}-{end}/{size}' or r.headers.get('Last-Modified') != modified or int(r.headers.get('Content-Length','-1')) != end-offset+1 or r.headers.get('Content-Encoding','identity') != 'identity':
                    raise ValueError('Range rejected or remote file changed')
                data = bytearray()
                for block in r.iter_content(65536):
                    if time.monotonic() >= deadline or len(data)+len(block) > end-offset+1:
                        raise ValueError('Range time or size bound exceeded')
                    data.extend(block)
                if len(data) != end-offset+1:
                    raise ValueError('Truncated range')
            f.write(data); f.flush(); os.fsync(f.fileno())
            offset = end+1
    if sha(part) != digest:
        raise ValueError('Pinned SHA-256 mismatch; quarantine partial file')
    os.link(part, dest); part.unlink()
    return size


def restore_streamed(root, *, max_bytes=LIMIT, phase_hook=None):
    """Restore the immutable native checkpoint with bounded, stage-visible memory."""
    import torch
    from safetensors import safe_open
    import copy
    from vincent.neural_fusion.expanded_fusion import PeerBlockBank
    from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM, CHECKPOINT_SCHEMA
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.kimi_situ_expansion import branch_factory

    def phase(name):
        if phase_hook is not None:
            phase_hook(name)

    root = Path(root)
    phase('manifest_read')
    manifest = json.loads((root/'provenance_manifest.json').read_text())
    phase('manifest_validation')
    if manifest['schema'] != CHECKPOINT_SCHEMA or manifest['source_backbone'] is not None:
        raise ValueError('Invalid expanded checkpoint')

    phase('checkpoint_integrity')
    expected = {**manifest['shard_sha256'], 'config.json':manifest['config_sha256'], 'model.safetensors.index.json':manifest['index_sha256'], 'tokenizer.json':manifest['tokenizer_file_sha256']}
    total = 0
    for name, digest in expected.items():
        p = root/name
        if Path(name).name != name or p.is_symlink() or not p.is_file():
            raise ValueError('Invalid checkpoint member')
        total += p.stat().st_size
        if total > max_bytes or sha(p) != digest:
            raise ValueError('Checkpoint size/checksum mismatch')

    phase('config_read')
    config = json.loads((root/'config.json').read_text())
    specs = config.pop('peer_expansion')
    if any(s['kind'] in ('clamped_swiglu_expert','mamba2_ssm_block','mla_latent_block') for ss in specs.values() for s in ss):
        from vincent.fusion_research.quant_adapters import unified_branch_factory as branch_factory

    # This model is newly constructed for this restore. Do not call install_blocks():
    # that helper deep-copies the entire initialized parameter graph before weights load.
    phase('model_construct')
    model = VincentNativeLM(config)

    phase('peer_inventory')
    locations = {p.repo: (layer, i, p) for layer in model.layers
                 for i, p in enumerate(layer.peers)}
    if len(locations) != len(model.peer_ids) or set(specs) - set(locations):
        raise ValueError('Invalid peer inventory')

    phase('expansion_install')
    for repo, blocks in specs.items():
        layer, index, peer = locations[repo]
        if not blocks:
            raise ValueError('Empty expansion')
        seen = set()
        new_blocks = []
        for spec in blocks:
            if (spec['repo'] != repo or spec['revision'] != peer.revision
                    or spec['kind'] not in ('swiglu_expert', 'swiglu_expert_paired', 'kimi_situ_expert',
                        'linear_projection_slice', 'clamped_swiglu_expert',
                        'mamba2_ssm_block', 'mla_latent_block')
                    or spec['block_id'] in seen):
                raise ValueError('Invalid peer expansion spec')
            seen.add(spec['block_id'])
            phase('expansion_block_build')
            block = branch_factory(spec, model.d_model, use_int8=model.use_int8)
            reference = next(peer.parameters())
            new_blocks.append(block.to(device=reference.device, dtype=reference.dtype))
        phase('expansion_bank_wrap')
        layer.peers[index] = PeerBlockBank(peer, new_blocks).to(next(peer.parameters()).device)

    phase('expansion_config_bind')
    model.config['peer_expansion'] = copy.deepcopy(specs)
    if list(model.peer_ids) != manifest['peer_ids'] or len(model.peer_ids) != manifest['peer_count']:
        raise ValueError('Peer inventory mismatch')

    phase('tensor_index_read')
    index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    target = model.state_dict()
    seen = set()
    phase('tensor_inventory')
    if set(target) != set(index) or len(index) != manifest['tensor_count']:
        raise ValueError('Checkpoint tensor inventory mismatch')

    phase('tensor_alias_check')
    pointers = [v.untyped_storage().data_ptr() for v in target.values() if v.numel()]
    if len(set(pointers)) != len(pointers):
        raise ValueError('Aliased state requires reference restore')

    with torch.no_grad():
        for name in manifest['shard_sha256']:
            phase('tensor_shard_open')
            with safe_open(str(root/name), framework='pt', device='cpu') as shard:
                for key in shard.keys():
                    if key in seen or index.get(key) != name:
                        raise ValueError('Shard/index mismatch')
                    phase('tensor_materialize')
                    tensor = shard.get_tensor(key)
                    phase('tensor_shape_dtype_check')
                    if tensor.shape != target[key].shape or tensor.dtype != target[key].dtype:
                        raise ValueError('Tensor shape/dtype mismatch')
                    phase('tensor_copy')
                    target[key].copy_(tensor)
                    seen.add(key)
                    del tensor

    phase('tensor_completeness')
    if seen != set(index) or any(sha(root/name) != digest for name,digest in expected.items()):
        raise ValueError('Incomplete or changed checkpoint')

    phase('tokenizer_load')
    tokenizer = VincentNeutralTokenizer.load(root/'tokenizer.json')
    phase('restore_complete')
    return model, tokenizer, manifest


def head_step(model, ids, labels, optimizer, *, accumulation=1):
    """Frozen upstream only; no gradient through peers, no precision changes."""
    import torch
    import torch.nn.functional as F
    if not 1 <= accumulation <= 8 or ids.device.type != 'cpu' or labels.shape != ids.shape:
        raise ValueError('Invalid bounded training batch')
    if any(p.requires_grad for n,p in model.named_parameters() if not n.startswith('lm_head.')):
        raise ValueError('Head-only experiment requires frozen upstream')
    model.eval()
    with torch.no_grad():
        hidden = model(ids)['hidden']
    logits = model.lm_head(hidden)
    loss = F.cross_entropy(logits[:,:-1,:].reshape(-1,model.vocab_size), labels[:,1:].reshape(-1), ignore_index=-100)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss')
    (loss/accumulation).backward()
    return loss.item()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('name'); p.add_argument('root'); p.add_argument('--sha256', required=True); p.add_argument('--size', type=int, required=True); p.add_argument('--verified-free-transfer', action='store_true'); a = p.parse_args()
    import requests
    try:
        with requests.Session() as s:
            s.trust_env = False
            s.headers['Authorization'] = 'Bearer '+os.environ['DATABRICKS_TOKEN']
            n = download(s, os.environ['DATABRICKS_HOST'], a.name, a.root, a.sha256, a.size, free_verified=a.verified_free_transfer)
        print(json.dumps({'verified_bytes':n}))
    except Exception as e:
        p.exit(2, 'Private transfer stopped: '+type(e).__name__+'\n')
