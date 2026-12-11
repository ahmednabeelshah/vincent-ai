"""Read-only Qwen V8 recovery audit. No GPU, network, writes or pickle loading."""
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path('/Volumes/workspace/default/vincent_checkpoints/vincent/gpu_readiness/quant_v8')
HEX = re.compile(r'[a-f0-9]{64}\Z')
ID = re.compile(r'ckpt-\d{8}-[a-f0-9]{12}\Z')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    require(path.is_file() and not path.is_symlink(), 'Missing or unsafe file: ' + path.name)
    h = hashlib.sha256(); size = 0
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**21), b''):
            h.update(block); size += len(block)
    return h.hexdigest(), size

def read_json(path):
    require(path.is_file() and not path.is_symlink(), 'Missing or unsafe JSON: ' + path.name)
    return json.loads(path.read_text())

def verify_checkpoint(store, ckpt, grid, optimizer=False):
    require(isinstance(ckpt, str) and ID.fullmatch(ckpt), 'Invalid checkpoint ID')
    d = store / ckpt
    require(d.is_dir() and not d.is_symlink(), 'Missing or unsafe checkpoint directory')
    raw = d / 'manifest.json'; sha, _ = digest(raw)
    marker = d / 'COMMITTED'; digest(marker)
    require(marker.read_text().strip() == sha, 'Commit marker mismatch')
    m = read_json(raw)
    require(m.get('format') == 'vincent-quant-adapter-v1' and m.get('id') == ckpt, 'Manifest identity mismatch')
    require(m.get('config_hash') == grid['config_hash'] and m.get('dataset_sha256') == grid['train_sha256'], 'Checkpoint lineage mismatch')
    files = m['files']; require(isinstance(files, dict) and files, 'Empty manifest')
    for name, info in files.items():
        require(isinstance(name, str) and Path(name).name == name and name not in ('.', '..'), 'Unsafe manifest file name')
        require(digest(d / name) == (info['sha256'], info['bytes']), 'File hash or size mismatch: ' + name)
    require({p.name for p in d.glob('*.safetensors')} <= files.keys(), 'Unlisted tensor files')
    shards = m['adapter']['shards']; require(shards and all(s in files and s.endswith('.safetensors') for s in shards), 'Missing adapter shards')
    require('trainer_state.json' in files, 'Missing trainer state')
    ts = read_json(d / 'trainer_state.json'); require(ts['step'] == m['step'], 'Trainer step mismatch')
    if optimizer:
        opt = m.get('optimizer') or {}; oshards = opt.get('shards', [])
        require(oshards and all(s in files and s.endswith('.safetensors') for s in oshards) and 'optimizer_groups.json' in files, 'Missing optimizer state')
        c = ts['candidate']; step = m['step']
        require(step >= 250 and c['next_step'] == step and len(c['losses']) == step and len(c['lrs']) == step, 'Resume cursor mismatch')
        require(ts.get('rng') and c.get('stopper') and c.get('expect'), 'Missing RNG, selection or cursor state')
        require(ts.get('lr') == 5e-5 and ts.get('config_hash') == grid['config_hash'], 'Candidate identity mismatch')
    return {'id': ckpt, 'step': m['step'], 'manifest_sha256': sha, 'optimizer_verified': optimizer}

def audit(root=ROOT):
    root = Path(root); grid = read_json(root / 'grid_state.json')
    require(grid.get('schema') == 'vincent.quant.v7.grid/1', 'Unexpected grid schema')
    for k in ('config_hash', 'train_sha256', 'validation_sha256'):
        require(isinstance(grid.get(k), str) and HEX.fullmatch(grid[k]), 'Invalid lineage: ' + k)
    require(grid.get('lr_grid') == [1e-5, 2e-5, 5e-5], 'Unexpected LR grid')
    require((grid.get('stress') or {}).get('passed') is True, 'No prior stress evidence')
    completed = grid['completed']; require(set(completed) == {'1e-05', '2e-05'}, 'Expected exactly two completed candidates')
    ck = root / 'checkpoints'; init = verify_checkpoint(ck / 'init', grid['init']['id'], grid)
    require(init['step'] == 0 and init['manifest_sha256'] == grid['init']['manifest_sha256'], 'Initial checkpoint mismatch')
    winners = {}
    for key, row in completed.items():
        require(row['lr'] == float(key) and math.isfinite(row['best_validation_loss']), 'Invalid completed candidate')
        store = row['best_store']; require(store in ('init', 'lr_' + key), 'Unexpected best checkpoint store')
        winners[key] = verify_checkpoint(ck / store, row['best_ref'], grid)
        require(winners[key]['step'] == row['best_step'], 'Completed candidate step mismatch')
    store = ck / 'lr_5e-05'
    candidates = sorted((p for p in store.glob('ckpt-*') if p.is_dir() and (p / 'COMMITTED').is_file()), reverse=True)
    require(bool(candidates), 'No committed remaining candidate')
    # Do not fall back silently to an older checkpoint.
    candidate = verify_checkpoint(store, candidates[0].name, grid, optimizer=True)
    return {'verdict': 'CHECKPOINT_BYTES_VERIFIED', 'config_hash': grid['config_hash'], 'train_sha256': grid['train_sha256'], 'validation_sha256': grid['validation_sha256'], 'initial': init, 'completed': winners, 'resume': candidate, 'gpu_authorized': False}

if __name__ == '__main__':
    try:
        print(json.dumps(audit(), indent=2))
    except Exception as exc:
        print(json.dumps({'verdict': 'BLOCKED', 'reason': str(exc), 'gpu_authorized': False}))
        raise SystemExit(1)
