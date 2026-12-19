"""Offline, owner-controlled V9B transfer. No network, OAuth or compute APIs."""
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path

PARENT = 'native_sampled_recovery_v9b/'
INPUTS = 'native_unification_inputs_v2/'
MANIFEST = 'bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661'
SIZE = 839101658
CAP = 2 * 1024**3
PART = 200 * 1024**2
CHUNK = 1024**2
PINS = {
    INPUTS+'corpus/reference-structured-clean.jsonl': 'de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c',
    INPUTS+'validation/data/quant/corpus_v1/validation.jsonl': '0f17129a923f969effcd04adb64c0ca5f5807e609687fa97258a5da4217a7343',
    INPUTS+'validation/data/quant/real_v2/validation.jsonl': '855ae23f282700bc0fa8316b5f005e3400ce451b593f71b094854d36d14ca3f0',
}
RECEIPT = INPUTS+'corpus/receipt.json'
MARKER = PARENT+'VINCent_COMPLETE.json'
FIXED = {'provenance_manifest.json', 'config.json', 'tokenizer.json', 'model.safetensors.index.json'}


def allowed(name):
    return name in PINS or name in (RECEIPT, MARKER) or (name.startswith(PARENT) and (name[len(PARENT):] in FIXED or re.fullmatch(r'model-\d+\.safetensors', name[len(PARENT):])))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def regular(root, name):
    if not allowed(name):
        raise ValueError('Unreviewed asset')
    p = root / name
    if root.is_symlink() or any(q.is_symlink() for q in (p, *p.parents) if q == root or root in q.parents) or not p.is_file():
        raise ValueError('Unsafe or missing asset')
    if not 0 < p.stat().st_size <= 1024**3:
        raise ValueError('Asset size out of bounds')
    return p


def read_json(path):
    if path.stat().st_size > 4 * CHUNK:
        raise ValueError('Metadata exceeds bound')
    return json.loads(path.read_text(encoding='utf-8'))


def inventory(root):
    root = Path(root).absolute()
    mpath = regular(root, PARENT+'provenance_manifest.json')
    if sha(mpath) != MANIFEST:
        raise ValueError('Pinned manifest mismatch')
    m = read_json(mpath)
    files = {**m['shard_sha256'], 'config.json': m['config_sha256'], 'tokenizer.json': m['tokenizer_file_sha256'], 'model.safetensors.index.json': m['index_sha256'], 'provenance_manifest.json': MANIFEST}
    mark = read_json(regular(root, MARKER))
    if mark.get('status') != 'PRIVATE_CHECKPOINT_READBACK_VERIFIED' or mark.get('manifest_sha256') != MANIFEST or mark.get('files') != files or mark.get('bytes') != SIZE or mark.get('public_distribution') is not False:
        raise ValueError('Checkpoint marker mismatch')
    if not m['shard_sha256'] or not all(re.fullmatch(r'model-\d+\.safetensors', k) for k in m['shard_sha256']):
        raise ValueError('Unexpected shard names')
    expected = {**{PARENT+k: v for k,v in files.items()}, **PINS}
    result = {}
    for name, digest in expected.items():
        p = regular(root, name)
        if not re.fullmatch(r'[0-9a-f]{64}', digest) or sha(p) != digest:
            raise ValueError('Pinned asset hash mismatch')
        result[name] = {'size': p.stat().st_size, 'sha256': digest}
    if sum(result[PARENT+k]['size'] for k in files) != SIZE:
        raise ValueError('Pinned byte count mismatch')
    receipt = read_json(regular(root, RECEIPT))
    if receipt.get('status') != 'STRUCTURED_REFERENCE_SPLIT_REPAIRED' or receipt.get('output_sha256') != PINS[INPUTS+'corpus/reference-structured-clean.jsonl'] or receipt.get('counts', {}).get('retained') != 30509:
        raise ValueError('Corpus receipt mismatch')
    for name in (MARKER, RECEIPT):
        p = regular(root, name)
        result[name] = {'size': p.stat().st_size, 'sha256': sha(p)}
    if len(result) > 256 or sum(v['size'] for v in result.values()) > CAP:
        raise ValueError('Inventory bound exceeded')
    return result


def pack(root, out):
    root, out = Path(root).absolute(), Path(out).absolute()
    if out == root or out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError('Output must be separate from source')
    expected = inventory(root)
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            zpath = Path(tmp)/'bundle.zip'
            with zipfile.ZipFile(zpath, 'w', compression=zipfile.ZIP_STORED) as z:
                for name in sorted(expected):
                    z.write(regular(root, name), name)
            if inventory(root) != expected:
                raise ValueError('Source changed during packaging')
            parts = []
            with zpath.open('rb') as src:
                remaining = zpath.stat().st_size
                while remaining:
                    name = f'v9b-part-{len(parts):03d}.bin'
                    size = min(PART, remaining)
                    p = out/name
                    with p.open('xb') as dst:
                        left = size
                        while left:
                            b = src.read(min(left, CHUNK))
                            if not b: raise ValueError('Archive truncated')
                            dst.write(b); left -= len(b)
                    parts.append({'name':name,'size':size,'sha256':sha(p)})
                    remaining -= size
            (out/'v9b-bundle.json').write_text(json.dumps({'version':1,'parts':parts,'files':expected}, indent=2))
        return {'parts':len(parts),'bytes':sum(x['size'] for x in parts),'verified_original_files':len(expected)}
    except Exception:
        shutil.rmtree(out)
        raise


def unpack(bundle, dest):
    bundle, dest = Path(bundle).absolute(), Path(dest).absolute()
    if bundle.is_symlink() or dest.exists() or dest.is_symlink() or dest.is_relative_to(bundle) or bundle.is_relative_to(dest):
        raise ValueError('Use separate fresh destination')
    rp = bundle/'v9b-bundle.json'
    if rp.is_symlink(): raise ValueError('Unsafe receipt')
    receipt = read_json(rp)
    parts, expected = receipt['parts'], receipt['files']
    if receipt['version'] != 1 or not 1 <= len(parts) <= 12 or not 1 <= len(expected) <= 256 or any(not allowed(n) for n in expected):
        raise ValueError('Invalid bundle inventory')
    if any(not isinstance(v['size'], int) or not 0 < v['size'] <= 1024**3 or not re.fullmatch(r'[0-9a-f]{64}',v['sha256']) for v in expected.values()) or sum(v['size'] for v in expected.values()) > CAP:
        raise ValueError('Invalid asset bounds')
    dest.mkdir(mode=0o700, parents=False, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            zpath = Path(tmp)/'bundle.zip'
            with zpath.open('xb') as dst:
                total = 0
                for i, x in enumerate(parts):
                    name = f'v9b-part-{i:03d}.bin'
                    p = bundle/name
                    if x['name'] != name or p.is_symlink() or not p.is_file() or not isinstance(x['size'],int) or not 0 < x['size'] <= PART or p.stat().st_size != x['size'] or sha(p) != x['sha256']:
                        raise ValueError('Part identity mismatch')
                    total += x['size']
                    if total > CAP + 2*CHUNK: raise ValueError('Archive exceeds bound')
                    with p.open('rb') as src: shutil.copyfileobj(src, dst, CHUNK)
            with zipfile.ZipFile(zpath) as z:
                members = z.infolist()
                if len(members) != len(expected) or set(x.filename for x in members) != set(expected): raise ValueError('Unexpected archive entries')
                for x in members:
                    if x.is_dir() or stat.S_ISLNK(x.external_attr >> 16) or x.compress_type != zipfile.ZIP_STORED or x.file_size != expected[x.filename]['size']:
                        raise ValueError('Unsafe archive entry')
                    p = dest/x.filename
                    p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    with z.open(x) as src, p.open('xb') as dst: shutil.copyfileobj(src, dst, CHUNK)
                    if sha(p) != expected[x.filename]['sha256']: raise ValueError('Asset integrity mismatch')
        if inventory(dest) != expected: raise ValueError('Original pinned asset verification failed')
        return {'verified_original_files':len(expected),'checkpoint_bytes':SIZE,'private_import_verified':True}
    except Exception:
        shutil.rmtree(dest)
        raise


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['pack','unpack'])
    p.add_argument('source'); p.add_argument('destination')
    a = p.parse_args()
    print(json.dumps((pack if a.action=='pack' else unpack)(a.source,a.destination)))
