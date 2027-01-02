"""Verify a GitHub Actions source archive against independently obtained Git tree SHA."""
import argparse, ast, hashlib, io, json, os, re, tarfile, zipfile
from pathlib import Path, PurePosixPath

HEX = re.compile(r'[0-9a-f]{40}')
MAX_BYTES = 64 * 1024 * 1024
MAX_FILES = 10000

def oid(kind, data):
    return hashlib.sha1(f'{kind} {len(data)}\0'.encode() + data).digest()

def safe_path(name):
    p = PurePosixPath(name)
    if not p.parts or p.is_absolute() or '..' in p.parts or '\\' in name or any(x.lower()=='.git' for x in p.parts) or str(p)!=name.rstrip('/'):
        raise ValueError(f'unsafe path {name!r}')
    return p

def tree_oid(files):
    root = {}
    for path, (mode, data) in files.items():
        node = root
        for part in path.parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict): raise ValueError('file/directory conflict')
        if path.name in node: raise ValueError('duplicate path')
        node[path.name] = (mode, oid('blob', data))
    def walk(node):
        entries = []
        for name, v in node.items():
            n = name.encode('utf-8')
            if isinstance(v, dict): entries.append((n+b'/', b'40000 '+n+b'\0'+walk(v)))
            else: entries.append((n, v[0].encode()+b' '+n+b'\0'+v[1]))
        return oid('tree', b''.join(v for _,v in sorted(entries)))
    return walk(root).hex()

def restore(artifact, dest, commit, expected_tree):
    if not HEX.fullmatch(commit) or not HEX.fullmatch(expected_tree): raise ValueError('require exact Git IDs')
    with zipfile.ZipFile(artifact) as z:
        names = z.namelist()
        if sorted(names)!=sorted(['source.tar.gz','commit.txt','tree.txt','SHA256SUMS']): raise ValueError(f'unexpected artifact entries: {names}')
        if any(i.file_size>MAX_BYTES for i in z.infolist()): raise ValueError('oversized artifact')
        if z.read('commit.txt').decode().strip()!=commit or z.read('tree.txt').decode().strip()!=expected_tree: raise ValueError('manifest identity mismatch')
        raw=z.read('source.tar.gz')
        digest=hashlib.sha256(raw).hexdigest()
        if z.read('SHA256SUMS').decode().strip()!=digest+'  source.tar.gz': raise ValueError('archive digest mismatch')
    files={}; total=0; seen=set()
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as t:
        for m in t:
            path=safe_path(m.name)
            if path in seen: raise ValueError('duplicate tar path')
            seen.add(path)
            if len(seen)>MAX_FILES: raise ValueError('too many entries')
            if m.isdir(): continue
            if not m.isfile(): raise ValueError('unsupported symlink, submodule or special member')
            total+=m.size
            if total>MAX_BYTES: raise ValueError('uncompressed archive exceeds bound')
            data=t.extractfile(m).read()
            if len(data)!=m.size: raise ValueError('truncated file')
            mode='100755' if m.mode & 0o111 else '100644'
            files[path]=(mode,data)
    calculated=tree_oid(files)
    if calculated!=expected_tree: raise ValueError(f'Git tree mismatch: {calculated}')
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    for path,(mode,data) in files.items():
        p=dest.joinpath(*path.parts); p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(data); p.chmod(0o755 if mode=='100755' else 0o644)
    return {'commit':commit,'tree':calculated,'files':len(files),'bytes':total,'archive_sha256':digest}

def discover(root):
    """Static inventory; dynamic/optional imports still require actual runtime tests."""
    root=Path(root); packages={p.name for p in root.iterdir() if p.is_dir()}; packages|={p.stem for p in root.glob('*.py')}; external=set(); internal=set(); errors=[]
    for p in sorted(root.rglob('*.py')):
        try: tree=ast.parse(p.read_bytes(),filename=str(p.relative_to(root)))
        except (SyntaxError,UnicodeError) as e: errors.append(str(p.relative_to(root))+': '+str(e)); continue
        for node in ast.walk(tree):
            if isinstance(node,ast.Import): names=[a.name.split('.')[0] for a in node.names]
            elif isinstance(node,ast.ImportFrom) and node.level==0 and node.module: names=[node.module.split('.')[0]]
            else: continue
            for n in names: (internal if n in packages else external).add(n)
    import sys
    return {'internal':sorted(internal),'third_party_candidates':sorted(external-set(sys.stdlib_module_names)),'parse_errors':errors}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('artifact');p.add_argument('destination');p.add_argument('--commit',required=True);p.add_argument('--tree',required=True);p.add_argument('--discover',action='store_true');a=p.parse_args(); result=restore(a.artifact,a.destination,a.commit,a.tree)
    if a.discover: result['dependency_inventory']=discover(a.destination)
    print(json.dumps(result,indent=2))
