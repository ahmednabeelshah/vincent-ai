"""Pinned private V9B collection, GitHub Releases publication, and restoration.
Run from an authorized owner-controlled CPU host; no jobs or compute APIs.
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote
import private_v9b_bundle as bundle

REPO = 'ahmednabeelshah/vincent-checkpoints'
HOST = 'https://dbc-4f65fcb3-c7e8.cloud.databricks.com'
RUNNER = '25bdd244-46f5-4d44-a661-d040d7624235'
VOLUME = '/Volumes/workspace/default/vincent_checkpoints/'


def gh(*args):
    env = {**os.environ, 'GH_HOST':'github.com', 'GH_PROMPT_DISABLED':'1', 'GH_NO_UPDATE_NOTIFIER':'1'}
    try:
        r = subprocess.run(['gh', *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=7200, check=True)
        return r.stdout.decode('utf-8')
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise RuntimeError('GitHub CLI operation failed; inspect authorized host privately') from None


def repo_check(repo_id):
    r = json.loads(gh('api', 'repos/'+REPO))
    if r.get('full_name') != REPO or r.get('private') is not True or r.get('visibility') != 'private' or r.get('id') != repo_id or r.get('archived') is True:
        raise PermissionError('Private repository identity check failed')
    return r


def assets(directory, expected_receipt=None):
    directory = Path(directory).absolute()
    p = directory/'v9b-bundle.json'
    if directory.is_symlink() or p.is_symlink() or not p.is_file():
        raise ValueError('Unsafe bundle')
    digest = bundle.sha(p)
    if expected_receipt is not None and digest != expected_receipt:
        raise ValueError('Pinned release receipt mismatch')
    receipt = bundle.read_json(p)
    parts = receipt['parts']
    if receipt['version'] != 1 or not 1 <= len(parts) <= 12:
        raise ValueError('Invalid multipart receipt')
    result = {p.name: (p.stat().st_size, digest)}
    for i, part in enumerate(parts):
        name = f'v9b-part-{i:03d}.bin'
        f = directory/name
        if part['name'] != name or f.is_symlink() or not f.is_file() or not 0 < part['size'] <= bundle.PART or f.stat().st_size != part['size'] or bundle.sha(f) != part['sha256']:
            raise ValueError('Part identity mismatch')
        result[name] = (part['size'], part['sha256'])
    if set(x.name for x in directory.iterdir()) != set(result) or sum(s for s,h in result.values()) > bundle.CAP+6*bundle.CHUNK:
        raise ValueError('Unexpected release assets')
    return digest, result


def release_tag(receipt):
    if not re.fullmatch(r'[0-9a-f]{64}', receipt):
        raise ValueError('Require exact SHA-256 receipt')
    return 'v9b-'+bundle.MANIFEST[:12]+'-'+receipt[:24]


def release_info(tag):
    pages = json.loads(gh('api','--paginate','--slurp','repos/'+REPO+'/releases?per_page=100'))
    matches = [r for page in pages for r in page if r.get('tag_name') == tag]
    if len(matches)>1:
        raise ValueError('Ambiguous release')
    return matches[0] if matches else None


def check_remote(info, expected, partial=False):
    remote = {}
    for a in info.get('assets', []):
        n = a.get('name')
        if n in remote or n not in expected or a.get('state') != 'uploaded' or a.get('size') != expected[n][0] or a.get('digest') != 'sha256:'+expected[n][1]:
            raise ValueError('Remote asset identity mismatch; no overwrite')
        remote[n] = a
    if not partial and set(remote) != set(expected):
        raise ValueError('Incomplete release')
    return remote


def readback(repo_id, tag, info, destination, expected_receipt, expected=None):
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError('Require fresh private download directory')
    # Never download unbounded or unreviewed assets.
    names = [a.get('name') for a in info.get('assets', [])]
    if len(names)!=len(set(names)) or not 2 <= len(names)<=13 or 'v9b-bundle.json' not in names or any(n!='v9b-bundle.json' and not re.fullmatch(r'v9b-part-\d{3}\.bin',n or '') for n in names) or any(a.get('state')!='uploaded' or not isinstance(a.get('size'),int) or not 0<a['size']<=(4*bundle.CHUNK if a['name']=='v9b-bundle.json' else bundle.PART) for a in info['assets']) or sum(a['size'] for a in info['assets'])>bundle.CAP+6*bundle.CHUNK:
        raise ValueError('Unexpected remote inventory')
    if expected is not None: check_remote(info, expected)
    repo_check(repo_id)
    destination.mkdir(mode=0o700)
    try:
        for name in names:
            gh('release','download',tag,'--repo',REPO,'--pattern',name,'--dir',str(destination))
        digest, actual = assets(destination, expected_receipt)
        check_remote(info,actual)
        repo_check(repo_id)
        return actual
    except Exception:
        import shutil
        shutil.rmtree(destination)
        raise


def publish(repo_id, directory):
    directory = Path(directory).absolute()
    r = repo_check(repo_id)
    receipt, expected = assets(directory)
    tag = release_tag(receipt)
    # Check original pins, not merely a transport receipt supplied by the caller.
    with tempfile.TemporaryDirectory() as t:
        bundle.unpack(directory, Path(t)/'verified')
    info = release_info(tag)
    if info is None:
        repo_check(repo_id)
        gh('release','create',tag,'--repo',REPO,'--draft','--prerelease','--target',r['default_branch'],'--title',tag,'--notes','Pinned private V9B checkpoint; bundle receipt SHA-256 '+receipt)
        info = release_info(tag)
        if info is None or info.get('draft') is not True: raise ValueError('Draft creation not verified')
    if info.get('draft') is not True and info.get('immutable') is not True:
        raise ValueError('Refuse non-immutable existing release')
    existing = check_remote(info,expected,partial=info.get('draft') is True)
    if info.get('draft') is True:
        for name in expected:
            if name not in existing:
                repo_check(repo_id)
                gh('release','upload',tag,str(directory/name),'--repo',REPO)
    info = release_info(tag)
    if info is None: raise ValueError('Release disappeared')
    check_remote(info, expected)
    with tempfile.TemporaryDirectory() as t:
        readback(repo_id,tag,info,Path(t)/'readback',receipt,expected)
    if info.get('draft') is True:
        repo_check(repo_id)
        gh('release','edit',tag,'--repo',REPO,'--draft=false','--prerelease')
    final = release_info(tag)
    if final is None or final.get('draft') is not False or final.get('immutable') is not True: raise ValueError('Published immutable release not verified; enable release immutability before publication')
    check_remote(final,expected)
    repo_check(repo_id)
    return {'tag':tag,'release_id':final['id'],'receipt_sha256':receipt,'asset_count':len(expected),'verified_bytes':sum(x[0] for x in expected.values())}


def restore(repo_id, receipt, dest):
    tag = release_tag(receipt)
    repo_check(repo_id)
    info = release_info(tag)
    if info is None or info.get('draft') is not False or info.get('immutable') is not True: raise ValueError('Published immutable pinned release required')
    with tempfile.TemporaryDirectory() as t:
        path = Path(t)/'bundle'
        readback(repo_id,tag,info,path,receipt)
        return {**bundle.unpack(path,dest),'release_id':info['id'],'tag':tag}



def stage_asset(repo_id, receipt, name, dest):
    """Stage one verified asset for a bounded private Actions artifact."""
    import shutil
    tag = release_tag(receipt)
    repo_check(repo_id)
    info = release_info(tag)
    if info is None or info.get('draft') is not False or info.get('immutable') is not True:
        raise ValueError('Published immutable pinned release required')
    entries = [a for a in info.get('assets', []) if a.get('name')=='v9b-bundle.json']
    if len(entries)!=1 or entries[0].get('digest')!='sha256:'+receipt or not 0<entries[0].get('size',0)<=4*bundle.CHUNK:
        raise ValueError('Release receipt metadata mismatch')
    dest = Path(dest).absolute()
    if dest.exists() or dest.is_symlink(): raise ValueError('Fresh staging directory required')
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t); rp=tmp/'v9b-bundle.json'
        gh('release','download',tag,'--repo',REPO,'--pattern',rp.name,'--dir',t)
        if rp.is_symlink() or not rp.is_file() or rp.stat().st_size!=entries[0]['size'] or bundle.sha(rp)!=receipt:
            raise ValueError('Pinned receipt mismatch')
        j=bundle.read_json(rp); parts=j['parts']
        if j['version']!=1 or not 1<=len(parts)<=12: raise ValueError('Invalid bundle receipt')
        expected={rp.name:(rp.stat().st_size,receipt)}
        for i,x in enumerate(parts):
            n=f'v9b-part-{i:03d}.bin'
            if x['name']!=n or not 0<x['size']<=bundle.PART or not re.fullmatch(r'[0-9a-f]{64}',x['sha256']):
                raise ValueError('Invalid receipt asset')
            expected[n]=(x['size'],x['sha256'])
        if sum(s for s,h in expected.values())>bundle.CAP+6*bundle.CHUNK or name not in expected:
            raise ValueError('Unreviewed staging asset')
        check_remote(info,expected)
        if name!=rp.name:
            repo_check(repo_id)
            gh('release','download',tag,'--repo',REPO,'--pattern',name,'--dir',t)
        p=tmp/name
        if p.is_symlink() or not p.is_file() or p.stat().st_size!=expected[name][0] or bundle.sha(p)!=expected[name][1]:
            raise ValueError('Asset checksum mismatch')
        repo_check(repo_id)
        dest.mkdir(mode=0o700)
        try:
            with p.open('rb') as src,(dest/name).open('xb') as dst: shutil.copyfileobj(src,dst,bundle.CHUNK)
            if bundle.sha(dest/name)!=expected[name][1]: raise ValueError('Staged asset mismatch')
        except Exception:
            shutil.rmtree(dest); raise
    return {'asset':name,'size':expected[name][0],'sha256':expected[name][1],'tag':tag,'receipt_sha256':receipt}


def cost_admission(path):
    x = bundle.read_json(Path(path))
    if x.get('workspace') != HOST or x.get('destination') != REPO or x.get('verified_zero_cost') is not True or not isinstance(x.get('evidence'),str) or len(x['evidence'].strip())<12 or not isinstance(x.get('max_bytes'),int) or not bundle.SIZE <= x['max_bytes'] <= bundle.CAP:
        raise PermissionError('Exact owner-verified zero-cost Files API transfer evidence required')
    return x['max_bytes']


def collect(root, cost_receipt):
    import requests
    from native_recovery import download
    max_bytes = cost_admission(cost_receipt)  # Before any provider network request.
    root = Path(root).absolute()
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_mode & 0o077: raise ValueError('Require private destination')
    with requests.Session() as session:
        session.trust_env = False
        secret = os.environ['VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET']
        with session.post(HOST+'/oidc/v1/token',auth=(RUNNER,secret),data={'grant_type':'client_credentials','scope':'files'},allow_redirects=False,timeout=15) as response:
            if response.status_code != 200: raise PermissionError('Files OAuth denied')
            x = response.json()
            if str(x.get('token_type','')).lower()!='bearer' or x.get('scope','files')!='files' or not isinstance(x.get('access_token'),str) or not 0<len(x['access_token'])<=16384 or re.search(r'\s',x['access_token']): raise PermissionError('Invalid files token')
            session.headers['Authorization']='Bearer '+x['access_token']
        def metadata(name):
            if not bundle.allowed(name): raise ValueError('Unexpected source asset')
            url=HOST+'/api/2.0/fs/files'+quote(VOLUME+name,safe='/')
            with session.head(url,headers={'Accept-Encoding':'identity'},allow_redirects=False,timeout=30) as r:
                size=int(r.headers.get('Content-Length','-1'))
                if r.status_code!=200 or not 0<size<=1024**3 or not r.headers.get('Last-Modified') or r.headers.get('Content-Encoding','identity')!='identity': raise ValueError('File metadata denied')
                return size,r.headers['Last-Modified']
        def small(name, size, modified):
            if size>4*bundle.CHUNK: raise ValueError('Metadata exceeds bound')
            url=HOST+'/api/2.0/fs/files'+quote(VOLUME+name,safe='/')
            with session.get(url,headers={'Range':f'bytes=0-{size-1}','If-Unmodified-Since':modified,'Accept-Encoding':'identity'},allow_redirects=False,timeout=30,stream=True) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes 0-{size-1}/{size}' or r.headers.get('Last-Modified')!=modified or r.headers.get('Content-Length')!=str(size) or r.headers.get('Content-Encoding','identity')!='identity': raise ValueError('Metadata range mismatch')
                data=bytearray()
                for b in r.iter_content(65536):
                    data.extend(b)
                    if len(data)>size: raise ValueError('Metadata exceeds size')
                if len(data)!=size: raise ValueError('Metadata truncated')
            p=root/name
            for q in reversed(p.parents):
                if q==root or root in q.parents:
                    q.mkdir(mode=0o700,exist_ok=True)
                    if q.is_symlink() or q.stat().st_mode & 0o077: raise ValueError('Unsafe private directory')
            if p.is_symlink(): raise ValueError('Unsafe destination')
            if p.exists():
                if not p.is_file() or p.stat().st_mode & 0o077 or p.stat().st_nlink!=1 or p.read_bytes()!=data: raise ValueError('Existing metadata mismatch')
            else:
                fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
                with os.fdopen(fd,'wb') as f: f.write(data)
            return json.loads(data)
        name=bundle.PARENT+'provenance_manifest.json'; size,_=metadata(name)
        if size>4*bundle.CHUNK: raise ValueError('Manifest exceeds bound')
        download(session,HOST,name,root,bundle.MANIFEST,size,free_verified=True)
        m=bundle.read_json(root/name)
        files={**m['shard_sha256'],'config.json':m['config_sha256'],'tokenizer.json':m['tokenizer_file_sha256'],'model.safetensors.index.json':m['index_sha256'],'provenance_manifest.json':bundle.MANIFEST}
        if not m['shard_sha256'] or not all(re.fullmatch(r'model-\d+\.safetensors',k) for k in m['shard_sha256']): raise ValueError('Unexpected shard inventory')
        expected={**{bundle.PARENT+k:v for k,v in files.items()},**bundle.PINS}
        meta={n:metadata(n) for n in [*expected,bundle.MARKER,bundle.RECEIPT]}
        if len(meta)>256 or sum(v[0] for v in meta.values())>max_bytes or sum(meta[bundle.PARENT+k][0] for k in files)!=bundle.SIZE: raise ValueError('Source transfer bound mismatch')
        marker=small(bundle.MARKER,*meta[bundle.MARKER]); receipt=small(bundle.RECEIPT,*meta[bundle.RECEIPT])
        if marker.get('status')!='PRIVATE_CHECKPOINT_READBACK_VERIFIED' or marker.get('files')!=files or marker.get('manifest_sha256')!=bundle.MANIFEST or marker.get('bytes')!=bundle.SIZE or marker.get('public_distribution') is not False: raise ValueError('Original custody marker mismatch')
        if receipt.get('status')!='STRUCTURED_REFERENCE_SPLIT_REPAIRED' or receipt.get('output_sha256')!=bundle.PINS[bundle.INPUTS+'corpus/reference-structured-clean.jsonl'] or receipt.get('counts',{}).get('retained')!=30509: raise ValueError('Original corpus receipt mismatch')
        for n,h in expected.items():
            download(session,HOST,n,root,h,meta[n][0],free_verified=True,seconds=7200)
    return {'verified_original_files':len(bundle.inventory(root)),'checkpoint_bytes':bundle.SIZE}


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    c=sub.add_parser('collect'); c.add_argument('destination'); c.add_argument('--cost-receipt',required=True)
    u=sub.add_parser('publish'); u.add_argument('bundle'); u.add_argument('--repo-id',type=int,required=True)
    d=sub.add_parser('restore'); d.add_argument('destination'); d.add_argument('--repo-id',type=int,required=True); d.add_argument('--receipt-sha256',required=True)
    s=sub.add_parser('stage'); s.add_argument('destination'); s.add_argument('--repo-id',type=int,required=True); s.add_argument('--receipt-sha256',required=True); s.add_argument('--asset',required=True)
    a=p.parse_args()
    try:
        r=collect(a.destination,a.cost_receipt) if a.action=='collect' else publish(a.repo_id,a.bundle) if a.action=='publish' else stage_asset(a.repo_id,a.receipt_sha256,a.asset,a.destination) if a.action=='stage' else restore(a.repo_id,a.receipt_sha256,a.destination)
        print(json.dumps(r))
    except Exception as e:
        p.exit(2,'Checkpoint operation stopped: '+type(e).__name__+'\n')
