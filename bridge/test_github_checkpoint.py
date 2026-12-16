import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import patch
import pytest
import private_v9b_bundle as b
import github_checkpoint as g


def fixture(tmp, monkeypatch):
    monkeypatch.setattr(b,'PART',64)
    root=tmp/'volume'; cp=root/b.PARENT; cp.mkdir(parents=True)
    files={}
    for name,data in [('config.json',b'{}'),('tokenizer.json',b'{}'),('model.safetensors.index.json',b'{}'),('model-0.safetensors',b'fixture-not-real-weights')]:
        (cp/name).write_bytes(data); files[name]=b.sha(cp/name)
    m={'shard_sha256':{'model-0.safetensors':files['model-0.safetensors']},'config_sha256':files['config.json'],'tokenizer_file_sha256':files['tokenizer.json'],'index_sha256':files['model.safetensors.index.json']}
    (cp/'provenance_manifest.json').write_text(json.dumps(m)); manifest=b.sha(cp/'provenance_manifest.json'); files['provenance_manifest.json']=manifest
    size=sum((cp/k).stat().st_size for k in files)
    monkeypatch.setattr(b,'MANIFEST',manifest); monkeypatch.setattr(b,'SIZE',size)
    (cp/'VINCent_COMPLETE.json').write_text(json.dumps({'status':'PRIVATE_CHECKPOINT_READBACK_VERIFIED','manifest_sha256':manifest,'files':files,'bytes':size,'public_distribution':False}))
    pins={}
    for name in b.PINS:
        p=root/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text('fixture\n'); pins[name]=b.sha(p)
    monkeypatch.setattr(b,'PINS',pins)
    (root/b.RECEIPT).write_text(json.dumps({'status':'STRUCTURED_REFERENCE_SPLIT_REPAIRED','output_sha256':pins[b.INPUTS+'corpus/reference-structured-clean.jsonl'],'counts':{'retained':30509}}))
    # Use multipart while staying within maximum twelve parts.
    monkeypatch.setattr(b,'PART',512)
    out=tmp/'bundle'; b.pack(root,out)
    return root,out


class FakeGH:
    def __init__(self): self.private=True; self.info=None; self.remote={}; self.writes=0; self.fail_download=False
    def __call__(self,*args):
        if args[:2]==('api','repos/'+g.REPO): return json.dumps({'id':42,'full_name':g.REPO,'private':self.private,'visibility':'private' if self.private else 'public','archived':False,'default_branch':'main'})
        if args[:2]==('api','--paginate'): return json.dumps([[self.info]] if self.info else [[]])
        if args[:2]==('release','create'):
            self.writes+=1; self.info={'id':123,'tag_name':args[2],'draft':True,'assets':[]}; return ''
        if args[:2]==('release','upload'):
            self.writes+=1; p=Path(args[3]); assert p.name not in self.remote; self.remote[p.name]=p.read_bytes()
            self.info['assets'].append({'name':p.name,'state':'uploaded','size':p.stat().st_size,'digest':'sha256:'+b.sha(p)}); return ''
        if args[:2]==('release','download'):
            name=args[args.index('--pattern')+1]; data=self.remote[name]
            if self.fail_download: data=b'x'+data[1:]
            (Path(args[args.index('--dir')+1])/name).write_bytes(data); return ''
        if args[:2]==('release','edit'):
            self.writes+=1; self.info['draft']=False; self.info['immutable']=True; return ''
        raise AssertionError(args)


def test_release_lifecycle(tmp_path,monkeypatch):
    root,p=fixture(tmp_path,monkeypatch); api=FakeGH(); monkeypatch.setattr(g,'gh',api)
    r=g.publish(42,p); assert api.info['draft'] is False and r['tag']==g.release_tag(r['receipt_sha256'])
    writes=api.writes; assert g.publish(42,p)==r and api.writes==writes
    dest=tmp_path/'restored'; result=g.restore(42,r['receipt_sha256'],dest)
    assert result['private_import_verified'] and b.inventory(dest)==b.inventory(root)


def test_public_or_wrong_id_fails_before_write(tmp_path,monkeypatch):
    _,p=fixture(tmp_path,monkeypatch); api=FakeGH(); monkeypatch.setattr(g,'gh',api)
    api.private=False
    with pytest.raises(PermissionError): g.publish(42,p)
    api.private=True
    with pytest.raises(PermissionError): g.publish(43,p)
    assert api.writes==0


def test_corrupt_readback_never_publishes(tmp_path,monkeypatch):
    _,p=fixture(tmp_path,monkeypatch); api=FakeGH(); monkeypatch.setattr(g,'gh',api); api.fail_download=True
    with pytest.raises(ValueError): g.publish(42,p)
    assert api.info['draft'] is True


def test_remote_digest_conflict_never_overwrites(tmp_path,monkeypatch):
    _,p=fixture(tmp_path,monkeypatch); api=FakeGH(); monkeypatch.setattr(g,'gh',api); r=g.publish(42,p); writes=api.writes
    api.info['assets'][0]['digest']='sha256:'+'0'*64
    with pytest.raises(ValueError): g.publish(42,p)
    assert api.writes==writes


def test_restore_wrong_pin_or_tampering(tmp_path,monkeypatch):
    _,p=fixture(tmp_path,monkeypatch); api=FakeGH(); monkeypatch.setattr(g,'gh',api); r=g.publish(42,p)
    with pytest.raises(ValueError): g.restore(42,'0'*64,tmp_path/'wrong')
    api.fail_download=True
    with pytest.raises(ValueError): g.restore(42,r['receipt_sha256'],tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def test_cost_admission_before_network(tmp_path):
    p=tmp_path/'cost.json'; p.write_text(json.dumps({'workspace':g.HOST,'destination':g.REPO,'verified_zero_cost':False,'max_bytes':b.CAP,'evidence':'not a verification'}))
    with patch('requests.Session') as session:
        with pytest.raises(PermissionError): g.collect(tmp_path/'volume',p)
        session.assert_not_called()


def test_stage_single_asset_and_block_unreviewed_name(tmp_path,monkeypatch):
    _,p=fixture(tmp_path,monkeypatch); api=FakeGH(); monkeypatch.setattr(g,'gh',api); r=g.publish(42,p)
    stage=tmp_path/'stage'; result=g.stage_asset(42,r['receipt_sha256'],'v9b-part-000.bin',stage)
    assert set(x.name for x in stage.iterdir())=={'v9b-part-000.bin'} and b.sha(stage/result['asset'])==result['sha256']
    with pytest.raises(ValueError): g.stage_asset(42,r['receipt_sha256'],'../bad',tmp_path/'bad-stage')
    assert not (tmp_path/'bad-stage').exists()



def test_nonimmutable_release_rejected(tmp_path,monkeypatch):
    _,p=fixture(tmp_path,monkeypatch); api=FakeGH(); monkeypatch.setattr(g,'gh',api); r=g.publish(42,p)
    api.info['immutable']=False; writes=api.writes
    with pytest.raises(ValueError): g.publish(42,p)
    with pytest.raises(ValueError): g.restore(42,r['receipt_sha256'],tmp_path/'restore')
    assert api.writes==writes


def test_collection_files_only(tmp_path,monkeypatch):
    root,_=fixture(tmp_path,monkeypatch)
    class Response:
        def __init__(self,status,headers=None,data=b'',payload=None): self.status_code=status; self.headers=headers or {}; self.data=data; self.payload=payload
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def json(self): return self.payload
        def iter_content(self,n): yield self.data
    class Session:
        def __init__(self): self.headers={}; self.calls=[]
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def post(self,url,**kw):
            assert url==g.HOST+'/oidc/v1/token' and kw['auth']==(g.RUNNER,'fixture-secret') and kw['data']=={'grant_type':'client_credentials','scope':'files'} and kw['allow_redirects'] is False and self.trust_env is False
            self.calls.append('token'); return Response(200,payload={'access_token':'fixture-token','token_type':'Bearer','scope':'files'})
        def source(self,url,kw):
            from urllib.parse import unquote
            prefix=g.HOST+'/api/2.0/fs/files'+g.VOLUME
            assert url.startswith(prefix) and kw['allow_redirects'] is False and self.headers['Authorization']=='Bearer fixture-token'
            name=unquote(url[len(prefix):]); assert b.allowed(name); return (root/name).read_bytes()
        def head(self,url,**kw):
            data=self.source(url,kw); self.calls.append('HEAD'); return Response(200,{'Content-Length':str(len(data)),'Last-Modified':'Wed, 16 Dec 2026 00:00:00 GMT'})
        def get(self,url,**kw):
            data=self.source(url,kw); h=kw['headers']; lo,hi=map(int,h['Range'][6:].split('-')); self.calls.append('GET'); assert h['If-Unmodified-Since']=='Wed, 16 Dec 2026 00:00:00 GMT'
            block=data[lo:hi+1]; return Response(206,{'Content-Length':str(len(block)),'Content-Range':f'bytes {lo}-{hi}/{len(data)}','Last-Modified':h['If-Unmodified-Since']},block)
    session=Session(); monkeypatch.setenv('VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET','fixture-secret'); monkeypatch.setattr('requests.Session',lambda:session)
    cost=tmp_path/'cost.json'; cost.write_text(json.dumps({'workspace':g.HOST,'destination':g.REPO,'verified_zero_cost':True,'max_bytes':b.CAP,'evidence':'synthetic cost receipt only'}))
    dest=tmp_path/'collected'; out=g.collect(dest,cost)
    assert out['verified_original_files']==len(b.inventory(root)) and b.inventory(dest)==b.inventory(root) and session.calls.count('token')==1
