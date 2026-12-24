import hashlib
import os
import re
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from native_recovery import download, restore_streamed, head_step
from vincent.neural_fusion.expanded_fusion import install_blocks, restore_expanded_checkpoint, PeerBlockBank
from vincent.neural_fusion.vincent_native.architecture import build_vincent_native_model, HeterogeneousPeerBranch, save_vincent_checkpoint
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer

class Response:
    def __init__(self, status, headers, data=b''):
        self.status_code, self.headers, self.data = status, headers, data
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def iter_content(self, n): yield self.data

class Server:
    def __init__(self, data, fail=None): self.data, self.fail, self.ranges = data, fail, []
    def head(self, *a, **k): return Response(200, {'Content-Length':str(len(self.data)), 'Last-Modified':'Wed, 16 Dec 2026 00:00:00 GMT'})
    def get(self, url, **k):
        h = k['headers']; start, end = map(int, re.findall(r'\d+',h['Range'])); self.ranges.append(start)
        data = self.data[start:end+1]; status = 206
        if start == self.fail: status = 412
        return Response(status, {'Content-Range':f'bytes {start}-{end}/{len(self.data)}','Content-Length':str(len(data)), 'Last-Modified':h['If-Unmodified-Since']}, data)

@pytest.mark.parametrize('mode', ['resume','denied','tamper','path','no-cost','reuse'])
def test_transfer(tmp_path, mode):
    data = b'abcdefghijk'; h = hashlib.sha256(data).hexdigest(); server = Server(data, 4 if mode == 'resume' else (0 if mode == 'denied' else None)); root=tmp_path/'private'; name='native_sampled_recovery_v9b/config.json'
    def run(): return download(server,'https://example.invalid',name,root,h,len(data),free_verified=mode!='no-cost',chunk=4)
    if mode=='path': name='../secret'; pytest.raises(ValueError,run); return
    if mode=='no-cost': pytest.raises(PermissionError,run); assert not server.ranges; return
    if mode=='denied': pytest.raises(ValueError,run); assert not (root/name).exists(); return
    if mode=='tamper': h='0'*64; pytest.raises(ValueError,run); assert not (root/name).exists(); return
    if mode=='resume':
        pytest.raises(ValueError,run); server.fail=None; server.ranges.clear(); assert run()==len(data); assert server.ranges==[4,8]
    else:
        assert run()==len(data); server.ranges.clear(); assert run()==len(data); assert not server.ranges
    assert (root/name).read_bytes()==data

def test_native_fixture(tmp_path):
    torch.set_num_threads(1); torch.manual_seed(18)
    tok=VincentNeutralTokenizer.train(['Margin is collateral for a position.'],num_merges=8)
    peers=[SimpleNamespace(repo=f'fixture/{i:02}',revision='a'*40,kind='matrix_proj',quant_format='F32',tensors={'weight':torch.randn(8,8)},source_hashes={'weight':'a'*64},rights={'resolution_category':'FIXTURE'}) for i in range(27)]
    parent,_=build_vincent_native_model(peers,vocab_size=tok.vocab_size,d_model=8,num_heads=2,kv_latent_dim=4,num_layers=3,max_seq_len=64)
    specs={p.repo:[dict(repo=p.repo,revision=p.revision,kind='swiglu_expert',block_id=str(j),in_dim=8,mid_dim=8,out_dim=8,source_hashes={'fixture':'b'*64},quant_format='F32') for j in range(3 if i<2 else 2)] for i,p in enumerate(peers)}
    model=install_blocks(parent,specs,HeterogeneousPeerBranch)
    with torch.no_grad():
        for _,p in model.iter_peers():
            if isinstance(p,PeerBlockBank): p.gains.fill_(.125)
    root=tmp_path/'checkpoint'; manifest=save_vincent_checkpoint(model,tok,root,max_shard_bytes=16384)
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    ref,rt,_=restore_expanded_checkpoint(root)
    phases=[]
    m,mt,_=restore_streamed(root,phase_hook=phases.append)
    assert phases[0]=='manifest_read' and phases[-1]=='restore_complete'
    assert {'model_construct','expansion_install','tensor_materialize',
            'tensor_copy','tensor_completeness','tokenizer_load'} <= set(phases)
    import ast, inspect
    restore_tree=ast.parse(inspect.getsource(restore_streamed))
    calls=[node.func for node in ast.walk(restore_tree) if isinstance(node,ast.Call)]
    assert not any(
        (isinstance(fn,ast.Name) and fn.id=='install_blocks')
        or (isinstance(fn,ast.Attribute) and fn.attr=='install_blocks')
        for fn in calls
    )
    ref.eval().requires_grad_(False); m.eval().requires_grad_(False)
    assert len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers())==56 and len(manifest['shard_sha256'])>1
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in ref.state_dict().items())
    ids=torch.randint(0,tok.vocab_size,(1,12)); assert torch.equal(ref(ids)['logits'],m(ids)['logits'])
    assert ref.generate(rt,'Margin?',max_new_tokens=3)['generated_ids']==m.generate(mt,'Margin?',max_new_tokens=3)['generated_ids']
    ref.lm_head.requires_grad_(True); m.lm_head.requires_grad_(True)
    a=torch.optim.AdamW(ref.lm_head.parameters(),lr=1e-4,foreach=False); b=torch.optim.AdamW(m.lm_head.parameters(),lr=1e-4,foreach=False)
    for _ in range(2):
        a.zero_grad(set_to_none=True); b.zero_grad(set_to_none=True)
        for _ in range(2):
            loss=ref(ids,labels=ids)['ce_loss']; (loss/2).backward()
            assert head_step(m,ids,ids,b,accumulation=2)==loss.item()
        assert torch.equal(ref.lm_head.weight.grad,m.lm_head.weight.grad)
        a.step(); b.step(); assert torch.equal(ref.lm_head.weight,m.lm_head.weight)
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    assert torch.equal(restore_streamed(root)[0].lm_head.weight,model.lm_head.weight)
    with (root/'config.json').open('a') as f:f.write(' ')
    with pytest.raises(ValueError,match='checksum'): restore_streamed(root)
